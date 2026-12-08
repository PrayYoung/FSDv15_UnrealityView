"""One frozen, gated Difix/TAESD experiment; no reserved/native data access."""
import argparse, hashlib, json, math, os, random, shutil, sys, time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw
from safetensors.torch import save_file, load_file
from diffusers import AutoencoderTiny
from huggingface_hub import hf_hub_download
from unrealityview.data.cache import atomic_json
from unrealityview.pipeline2.flying_data import FlyingScenes
from unrealityview.pipeline2.difix_refiner import DifixRefiner,Codec,CompatibleLoRA,pixel_holes,choose_codec,interleave
from unrealityview.pipeline2.losses import ChannelNormalizedVGG16,three_term_loss,decoded_rgb_for_loss
from unrealityview.pipeline2.hybrid_evaluate import metrics,temporal,rgb_image

SUBSET=[0,10,20,30,40,50,60,67]


def seed():torch.manual_seed(42);random.seed(42);np.random.seed(42)
def finite(x):
    if not torch.isfinite(x).all():raise ValueError('Nonfinite output')
    return x


def timing(fn,warmup=5,repeats=20,*,autocast=True):
    with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16,enabled=autocast):
        for _ in range(warmup):fn()
        values=[]
        for _ in range(repeats):
            a=torch.cuda.Event(enable_timing=True);b=torch.cuda.Event(enable_timing=True)
            a.record();fn();b.record();b.synchronize();values.append(a.elapsed_time(b))
    return dict(median_ms=float(np.median(values)),p95_ms=float(np.percentile(values,95)),batch_size=1,warmup=warmup,repeats=repeats)


def refs(dataset,tiny):
    # Exactly one TAESD front decode and one selected-codec encode per frame.
    for d in dataset.data:
        result=[]
        for start in range(0,68,4):
            with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):
                front=decoded_rgb_for_loss(tiny.decode(d['cameras'][start:start+4,0].cuda())).clamp(0,1)
                content=F.interpolate(front.float(),size=(307,512),mode='bilinear',align_corners=False)
                result.append(F.pad(content,(0,0,6,7)).cpu())
        d['reference_rgb']=torch.cat(result)


def preencode(dataset,codec):
    for d in dataset.data:
        storage=d.setdefault('codec_cache',{}).setdefault('native_vae' if codec.native else 'taesd',{})
        for role,source in (('reference_z','reference_rgb'),('target_z','truth')):
            if role in storage:
                d[role]=storage[role];continue
            values=[]
            for start in range(0,68,4):
                x=d[source][start:start+4].cuda().float()
                if source=='truth':x=x/255
                with torch.autocast('cuda',dtype=torch.bfloat16):values.append(codec.encode(x)[0].cpu())
            d[role]=storage[role]=torch.cat(values)


def prepare(dataset,pairs,codec,augment=False):
    # Only copy fields consumed by this architecture to the GPU.
    keys=('rough_rgb','truth','mask','observed','reference_z','target_z')
    b={k:torch.stack([dataset.data[s][k][i] for s,i in pairs]).cuda() for k in keys}
    b['rough_rgb']=b['rough_rgb'].float()/255;b['truth']=b['truth'].float()/255
    b['mask']=b['mask'].float();b['observed']=b['observed'].float()
    if augment:
        b['rough_rgb'],b['mask'],b['observed']=pixel_holes(b['rough_rgb'],b['mask'],b['observed'])
        drop=torch.rand(len(pairs),device='cuda')<.15;b['reference_z'][drop]=0
    b['rough_z'],b['context']=codec.encode(b['rough_rgb'])
    return b


def encode_predict(model,codec,b):
    z,context=codec.encode(b['rough_rgb'])
    pred=model(z,b['reference_z'],b['mask'],b['observed'])
    return codec.decode(pred,context)


def predict(model,codec,b,drop=False,decode=True):
    ref=torch.zeros_like(b['reference_z']) if drop else b['reference_z']
    z=model(b['rough_z'],ref,b['mask'],b['observed'])
    if not decode:return finite(z)
    rgb=decoded_rgb_for_loss(finite(codec.decode(z,b['context']))).float()
    return finite(z),finite(rgb)


@torch.no_grad()
def subset(model,codec,val,vgg,images=False):
    model.eval();scores=[];pictures={}
    for s in range(2):
        pictures[s]=[]
        for i in SUBSET:
            with torch.autocast('cuda',dtype=torch.bfloat16):
                b=prepare(val,[(s,i)],codec);z,rgb=predict(model,codec,b);rgb=rgb.clamp(0,1)
                x=rgb[:,:,6:313];y=b['truth'][:,:,6:313]
                scores.append(dict(psnr=float(-10*torch.log10((x-y).square().mean().clamp_min(1e-12))),vgg=float(vgg(x,y))))
            if images:pictures[s].append(rgb[0].cpu())
    return {k:sum(v[k] for v in scores)/len(scores) for k in ('psnr','vgg')},pictures


def strip(path,cols,labels):
    rows=len(cols[0]);sheet=Image.new('RGB',(512*len(cols),344*rows),'#111820');draw=ImageDraw.Draw(sheet)
    for c,(frames,label) in enumerate(zip(cols,labels)):
        for r,frame in enumerate(frames):
            sheet.paste(rgb_image(frame),(c*512,r*344+24));draw.text((c*512+5,r*344+5),label,fill='white')
    sheet.save(path)


def save_adapter(output,model,state,step,score,label):
    temp=output/'best_val_ema.tmp';save_file({k:v.float().cpu().contiguous() for k,v in state.items()},str(temp),metadata=dict(format='unrealityview-difix-v1',step=str(step),codec=label));temp.replace(output/'best_val_ema.safetensors')
    atomic_json(output/'best_checkpoint.json',dict(step=step,val_vgg=score['vgg'],val_psnr=score['psnr'],codec=label))


@torch.no_grad()
def parity(pipe,model,native,val,output):
    from unrealityview.pipeline2.difix_parity import pipeline_parity
    rough=val.data[0]['rough_rgb'][0:1].cuda().float()/255
    ref=val.data[0]['reference_rgb'][0:1].cuda()
    return pipeline_parity(pipe,model,native,rough,ref)


@torch.no_grad()
def codec_sanity(native,tiny,val):
    rgb=val.data[0]['rough_rgb'][:1].cuda().float()/255;rows={}
    for name,codec in (('native_vae',native),('taesd',tiny)):
        with torch.autocast('cuda',dtype=torch.bfloat16):
            z,context=codec.encode(rgb);decoded=decoded_rgb_for_loss(codec.decode(z,context)).clamp(0,1)
        x=decoded[:,:,6:313];y=rgb[:,:,6:313]
        rows[name]=dict(scaled_latent_mean=float(z.float().mean()),scaled_latent_std=float(z.float().std()),per_channel_mean=z.float().mean((0,2,3)).tolist(),per_channel_std=z.float().std((0,2,3)).tolist(),roundtrip_psnr_db=float(-10*torch.log10((x-y).square().mean())),scaling_factor=codec.scale,skip_count=4 if codec.native else 0)
    return rows


@torch.no_grad()
def evaluate(model,codecs,selected,val,vgg,output,zero_state,trained_state,baseline):
    trained_name='difix_'+selected+'_lora';reports=[];fusion={}
    for s,identity in enumerate(val.ids):
        atomic_json(output/'progress.json',dict(stage='final_evaluation',scene=identity))
        predictions={}
        for name,codec_key,state,drop in ((trained_name,selected,trained_state,False),(trained_name+'_dropref',selected,trained_state,True),('difix_full_vae_zeroshot','native_vae',zero_state,False),('difix_taesd_zeroshot','taesd',zero_state,False)):
            model.restore_adapter(state);codec=codecs[codec_key];preencode(val,codec);values=[]
            for i in range(68):
                with torch.autocast('cuda',dtype=torch.bfloat16):
                    b=prepare(val,[(s,i)],codec);_,rgb=predict(model,codec,b,drop=drop)
                values.append(rgb.clamp(0,1).cpu())
            predictions[name]=torch.cat(values)
        d=val.data[s];truth=d['truth'].float()/255;predictions['raw_rough']=d['rough_rgb'].float()/255
        values=[]
        for start in range(0,68,4):
            with torch.autocast('cuda',dtype=torch.bfloat16):
                # Codec reference uses the exact cached target TAESD latents.
                pixels=decoded_rgb_for_loss(codecs['taesd'].decode(d['target'][start:start+4].cuda())).float().clamp(0,1)
            values.append(pixels.cpu())
        predictions['taesd_codec']=torch.cat(values)
        rows={k:metrics(v,truth,d['pixel_mask'],d['pixel_observed'],vgg) for k,v in predictions.items()}
        for tag,data in baseline.items():
            scene=next(x for x in data['scene_reports'] if x['sequence']==identity)
            rows[tag]=scene['variants']['with_6_cams']
        reports.append(dict(sequence=identity,frames=68,variants=rows,temporal={k:temporal(v[:,:,6:313],truth[:,:,6:313]) for k,v in predictions.items()}))
        indices=[0,23,43,63]
        strip(output/f'val_{identity}_comparison.png',[[predictions[k][i] for i in indices] for k in ('raw_rough','difix_full_vae_zeroshot','difix_taesd_zeroshot',trained_name)]+[[truth[i] for i in indices]],['Raw rough','Native VAE zero-shot','TAESD zero-shot',trained_name,'PoseB generative teacher'])
        frames=[]
        for x in predictions[trained_name]:
            x=x.clone();x[:,:6]=0;x[:,313:]=0;frames.append(rgb_image(x))
        frames[0].save(output/f'val_{identity}_{"day" if identity=="047" else "night"}_difix.gif',save_all=True,append_images=frames[1:],duration=100,loop=0)
        atomic_json(output/'per_scene.json',reports)
    # The old base UNet weights remain unchanged until every zero-shot comparison is complete.
    model.restore_adapter(trained_state);preencode(val,codecs[selected]);b=prepare(val,[(0,0)],codecs[selected])
    with torch.autocast('cuda',dtype=torch.bfloat16):unfused=predict(model,codecs[selected],b,decode=False).float()
    model.fuse()
    with torch.autocast('cuda',dtype=torch.bfloat16):fused=predict(model,codecs[selected],b,decode=False).float()
    fusion=dict(max_abs_latent_difference=float((unfused-fused).abs().max()),mean_abs_latent_difference=float((unfused-fused).abs().mean()),fp32_unit_equivalence='tested locally; BF16 base fusion rounds weights')
    timings={'unet_only':timing(lambda:model(b['rough_z'],b['reference_z'],b['mask'],b['observed'])), 'selected_codec_encode_unet_decode':timing(lambda:encode_predict(model,codecs[selected],b))}
    # All timing variants use cached reference/prompt. Include both codec totals.
    for key,codec in codecs.items():
        preencode(val,codec);timed_batch=prepare(val,[(0,0)],codec)
        timings[key+'_encode_unet_decode']=timing(lambda:encode_predict(model,codec,timed_batch))
    atomic_json(output/'evaluation.json',dict(status='completed',scene_reports=reports,trained_variant=trained_name,latency=timings,fusion=fusion,active_rows=[6,313],ground_truth='Dynamic3DGS+Difix generative teacher; not real novel-view ground truth',latency_excludes=['prompt encoding','reference encoding','native JPEG decode','camera encoding','depth','IO','network'],latency_note='Preloaded RGB, masks and reference latents; CUDA event timing; no data loading or full-system FPS claim',mask_note='M1 includes pinhole-filled pixels; actual_observed separately measured',selection_note='Same validation scenes select checkpoint; no independent test claim'))


def main():
    p=argparse.ArgumentParser();p.add_argument('--cache',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--resume',type=Path,help='Verified recovery directory; resumes after fresh preflights');p.add_argument('--parity-only',action='store_true',help='Only two validation caches, no VGG download or optimizer; preserve the strict parity gate');a=p.parse_args()
    if not torch.cuda.is_available() or torch.cuda.get_device_properties(0).total_memory<22*2**30:raise RuntimeError('24GB-class CUDA GPU required (at least22GiB usable VRAM)')
    seed();torch.set_num_threads(4);output=a.output;output.mkdir(parents=True,exist_ok=True);start=time.monotonic()
    config=json.loads(Path('configs/difix_taesd_flying.json').read_text());contract=json.loads(Path('configs/difix_taesd_contract.json').read_text())
    resume_step=0
    if a.resume:
        if a.parity_only:raise ValueError('Resume cannot be combined with parity-only')
        prior=torch.load(a.resume/'resume_latest.pt',map_location='cpu',weights_only=False)
        if prior['config']!=config:raise ValueError('Frozen resume configuration changed')
        resume_step=int(prior['step']);del prior
        if json.loads((a.resume/'run_config.json').read_text())['contract']!=contract:raise ValueError('Resume pinned model contract changed')
    atomic_json(output/'run_config.json',dict(**config,contract=contract,parity_only=a.parity_only));atomic_json(output/'progress.json',dict(stage='verify_caches'))
    selection=json.loads(Path('configs/flying_export_selection.json').read_text());train=None if a.parity_only else FlyingScenes(a.cache,selection,'train');val=FlyingScenes(a.cache,selection,'val')
    if val.ids!=['047','074'] or (train is not None and set(train.ids)&set(val.ids)):raise ValueError('Split mismatch')
    atomic_json(output/'data_receipt.json',dict(train=train.ids if train is not None else [],val=val.ids,frames_per_scene=68,manifests=(train.receipts if train is not None else [])+val.receipts,reserved_test_access=False,native_archive_download=False))
    if a.resume and json.loads((a.resume/'data_receipt.json').read_text())!=json.loads((output/'data_receipt.json').read_text()):raise ValueError('Resume data manifests/splits changed')
    atomic_json(output/'progress.json',dict(stage='load_pinned_models'))
    # Pin and hash executable remote code before trusting the model loader.
    for name,spec in contract['files'].items():
        path=hf_hub_download(contract['model_repo'],name,revision=contract['model_revision'])
        if hashlib.sha256(Path(path).read_bytes()).hexdigest()!=spec['sha256']:raise ValueError('Pinned source/config hash mismatch: '+name)
    sys.path.insert(0,str(Path('.cache/third_party/difix/src').resolve()))
    from pipeline_difix import DifixPipeline
    pipe=DifixPipeline.from_pretrained(contract['model_repo'],revision=contract['model_revision'],code_revision=contract['model_revision'],use_safetensors=True,trust_remote_code=True,torch_dtype=torch.bfloat16).to('cuda')
    pipe.set_progress_bar_config(disable=True)
    if pipe.scheduler.config.prediction_type!='epsilon' or not math.isclose(pipe.vae.config.scaling_factor,.18215):raise ValueError('Pinned scheduler/VAE contract changed')
    with torch.no_grad():prompt=pipe.encode_prompt(config['prompt'],'cuda',1,False)[0]
    prompt=prompt.to(torch.bfloat16);save_file({'prompt':prompt.cpu().contiguous()},str(output/'prompt_embedding.safetensors'),metadata=dict(prompt=config['prompt'],model_revision=contract['model_revision']))
    pins=json.loads(Path('configs/pixart_stateless_pins.json').read_text())['taesd']
    tiny_ae=AutoencoderTiny.from_pretrained(pins['repo'],revision=pins['revision'],use_safetensors=True,torch_dtype=torch.bfloat16).cuda().eval().requires_grad_(False)
    codecs={'taesd':Codec(tiny_ae),'native_vae':Codec(pipe.vae,True)}
    model=DifixRefiner(pipe.unet,pipe.scheduler,prompt,config['lora_rank'],config['lora_alpha']);model.eval()
    refs(val,codecs['taesd'])
    atomic_json(output/'progress.json',dict(stage='pipeline_parity'))
    check=parity(pipe,model,codecs['native_vae'],val,output)
    sanity=dict(parity=check,codec=codec_sanity(codecs['native_vae'],codecs['taesd'],val),view_order='target0,reference0,target1,reference1',native_decode_skips='rough-only; explicit per-call context',scheduler=contract['scheduler_config'])
    atomic_json(output/'step_sanity.json',sanity)
    if not check['passed']:
        atomic_json(output/'summary.json',dict(status='pipeline_parity_failed',completed_updates=0,parity_only=a.parity_only,first_divergent_stage=check['first_stage_above_tolerance'],total_seconds=time.monotonic()-start))
        raise RuntimeError('Pipeline latent parity gate failed')
    if a.parity_only:
        atomic_json(output/'summary.json',dict(status='parity_diagnostic_completed',completed_updates=0,parity_only=True,total_seconds=time.monotonic()-start))
        return
    vgg=ChannelNormalizedVGG16().cuda().eval()
    pipe.text_encoder.to('cpu');pipe.text_encoder=None;torch.cuda.empty_cache()
    zero=model.adapter_state();zero_scores={};zero_images={};latency={}
    atomic_json(output/'progress.json',dict(stage='zero_shot_benchmarks'))
    for key,codec in codecs.items():
        preencode(val,codec);score,images=subset(model,codec,val,vgg,True);zero_scores[key]=score;zero_images[key]=images
        b=prepare(val,[(0,0)],codec)
        latency[key]=timing(lambda:encode_predict(model,codec,b))
    for s,identity in enumerate(val.ids):
        d=val.data[s]
        strip(output/f'step0_val_{identity}.png',[[d['rough_rgb'][i].float()/255 for i in SUBSET],zero_images['native_vae'][s],zero_images['taesd'][s],[d['truth'][i].float()/255 for i in SUBSET]],['Raw rough','Full VAE zero-shot','TAESD zero-shot','Generative teacher'])
    selected=choose_codec(zero_scores['taesd']['psnr'],zero_scores['native_vae']['psnr'],latency['native_vae']['median_ms'],config)
    sanity.update(zero_shot=zero_scores,latency=latency,selected_codec=selected,passed=selected is not None,optimizer_updates=0,gate_reason='Frozen quality/gap/latency thresholds; native custom skips are not available in TAESD')
    atomic_json(output/'step_sanity.json',sanity)
    if selected is None:
        atomic_json(output/'summary.json',dict(status='stopped_at_compatibility_gate',completed_updates=0,total_seconds=time.monotonic()-start,reason=sanity['gate_reason']));return
    del zero_images
    codec=codecs[selected];refs(train,codecs['taesd']);preencode(train,codec);preencode(val,codec)
    model.unet.enable_gradient_checkpointing();model.train()
    params={n:p for n,p in model.named_parameters() if p.requires_grad}
    atomic_json(output/'parameters.json',dict(total=sum(p.numel() for p in model.parameters()),trainable=sum(p.numel() for p in params.values()),shapes={n:list(v.shape) for n,v in params.items()},targets=model.targets))
    # Confirm the zero-initialized mask and LoRA preserve the selected zero-shot path.
    b=prepare(val,[(0,0)],codec)
    with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):
        a0=model.joint_step(interleave(b['rough_z'],b['reference_z']))[::2];b0=predict(model,codec,b,decode=False)
    zero_delta=float((a0-b0).abs().max())
    if zero_delta>=.001:raise ValueError('Step0 zero adapter changed baseline')
    sanity['zero_adapter_max_abs']=zero_delta;atomic_json(output/'step_sanity.json',sanity)
    def optimizer():return torch.optim.AdamW(params.values(),lr=config['learning_rate'],weight_decay=config['weight_decay'])
    opt=optimizer()
    def update():
        opt.zero_grad(set_to_none=True);terms={}
        for _ in range(4):
            pairs=[(random.randrange(10),random.randrange(68)) for _ in range(4)]
            with torch.autocast('cuda',dtype=torch.bfloat16):
                b=prepare(train,pairs,codec,True);z,rgb=predict(model,codec,b)
                loss,parts=three_term_loss(z,b['target_z'],rgb[:,:,6:313],b['truth'][:,:,6:313],vgg)
            finite(loss);(loss/4).backward()
            for k,v in dict(total=loss,**parts).items():terms[k]=terms.get(k,0)+float(v.detach())/4
        norm=float(torch.nn.utils.clip_grad_norm_(params.values(),config['grad_clip'],error_if_nonfinite=True));opt.step();return terms,norm
    torch.cuda.reset_peak_memory_stats();durations=[]
    for i in range(3):
        torch.cuda.synchronize();t=time.monotonic();terms,norm=update();torch.cuda.synchronize();durations.append(time.monotonic()-t)
        for name,param in params.items():
            if name.endswith('lora_b') or name=='mask_embed.weight':
                if param.grad is None or not torch.isfinite(param.grad).all() or not param.grad.abs().sum()>0:raise ValueError('Missing/zero/nonfinite adapter gradient: '+name)
        print('DIFIX_PREFLIGHT_UPDATE',i+1,flush=True)
    seconds=sum(durations[1:])/2
    atomic_json(output/'cuda_preflight.json',dict(status='passed',optimizer_updates=3,effective_batch=16,batch_size=4,grad_accum=4,seconds_per_update=seconds,per_update_seconds=durations,peak_vram_bytes=torch.cuda.max_memory_allocated(),finite_nonzero_lora_b_and_mask_gradients=True))
    # Leave headroom for full136-frame comparisons, setup and artifact return.
    if seconds*(1500-resume_step)+time.monotonic()-start+1500>min(.9*config['max_cost_usd']/config['hourly_ceiling_usd']*3600,float(os.environ.get('UNREALITY_WALL_BUDGET_SECONDS','inf'))):raise RuntimeError('Measured throughput cannot fit runtime/cost budget; no full training started')
    model.restore_adapter(zero);del opt;opt=optimizer();seed();ema={n:p.detach().clone() for n,p in params.items()}
    score=zero_scores[selected];best=score['vgg'];curve=[dict(step=0,val_vgg=score['vgg'],val_psnr=score['psnr'])];train_curve=[]
    from unrealityview.runtime.training_recovery import save_recovery,restore_recovery
    if a.resume:
        restored=restore_recovery(a.resume,model,opt,config,selected)
        resume_step=restored['step'];ema=restored['ema'];best=restored['best'];curve=restored['validation_curve'];train_curve=restored['training_curve']
        shutil.copy2(a.resume/'best_val_ema.safetensors',output/'best_val_ema.safetensors');shutil.copy2(a.resume/'best_checkpoint.json',output/'best_checkpoint.json')
        atomic_json(output/'resume_receipt.json',dict(resumed_from_step=resume_step,next_optimizer_update=resume_step+1,remaining_updates=1500-resume_step,optimizer_ema_rng_restored=True,config_and_data_verified=True))
        del restored
    else:save_adapter(output,model,zero,0,score,selected)
    atomic_json(output/'validation_curve.json',curve)
    if train_curve:atomic_json(output/'training_curve.json',train_curve)
    elapsed_offset=train_curve[-1]['seconds'] if train_curve else 0.;fit_start=time.monotonic()
    save_recovery(output,model,opt,ema,resume_step,best,curve,train_curve,selected,config)
    atomic_json(output/'progress.json',dict(stage='training',completed_updates=resume_step,total_updates=1500,resumed_from_step=resume_step))
    for step in range(resume_step+1,1501):
        rate=config['learning_rate']*step/100 if step<=100 else 1e-5+(1e-4-1e-5)*.5*(1+math.cos(math.pi*(step-100)/1400))
        for group in opt.param_groups:group['lr']=rate
        model.train();terms,norm=update()
        with torch.no_grad():
            for n,p in params.items():ema[n].lerp_(p,1-config['ema_decay'])
        atomic_json(output/'optimizer_progress.json',dict(completed_updates=step,total_updates=1500,loss=terms['total']))
        atomic_json(output/'progress.json',dict(stage='training',completed_updates=step,total_updates=1500))
        if step==1 or step%20==0:
            train_curve.append(dict(step=step,lr=rate,gradient_norm=norm,seconds=elapsed_offset+time.monotonic()-fit_start,**terms));atomic_json(output/'training_curve.json',train_curve)
        if step%150==0:
            raw=model.adapter_state();model.restore_adapter(ema);score,_=subset(model,codec,val,vgg)
            if not all(math.isfinite(v) for v in score.values()):raise ValueError('Nonfinite validation')
            curve.append(dict(step=step,val_vgg=score['vgg'],val_psnr=score['psnr']));atomic_json(output/'validation_curve.json',curve)
            if score['vgg']<best:best=score['vgg'];save_adapter(output,model,ema,step,score,selected)
            model.restore_adapter(raw)
        if step%300==0:save_recovery(output,model,opt,ema,step,best,curve,train_curve,selected,config)
    trained=load_file(str(output/'best_val_ema.safetensors'));del opt,ema,params;torch.cuda.empty_cache();model.eval()
    baseline={tag:json.loads(Path(path).read_text()) for tag,path in (('pixart_v1','docs/results/pandaset-hybrid-p25-flying-512/evaluation.json'),('pixart_v2','docs/results/pandaset-hybrid-p25-flying-512-v2/evaluation.json'))}
    evaluate(model,codecs,selected,val,vgg,output,zero,trained,baseline)
    atomic_json(output/'summary.json',dict(status='completed',completed_updates=1500,resumed_from_step=resume_step,new_optimizer_updates=1500-resume_step,selected_codec=selected,best_checkpoint=json.loads((output/'best_checkpoint.json').read_text()),preflight_updates_excluded=3,total_seconds=time.monotonic()-start,train_scenes=10,val_scenes=2,validation_frames=136,no_style_or_orbit_training=True))


if __name__=='__main__':main()
