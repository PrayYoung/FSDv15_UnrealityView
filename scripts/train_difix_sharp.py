"""Fresh Difix+TAESD realism experiment; all scientific settings frozen."""
import argparse,copy,hashlib,json,math,os,random,sys,time
from pathlib import Path
import torch
from torch.nn import functional as F
from diffusers import AutoencoderTiny
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file,save_file
from scripts.train_difix_taesd_flying import seed,refs,preencode,prepare,predict,finite,strip,save_adapter,SUBSET
from unrealityview.data.cache import atomic_json
from unrealityview.pipeline2.flying_data import FlyingScenes
from unrealityview.pipeline2.difix_refiner import Codec,DifixRefiner
from unrealityview.pipeline2.difix_parity import pipeline_parity
from unrealityview.pipeline2.sharp_losses import SpatialGramVGG,PatchGAN,adversarial_weight,realism_loss,hinge_discriminator
from unrealityview.pipeline2.hybrid_evaluate import metrics,temporal,rgb_image
from unrealityview.pipeline2.losses import decoded_rgb_for_loss


@torch.no_grad()
def validate(model,codec,val,vgg):
    model.eval();rows=[];pictures={}
    for scene in range(2):
        pictures[scene]=[]
        for index in SUBSET:
            with torch.autocast('cuda',dtype=torch.bfloat16):
                b=prepare(val,[(scene,index)],codec);_,rgb=predict(model,codec,b);rgb=rgb.clamp(0,1);x=rgb[:,:,6:313];y=b['truth'][:,:,6:313];spatial,gram=vgg(x,y)
            rows.append(dict(vgg=float(spatial),gram=float(gram),psnr=float(-10*torch.log10((x-y).square().mean().clamp_min(1e-12)))))
            pictures[scene].append(rgb[0].cpu())
    return {k:sum(r[k] for r in rows)/len(rows) for k in rows[0]},pictures


@torch.no_grad()
def evaluate(model,codec,val,vgg,output):
    reports=[];method='difix_taesd_sharp'
    baselines={name:json.loads(Path(path).read_text()) for name,path in (('pixart_v2','docs/results/pandaset-hybrid-p25-flying-512-v2/evaluation.json'),('difix_taesd_lora','docs/results/pandaset-difix-taesd-flying-512/vast-resume300/evaluation.json'))}
    for scene,identity in enumerate(val.ids):
        atomic_json(output/'progress.json',dict(stage='final_evaluation',scene=identity));predictions={method:[],method+'_dropref':[],'taesd_codec':[]};d=val.data[scene];truth=d['truth'].float()/255
        for index in range(68):
            with torch.autocast('cuda',dtype=torch.bfloat16):
                b=prepare(val,[(scene,index)],codec)
                for name,drop in ((method,False),(method+'_dropref',True)):
                    _,rgb=predict(model,codec,b,drop=drop);predictions[name].append(rgb.clamp(0,1).cpu())
                predictions['taesd_codec'].append(decoded_rgb_for_loss(codec.decode(d['target'][index:index+1].cuda())).float().clamp(0,1).cpu())
        predictions={k:torch.cat(v) for k,v in predictions.items()};predictions['raw_rough']=d['rough_rgb'].float()/255
        rows={k:metrics(v,truth,d['pixel_mask'],d['pixel_observed'],lambda x,y:vgg(x,y)[0]) for k,v in predictions.items()}
        for name,prior in baselines.items():
            old=next(r for r in prior['scene_reports'] if r['sequence']==identity);rows[name]=old['variants']['with_6_cams' if name=='pixart_v2' else 'difix_taesd_lora']
        reports.append(dict(sequence=identity,frames=68,variants=rows,temporal={k:temporal(v[:,:,6:313],truth[:,:,6:313]) for k,v in predictions.items()}))
        indices=[0,23,43,63];strip(output/f'val_{identity}_comparison.png',[[predictions[k][i] for i in indices] for k in ('raw_rough',method,method+'_dropref','taesd_codec')]+[[truth[i] for i in indices]],['Raw rough','Sharp best EMA','Sharp drop reference','TAESD codec','Generative teacher'])
        frames=[rgb_image(v) for v in predictions[method]];frames[0].save(output/f'val_{identity}_{"day" if identity=="047" else "night"}_difix.gif',save_all=True,append_images=frames[1:],duration=100,loop=0)
    atomic_json(output/'evaluation.json',dict(status='completed',trained_variant=method,scene_reports=reports,active_rows=[6,313],ground_truth='Generated3DGS+Difixteacher;notrealnovelviewtruth',selection_note='Samevalidation scenesselectcheckpoint;noindependenttestclaim',mask_note='M1includespinholefill;actual_observedseparate'))


def main():
    p=argparse.ArgumentParser();p.add_argument('--cache',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();seed();torch.set_num_threads(4)
    if not torch.cuda.is_available() or torch.cuda.get_device_properties(0).total_memory<22*2**30:raise RuntimeError('24GB-class CUDA required')
    output=a.output;output.mkdir(parents=True,exist_ok=True);started=time.monotonic();config=json.loads(Path('configs/difix_taesd_sharp.json').read_text());contract=json.loads(Path('configs/difix_taesd_contract.json').read_text())
    atomic_json(output/'run_config.json',dict(**config,contract=contract));atomic_json(output/'progress.json',dict(stage='verify_caches'))
    selection=json.loads(Path('configs/flying_export_selection.json').read_text());train=FlyingScenes(a.cache,selection,'train');val=FlyingScenes(a.cache,selection,'val');atomic_json(output/'data_receipt.json',dict(train=train.ids,val=val.ids,manifests=train.receipts+val.receipts,reserved_test_access=False,native_archive_download=False))
    for name,spec in contract['files'].items():
        path=hf_hub_download(contract['model_repo'],name,revision=contract['model_revision'])
        if hashlib.sha256(Path(path).read_bytes()).hexdigest()!=spec['sha256']:raise ValueError('Pinned code/config mismatch')
    sys.path.insert(0,str(Path('.cache/third_party/difix/src').resolve()));from pipeline_difix import DifixPipeline
    pipe=DifixPipeline.from_pretrained(contract['model_repo'],revision=contract['model_revision'],code_revision=contract['model_revision'],trust_remote_code=True,use_safetensors=True,torch_dtype=torch.bfloat16).to('cuda');pipe.set_progress_bar_config(disable=True)
    with torch.no_grad():prompt=pipe.encode_prompt('remove degradation','cuda',1,False)[0].to(torch.bfloat16)
    save_file({'prompt':prompt.cpu().contiguous()},str(output/'prompt_embedding.safetensors'))
    pins=json.loads(Path('configs/pixart_stateless_pins.json').read_text())['taesd'];tiny=AutoencoderTiny.from_pretrained(pins['repo'],revision=pins['revision'],use_safetensors=True,torch_dtype=torch.bfloat16).cuda().eval().requires_grad_(False);codec=Codec(tiny)
    model=DifixRefiner(pipe.unet,pipe.scheduler,prompt,16,32).eval();refs(val,codec)
    atomic_json(output/'progress.json',dict(stage='pipeline_parity'));rough=val.data[0]['rough_rgb'][:1].cuda().float()/255;ref=val.data[0]['reference_rgb'][:1].cuda();check=pipeline_parity(pipe,model,Codec(pipe.vae,True),rough,ref)
    atomic_json(output/'step_sanity.json',dict(passed=check['passed'],parity=check,selected_codec='taesd',native_compatibility_gate_rerun=False,fresh_pristine_base=True,gate_type='pipeline_parity_only'))
    if not check['passed']:raise RuntimeError('Unchanged pipeline parity gate failed')
    pipe.text_encoder.to('cpu');pipe.text_encoder=None;pipe.vae.to('cpu');pipe.vae=None;torch.cuda.empty_cache()
    refs(train,codec);preencode(train,codec);preencode(val,codec);vgg=SpatialGramVGG().cuda().eval();d=PatchGAN().cuda();model.unet.enable_gradient_checkpointing();params={n:p for n,p in model.named_parameters() if p.requires_grad}
    atomic_json(output/'parameters.json',dict(shapes={n:list(p.shape) for n,p in params.items()},trainable=sum(p.numel() for p in params.values()),discriminator_parameters=sum(p.numel() for p in d.parameters()),targets=model.targets))
    zero=model.adapter_state();pristine_d=copy.deepcopy(d.state_dict());gopt=torch.optim.AdamW(params.values(),lr=1e-4,weight_decay=.01);dopt=torch.optim.AdamW(d.parameters(),lr=1e-4,betas=(0.,.99),weight_decay=.01)
    def update(step):
        gopt.zero_grad(set_to_none=True);dopt.zero_grad(set_to_none=True);terms={};model.train()
        for _ in range(4):
            pairs=[(random.randrange(10),random.randrange(68)) for _ in range(4)]
            with torch.autocast('cuda',dtype=torch.bfloat16):
                b=prepare(train,pairs,codec,True);z,rgb=predict(model,codec,b);x=rgb[:,:,6:313];y=b['truth'][:,:,6:313]
                content,parts=realism_loss(z,b['target_z'],x,y,vgg,config['charbonnier_effective_weight']);d.eval().requires_grad_(False);adv=-d(x).mean();loss=content+adversarial_weight(step)*adv
            finite(loss);(loss/4).backward()
            d.train().requires_grad_(True)
            with torch.autocast('cuda',dtype=torch.bfloat16):real=d(y);fake=d(x.detach());dloss=hinge_discriminator(real,fake)
            finite(dloss);(dloss/4).backward()
            for k,v in dict(total=loss,**parts,g_adv=adv,d_loss=dloss,d_real_mean=real.mean(),d_fake_mean=fake.mean()).items():terms[k]=terms.get(k,0)+float(v.detach())/4
        norm=float(torch.nn.utils.clip_grad_norm_(params.values(),1.,error_if_nonfinite=True))
        if any(p.grad is None or not torch.isfinite(p.grad).all() for p in d.parameters()):raise ValueError('Missing/nonfinite D gradient')
        dopt.step();gopt.step();return terms,norm
    model.train();torch.cuda.reset_peak_memory_stats();times=[];grams=[]
    for i in range(3):
        torch.cuda.synchronize();t=time.monotonic();parts,norm=update(1);torch.cuda.synchronize();times.append(time.monotonic()-t);grams.append(parts['gram'])
        for n,p in params.items():
            if n.endswith('lora_b') or n=='mask_embed.weight':
                if p.grad is None or not torch.isfinite(p.grad).all() or not p.grad.abs().sum()>0:raise ValueError('G preflight gradient:'+n)
        if not any(p.grad.abs().sum()>0 for p in d.parameters()) or not .005<parts['gram']<3.:raise ValueError('D gradient/Gram scale preflight failed')
    seconds=sum(times[1:])/2;atomic_json(output/'cuda_preflight.json',dict(status='passed',optimizer_updates=3,effective_batch=16,seconds_per_update=seconds,gram_values=grams,peak_vram_bytes=torch.cuda.max_memory_allocated(),finite_nonzero_lora_b_mask_and_d_gradients=True))
    if seconds*1000+time.monotonic()-started+900>.85*config['max_cost_usd']/config['hourly_ceiling_usd']*3600:raise RuntimeError('Measured throughput cannot fit frozen1USD budget')
    model.restore_adapter(zero);d.load_state_dict(pristine_d);del gopt,dopt,pristine_d;gopt=torch.optim.AdamW(params.values(),lr=1e-4,weight_decay=.01);dopt=torch.optim.AdamW(d.parameters(),lr=1e-4,betas=(0.,.99),weight_decay=.01);seed();ema={n:p.detach().clone() for n,p in params.items()}
    score,_=validate(model,codec,val,vgg);best=score['vgg'];curve=[dict(step=0,val_vgg=score['vgg'],val_psnr=score['psnr'],val_gram=score['gram'])];train_curve=[];progressions={0:[],1:[]};save_adapter(output,model,zero,0,score,'taesd');atomic_json(output/'validation_curve.json',curve)
    for step in range(1,1001):
        rate=1e-4*step/100 if step<=100 else 1e-5+9e-5*.5*(1+math.cos(math.pi*(step-100)/900))
        for group in gopt.param_groups:group['lr']=rate
        parts,norm=update(step)
        with torch.no_grad():
            for n,p in params.items():ema[n].lerp_(p,.008)
        atomic_json(output/'progress.json',dict(stage='training',completed_updates=step,total_updates=1000));atomic_json(output/'optimizer_progress.json',dict(completed_updates=step,total_updates=1000,loss=parts['total']))
        if step==1 or step%20==0:train_curve.append(dict(step=step,lr=rate,w_adv=adversarial_weight(step),gradient_norm=norm,seconds=time.monotonic()-started,**parts));atomic_json(output/'training_curve.json',train_curve)
        if step%100==0:
            raw=model.adapter_state();model.restore_adapter(ema);score,pictures=validate(model,codec,val,vgg);curve.append(dict(step=step,val_vgg=score['vgg'],val_psnr=score['psnr'],val_gram=score['gram']));atomic_json(output/'validation_curve.json',curve)
            if score['vgg']<best:best=score['vgg'];save_adapter(output,model,ema,step,score,'taesd')
            if step in (400,600,800,1000):
                for scene in range(2):progressions[scene].append((step,pictures[scene][3]))
            model.restore_adapter(raw)
    from PIL import Image,ImageDraw
    for scene,identity in enumerate(val.ids):
        sheet=Image.new('RGB',(2048,344),'#111820');draw=ImageDraw.Draw(sheet)
        for col,(step,pixels) in enumerate(progressions[scene]):sheet.paste(rgb_image(pixels),(512*col,24));draw.text((512*col+5,5),f'EMA step{step},frame42',fill='white')
        sheet.save(output/f'progression_val_{identity}.png')
    model.restore_adapter(load_file(str(output/'best_val_ema.safetensors')));model.eval();del gopt,dopt,ema,params,d;torch.cuda.empty_cache();evaluate(model,codec,val,vgg,output)
    atomic_json(output/'summary.json',dict(status='completed',completed_updates=1000,best_checkpoint=json.loads((output/'best_checkpoint.json').read_text()),selected_codec='taesd',train_scenes=10,val_scenes=2,validation_frames=136,total_seconds=time.monotonic()-started,preflight_updates_excluded=3,style_or_orbit_training=False))


if __name__=='__main__':main()
