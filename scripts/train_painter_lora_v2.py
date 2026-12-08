"""Two soft content-constrained style adapters on the frozen fused Reality model."""
import argparse,hashlib,json,math,os,random,time
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from safetensors.torch import save_file,load_file

from unrealityview.demo.runtime import load_runtime
from unrealityview.demo.orbit import OrbitFrontend,encode_camera_reference
from unrealityview.data.cache import atomic_json
from unrealityview.pipeline2.flying_data import FlyingScenes
from unrealityview.pipeline2.losses import decoded_rgb_for_loss
from unrealityview.pipeline2.painter_losses import PainterLoss,light_mask
from unrealityview.pipeline2.painter_lora import PainterLoRA
from unrealityview.pipeline2.hybrid_evaluate import rgb_image,temporal
from scripts.train_difix_taesd_flying import refs,preencode,prepare,timing
from scripts.render_unrealityview_demo import gif,grid,car
from scripts.render_orbit_geometry_diag import sheet
from unrealityview.pipeline2.painter_pairs import consecutive_pairs,augment_pairs
from scripts.painter_v2_evaluate import evaluate_v1,evaluate_v2


def seed():random.seed(42);np.random.seed(42);torch.manual_seed(42)


def predict(model,codec,b):
    # Frozen encoder inputs need gradients at the first checkpointed block even
    # though only the newly inserted LoRA parameters are optimized.
    rough=b['rough_z'].detach().requires_grad_(torch.is_grad_enabled())
    z=model(rough,b['reference_z'],b['mask'],b['observed'])
    rgb=decoded_rgb_for_loss(codec.decode(z)).float()
    return z,rgb


def black_bars(rgb):
    rgb=rgb.float().clamp(0,1).clone();rgb[:,:,:6]=0;rgb[:,:,313:]=0
    return rgb


def main():
    p=argparse.ArgumentParser()
    for k in ('cache','adapter','output'):p.add_argument('--'+k,type=Path,required=True)
    args=p.parse_args();out=args.output;out.mkdir(parents=True,exist_ok=True);started=time.monotonic();seed()
    config=json.loads(Path('configs/painter_lora_v2.json').read_text())
    val,model,codec,selection=load_runtime(args.cache,args.adapter)
    if torch.cuda.get_device_properties(0).total_memory<22*2**30:raise RuntimeError('At least22GiB usable VRAM required for frozen batch4 recipe')
    selection_data=json.loads(Path('configs/flying_export_selection.json').read_text());train=FlyingScenes(args.cache,selection_data,'train')
    if set(train.ids)&set(val.ids):raise ValueError('Train/validation overlap')
    atomic_json(out/'data_receipt.json',dict(train=train.ids,val=val.ids,manifests=train.receipts+val.receipts,reserved_test_access=False,native_archive_download=False,target='Generated teacher; v2 training anchors frozen Reality, neither is real-world novel-view GT'))
    pins=json.loads(Path('configs/painter_style_pins.json').read_text());criterion=PainterLoss(weights=config['weights'],gram_layers=config['gram_layers'],adain_layers=config['adain_layers']).cuda().eval();style_stats={}
    for name,pin in pins.items():
        path=Path(pin['resized_file'])
        if hashlib.sha256(path.read_bytes()).hexdigest()!=pin['resized_sha256']:raise ValueError('Artwork checksum mismatch')
        image=torch.from_numpy(np.array(Image.open(path).convert('RGB'),copy=True)).permute(2,0,1)[None].cuda().float()/255
        with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):style_stats[name]=criterion.style_statistics(image)
    atomic_json(out/'run_config.json',dict(**config,checkpoint=selection,artworks=pins,gpu=torch.cuda.get_device_name(0),
        feature_weights='torchvision VGG16 IMAGENET1K_V1, official filename hash checked by torchvision',
        gram_normalization='Gram=FFt/N; Frobenius squared divided by C squared, averaged over layers3/8/15',
        content_normalization='channel L2 normalize each location, squared L2 over channels; layers8/15/22 mean',
        fused_baseline='No additional native Difix adapter remains trainable',inference='single merged UNet pass; slider weight-merge cost separate'))
    refs(train,codec);preencode(train,codec);refs(val,codec);preencode(val,codec)
    style=PainterLoRA(model,config['rank'],config['alpha']);zero=style.state();params=style.parameters()
    if any('lora_' not in key for key in params):raise ValueError('Only fresh style LoRA may train')
    frozen={n:p.detach().clone() for n,p in model.mask_embed.named_parameters()}
    atomic_json(out/'parameters.json',dict(trainable=sum(p.numel() for p in params.values()),bytes_fp32=sum(p.numel()*4 for p in params.values()),shapes={n:list(p.shape) for n,p in params.items()},mask_embed_frozen=True,taesd_frozen=True))
    baseline=evaluate_v1(model,codec,val,style,criterion,out)
    style.restore(zero);style.set_scale(1.)
    model.unet.enable_gradient_checkpointing()
    initial_styles={}
    with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):
        initial=prepare(train,consecutive_pairs(),codec,False);style.set_scale(0.);base_z,base_rgb=predict(model,codec,initial);style.set_scale(1.)
        for name in config['styles']:
            _,parts=criterion(base_z,base_z,base_rgb,base_rgb,style_stats[name],initial['mask'])
            initial_styles[name]=float(parts['gram']*config['weights']['gram']+parts['adain']*config['weights']['adain'])
    atomic_json(out/'initial_style_gate.json',dict(weighted_style_sum=initial_styles,limit=3.,passed=all(x<=3. for x in initial_styles.values())))
    if any(x>3. for x in initial_styles.values()):
        atomic_json(out/'summary.json',dict(status='stopped_at_style_balance_gate',completed_training_updates=0,initial_styles=initial_styles));return
    def optimizer():return torch.optim.AdamW(params.values(),lr=config['learning_rate'],weight_decay=config['weight_decay'])
    opt=optimizer()
    def update(name):
        model.train();opt.zero_grad(set_to_none=True);terms={}
        for _ in range(config['grad_accum']):
            pairs=consecutive_pairs()
            # Checkpoint replay must execute the same casts as the training
            # forward. The frozen no-grad pass must not seed a shared cache.
            with torch.autocast('cuda',dtype=torch.bfloat16,cache_enabled=False):
                b=prepare(train,pairs,codec,False);b,draws=augment_pairs(b)
                b['rough_z'],_=codec.encode(b['rough_rgb'])
                style.set_scale(0.)
                with torch.no_grad():base_z,base_rgb=predict(model,codec,b)
                style.set_scale(1.);z,rgb=predict(model,codec,b)
                loss,parts=criterion(z,base_z.detach(),rgb,base_rgb.detach(),style_stats[name],b['mask'])
            if not torch.isfinite(loss):raise ValueError('Nonfinite painter loss')
            (loss/config['grad_accum']).backward()
            for key,value in dict(total=loss,**parts).items():terms[key]=terms.get(key,0)+float(value.detach())/config['grad_accum']
        norm=float(torch.nn.utils.clip_grad_norm_(params.values(),config['gradient_clip'],error_if_nonfinite=True));opt.step()
        return dict(**terms,gradient_norm=norm)
    torch.cuda.reset_peak_memory_stats();durations=[];preflight=[]
    for i in range(3):
        torch.cuda.synchronize();t=time.monotonic();terms=update('vangogh');torch.cuda.synchronize()
        durations.append(time.monotonic()-t);preflight.append(terms)
        for name,param in params.items():
            if param.grad is None or not torch.isfinite(param.grad).all():raise ValueError('Missing/nonfinite painter gradient:'+name)
        if not any(p.grad.abs().sum()>0 for n,p in params.items() if n.endswith('lora_b')):raise ValueError('No nonzero style LoRA-B gradient')
        print('PAINTER_CUDA_PREFLIGHT',i+1,flush=True)
    seconds=float(np.mean(durations[1:]));remaining=float(os.environ.get('UNREALITY_WALL_BUDGET_SECONDS','10800'))-(time.monotonic()-started)
    estimated=seconds*800+900
    style_gate=all(row['gram']*config['weights']['gram']+row['adain']*config['weights']['adain']<=config['preflight_style_sum_max'] for row in preflight)
    atomic_json(out/'cuda_preflight.json',dict(status='passed' if style_gate else 'style_balance_failed',style_balance_passed=style_gate,style_sum_limit=3.,seconds_per_update=seconds,update_seconds=durations,initial_loss_terms=preflight,
        weighted_terms=[{k:v*config['weights'].get(k,1) for k,v in row.items()} for row in preflight],
        peak_vram_bytes=torch.cuda.max_memory_allocated(),estimated_remaining_seconds=estimated,available_seconds=remaining,
        preflight_updates_excluded=3,all_losses_finite=True,nonzero_lora_b_gradient=True))
    if not style_gate:
        atomic_json(out/'summary.json',dict(status='stopped_at_style_balance_gate',completed_training_updates=0,weighted_style_limit=3.,preflight=preflight));return
    if estimated>remaining:
        atomic_json(out/'summary.json',dict(status='stopped_at_throughput_gate',completed_training_updates=0,estimated_seconds=estimated,remaining_seconds=remaining));return
    for n,p in model.mask_embed.named_parameters():
        if not torch.equal(p,frozen[n]):raise ValueError('Frozen mask changed')
    style.restore(zero);del opt;seed();curves={};states={};progression={}
    @torch.no_grad()
    def validation(name):
        model.eval();rows=[];images={}
        for scene in range(2):
            for index in (0,23,43,63):
                with torch.autocast('cuda',dtype=torch.bfloat16):
                    b=prepare(val,[(scene,index),(scene,index+1)],codec)
                    style.set_scale(0.);base_z,base_rgb=predict(model,codec,b);style.set_scale(1.);z,rgb=predict(model,codec,b)
                    _,parts=criterion(z,base_z,rgb,base_rgb,style_stats[name],b['mask'])
                    parts['teacher_rgb_l1']=(rgb[:,:,6:313]-b['truth'][:,:,6:313]).abs().mean()
                rows.append({k:float(v) for k,v in parts.items()})
                if index==43:images[scene]=black_bars(rgb)[0].cpu()
        return {k:float(np.mean([r[k] for r in rows])) for k in rows[0]},images
    for name in config['styles']:
        style.restore(zero);style.set_scale(1.);opt=optimizer();ema={n:p.detach().clone() for n,p in params.items()};curve=[]
        score,images=validation(name);progression[name]={scene:[image] for scene,image in images.items()};curve.append(dict(step=0,**score))
        for step in range(1,401):
            if step<=40:rate=config['learning_rate']*step/40
            else:rate=config['minimum_learning_rate']+(config['learning_rate']-config['minimum_learning_rate'])*.5*(1+math.cos(math.pi*(step-40)/360))
            for group in opt.param_groups:group['lr']=rate
            terms=update(name)
            with torch.no_grad():
                for n,p in params.items():ema[n].lerp_(p,1-config['ema_decay'])
            atomic_json(out/'progress.json',dict(stage='training',style=name,completed_updates=step,total_updates=400))
            if step==1:print(f'PAINTER_TRAINING_STARTED {name} optimizer_update=1',flush=True)
            if step==1 or step%20==0:
                curves.setdefault(name,[]).append(dict(step=step,learning_rate=rate,seconds=time.monotonic()-started,weighted_terms={k:v*config['weights'].get(k,1) for k,v in terms.items()},**terms));atomic_json(out/'training_curve.json',curves)
            if step in (100,200,400):
                raw=style.state();style.restore(ema);score,images=validation(name);curve.append(dict(step=step,**score))
                save_file(style.state(),str(out/f'{name}_v2_lora.safetensors'),metadata=dict(style=name,step=str(step),format='unrealityview-painter-v2',base_sha256=selection['adapter_sha256']))
                for scene,image in images.items():
                    progression[name][scene].append(image)
                    sheet(out/f'progression_{name}_{val.ids[scene]}.png',[progression[name][scene]],[name],[str(s) for s in (0,100,200,400)[:len(progression[name][scene])]])
                atomic_json(out/f'validation_{name}.json',curve)
                # Remote-only resumable state, included in a partial failure return
                # but removed after both final adapters and media are complete.
                torch.save(dict(format='unrealityview-painter-resume-v2',style=name,step=step,parameters=raw,ema={n:v.detach().cpu() for n,v in ema.items()},optimizer=opt.state_dict(),config=config,
                    python_rng=random.getstate(),numpy_rng=np.random.get_state(),torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all()),out/'resume_latest.pt')
                style.restore(raw)
        states[name]=load_file(str(out/f'{name}_v2_lora.safetensors'));del opt,ema
    model.eval();torch.cuda.empty_cache()
    evaluate_v2(model,codec,val,style,states,criterion,baseline,out)
    (out/'resume_latest.pt').unlink(missing_ok=True)
    atomic_json(out/'summary.json',dict(status='completed',completed_training_updates=800,styles=config['styles'],updates_per_style=400,preflight_updates_excluded=3,
        train_scenes=10,validation_frames=136,total_seconds=time.monotonic()-started,visual_review_required=True,
        semantic_truthfulness_guaranteed=False,target='Generated teacher; v2 training anchors frozen Reality, neither is real-world novel-view GT'))


if __name__=='__main__':main()
