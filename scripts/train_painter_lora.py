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
    config=json.loads(Path('configs/painter_lora.json').read_text())
    val,model,codec,selection=load_runtime(args.cache,args.adapter)
    if torch.cuda.get_device_properties(0).total_memory<22*2**30:raise RuntimeError('At least22GiB usable VRAM required for frozen batch4 recipe')
    selection_data=json.loads(Path('configs/flying_export_selection.json').read_text());train=FlyingScenes(args.cache,selection_data,'train')
    if set(train.ids)&set(val.ids):raise ValueError('Train/validation overlap')
    atomic_json(out/'data_receipt.json',dict(train=train.ids,val=val.ids,manifests=train.receipts+val.receipts,reserved_test_access=False,native_archive_download=False,target=config['target_disclosure']))
    pins=json.loads(Path('configs/painter_style_pins.json').read_text());criterion=PainterLoss().cuda().eval();style_stats={}
    for name,pin in pins.items():
        path=Path(pin['resized_file'])
        if hashlib.sha256(path.read_bytes()).hexdigest()!=pin['resized_sha256']:raise ValueError('Artwork checksum mismatch')
        image=torch.from_numpy(np.array(Image.open(path).convert('RGB'),copy=True)).permute(2,0,1)[None].cuda().float()/255
        with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):style_stats[name]=criterion.style_statistics(image)
    atomic_json(out/'run_config.json',dict(**config,checkpoint=selection,artworks=pins,gpu=torch.cuda.get_device_name(0),
        feature_weights='torchvision VGG16 IMAGENET1K_V1, official filename hash checked by torchvision',
        weights=dict(content=1.,luma=.35,lights=.5,latent=.05,gram=2.5,adain=.5),
        gram_normalization='Gram=FFt/N; Frobenius squared divided by C squared, averaged over layers3/8/15/22',
        content_normalization='channel L2 normalize each location, squared L2 over channels; layers8/15/22 mean',
        fused_baseline='No additional native Difix adapter remains trainable',inference='single merged UNet pass; slider weight-merge cost separate'))
    refs(train,codec);preencode(train,codec);refs(val,codec);preencode(val,codec)
    style=PainterLoRA(model,config['rank'],config['alpha']);zero=style.state();params=style.parameters()
    if any('lora_' not in key for key in params):raise ValueError('Only fresh style LoRA may train')
    frozen={n:p.detach().clone() for n,p in model.mask_embed.named_parameters()}
    atomic_json(out/'parameters.json',dict(trainable=sum(p.numel() for p in params.values()),bytes_fp32=sum(p.numel()*4 for p in params.values()),shapes={n:list(p.shape) for n,p in params.items()},mask_embed_frozen=True,taesd_frozen=True))
    model.unet.enable_gradient_checkpointing()
    def optimizer():return torch.optim.AdamW(params.values(),lr=config['learning_rate'],weight_decay=config['weight_decay'])
    opt=optimizer()
    def update(name):
        model.train();opt.zero_grad(set_to_none=True);terms={}
        for _ in range(config['grad_accum']):
            pairs=[(random.randrange(10),random.randrange(68)) for _ in range(config['batch_size'])]
            with torch.autocast('cuda',dtype=torch.bfloat16):
                b=prepare(train,pairs,codec,True);z,rgb=predict(model,codec,b)
                loss,parts=criterion(z,b['target_z'],rgb,b['truth'],style_stats[name])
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
    estimated=seconds*1200+900
    atomic_json(out/'cuda_preflight.json',dict(status='passed',seconds_per_update=seconds,update_seconds=durations,initial_loss_terms=preflight,
        weighted_terms=[{k:v*dict(content=1.,luma=.35,lights=.5,latent=.05,gram=2.5,adain=.5).get(k,1) for k,v in row.items()} for row in preflight],
        peak_vram_bytes=torch.cuda.max_memory_allocated(),estimated_remaining_seconds=estimated,available_seconds=remaining,
        preflight_updates_excluded=3,all_losses_finite=True,nonzero_lora_b_gradient=True))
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
                    b=prepare(val,[(scene,index)],codec);z,rgb=predict(model,codec,b)
                    _,parts=criterion(z,b['target_z'],rgb,b['truth'],style_stats[name])
                rows.append({k:float(v) for k,v in parts.items()})
                if index==43:images[scene]=black_bars(rgb)[0].cpu()
        return {k:float(np.mean([r[k] for r in rows])) for k in rows[0]},images
    for name in config['styles']:
        style.restore(zero);style.set_scale(1.);opt=optimizer();ema={n:p.detach().clone() for n,p in params.items()};curve=[]
        score,images=validation(name);progression[name]={scene:[image] for scene,image in images.items()};curve.append(dict(step=0,**score))
        for step in range(1,601):
            if step<=60:rate=config['learning_rate']*step/60
            else:rate=config['minimum_learning_rate']+(config['learning_rate']-config['minimum_learning_rate'])*.5*(1+math.cos(math.pi*(step-60)/540))
            for group in opt.param_groups:group['lr']=rate
            terms=update(name)
            with torch.no_grad():
                for n,p in params.items():ema[n].lerp_(p,1-config['ema_decay'])
            atomic_json(out/'progress.json',dict(stage='training',style=name,completed_updates=step,total_updates=600))
            if step==1 or step%20==0:
                curves.setdefault(name,[]).append(dict(step=step,learning_rate=rate,seconds=time.monotonic()-started,**terms));atomic_json(out/'training_curve.json',curves)
            if step%200==0:
                raw=style.state();style.restore(ema);score,images=validation(name);curve.append(dict(step=step,**score))
                save_file(style.state(),str(out/f'{name}_lora.safetensors'),metadata=dict(style=name,step=str(step),format='unrealityview-painter-v1',base_sha256=selection['adapter_sha256']))
                for scene,image in images.items():
                    progression[name][scene].append(image)
                    sheet(out/f'progression_{name}_{val.ids[scene]}.png',[progression[name][scene]],[name],[str(s) for s in (0,200,400,600)[:len(progression[name][scene])]])
                atomic_json(out/f'validation_{name}.json',curve)
                # Remote-only resumable state, included in a partial failure return
                # but removed after both final adapters and media are complete.
                torch.save(dict(format='unrealityview-painter-resume-v1',style=name,step=step,parameters=raw,ema={n:v.detach().cpu() for n,v in ema.items()},optimizer=opt.state_dict(),config=config,
                    python_rng=random.getstate(),numpy_rng=np.random.get_state(),torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all()),out/'resume_latest.pt')
                style.restore(raw)
        states[name]=load_file(str(out/f'{name}_lora.safetensors'));del opt,ema
    model.eval();torch.cuda.empty_cache()
    evaluate(model,codec,val,style,states,criterion,style_stats,out)
    (out/'resume_latest.pt').unlink(missing_ok=True)
    atomic_json(out/'summary.json',dict(status='completed',completed_training_updates=1200,styles=config['styles'],updates_per_style=600,preflight_updates_excluded=3,
        train_scenes=10,validation_frames=136,total_seconds=time.monotonic()-started,visual_review_required=True,
        semantic_truthfulness_guaranteed=False,target=config['target_disclosure']))


@torch.no_grad()
def evaluate(model,codec,val,style,states,criterion,stats,out):
    def render(scene,index):
        with torch.autocast('cuda',dtype=torch.bfloat16):
            b=prepare(val,[(scene,index)],codec);z,rgb=predict(model,codec,b)
        if not torch.isfinite(z).all() or not torch.isfinite(rgb).all():raise ValueError('Nonfinite final painter output')
        return black_bars(rgb),z,b
    timed_batch=prepare(val,[(0,43)],codec)
    def timed_render():
        with torch.autocast('cuda',dtype=torch.bfloat16):
            rough,_=codec.encode(timed_batch['rough_rgb'])
            z=model(rough,timed_batch['reference_z'],timed_batch['mask'],timed_batch['observed'])
            return codec.decode(z)
    baseline={};timings={};fusion={};merge_ms={};predictions={}
    # Zero scale is merged too: a genuine frozen Reality network with no LoRA GEMMs.
    style.restore(states['vangogh'])
    with style.fused(0.):
        for scene in range(2):baseline[scene]=torch.cat([render(scene,i)[0].cpu() for i in range(68)])
        timings['reality']=timing(timed_render)
    for name in states:
        style.restore(states[name]);style.set_scale(1.)
        before=render(0,43)[1].clone();torch.cuda.synchronize();begin=time.perf_counter()
        with style.fused(1.):
            torch.cuda.synchronize();merge_ms[name]=(time.perf_counter()-begin)*1000
            after=render(0,43)[1];fusion[name]=dict(latent_max_abs=float((before-after).abs().max()),latent_mean_abs=float((before-after).abs().mean()))
            timings[name]=timing(timed_render)
        for alpha in (.4,.7,1.):
            with style.fused(alpha):
                for scene in range(2):
                    if alpha==.4:values=render(scene,43)[0].cpu()
                    else:values=torch.cat([render(scene,index)[0].cpu() for index in range(68)])
                    predictions[name,alpha,scene]=values
    metrics=[]
    for scene,identity in enumerate(val.ids):
        rows=[]
        for name in states:
            rows.append([baseline[scene][43],predictions[name,.4,scene][0],predictions[name,.7,scene][43],predictions[name,1.,scene][43]])
        sheet(out/f'blend_{identity}.png',rows,list(states),['Reality a=0','a=.4','a=.7','a=1'])
        frames=[];egos=[]
        variants={'reality':baseline[scene],'vangogh_.7':predictions['vangogh',.7,scene],'vangogh_1':predictions['vangogh',1.,scene],'ukiyoe_1':predictions['ukiyoe',1.,scene]}
        for index in range(68):
            pictures=[rgb_image(value[index]) for value in variants.values()]
            ego=[car(value[index],val.data[scene],index,'reality')[0] for value in variants.values()]
            labels=['Reality','Van Gogh a=.7','Van Gogh a=1','Ukiyo-e a=1'];frames.append(grid(pictures,labels));egos.append(grid(ego,labels))
            if index==43:
                frames[-1].save(out/f'hero_{identity}_painter_4panel.png');egos[-1].save(out/f'hero_{identity}_painter_4panel_ego.png')
        gif(frames,out/f'unreality_{identity}_painter_4panel.gif');gif(egos,out/f'unreality_{identity}_painter_4panel_ego.gif')
        scene_metrics={}
        target=val.data[scene]['truth'].float()/255
        for tag,images in variants.items():
            content=[];light=[]
            for i in range(0,68,4):
                x=images[i:i+4].cuda();y=baseline[scene][i:i+4].cuda();truth=target[i:i+4].cuda()
                with torch.autocast('cuda',dtype=torch.bfloat16):
                    fx=criterion.extract(x[:,:,6:313]);fy=criterion.extract(y[:,:,6:313])
                    content.append(float(sum((torch.nn.functional.normalize(fx[k].float(),dim=1)-torch.nn.functional.normalize(fy[k].float(),dim=1)).square().sum(1).mean() for k in (8,15,22))/3))
                mask=light_mask(truth[:,:,6:313]);light.append(float(((x[:,:,6:313]-truth[:,:,6:313]).abs()*mask).sum()/(mask.sum()*3).clamp_min(1)))
            scene_metrics[tag]=dict(vgg_content_vs_reality=float(np.mean(content)),signal_light_l1_vs_teacher=float(np.mean(light)),
                **temporal(images[:,:,6:313],baseline[scene][:,:,6:313]))
        metrics.append(dict(scene=identity,variants=scene_metrics))
    baselines={name:json.loads(Path(f'inputs/baselines/{name}_temporal.json').read_text()) for name in ('controlnet','sd_turbo')}
    atomic_json(out/'evaluation.json',dict(scenes=metrics,baseline_temporal_receipts=baselines,scope='Soft perceptual/photometric diagnostics; no car-count/lane accuracy or true novel-view ground truth established',
        controlnet_baseline='docs/results/pandaset-controlnet-unreality-512-retry1/temporal_metrics.json',sd_turbo_baseline='docs/results/pandaset-unrealityview-demo-512-v3/temporal_metrics.json'))
    atomic_json(out/'latency_benchmark.json',dict(gpu=torch.cuda.get_device_name(0),precision='BF16',variants=timings,merge_ms=merge_ms,fusion=fusion,
        scope='Warmed CUDA-event preloaded rough encode + one merged UNet + Tiny decode; excludes cached front-reference prep, depth/reprojection, IO and style-slider weight merge; merge time separately measured. Not an RTX3090 measurement unless that GPU is actually present.'))
    # Exact +25-degree constant-yaw orbit requested, with the default filter and V2 front reference.
    from tools.chase_3dgs.explicit_proof import load_depth
    depth,_=load_depth();style.restore(states['vangogh'])
    with style.fused(1.):
        for scene,identity in enumerate(val.ids):
            frontend=OrbitFrontend(codec.vae,val.data[scene],depth);images=[]
            for index in range(68):
                atomic_json(out/'progress.json',dict(stage='painter_orbit',scene=identity,frame=index+12,yaw=25))
                raw,mask,observed,cam,_=frontend.render(index,25)
                with torch.autocast('cuda',dtype=torch.bfloat16):
                    ref=encode_camera_reference(codec,val.data[scene],index,0);z,_=codec.encode(raw);pred=model(z,ref,mask,observed);rgb=black_bars(decoded_rgb_for_loss(codec.decode(pred)))
                images.append(car(rgb[0],val.data[scene],index,'reality',cam)[0])
            gif(images,out/f'orbit_{identity}_vangogh.gif');del frontend


if __name__=='__main__':main()
