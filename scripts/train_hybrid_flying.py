"""Config-frozen Hybrid P2.5 v1/v2 pilots using only verified compact caches."""
import argparse,json,math,os,random,time
from pathlib import Path
import torch
from safetensors.torch import save_file,load_file
from diffusers import AutoencoderTiny,PixArtTransformer2DModel
from unrealityview.pipeline2.hybrid_model import HybridPixArt
from unrealityview.pipeline2.flying_data import FlyingScenes,augment_masks
from unrealityview.pipeline2.losses import three_term_loss,ChannelNormalizedVGG16,decoded_rgb_for_loss
from unrealityview.data.cache import atomic_json
from unrealityview.runtime.optimizer_progress import record_optimizer_progress


def inference(model,batch,noise,drop_cameras=False):
    cameras=torch.zeros_like(batch['cameras']) if drop_cameras else batch['cameras']
    return model(batch['rough'],batch['mask'],batch['observed'],noise,cameras,batch['camera_rays'],batch['target_rays'])


def loss_batch(model,ae,vgg,batch,augment):
    mask,observed=(augment_masks(batch['mask'],batch['observed']) if augment else (batch['mask'],batch['observed']))
    cameras=batch['cameras'].clone();perturb=None
    if augment:
        for i in range(len(cameras)):
            if torch.rand((),device=cameras.device)<.10:cameras[i,int(torch.randint(6,(),device=cameras.device))]=0
        perturb=torch.randn_like(batch['rough'])*torch.rand(len(cameras),1,1,1,device=cameras.device)*.06
    pred=model(batch['rough'],mask,observed,torch.randn_like(batch['rough']),cameras,batch['camera_rays'],batch['target_rays'],input_perturbation=perturb)
    rgb=decoded_rgb_for_loss(ae.decode(pred).sample)
    return three_term_loss(pred,batch['target'],rgb[:,:,6:313],batch['truth'][:,:,6:313],vgg)


@torch.no_grad()
def validate(model,ae,vgg,val):
    model.eval();scores=[]
    for scene in range(2):
        for start in (0,4):
            ids=[0,10,20,30,40,50,60,67][start:start+4];b=val.batch([(scene,i) for i in ids],'cuda')
            noise=torch.randn((1,4,40,64),device='cuda',generator=torch.Generator(device='cuda').manual_seed(917+scene)).expand(len(ids),-1,-1,-1)
            with torch.autocast('cuda',dtype=torch.bfloat16):
                latent=inference(model,b,noise)
                if not torch.isfinite(latent).all():raise ValueError('Nonfinite validation latent')
                decoded=ae.decode(latent).sample
                if not torch.isfinite(decoded).all():raise ValueError('Nonfinite validation decode')
                rgb=decoded_rgb_for_loss(decoded).clamp(0,1)
            x=rgb[:,:,6:313];y=b['truth'][:,:,6:313]
            scores.append(dict(vgg=float(vgg(x,y)),psnr=float((-10*torch.log10((x-y).square().flatten(1).mean(1).clamp_min(1e-12))).mean())))
    model.train();return {k:sum(s[k] for s in scores)/len(scores) for k in ('vgg','psnr')}


def save_adapter(path,state,metadata):
    path=Path(path);tmp=path.with_suffix('.tmp');save_file({k:v.detach().float().cpu().contiguous() for k,v in state.items()},str(tmp),metadata=metadata);tmp.replace(path)


def learning_rate(step,steps,peak,floor=0.,warmup=150):
    return peak*step/warmup if step<=warmup else floor+(peak-floor)*.5*(1+math.cos(math.pi*(step-warmup)/(steps-warmup)))


def main(default_config=Path('configs/hybrid_p25_flying.json')):
    p=argparse.ArgumentParser();p.add_argument('--cache',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--config',type=Path,default=default_config);a=p.parse_args()
    if not torch.cuda.is_available() or torch.cuda.get_device_properties(0).total_memory<23*2**30:raise RuntimeError('24GB CUDA GPU required')
    torch.manual_seed(42);random.seed(42);torch.set_num_threads(4)
    for toggle in (torch.backends.cuda.enable_flash_sdp,torch.backends.cuda.enable_mem_efficient_sdp,torch.backends.cuda.enable_math_sdp):toggle(True)
    output=a.output;output.mkdir(parents=True,exist_ok=True);start=time.monotonic();os.environ['UNREALITY_PROGRESS_FILE']=str(output/'optimizer_progress.json')
    selection=json.loads(Path('configs/flying_export_selection.json').read_text());pins=json.loads(Path('configs/pixart_stateless_pins.json').read_text())
    config=json.loads(a.config.read_text());v2=config.get('architecture')=='t200_polishing_v2';steps=config['steps'];lr=config['learning_rate'];wd=config['weight_decay']
    if (steps,config['batch_size'],config['grad_accum'],config['resolution'])!=((3000 if v2 else 2000),4,4,[512,320]):raise ValueError('Frozen experiment schedule mismatch')
    run_config=dict(**config,pins=pins,visual_approval_source=config['visual_approval_basis'],reserved_test_access=False,archive_download=False)
    constants=None
    if v2:
        from diffusers import LCMScheduler
        from unrealityview.pipeline2.hybrid_model_v2 import scheduler_constants
        spec=pins['transformer'];scheduler=LCMScheduler.from_pretrained(spec['repo'],revision=spec['revision'],subfolder='scheduler')
        constants=scheduler_constants(scheduler);run_config.update(constants);run_config['scheduler_revision']=spec['revision']
    atomic_json(output/'run_config.json',run_config)
    atomic_json(output/'progress.json',dict(stage='verify_caches'))
    train=FlyingScenes(a.cache,selection,'train');val=FlyingScenes(a.cache,selection,'val')
    if set(train.ids)&set(val.ids) or val.ids!=['047','074']:raise ValueError('Frozen split identity mismatch')
    atomic_json(output/'data_receipt.json',dict(train=train.ids,val=val.ids,frames_per_scene=68,active_rows=[6,313],manifests=train.receipts+val.receipts,source='12verifiedcompactcaches',camera_order='front,front_left,front_right,left,right,back',front_panels='Original native-front inspection previews,320x192 enlarged to512x320;full nativeJPEGs are not in compact caches'))
    atomic_json(output/'progress.json',dict(stage='load_pinned_models'))
    ae=AutoencoderTiny.from_pretrained(pins['taesd']['repo'],revision=pins['taesd']['revision'],use_safetensors=True).cuda().eval().requires_grad_(False)
    spec=pins['transformer'];base=PixArtTransformer2DModel.from_pretrained(spec['repo'],revision=spec['revision'],subfolder='transformer',use_safetensors=True,torch_dtype=torch.bfloat16)
    if len(base.transformer_blocks)!=28 or base.config.num_attention_heads*base.config.attention_head_dim!=1152:raise ValueError('Pinned611M architecture mismatch')
    if v2:
        from unrealityview.pipeline2.hybrid_model_v2 import PolishingPixArt
        model=PolishingPixArt(base,constants,rank=config['lora_rank'],alpha=config['lora_alpha'])
    else:model=HybridPixArt(base,rank=config['lora_rank'],alpha=config['lora_alpha'])
    model=model.cuda().to(dtype=torch.bfloat16)
    for parameter in model.parameters():
        if parameter.requires_grad:parameter.data=parameter.data.float()
    params={n:v for n,v in model.named_parameters() if v.requires_grad};vgg=ChannelNormalizedVGG16().cuda().eval()
    atomic_json(output/'parameters.json',dict(total=sum(p.numel() for p in model.parameters()),trainable=sum(p.numel() for p in params.values()),names=list(params),shapes={n:list(p.shape) for n,p in params.items()},tokens=1600))
    if v2:
        atomic_json(output/'progress.json',dict(stage='step0_sanity'))
        if torch.count_nonzero(model.cond_embed.weight) or torch.count_nonzero(model.cond_embed.bias) or any(torch.count_nonzero(m.lora_b) for m in model.modules() if hasattr(m,'lora_b')):raise ValueError('Step0 requires zero effective LoRA and conditioning adapters')
        try:score=validate(model,ae,vgg,val)
        except Exception as error:
            atomic_json(output/'step0_sanity.json',dict(passed=False,error=str(error),optimizer_updates=0,validation_frames=16,scheduler=constants));raise
        passed=all(math.isfinite(v) for v in score.values()) and score['psnr']>=config['step0_minimum_validation_psnr_db']
        atomic_json(output/'step0_sanity.json',dict(step0_val_psnr=score['psnr'],step0_val_vgg=score['vgg'],passed=passed,threshold_db=15.,validation_frames=16,optimizer_updates=0,zero_effective_lora_and_cond_embed_verified=True,scheduler=constants))
        if not passed:raise RuntimeError('Step0 zero-shot validation failed;no optimizer steps run')
    optimizer=torch.optim.AdamW(params.values(),lr=lr,weight_decay=wd)
    def update():
        optimizer.zero_grad(set_to_none=True);terms={}
        for micro in range(4):
            pairs=[(random.randrange(10),random.randrange(68)) for _ in range(4)];b=train.batch(pairs,'cuda')
            with torch.autocast('cuda',dtype=torch.bfloat16):loss,parts=loss_batch(model,ae,vgg,b,True)
            if not torch.isfinite(loss):raise ValueError('Nonfinite training loss')
            (loss/4).backward()
            for key,value in dict(total=loss,**parts).items():terms[key]=terms.get(key,0.)+float(value.detach())/4
        norm=torch.nn.utils.clip_grad_norm_(params.values(),1.,error_if_nonfinite=True);optimizer.step();return terms,float(norm)
    pristine=model.adapter_state();model.train();torch.cuda.reset_peak_memory_stats();preflight_steps=[];preflight_norms=[]
    for step in range(3):
        torch.cuda.synchronize();clock=time.monotonic()
        terms,norm=update()
        preflight_norms.append(norm)
        torch.cuda.synchronize();preflight_steps.append(time.monotonic()-clock)
        for i,block in enumerate(base.transformer_blocks):
            for name in ('attn1.to_q','attn1.to_k','attn1.to_v','attn1.to_out.0','ff.net.0.proj','ff.net.2'):
                grad=block.get_submodule(name).lora_b.grad
                if grad is None or not torch.isfinite(grad).all() or not grad.abs().sum()>0:raise ValueError(f'LoRA gradient missing:block{i}/{name}')
        if v2:
            grad=model.cond_embed.weight.grad
            if grad is None or not torch.isfinite(grad).all() or not grad.abs().sum()>0:raise ValueError('Conditioning adapter gradient missing')
        print('HYBRID_CUDA_PREFLIGHT_UPDATE',step+1,flush=True)
    update_seconds=sum(preflight_steps[1:])/2
    atomic_json(output/'cuda_preflight.json',dict(status='passed',optimizer_updates=3,batch_size=4,grad_accum=4,peak_vram_bytes=torch.cuda.max_memory_allocated(),seconds_per_update=update_seconds,per_update_seconds=preflight_steps,preflight_grad_norms=preflight_norms,cond_embed_gradient_checked=v2,throughput_excludes_first_warmup_update=True,all28blocks_gradient_checked=True,finite_losses=True,synthetic_timing=False))
    # Do not spend the full budget on a run that cannot plausibly fit the cap.
    if update_seconds*steps+3000>.85*config['max_cost_usd']/config['hourly_ceiling_usd']*3600:raise RuntimeError('Measured throughput cannot fit conservative budget projection')
    model.restore_adapter(pristine);del pristine,optimizer
    optimizer=torch.optim.AdamW(params.values(),lr=lr,weight_decay=wd);torch.manual_seed(42);random.seed(42)
    ema={n:p.detach().clone() for n,p in params.items()};curve=[];validations=[];best=float('inf');fit_start=time.monotonic()
    for step in range(1,steps+1):
        rate=learning_rate(step,steps,lr,config.get('min_learning_rate',0.),config['warmup'])
        for group in optimizer.param_groups:group['lr']=rate
        terms,norm=update()
        with torch.no_grad():
            for n,p in params.items():ema[n].lerp_(p,.008)
        record_optimizer_progress(step-1,terms,note='Completed hybrid AdamW update;preflightupdatesnotcounted')
        if step%20==0 or step==1:
            curve.append(dict(step=step,seconds=time.monotonic()-fit_start,lr=optimizer.param_groups[0]['lr'],gradient_norm=norm,**terms));atomic_json(output/'training_curve.json',curve)
        atomic_json(output/'progress.json',dict(stage='training',completed_updates=step,total_updates=steps))
        if step%250==0:
            raw={n:p.detach().clone() for n,p in params.items()}
            with torch.no_grad():
                for n,p in params.items():p.copy_(ema[n])
            score=validate(model,ae,vgg,val);validations.append(dict(step=step,train_vgg=terms['vgg'],val_vgg=score['vgg'],val_psnr=score['psnr'],subset_frames_per_scene=[12,22,32,42,52,62,72,79]));atomic_json(output/'validation_curve.json',validations)
            if not all(math.isfinite(v) for v in score.values()):raise ValueError('Nonfinite EMA validation metric')
            if score['vgg']<best:
                best=score['vgg'];save_adapter(output/'best_val_ema.safetensors',ema,dict(format='unrealityview-hybrid-p25-'+('v2' if v2 else 'v1'),step=str(step),selection_metric='minimum_fixed16frame_ema_val_vgg',source_config=json.dumps(config,sort_keys=True)))
                atomic_json(output/'best_checkpoint.json',dict(step=step,val_vgg=best,val_psnr=score['psnr']))
            with torch.no_grad():
                for n,p in params.items():p.copy_(raw[n])
            del raw
    model.restore_adapter(load_file(str(output/'best_val_ema.safetensors')));del optimizer,ema,params;torch.cuda.empty_cache();model.eval()
    from unrealityview.pipeline2.hybrid_evaluate import evaluate
    evaluate(model,ae,vgg,val,output,method_label='Hybrid v2 best-val EMA' if v2 else 'Hybrid best-val EMA')
    atomic_json(output/'summary.json',dict(status='completed',completed_updates=steps,preflight_updates_excluded=3,train_scenes=10,val_scenes=2,total_seconds=time.monotonic()-start,best_checkpoint=json.loads((output/'best_checkpoint.json').read_text()),source='generative3DGS+Difixteacher;notrealnovelviewgroundtruth',no_style_or_orbit_training=True))


if __name__=='__main__':main()
