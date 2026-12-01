"""Teacher-relative validation, camera ablation, temporal probes and true timings."""
import time
import numpy as np
import torch
from PIL import Image,ImageDraw
from unrealityview.data.cache import atomic_json
from unrealityview.pipeline2.losses import sobel_l1,decoded_rgb_for_loss


def region_metrics(pred,target,mask):
    count=mask.flatten(1).sum(1)*pred.shape[1];valid=count>0
    if not valid.any():return dict(psnr_db=None,l1=None,valid_frames=0)
    difference=pred-target;mse=(difference.square()*mask).flatten(1).sum(1)[valid]/count[valid]
    l1=(difference.abs()*mask).flatten(1).sum(1)[valid]/count[valid]
    return dict(psnr_db=float((-10*torch.log10(mse.clamp_min(1e-12))).mean()),l1=float(l1.mean()),valid_frames=int(valid.sum()))


def rgb_image(x):return Image.fromarray(np.rint(x.detach().cpu().clamp(0,1).permute(1,2,0).numpy()*255).astype('uint8'))


def temporal(pred,truth):
    d=pred[1:]-pred[:-1];dt=truth[1:]-truth[:-1]
    return dict(frame_delta_l1=float(d.abs().mean()),motion_residual_l1=float((d-dt).abs().mean()),consecutive_frames=len(pred))


@torch.no_grad()
def metrics(pred,truth,mask,observed,vgg):
    x=pred[:,:,6:313];y=truth[:,:,6:313];m=mask[:,:,6:313];obs=observed[:,:,6:313]
    row=region_metrics(x,y,torch.ones_like(m));row['covered_M1']=region_metrics(x,y,m);row['holes_M0']=region_metrics(x,y,~m);row['actual_observed']=region_metrics(x,y,obs)
    values=[];edges=[]
    for start in range(0,len(x),4):
        a=x[start:start+4].cuda();b=y[start:start+4].cuda()
        with torch.autocast('cuda',dtype=torch.bfloat16):values.append(float(vgg(a,b))*len(a))
        edges.append(float(sobel_l1(a,b))*len(a))
    row['vgg_distance']=sum(values)/len(x);row['sobel_edge_l1']=sum(edges)/len(x);return row


@torch.no_grad()
def evaluate(model,ae,vgg,val,output,method_label='Hybrid best-val EMA'):
    from scripts.train_hybrid_flying import inference
    example=val.batch([(0,0)],'cuda');eps=torch.randn_like(example['rough'])
    with torch.autocast('cuda',dtype=torch.bfloat16):unfused=inference(model,example,eps).float()
    model.fuse_lora()
    with torch.autocast('cuda',dtype=torch.bfloat16):fused=inference(model,example,eps).float()
    fusion=dict(max_abs_latent_difference=float((unfused-fused).abs().max()),mean_abs_latent_difference=float((unfused-fused).abs().mean()),note='BF16 base fusion introduces rounding;CPU FP32 equivalence tested separately')
    reports=[]
    for scene,identity in enumerate(val.ids):
        atomic_json(output/'progress.json',dict(stage='final_evaluation',scene=identity))
        predictions={k:[] for k in ('with_6_cams','drop_all_6_cams','fresh_noise','taesd_codec','rough_taesd_codec')}
        fixed=torch.randn(1,4,40,64,device='cuda',generator=torch.Generator(device='cuda').manual_seed(917+scene));fresh=torch.Generator(device='cuda').manual_seed(1271+scene)
        for start in range(0,68,4):
            b=val.batch([(scene,i) for i in range(start,min(start+4,68))],'cuda');noise=fixed.expand(len(b['rough']),-1,-1,-1)
            with torch.autocast('cuda',dtype=torch.bfloat16):
                for variant in ('with_6_cams','drop_all_6_cams','fresh_noise'):
                    z=torch.randn(b['rough'].shape,device='cuda',generator=fresh) if variant=='fresh_noise' else noise
                    pred=inference(model,b,z,drop_cameras=variant=='drop_all_6_cams');pixels=decoded_rgb_for_loss(ae.decode(pred).sample).float().clamp(0,1)
                    if not torch.isfinite(pixels).all():raise ValueError('Nonfinite evaluated output')
                    predictions[variant].append(pixels.cpu())
                for name,z in (('taesd_codec',b['target']),('rough_taesd_codec',b['rough'])):
                    predictions[name].append(decoded_rgb_for_loss(ae.decode(z).sample).float().clamp(0,1).cpu())
        predictions={k:torch.cat(v) for k,v in predictions.items()};d=val.data[scene];truth=d['truth'].float()/255;rough=d['rough_rgb'].float()/255;predictions['raw_rough']=rough
        report=dict(sequence=identity,frames=68,variants={k:metrics(v,truth,d['pixel_mask'],d['pixel_observed'],vgg) for k,v in predictions.items()},temporal={k:temporal(v[:,:,6:313],truth[:,:,6:313]) for k,v in predictions.items() if k in ('with_6_cams','fresh_noise','raw_rough')})
        report['camera_conditioning_vgg_improvement']=report['variants']['drop_all_6_cams']['vgg_distance']-report['variants']['with_6_cams']['vgg_distance']
        reports.append(report);atomic_json(output/'per_scene.json',reports)
        sheet=Image.new('RGB',(2048,344*4),'#111820');draw=ImageDraw.Draw(sheet)
        labels=['Native front: cached inspection preview','Raw 3-ts rough',method_label,'PoseB generative teacher']
        for row,index in enumerate((12,35,55,75)):
            pictures=[val.front_preview(scene,index),rgb_image(rough[index-12]),rgb_image(predictions['with_6_cams'][index-12]),rgb_image(truth[index-12])]
            for col,(picture,label) in enumerate(zip(pictures,labels)):
                sheet.paste(picture,(col*512,row*344+24));draw.text((col*512+4,row*344+5),label+f' /{index}',fill='white')
        sheet.save(output/f'val_{identity}_comparison.png')
        frames=[]
        for x in predictions['with_6_cams']:
            x=x.clone();x[:,:6]=0;x[:,313:]=0;frames.append(rgb_image(x))
        frames[0].save(output/f'val_{identity}_{"day" if identity=="047" else "night"}_hybrid.gif',save_all=True,append_images=frames[1:],duration=100,loop=0)
    # CUDA-event timing, batch1, fused model, warmed kernels; no depth/IO claims.
    timings={}
    with torch.autocast('cuda',dtype=torch.bfloat16):
        for _ in range(10):ae.decode(inference(model,example,eps))
        for name,decode in (('fused_model',False),('fused_model_plus_decode',True)):
            elapsed=[]
            for _ in range(30):
                begin=torch.cuda.Event(enable_timing=True);end=torch.cuda.Event(enable_timing=True);begin.record();z=inference(model,example,eps)
                if decode:ae.decode(z)
                end.record();end.synchronize();elapsed.append(begin.elapsed_time(end))
            timings[name]=dict(median_ms=float(np.median(elapsed)),p95_ms=float(np.percentile(elapsed,95)),fps=1000/float(np.median(elapsed)),batch_size=1)
    atomic_json(output/'evaluation.json',dict(status='completed',scene_reports=reports,latency=timings,fusion=fusion,active_rows=[6,313],ground_truth='Generative3DGS+Difixteacher;notrealnovelviewtruth',mask_note='M1includespinholefilledpixels;actual_observedreportedseparately',val_selection='Best EMA selected on fixed16frames from same two validation scenes;final136frameevaluation is validation,notindependenttest',codec_note='TAESD reconstruction reference,not a guaranteed mathematical ceiling for image-space metrics',latency_excludes=['nativeJPEGdecode','cameraencoding','depth','projection','network','startup'],style_or_orbit_training_started=False))
