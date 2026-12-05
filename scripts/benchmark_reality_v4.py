"""V4 orbit media and explicitly redefined decoded-RGB acceleration gate."""
import argparse,json,math,signal,time
from pathlib import Path
import numpy as np
import torch
from unrealityview.demo.runtime import load_runtime
from unrealityview.demo.orbit import OrbitFrontend,orbit_yaws,encode_camera_reference
from unrealityview.pipeline2.losses import decoded_rgb_for_loss
from unrealityview.explicit3d.preprocess import preprocess_rgb
from unrealityview.data.cache import atomic_json
from scripts.render_unrealityview_demo import gif,car
from scripts.render_orbit_geometry_diag import sheet
from scripts.train_difix_taesd_flying import timing


def visual_gate(z,baseline_z,rgb,baseline_rgb):
    if not all(torch.isfinite(x).all() for x in (z,baseline_z,rgb,baseline_rgb)):raise ValueError('Nonfinite parity probe')
    mse=float((rgb.float()-baseline_rgb.float()).square().mean())
    psnr=-10*math.log10(max(mse,1e-12));l1=float((rgb.float()-baseline_rgb.float()).abs().mean())
    return dict(decoded_rgb_psnr_db=psnr,decoded_rgb_l1=l1,
        latent_max_abs=float((z.float()-baseline_z.float()).abs().max()),
        latent_mean_abs=float((z.float()-baseline_z.float()).abs().mean()),
        visual_gate_passed=psnr>=40. and l1<=.01,
        old_strict_latent_gate_passed=float((z.float()-baseline_z.float()).abs().max())<.01)


def pipeline_probe(depth_fn,infer_fn,repeats=10):
    a=torch.cuda.Stream();b=torch.cuda.Stream();rows={}
    for parallel in (False,True):
        values=[]
        for i in range(repeats+3):
            torch.cuda.synchronize();start=time.perf_counter()
            if parallel:
                a.wait_stream(torch.cuda.current_stream());b.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(a):depth_fn()
                with torch.cuda.stream(b):infer_fn()
                a.synchronize();b.synchronize()
            else:depth_fn();infer_fn();torch.cuda.synchronize()
            elapsed=(time.perf_counter()-start)*1000
            if i>=3:values.append(elapsed)
        rows['two_stream_overlap' if parallel else 'sequential']=dict(median_ms=float(np.median(values)),p95_ms=float(np.percentile(values,95)),repeats=repeats)
    rows['scope']='Independent pipelined work: depth for next frame overlaps refiner of an already available prior rough frame; no same-frame dependency removal, native JPEG decode, poses, projection, ingest or IO measured'
    return rows


@torch.no_grad()
def main():
    p=argparse.ArgumentParser()
    for k in ('cache','adapter','output'):p.add_argument('--'+k,type=Path,required=True)
    args=p.parse_args();out=args.output;out.mkdir(parents=True,exist_ok=True)
    started=time.monotonic();val,model,codec,selection=load_runtime(args.cache,args.adapter)
    model.unet.to(memory_format=torch.contiguous_format);codec.vae.to(memory_format=torch.contiguous_format)
    from tools.chase_3dgs.explicit_proof import load_depth
    depth,pins=load_depth()
    atomic_json(out/'run_config.json',dict(checkpoint=selection,depth=pins,validation=val.ids,training_updates=0,
        native_archive_download=False,reserved_test_access=False,filter_max_log_diff=.12,reference='V2 paired live front',
        visual_gate=dict(psnr_min=40.,l1_max=.01),old_gate='latent maxabs<.01 retained as a separate report',
        interpretation='New approval criterion explicitly requested by user; prior failures are not retrospectively changed. BF16 rounding alone is not established as the cause.'))
    def infer(raw,mask,observed,ref):
        with torch.autocast('cuda',dtype=torch.bfloat16):
            z,_=codec.encode(raw);z=model(z,ref,mask,observed)
            rgb=decoded_rgb_for_loss(codec.decode(z)).float().clamp(0,1)
        rgb[:,:,:6]=0;rgb[:,:,313:]=0
        return z,rgb
    samples=[];front_timings=[]
    for scene,identity in enumerate(val.ids):
        data=val.data[scene];frontend=OrbitFrontend(codec.vae,data,depth);images=[];angles=[]
        for index,yaw in enumerate(orbit_yaws()):
            atomic_json(out/'progress.json',dict(stage='orbit',scene=identity,frame=index+12))
            raw,mask,observed,cam,_=frontend.render(index,yaw)
            with torch.autocast('cuda',dtype=torch.bfloat16):ref=encode_camera_reference(codec,data,index,0)
            _,rgb=infer(raw,mask,observed,ref);images.append(car(rgb[0],data,index,'reality',cam)[0])
        gif(images,out/f'reality_v4_orbit_{identity}.gif')
        for yaw in (-25,-12,0,12,25):
            raw,mask,observed,cam,_=frontend.render(43,yaw)
            with torch.autocast('cuda',dtype=torch.bfloat16):ref=encode_camera_reference(codec,data,43,0)
            z,rgb=infer(raw,mask,observed,ref);angles.append(car(rgb[0],data,43,'reality',cam)[0])
            samples.append(dict(scene=identity,yaw=yaw,inputs=tuple(x.clone() for x in (raw,mask,observed,ref)),z=z.clone(),rgb=rgb.clone()))
        sheet(out/f'orbit_v4_{identity}_angles.png',[angles],['Filtered V4 + paired front'],[str(x) for x in (-25,-12,0,12,25)])
        front_timings.append(dict(scene=identity,depth_decode_alignment_wall_ms=frontend.timings))
        if scene==0:
            frontend.prepare(43)
            with torch.autocast('cuda',dtype=torch.bfloat16):live=decoded_rgb_for_loss(codec.vae.decode(data['cameras'][43].cuda()).sample).clamp(0,1)
            depth_input=preprocess_rgb(live.permute(0,2,3,1).float(),392)
        del frontend
    original=(model.unet,codec.vae.encoder,codec.vae.decoder);variants={};diff_rows=[];diff_labels=[];benchmarks={}
    def restore():
        model.unet,codec.vae.encoder,codec.vae.decoder=original
        model.unet.to(memory_format=torch.contiguous_format);codec.vae.to(memory_format=torch.contiguous_format)
        torch._dynamo.reset()
    def deadline(*_):raise TimeoutError('Variant exceeded360second compiler/probe allowance')
    previous=signal.signal(signal.SIGALRM,deadline)
    try:
        for name in ('eager_nchw','eager_channels_last','compile_only_nchw','compile_plus_channels_last'):
            restore();row=dict(status='failed',visual_gate_passed=False)
            atomic_json(out/'progress.json',dict(stage='benchmark',variant=name))
            try:
                signal.alarm(360)
                if 'channels_last' in name:
                    model.unet.to(memory_format=torch.channels_last);codec.vae.to(memory_format=torch.channels_last)
                if name.startswith('compile'):
                    model.unet=torch.compile(model.unet,mode='reduce-overhead')
                    codec.vae.encoder=torch.compile(codec.vae.encoder,mode='reduce-overhead')
                    codec.vae.decoder=torch.compile(codec.vae.decoder,mode='reduce-overhead')
                parity=[]
                for sample in samples:
                    z,rgb=infer(*sample['inputs']);metrics=visual_gate(z,sample['z'],rgb,sample['rgb'])
                    parity.append(dict(scene=sample['scene'],yaw=sample['yaw'],**metrics))
                    if sample['yaw']==0:
                        diff_rows.append([sample['rgb'][0].cpu(),rgb[0].cpu(),((rgb-sample['rgb']).abs()*10).clamp(0,1)[0].cpu()]);diff_labels.append(name+'/'+sample['scene'])
                row.update(status='completed',samples=parity,visual_gate_passed=all(x['visual_gate_passed'] for x in parity),old_strict_gate_passed=all(x['old_strict_latent_gate_passed'] for x in parity))
                b=samples[2]['inputs'];fn=lambda:infer(*b)
                benchmarks[name]=dict(**timing(fn),approved_by_visual_gate=row['visual_gate_passed'])
                benchmarks[name]['fps']=1000/benchmarks[name]['median_ms']
                if name=='compile_only_nchw':
                    def depth_fn():
                        with torch.autocast('cuda',dtype=torch.float16):return depth(depth_input)
                    row['async_probe']=dict(depth_only=timing(depth_fn),refiner_only=benchmarks[name],**pipeline_probe(depth_fn,fn))
                    row['async_probe']['refiner_visual_gate_passed']=row['visual_gate_passed']
            except Exception as error:row['error']=f'{type(error).__name__}: {str(error)[-1200:]}'
            finally:
                signal.alarm(0);variants[name]=row
                atomic_json(out/'compile_parity.json',dict(criteria='RGB PSNR>=40dB AND L1<=.01 for all10 scene/yaw probes; old latent gate also reported',variants=variants))
                atomic_json(out/'latency_benchmark.json',dict(gpu=torch.cuda.get_device_name(0),precision='BF16',batch_size=1,variants=benchmarks,frontend=front_timings,
                    scope='Warmed CUDA-event encode + fused refiner + decode; prompt/reference encoding, native camera input, depth/reprojection, overlays and IO excluded. Different GPU from prior RTX3090 results; no matched-speed claim.'))
    finally:signal.signal(signal.SIGALRM,previous);restore()
    sheet(out/'compile_parity_diff.png',diff_rows,diff_labels,['Eager reference','Variant','Absolute difference x10'])
    atomic_json(out/'summary.json',dict(status='completed',training_updates=0,validation_frames=136,total_seconds=time.monotonic()-started,
        visual_review_required=True,gpu=torch.cuda.get_device_name(0),variants_completed=[k for k,v in variants.items() if v['status']=='completed']))


if __name__=='__main__':main()
