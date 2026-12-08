"""Quality-gated depth matrix; no change to production frontend defaults."""
import argparse,copy,json,signal,time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image,ImageDraw
from unrealityview.data.cache import atomic_json
from unrealityview.demo.runtime import load_runtime
from unrealityview.demo.depth_benchmark import BenchFrontend,coverage
from unrealityview.demo.orbit import OrbitFrontend,orbit_yaws,encode_camera_reference,ego_pose
from unrealityview.demo.ego_car import orbit_camera
from unrealityview.pipeline2.difix_refiner import Codec
from unrealityview.pipeline2.losses import decoded_rgb_for_loss
from unrealityview.pipeline2.hybrid_evaluate import temporal
from unrealityview.explicit3d.preprocess import preprocess_rgb,depth_input_shape
from unrealityview.explicit3d.project import align_camera_scales
from scripts.train_difix_taesd_flying import timing
from scripts.render_unrealityview_demo import gif,car
from scripts.render_orbit_geometry_diag import sheet
from scripts.benchmark_reality_v4 import visual_gate

VARIANTS=[('baseline_6cam_392_eager',6,392,False,1),('compile_6cam_392',6,392,True,1),
 ('compile_5cam_392_noback',5,392,True,1),('compile_3cam_front_392',3,392,True,1),
 ('compile_6cam_336',6,336,True,1),('compile_5cam_336',5,336,True,1),
 ('compile_5cam_280',5,280,True,1),('compile_3cam_280',3,280,True,1),('depth_stride_2',6,392,True,2)]


def ssim(x,y):
    channels=x.shape[1];axis=torch.arange(11,device=x.device,dtype=torch.float32)-5;g=torch.exp(-axis.square()/(2*1.5**2));g=g/g.sum();kernel=(g[:,None]*g[None,:])[None,None].expand(channels,1,11,11)
    mu=lambda a:F.conv2d(a.float(),kernel,groups=channels)
    a,b=mu(x),mu(y);va=mu(x*x)-a*a;vb=mu(y*y)-b*b;cov=mu(x*y)-a*b
    return float((((2*a*b+.01**2)*(2*cov+.03**2))/((a*a+b*b+.01**2)*(va+vb+.03**2))).mean())


def wall_timing(fn,repeats=10):
    values=[]
    for i in range(repeats+3):
        torch.cuda.synchronize();start=time.perf_counter();fn();torch.cuda.synchronize()
        if i>=3:values.append((time.perf_counter()-start)*1000)
    return dict(median_ms=float(np.median(values)),p95_ms=float(np.percentile(values,95)),repeats=repeats)


@torch.no_grad()
def main():
    p=argparse.ArgumentParser()
    for k in ('cache','adapter','output'):p.add_argument('--'+k,type=Path,required=True)
    a=p.parse_args();out=a.output;out.mkdir(parents=True,exist_ok=True);started=time.monotonic()
    val,model,codec,selected=load_runtime(a.cache,a.adapter)
    from tools.chase_3dgs.explicit_proof import load_depth
    depth,pins=load_depth();depth.to(memory_format=torch.contiguous_format)
    compiled_depth=copy.deepcopy(depth).to(memory_format=torch.channels_last)
    front_tiny=copy.deepcopy(codec.vae).eval().requires_grad_(False);front_codec=Codec(front_tiny)
    # Keep camera-proxy decode and reference preparation eager, independent of
    # the separately compiled refiner's copy of Tiny.
    model.unet.to(memory_format=torch.channels_last);codec.vae.to(memory_format=torch.channels_last)
    model.unet=torch.compile(model.unet,mode='reduce-overhead');codec.vae.encoder=torch.compile(codec.vae.encoder,mode='reduce-overhead');codec.vae.decoder=torch.compile(codec.vae.decoder,mode='reduce-overhead')
    refs={}
    for s in range(2):
        with torch.autocast('cuda',dtype=torch.bfloat16):refs[s]=encode_camera_reference(front_codec,val.data[s],43,0)
    def refine(raw,mask,observed,ref):
        with torch.autocast('cuda',dtype=torch.bfloat16):
            z,_=codec.encode(raw);z=model(z,ref,mask,observed);rgb=decoded_rgb_for_loss(codec.decode(z)).float().clamp(0,1)
        rgb[:,:,:6]=0;rgb[:,:,313:]=0;return z,rgb
    atomic_json(out/'run_config.json',dict(checkpoint=selected,depth=pins,variants=VARIANTS,training_updates=0,validation=val.ids,
        native_archive_download=False,reserved_test_access=False,filter=.12,refiner='Compiled channels-last BF16 V2/front',
        frontend_reference='Original OrbitFrontend,6cameras392,eagerFP16; eager BF16 camera Tiny and front-reference prep on a separate frozen copy',
        camera_order=['front','front_left','front_right','left','right','back'],quality_gate='All10probes RGBPSNR>=40dB andL1<=.01; winning temporal sequence must also pass; semantic/car review still required',
        input_shapes={str(size):depth_input_shape(160,256,size) for size in (392,336,280)},ssim='11x11Gaussian,sigma1.5,C1=.01^2,C2=.03^2,valid crop',default_promoted=False))
    baseline={};camera_rows=[];matrix=[];pictures={};models={};configs={}
    for s,identity in enumerate(val.ids):
        depth.to(memory_format=torch.contiguous_format);front=OrbitFrontend(front_tiny,val.data[s],depth)
        provenance=BenchFrontend(front_tiny,val.data[s],depth)
        for yaw in (-25,-12,0,12,25):
            raw,mask,observed,_,_=front.render(43,yaw);z,rgb=refine(raw,mask,observed,refs[s]);baseline[s,yaw]=(z.clone(),rgb.clone(),float(observed.mean())*320/307)
            camera_rows.append(dict(scene=identity,**coverage(provenance,43,yaw)))
        del front,provenance
    atomic_json(out/'camera_coverage.json',dict(rows=camera_rows,camera_names=['front','front_left','front_right','left','right','back']))
    def deadline(*_):raise TimeoutError('Depth variant exceeded90second allowance')
    previous=signal.signal(signal.SIGALRM,deadline)
    try:
        for name,count,size,compiled,stride in VARIANTS:
            if time.monotonic()-started>float(__import__('os').environ.get('UNREALITY_WALL_BUDGET_SECONDS','1800'))-300:
                matrix.append(dict(name=name,status='skipped_lease_headroom',approved=False));continue
            row=dict(name=name,status='failed',approved=False,cameras=list(range(count)),size=size,stride=stride)
            atomic_json(out/'progress.json',dict(stage='depth_matrix',variant=name))
            try:
                signal.alarm(90)
                key=(count,size)
                net=models.setdefault(key,torch.compile(compiled_depth,mode='reduce-overhead')) if compiled else depth
                probes=[];component=[]
                for s,identity in enumerate(val.ids):
                    front=BenchFrontend(front_tiny,val.data[s],net,cameras=range(count),size=size,stride=stride)
                    for yaw in (-25,-12,0,12,25):
                        raw,mask,observed,_,_=front.render(43,yaw);z,rgb=refine(raw,mask,observed,refs[s]);bz,brgb,obs=baseline[s,yaw]
                        q=visual_gate(z,bz,rgb,brgb);q['ssim']=ssim(rgb[:,:,6:313],brgb[:,:,6:313]);q.update(scene=identity,yaw=yaw,rough_observed_ratio=float(observed.mean())*320/307,baseline_rough_observed_ratio=obs,coverage_denominator='512x307 active pixels')
                        probes.append(q)
                        if yaw in (0,25):pictures[name,s,yaw]=rgb[0].cpu()
                    sample_index=42 if stride==2 else 43;front.prepare(sample_index)
                    rgb,batch,d,k,poses=front.inputs[sample_index]
                    def decode():
                        with torch.autocast('cuda',dtype=torch.bfloat16):return front_tiny.decode(val.data[s]['cameras'][sample_index,list(range(count))].cuda()).sample
                    def infer_depth():
                        with torch.autocast('cuda',dtype=torch.float16):return net(batch)
                    def total():
                        front.history.pop(43,None);return front.render(43,0)
                    # Each component owns its precision. A BF16 wrapper here
                    # changes FP32 reprojection matmuls and breaks z-buffer scatter.
                    components={key:dict(cuda=timing(fn,warmup=3,repeats=10,autocast=False),wall=wall_timing(fn)) for key,fn in (
                        ('taesd_cam_decode',decode),('preprocess',lambda:preprocess_rgb(rgb,size)),('depth_forward',infer_depth),
                        ('scale_align',lambda:align_camera_scales(d,k,poses)),('reproject_splat',lambda:front.render(43,0)),('total_frontend_ms',total))}
                    component.append(dict(scene=identity,components=components,alignment_graphs=front.graphs,
                        stride_note='Individual inference timing is on computed even frame; full temporal loop captures alternate-frame reuse' if stride==2 else None))
                    del front
                row.update(status='completed',probes=probes,components=component,approved=all(p['visual_gate_passed'] for p in probes),
                    median_total_frontend_ms=float(np.mean([r['components']['total_frontend_ms']['wall']['median_ms'] for r in component])))
                configs[name]=(count,size,compiled,stride)
                print(f'DEPTH_VARIANT_COMPLETED {name} probes={len(probes)} rgb_gate_passed={row["approved"]}',flush=True)
            except Exception as error:row['error']=f'{type(error).__name__}: {str(error)[-1000:]}'
            finally:signal.alarm(0);matrix.append(row);atomic_json(out/'frontend_matrix.json',dict(rows=matrix,precision='FP16 depth; BF16 Tiny/refiner',selection_requires_visual_review=True))
    finally:signal.signal(signal.SIGALRM,previous)
    approved=[r for r in matrix if r.get('approved') and r['name']!='depth_stride_2']
    candidate=min(approved,key=lambda r:r['median_total_frontend_ms'])['name'] if approved else 'baseline_6cam_392_eager'
    # Stride2 is diagnostic only: moving-object ghosting cannot be approved by a
    # sparse pixel gate, so it is not automatically promoted to winning config.
    for s,identity in enumerate(val.ids):
        names=['baseline_6cam_392_eager']+[r['name'] for r in sorted(approved,key=lambda r:r['median_total_frontend_ms'])[:3] if r['name']!='baseline_6cam_392_eager']
        rows=[];labels=[]
        for name in names:
            if (name,s,0) not in pictures:continue
            for yaw in (0,25):
                base=baseline[s,yaw][1][0].cpu();current=pictures[name,s,yaw]
                rows.append([base,current,((current-base).abs()*10).clamp(0,1)]);labels.append(name+f' yaw{yaw}')
        if not rows:
            for yaw in (0,25):
                base=baseline[s,yaw][1][0].cpu()
                rows.append([base,torch.zeros_like(base),torch.zeros_like(base)])
                labels.append(f'Baseline yaw {yaw}')
            columns=['Baseline compiled Reality','No completed candidate','No comparison']
        else:columns=['Baseline compiled Reality','Depth candidate','Absolute diff x10']
        sheet(out/f'variant_compare_{identity}.png',rows,labels,columns)
    temporal_rows=[];e2e=[];winning_frames={}
    for s,identity in enumerate(val.ids):
        scene_outputs={};latencies={}
        for label,name in (('baseline','baseline_6cam_392_eager'),('candidate',candidate)):
            count,size,compiled,stride=configs.get(name,(6,392,False,1))
            net=models.get((count,size),depth) if compiled else depth
            front=BenchFrontend(front_tiny,val.data[s],net,cameras=range(count),size=size,stride=stride) if label=='candidate' else OrbitFrontend(front_tiny,val.data[s],depth)
            outputs=[];frames=[];wall=[];overlays=[]
            for i,yaw in enumerate(orbit_yaws()):
                with torch.autocast('cuda',dtype=torch.bfloat16):ref=encode_camera_reference(front_codec,val.data[s],i,0)
                ego=ego_pose(val.data[s]['camera_to_world'][i,0].numpy());local=orbit_camera(np.linalg.inv(ego)@val.data[s]['target_to_world'][i].numpy(),float(yaw))
                car(Image.new('RGB',(512,320)),val.data[s],i,'reality',np.linalg.inv(local))
                torch.cuda.synchronize();begin=time.perf_counter();raw,mask,observed,cam,_=front.render(i,yaw);_,rgb=refine(raw,mask,observed,ref);image,meta=car(rgb[0],val.data[s],i,'reality',cam);torch.cuda.synchronize()
                elapsed=(time.perf_counter()-begin)*1000
                outputs.append(rgb[0].cpu());frames.append(image)
                if i>=8:wall.append(elapsed);overlays.append(meta)
                atomic_json(out/'progress.json',dict(stage='temporal_and_e2e',scene=identity,variant=label,frame=i+12))
            scene_outputs[label]=torch.stack(outputs);latencies[label]=dict(median_ms=float(np.median(wall)),p95_ms=float(np.percentile(wall,95)),fps=1000/float(np.median(wall)),frames_measured=60,overlay_cache_hit_fraction=sum(m['cache_hit'] for m in overlays)/len(overlays),overlay_cpu_median_ms=float(np.median([m['cpu_wall_ms'] for m in overlays])),overlay_preload='Each pose sprite warmed before timed loop; dynamic raster cost excluded')
            if label=='candidate':winning_frames[s]=frames
            del front
        base=scene_outputs['baseline'];current=scene_outputs['candidate']
        def rgb_quality(x,y):
            psnr=float(-10*torch.log10((x-y).square().mean().clamp_min(1e-12)));l1=float((x-y).abs().mean())
            return dict(decoded_rgb_psnr_db=psnr,decoded_rgb_l1=l1,visual_gate_passed=psnr>=40 and l1<=.01)
        per_frame=[rgb_quality(x,y) for x,y in zip(current,base)]
        quality=dict(**rgb_quality(current,base),per_frame=per_frame)
        quality['visual_gate_passed']=all(x['visual_gate_passed'] for x in per_frame)
        temporal_rows.append(dict(scene=identity,candidate=candidate,quality=quality,temporal=temporal(current[:,:,6:313],base[:,:,6:313])))
        e2e.append(dict(scene=identity,variants=latencies))
        if not quality['visual_gate_passed']:
            # Do not present a sparse-probe-only winner as parity approved.
            winning_frames[s]=None
        depth.to(memory_format=torch.contiguous_format);reuse=BenchFrontend(front_tiny,val.data[s],depth,stride=2);reuse_rgb=[];comparison=[]
        for i,yaw in enumerate(orbit_yaws()):
            raw,mask,observed,_,_=reuse.render(i,yaw)
            with torch.autocast('cuda',dtype=torch.bfloat16):ref=encode_camera_reference(front_codec,val.data[s],i,0)
            _,rgb=refine(raw,mask,observed,ref);reuse_rgb.append(rgb[0].cpu())
            from unrealityview.pipeline2.hybrid_evaluate import rgb_image
            canvas=Image.new('RGB',(1024,344),'#101820');canvas.paste(rgb_image(base[i]),(0,24));canvas.paste(rgb_image(rgb[0]),(512,24));draw=ImageDraw.Draw(canvas);draw.text((5,5),'Baseline current-frame depth',fill='white');draw.text((517,5),'Stride2 stale static world cloud; inspect car lag',fill='white');comparison.append(canvas)
        gif(comparison,out/f'stride2_compare_{identity}.gif');stride_quality=dict(scene=identity,**temporal(torch.stack(reuse_rgb)[:,:,6:313],base[:,:,6:313]),automatic_approval=False,depth='eager392; isolates temporal reuse from compilation')
        atomic_json(out/f'stride2_temporal_{identity}.json',stride_quality);del reuse
    temporal_pass=all(x['quality']['visual_gate_passed'] for x in temporal_rows)
    # Save the measured candidate even if temporal gate fails, clearly marked
    # rejected in receipts; do not claim a successful fast default in that case.
    if not temporal_pass:
        candidate_note='Candidate failed full-sequence gate; no optimization approved. Fast GIFs use baseline.'
        for s,identity in enumerate(val.ids):
            depth.to(memory_format=torch.contiguous_format);front=OrbitFrontend(front_tiny,val.data[s],depth);frames=[]
            for i,yaw in enumerate(orbit_yaws()):
                raw,mask,observed,cam,_=front.render(i,yaw)
                with torch.autocast('cuda',dtype=torch.bfloat16):ref=encode_camera_reference(front_codec,val.data[s],i,0)
                _,rgb=refine(raw,mask,observed,ref);frames.append(car(rgb[0],val.data[s],i,'reality',cam)[0])
            winning_frames[s]=frames
    else:candidate_note='Numerically parity-qualified candidate; semantic/car/ghost review still required before any default change.'
    for s,identity in enumerate(val.ids):gif(winning_frames[s],out/f'fast_orbit_{identity}.gif')
    atomic_json(out/'end_to_end_latency.json',dict(scenes=e2e,temporal=temporal_rows,candidate=candidate,temporal_gate_passed=temporal_pass,
        note=candidate_note,scope='Synchronized loop includes current camera-proxy decode/depth/alignment, causal history reprojection/filter/close, compiled refiner, GPU-to-CPU image transfer and cached OpenCV ego lookup/blend; excludes front-reference preparation, nativeJPEG/pose ingest and display. First8frames excluded; no sum-of-components FPS claim.'))
    atomic_json(out/'summary.json',dict(status='completed' if configs else 'matrix_failed',training_updates=0,validation_frames=136,candidate=candidate,temporal_gate_passed=temporal_pass,
        default_promoted=False,visual_review_required=True,total_seconds=time.monotonic()-started))


if __name__=='__main__':main()
