"""Inference-only four-theme showcase and real camera-pose orbit, no training."""
import argparse,contextlib,copy,hashlib,json,sys,time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image,ImageDraw
from diffusers import AutoencoderTiny,UNet2DConditionModel,EulerDiscreteScheduler
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file
# Capture original attention before the custom Difix loader patches it globally.
from unrealityview.demo.stylizer import turbo_step,single_view_attention
from unrealityview.demo.ego_car import render_ego_car,benchmark_overlay
from unrealityview.demo.orbit import OrbitFrontend,ego_pose,orbit_yaws
from unrealityview.pipeline2.difix_refiner import DifixRefiner,Codec
from unrealityview.pipeline2.flying_data import FlyingScenes
from unrealityview.pipeline2.losses import decoded_rgb_for_loss,sobel_l1
from unrealityview.pipeline2.hybrid_evaluate import rgb_image,temporal
from unrealityview.data.cache import atomic_json
from scripts.train_difix_taesd_flying import refs,preencode,prepare,encode_predict,timing,strip


def safe_pixels(x):
    if not torch.isfinite(x).all():raise ValueError('Nonfinite demo image')
    return x.float().clamp(0,1)


def gif(images,path):images[0].save(path,save_all=True,append_images=images[1:],duration=100,loop=0)


def car(pixels,data,index,skin,cam=None):
    if cam is None:
        ego=ego_pose(data['camera_to_world'][index,0].numpy());cam=np.linalg.inv(np.linalg.inv(ego)@data['target_to_world'][index].numpy())
    image=rgb_image(pixels) if isinstance(pixels,torch.Tensor) else pixels
    result,meta=render_ego_car(image,data['target_intrinsics'][index].numpy(),cam,skin)
    draw=ImageDraw.Draw(result);draw.rectangle((0,0,511,5),fill='black');draw.rectangle((0,313,511,319),fill='black')
    return result,meta


def grid(images,labels=None):
    canvas=Image.new('RGB',(1024,640),'black');draw=ImageDraw.Draw(canvas)
    for i,image in enumerate(images):
        x=(i%2)*512;y=(i//2)*320;canvas.paste(image,(x,y))
        if labels:draw.rectangle((x,y,x+512,y+21),fill='#101820');draw.text((x+5,y+4),labels[i],fill='white')
    return canvas


@torch.no_grad()
def main():
    p=argparse.ArgumentParser();p.add_argument('--cache',type=Path,required=True);p.add_argument('--adapter',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();output=a.output;output.mkdir(parents=True,exist_ok=True);torch.manual_seed(42);torch.set_num_threads(4);started=time.monotonic()
    if not torch.cuda.is_available():raise RuntimeError('CUDA required')
    import cv2
    cv2.setNumThreads(1)
    config=json.loads(Path('configs/unrealityview_demo.json').read_text());contract=json.loads(Path('configs/difix_taesd_contract.json').read_text());turbo_pin=json.loads(Path('configs/sd_turbo_demo_pins.json').read_text());atomic_json(output/'run_config.json',dict(**config,difix=contract,sd_turbo=turbo_pin,checkpoint=json.loads(Path('inputs/checkpoint_selection.json').read_text())))
    atomic_json(output/'progress.json',dict(stage='verify_validation_caches'));selection=json.loads(Path('configs/flying_export_selection.json').read_text());val=FlyingScenes(a.cache,selection,'val')
    if val.ids!=['047','074']:raise ValueError('Unexpected validation scene order')
    atomic_json(output/'data_receipt.json',dict(validation=val.ids,manifests=val.receipts,camera_source=config['orbit_source'],ego_reference=config['ego_reference'],reserved_test_access=False,native_archive_download=False))
    for spec,repo,revision in ((contract['files'],contract['model_repo'],contract['model_revision']),(turbo_pin['files'],turbo_pin['repo'],turbo_pin['revision'])):
        for name,record in spec.items():
            path=hf_hub_download(repo,name,revision=revision)
            if hashlib.sha256(Path(path).read_bytes()).hexdigest()!=record['sha256']:raise ValueError('Pinned file mismatch:'+name)
    sys.path.insert(0,str(Path('.cache/third_party/difix/src').resolve()));from pipeline_difix import DifixPipeline
    pipe=DifixPipeline.from_pretrained(contract['model_repo'],revision=contract['model_revision'],code_revision=contract['model_revision'],trust_remote_code=True,use_safetensors=True,torch_dtype=torch.bfloat16).to('cuda');pipe.set_progress_bar_config(disable=True)
    difix_prompts={name:pipe.encode_prompt(text,'cuda',1,False)[0].to(torch.bfloat16) for name,text in config['styles'].items()}
    model=DifixRefiner(pipe.unet,pipe.scheduler,difix_prompts['reality'],16,32);model.restore_adapter(load_file(str(a.adapter)));model.eval()
    tiny_pin=json.loads(Path('configs/pixart_stateless_pins.json').read_text())['taesd'];tiny=AutoencoderTiny.from_pretrained(tiny_pin['repo'],revision=tiny_pin['revision'],use_safetensors=True,torch_dtype=torch.bfloat16).cuda().eval().requires_grad_(False);codec=Codec(tiny)
    refs(val,codec);preencode(val,codec);example=prepare(val,[(0,43)],codec)
    def latent(batch):return model(batch['rough_z'],batch['reference_z'],batch['mask'],batch['observed'])
    with torch.autocast('cuda',dtype=torch.bfloat16):unfused=latent(example).float();model.fuse();model.requires_grad_(False);fused=latent(example).float()
    fusion=dict(max_abs_latent_difference=float((unfused-fused).abs().max()),mean_abs_latent_difference=float((unfused-fused).abs().mean()),note='BF16weightfusionrounds;allshowcaseframesusefusedmodel')
    probe={};probe_images=[]
    for name,prompt in difix_prompts.items():
        model.prompt=prompt
        with torch.autocast('cuda',dtype=torch.bfloat16):image=safe_pixels(decoded_rgb_for_loss(codec.decode(latent(example))))
        if name=='reality':baseline_probe=image
        probe[name]=dict(rgb_l1_vs_remove_degradation=float((image-baseline_probe).abs().mean()),interpretation='Sensitivitymetriconly;visualthematicresponsemustbeinspected');probe_images.append(image[0].cpu())
    model.prompt=difix_prompts['reality'];strip(output/'difix_prompt_probe.png',[[x] for x in probe_images],list(config['styles']));atomic_json(output/'style_probe.json',dict(difix_prompt_probe=probe,fusion=fusion,extra_training_updates=0))
    pipe.vae.to('cpu');pipe.vae=None;pipe.text_encoder.to('cpu');pipe.text_encoder=None;torch.cuda.empty_cache()
    # Default SD-Turbo components must use ordinary single-view attention.
    turbo=UNet2DConditionModel.from_pretrained(turbo_pin['repo'],subfolder='unet',revision=turbo_pin['revision'],variant='fp16',use_safetensors=True,torch_dtype=torch.bfloat16).cuda().eval().requires_grad_(False)
    from transformers import CLIPTextModel,CLIPTokenizer
    text=CLIPTextModel.from_pretrained(turbo_pin['repo'],subfolder='text_encoder',revision=turbo_pin['revision'],variant='fp16',torch_dtype=torch.bfloat16).cuda().eval();tokenizer=CLIPTokenizer.from_pretrained(turbo_pin['repo'],subfolder='tokenizer',revision=turbo_pin['revision'])
    prompts={}
    for name,value in config['styles'].items():
        ids=tokenizer(value,padding='max_length',max_length=tokenizer.model_max_length,truncation=True,return_tensors='pt').input_ids.cuda();prompts[name]=text(ids)[0].to(torch.bfloat16)
    text.to('cpu');del text;torch.cuda.empty_cache();scheduler=EulerDiscreteScheduler.from_pretrained(turbo_pin['repo'],subfolder='scheduler',revision=turbo_pin['revision'])
    if scheduler.config.prediction_type!='epsilon':raise ValueError('Pinned Turbo prediction type changed')
    noises=[torch.randn((1,4,40,64),device='cuda',generator=torch.Generator(device='cuda').manual_seed(n)) for n in config['fixed_noise_seed_per_scene']]
    def style(z,name,scene,t):return turbo_step(turbo,z,prompts[name],noises[scene],scheduler.alphas_cumprod[t],torch.tensor(t,device='cuda'))
    atomic_json(output/'progress.json',dict(stage='style_calibration'));calibration=[];cal_images={}
    for scene in range(2):
        b=prepare(val,[(scene,43)],codec)
        with torch.autocast('cuda',dtype=torch.bfloat16):z=latent(b);reality=safe_pixels(decoded_rgb_for_loss(codec.decode(z)))
        cal_images[scene]={'reality':reality[0].cpu()}
        for t in config['style_calibration_timesteps']:
            values=[]
            for name in ('comic','cyberpunk','alien'):
                with torch.autocast('cuda',dtype=torch.bfloat16):rgb=safe_pixels(decoded_rgb_for_loss(codec.decode(style(z,name,scene,t))))
                diff=float((rgb[:,:,6:313]-reality[:,:,6:313]).abs().mean());edge=float(sobel_l1(rgb[:,:,6:313],reality[:,:,6:313]));values.append(abs(diff-config['style_calibration_rgb_l1_target'])+.5*edge);cal_images[scene][f'{name}_{t}']=rgb[0].cpu()
                calibration.append(dict(scene=val.ids[scene],frame=55,timestep=t,style=name,rgb_l1=diff,sobel_l1=edge,score=values[-1]))
    scores={t:sum(r['score'] for r in calibration if r['timestep']==t)/6 for t in config['style_calibration_timesteps']};selected=min(scores,key=scores.get)
    atomic_json(output/'style_calibration.json',dict(rows=calibration,selected_timestep=selected,score=scores,rule=config['style_calibration_rule'],claim='No guarantee of zeroflicker or optimalstyling'))
    for scene in range(2):
        strip(output/f'style_calibration_{val.ids[scene]}.png',[[cal_images[scene]['reality'] for _ in range(3)]]+[[cal_images[scene][f'{name}_{t}'] for name in ('comic','cyberpunk','alien')] for t in config['style_calibration_timesteps']],['Reality']+[f't{t}' for t in config['style_calibration_timesteps']])
    overlay_times=[];style_reports=[];hero_images={}
    for scene,identity in enumerate(val.ids):
        atomic_json(output/'progress.json',dict(stage='four_theme_render',scene=identity));frames=[];pixels_by_style={name:[] for name in config['styles']};data=val.data[scene]
        for index in range(68):
            b=prepare(val,[(scene,index)],codec)
            with torch.autocast('cuda',dtype=torch.bfloat16):
                z=latent(b);rgb=safe_pixels(decoded_rgb_for_loss(codec.decode(z)));images=[]
                for name in config['styles']:
                    styled=rgb if name=='reality' else safe_pixels(decoded_rgb_for_loss(codec.decode(style(z,name,scene,selected))))
                    pixels_by_style[name].append(styled[0].cpu());image,meta=car(styled[0],data,index,name);overlay_times.append(meta['cpu_wall_ms']);images.append(image)
            frames.append(grid(images,['Reality','Comic','Cyberpunk','Rocket-Alien']))
            if index==43:hero_images[scene]=images
        gif(frames,output/f'unreality_{identity}_{"day" if identity=="047" else "night"}_4styles.gif');grid(hero_images[scene],['Reality','Comic','Cyberpunk','Rocket-Alien']).save(output/f'hero_{identity}_{"day" if identity=="047" else "night"}_4styles.png')
        reality=torch.stack(pixels_by_style['reality']);style_reports.append(dict(sequence=identity,frames=68,temporal={name:temporal(torch.stack(values)[:,:,6:313],reality[:,:,6:313]) for name,values in pixels_by_style.items()},fixed_noise_seed=config['fixed_noise_seed_per_scene'][scene]))
    atomic_json(output/'temporal_metrics.json',dict(scenes=style_reports,note='StyletemporalresidualrelativeReality;notgroundtruth;fixednoiseisnotzeroflickerguarantee'))
    # Actual camera-only depth and reprojection on the decoded-camera fallback.
    atomic_json(output/'progress.json',dict(stage='orbit_depth_and_render'));from tools.chase_3dgs.explicit_proof import load_depth
    depth,depth_pins=load_depth();frontend=OrbitFrontend(tiny,val.data[0],depth);orbit_frames={name:[] for name in ('reality','cyberpunk')};orbit_rows=[]
    def orbit_render(index,yaw):
        torch.cuda.synchronize();front_start=time.perf_counter();raw,mask,observed,cam,scene_depth=frontend.render(index,yaw);torch.cuda.synchronize();front_ms=(time.perf_counter()-front_start)*1000
        with torch.autocast('cuda',dtype=torch.bfloat16):
            rough_z,_=codec.encode(raw);z=model(rough_z,val.data[0]['reference_z'][index:index+1].cuda(),mask,observed);result={}
            for name in ('reality','cyberpunk'):
                pixels=safe_pixels(decoded_rgb_for_loss(codec.decode(z if name=='reality' else style(z,name,0,selected))))[0]
                image,meta=car(pixels,val.data[0],index,name,cam);overlay_times.append(meta['cpu_wall_ms']);result[name]=image
        return result,dict(frame=index+12,yaw=float(yaw),camera_from_ego=cam.tolist(),intrinsics=val.data[0]['target_intrinsics'][index].tolist(),explicit_frontend_wall_ms=front_ms,history_timestamps=min(index+1,9),observed_fraction=float(observed.mean()),ego_overlay_geometry={key:meta[key] for key in ('ground_z_m','x_offset_m','overlay_rows','vehicle_bounds_xyxy','cropped_vehicle_fraction')})
    for index,yaw in enumerate(orbit_yaws()):
        result,row=orbit_render(index,yaw);orbit_rows.append(row)
        for name in orbit_frames:orbit_frames[name].append(result[name])
    for name,images in orbit_frames.items():gif(images,output/f'unreality_047_orbit_{name}.gif')
    contacts=[]
    for yaw in (-25,-12,0,12,25):contacts.append(orbit_render(43,yaw)[0]['reality'])
    canvas=Image.new('RGB',(2560,344),'#101820');draw=ImageDraw.Draw(canvas)
    for i,(yaw,image) in enumerate(zip((-25,-12,0,12,25),contacts)):canvas.paste(image,(512*i,24));draw.text((512*i+5,5),f'frame55,yaw{yaw:+d}',fill='white')
    canvas.save(output/'orbit_047_angles.png');atomic_json(output/'orbit_calibration.json',dict(frames=orbit_rows,source=config['orbit_source'],ego_reference=config['ego_reference'],depth=depth_pins,history_filter=config['history_filter'],history_policy=config['initial_history_policy'],per_live_depth_wall_ms=frontend.timings,prior72ms_frontend='Earlier scene040 measurement;differentinputs/settings/hardware;notaddedascurrentendtoendmeasurement'))
    # CPU-only interactive viewer uses the five measured, discrete camera poses.
    orbit_dir=output/'orbit_frames';orbit_dir.mkdir(exist_ok=True)
    for yaw,image in zip((-25,-12,0,12,25),contacts):image.save(orbit_dir/f'yaw_{yaw:+03d}.png')
    (output/'orbit.html').write_text('''<!doctype html><meta charset="utf-8"><title>UnrealityView orbit</title><p>Drag to select five rendered camera angles. Discrete camera-only proxy views, not continuous interactive reconstruction.</p><input id="a" type="range" min="0" max="4" step="1" value="2"><span id="label"></span><br><img id="v" width="1024" draggable="false"><script>const angles=[-25,-12,0,12,25],a=document.getElementById('a'),v=document.getElementById('v');function update(){let y=angles[+a.value];v.src='orbit_frames/yaw_'+(y>=0?'+':'-')+String(Math.abs(y)).padStart(2,'0')+'.png';document.getElementById('label').textContent=y+' degrees'}a.oninput=update;let start;v.onpointerdown=e=>{start=e.clientX;v.setPointerCapture(e.pointerId)};v.onpointermove=e=>{if(start!==undefined){a.value=Math.max(0,Math.min(4,2+Math.round((e.clientX-start)/80)));update()}};v.onpointerup=()=>start=undefined;update()</script>''')
    frontend_timings=list(frontend.timings);del frontend,depth;torch.cuda.empty_cache();atomic_json(output/'progress.json',dict(stage='latency_benchmark'));b=prepare(val,[(0,43)],codec)
    def reality_fn():return encode_predict(model,codec,b)
    with torch.autocast('cuda',dtype=torch.bfloat16):reality_z=latent(b).float()
    def complete_style():
        z,_=codec.encode(b['rough_rgb']);refined=model(z,b['reference_z'],b['mask'],b['observed']);return codec.decode(style(refined,'cyberpunk',0,selected))
    with torch.autocast('cuda',dtype=torch.bfloat16):eager_style_z=style(reality_z,'cyberpunk',0,selected).float()
    eager=dict(difix_taesd=timing(reality_fn),style_pass=timing(lambda:codec.decode(style(reality_z,'cyberpunk',0,selected))),difix_plus_style=timing(complete_style))
    for value in eager.values():value['fps']=1000/value['median_ms']
    demo_data=val.data[0];ego=ego_pose(demo_data['camera_to_world'][43,0].numpy());car_cam=np.linalg.inv(np.linalg.inv(ego)@demo_data['target_to_world'][43].numpy())
    overlay_benchmark=benchmark_overlay(rgb_image(b['rough_rgb'][0]),demo_data['target_intrinsics'][43].numpy(),car_cam)
    dynamic_ms=overlay_benchmark['ego_overlay_dynamic_ms']['median_ms'];cached_ms=overlay_benchmark['ego_overlay_cached_ms']['median_ms']
    try:
        assert dynamic_ms<5.,f'Host uncached overlay {dynamic_ms:.3f}ms exceeds5ms target'
        overlay_host_assertion=dict(passed=True,target_dynamic_ms=5.)
    except AssertionError as error:overlay_host_assertion=dict(passed=False,target_dynamic_ms=5.,reason=str(error),classification='performance_target_not_met;notinfrastructurefailure')
    benchmark_payload=dict(gpu=torch.cuda.get_device_name(0),precision='BF16',eager=eager,compiled_channels_last=dict(passed=False,status="not_completed"),**overlay_benchmark,ego_overlay_host_target=overlay_host_assertion,ego_overlay_cpu=dict(median_ms=float(np.median(overlay_times)),p95_ms=float(np.percentile(overlay_times,95)),device='CPU',includes='Mixedoperationalcachehitsandmisses;OpenCVpainterandspriteblend;preloadedCPUbackground'),explicit_frontend=dict(history_filter=config['history_filter'],depth_decode_alignment_wall_ms=frontend_timings,orbit_frame_wall_ms=[row['explicit_frontend_wall_ms'] for row in orbit_rows],scope='DecodedcameraRGB+metricdepth+9timestampreprojection+pinholeclose;first8frameswarmuphistory'),excludes=['prompt_encoding','reference_encoding','camera_native_decode','diskIO','depth/reprojection unless explicitly reported'],prior72ms='Separate historical front-end measurement,notcurrentpipelineFPS',compile_warmup_excluded=True)
    atomic_json(output/'latency_benchmark.json',benchmark_payload)
    compiled={};original_unet=model.unet;original_encoder=tiny.encoder;original_decoder=tiny.decoder;original_turbo=turbo
    try:
        original_unet.to(memory_format=torch.channels_last);tiny.to(memory_format=torch.channels_last);turbo.to(memory_format=torch.channels_last)
        model.unet=torch.compile(original_unet,mode='reduce-overhead');tiny.encoder=torch.compile(original_encoder,mode='reduce-overhead');tiny.decoder=torch.compile(original_decoder,mode='reduce-overhead')
        with single_view_attention():turbo=torch.compile(turbo,mode='reduce-overhead')
        with torch.autocast('cuda',dtype=torch.bfloat16):
            compiled_rough_z,_=codec.encode(b['rough_rgb']);compiled_z=model(compiled_rough_z,b['reference_z'],b['mask'],b['observed']).float()
        delta=float((compiled_z-reality_z).abs().max())
        with torch.autocast('cuda',dtype=torch.bfloat16):compiled_style_z=style(reality_z,'cyberpunk',0,selected).float()
        style_delta=float((compiled_style_z-eager_style_z).abs().max());passed=max(delta,style_delta)<config['compile_latent_max_abs_tolerance'];compiled.update(max_abs_latent_difference=delta,style_max_abs_latent_difference=style_delta,passed=passed)
        if passed:
            compiled.update(difix_taesd=timing(reality_fn),style_pass=timing(lambda:codec.decode(style(reality_z,'cyberpunk',0,selected))),difix_plus_style=timing(complete_style))
            for value in compiled.values():
                if isinstance(value,dict) and 'median_ms' in value:value['fps']=1000/value['median_ms']
        else:compiled['reason']='Unchanged0.01latentparitygatefailed;optimizedpathnotapproved'
    except Exception as error:compiled.update(passed=False,error=str(error)[-1500:])
    finally:model.unet=original_unet;tiny.encoder=original_encoder;tiny.decoder=original_decoder;turbo=original_turbo
    benchmark_payload['compiled_channels_last']=compiled;atomic_json(output/'latency_benchmark.json',benchmark_payload)
    atomic_json(output/'summary.json',dict(status='completed',model_training_updates=0,validation_frames=136,orbit_frames=68,selected_style_timestep=selected,total_seconds=time.monotonic()-started,checkpoint=json.loads(Path('inputs/checkpoint_selection.json').read_text()),disclosures=['047/074wereusedforvalidationselection,notunseenscenes','TAESDdecodedcamera proxy for orbit','front-camera-centerFLUproxyego','fixednoisedoesnotguaranteenoflicker','five-angleHTMLviewerisdiscrete']))


if __name__=='__main__':main()
