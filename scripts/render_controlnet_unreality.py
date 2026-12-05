"""Inference-only depth-ControlNet/LCM wild-theme validation, no archive access."""
import argparse
import json
import time
from pathlib import Path

import torch
from unrealityview.data.cache import atomic_json
from unrealityview.demo.runtime import load_runtime, refine
from unrealityview.demo.controlnet import WildStyler, PROMPTS, reality_depth, canny_map
from unrealityview.demo.orbit import encode_camera_reference
from unrealityview.pipeline2.hybrid_evaluate import rgb_image, temporal
from scripts.train_difix_taesd_flying import timing
from scripts.render_unrealityview_demo import car, gif, grid
from scripts.render_orbit_geometry_diag import sheet


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    for name in ('cache','adapter','output'): parser.add_argument('--'+name,type=Path,required=True)
    args = parser.parse_args(); out=args.output; out.mkdir(parents=True,exist_ok=True)
    started = time.monotonic()
    val, model, codec, selection = load_runtime(args.cache, args.adapter)
    from tools.chase_3dgs.explicit_proof import load_depth
    depth_model, depth_pins = load_depth()
    styler = WildStyler(codec.vae)
    atomic_json(out/'run_config.json', dict(checkpoint=selection, models=styler.pins, depth=depth_pins,
        prompts=PROMPTS, validation=val.ids, training_updates=0, reserved_test_access=False,
        native_archive_download=False, resolution=[512,320], active_rows=[6,313], actual_denoising_steps=4,
        cfg=1.5, seeds=[917,918], seed_reset='every image; same sequence of initial/inter-step LCM noise',
        calibration_strengths=[.65,.80,.92], calibration_depth_scales=[.70,.90],
        wild_defaults=dict(strength=.85,depth_scale=.80), comic_defaults=dict(strength=.70,depth_scale=.75,canny_scale=.30),
        defaults_basis='User-predeclared defaults, not claimed visually selected from the grid',
        depth_normalization='DAv2 metric predicted on Reality active crop; inverse depth; per-frame 2/98 percentiles; RGB uint8 quantization, black bars',
        step_policy='LCM native strength-adjusted 50-step grid evenly subsampled to exactly 4 (or 2) model updates; avoids old img2img floor(n*strength)',
        ego='same cached neutral white grounded presentation overlay in every panel, after styling'))
    calibration=[]; temporal_rows=[]; timetable=[]; bench=None
    for scene, identity in enumerate(val.ids):
        data=val.data[scene]; seed=917+scene
        def reality_at(index):
            with torch.autocast('cuda',dtype=torch.bfloat16):
                reference=encode_camera_reference(codec,data,index,0)
            return refine(model,codec,data['rough_rgb'][index:index+1].cuda().float()/255,
                data['mask'][index:index+1].cuda().float(),data['observed'][index:index+1].cuda().float(),reference)[1]
        reality=reality_at(43); depth=reality_depth(depth_model,reality); canny=canny_map(reality)
        rgb_image(depth[0]).save(out/f'depth_condition_{identity}.png')
        rgb_image(canny[0]).save(out/f'canny_condition_{identity}.png')
        columns=['Reality']+[f's={strength:.2f}, d={scale:.2f}' for strength in (.65,.80,.92) for scale in (.70,.90)]
        rows=[]
        for name in PROMPTS:
            images=[reality[0].cpu()]
            for strength in (.65,.80,.92):
                for scale in (.70,.90):
                    result=styler(reality,depth,canny,name,seed,strength,scale)
                    pipe=styler.comic if name=='comic' else styler.depth
                    calibration.append(dict(scene=identity,frame=55,theme=name,strength=strength,depth_scale=scale,
                        canny_scale=.30 if name=='comic' else None,seed=seed,actual_timesteps=pipe.scheduler.timesteps.tolist(),
                        active_rgb_l1_vs_reality=float((result[:,:,6:313]-reality[:,:,6:313]).abs().mean())))
                    images.append(result[0].cpu())
            rows.append(images)
        sheet(out/f'calibration_{identity}.png',rows,list(PROMPTS),columns)
        atomic_json(out/'calibration.json', dict(cells=calibration, default_selection='predeclared by user; pending visual review'))
        if scene==0:
            four=styler(reality,depth,canny,'jets',seed)
            two=styler(reality,depth,canny,'jets',seed,steps=2)
            sheet(out/'two_vs_four_steps.png', [[reality[0].cpu(),four[0].cpu(),two[0].cpu()]],
                  ['Jets, same seed917 / strength.85 / depth.80'],['Reality','4 actual steps','2 actual steps'])
            with torch.autocast('cuda',dtype=torch.bfloat16): reference=encode_camera_reference(codec,data,43,0)
            raw=data['rough_rgb'][43:44].cuda().float()/255
            mask=data['mask'][43:44].cuda().float(); observed=data['observed'][43:44].cuda().float()
            bench=dict(gpu=torch.cuda.get_device_name(0),precision='BF16 diffusion/TAESD; FP16 DAv2',
                difix_taesd=timing(lambda:refine(model,codec,raw,mask,observed,reference)),
                reality_depth_extract_and_map=timing(lambda:reality_depth(depth_model,reality)),
                depth_lcm_taesd_4step=timing(lambda:styler(reality,depth,canny,'jets',seed)),
                depth_canny_lcm_taesd_4step=timing(lambda:styler(reality,depth,canny,'comic',seed)),
                depth_lcm_taesd_2step=timing(lambda:styler(reality,depth,canny,'jets',seed,steps=2)),
                scope='Warmed CUDA events; CN includes Tiny input encode + exact 4/2 updates + Tiny decode; excludes conditioning extraction, prompt/reference preparation, Canny CPU extraction, ego overlay, disk IO; no end-to-end FPS claim')
            atomic_json(out/'latency_benchmark.json',bench)
            for count in (2,4):
                styler(reality,depth,canny,'jets',seed,steps=count)
                timetable.append(dict(steps=count,strength=.85,timesteps=styler.depth.scheduler.timesteps.tolist()))
        frames=[]; ego_frames=[]; pixels={name:[] for name in ('reality',*PROMPTS)}
        for index in range(68):
            atomic_json(out/'progress.json', dict(stage='four_styles',scene=identity,frame=index+12))
            reality=reality_at(index); depth=reality_depth(depth_model,reality); canny=canny_map(reality)
            outputs={'reality':reality}
            for name in PROMPTS:outputs[name]=styler(reality,depth,canny,name,seed)
            images=[]; egos=[]
            for name,result in outputs.items():
                pixels[name].append(result[0].cpu());images.append(rgb_image(result[0]));egos.append(car(result[0],data,index,'reality')[0])
            labels=['Reality','Comic: depth + Canny','Jets: depth','Alien: depth']
            frames.append(grid(images,labels));ego_frames.append(grid(egos,labels))
            if index==43:
                frames[-1].save(out/f'hero_{identity}_wild_4styles.png')
                ego_frames[-1].save(out/f'hero_{identity}_wild_4styles_ego.png')
        gif(frames,out/f'unreality_{identity}_wild_4styles.gif')
        gif(ego_frames,out/f'unreality_{identity}_wild_4styles_ego.gif')
        base=torch.stack(pixels['reality'])[:,:,6:313]
        temporal_rows.append(dict(scene=identity,frames=68,seed=seed,
            temporal={name:temporal(torch.stack(value)[:,:,6:313],base) for name,value in pixels.items()}))
        atomic_json(out/'temporal_metrics.json',dict(scenes=temporal_rows,
            reference='Generated Reality active crop; not GT, fixed seed is not a no-flicker guarantee'))
    atomic_json(out/'timestep_receipt.json',dict(probes=timetable,calibration=calibration))
    atomic_json(out/'summary.json',dict(status='completed',training_updates=0,validation_frames=136,
        styles_per_frame=4,world_only_and_ego=True,total_seconds=time.monotonic()-started,
        visual_review_required=True,geometry_lock_established=False,object_swaps_established=False))


if __name__=='__main__':main()
