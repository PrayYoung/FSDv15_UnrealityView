"""Matched v1/v2 evaluation and isolated compiled merged-painter measurements."""
import hashlib,json,signal,time
from pathlib import Path
import torch
import torch.nn.functional as F
from safetensors.torch import load_file
from unrealityview.data.cache import atomic_json
from unrealityview.pipeline2.losses import decoded_rgb_for_loss
from unrealityview.pipeline2.painter_losses import light_mask,luma
from unrealityview.pipeline2.hybrid_evaluate import rgb_image,temporal
from unrealityview.demo.orbit import OrbitFrontend,encode_camera_reference
from scripts.train_difix_taesd_flying import prepare,timing
from scripts.render_orbit_geometry_diag import sheet
from scripts.render_unrealityview_demo import grid,gif,car
from scripts.benchmark_reality_v4 import visual_gate


def black(rgb):
    rgb=rgb.float().clamp(0,1).clone();rgb[:,:,:6]=0;rgb[:,:,313:]=0;return rgb


@torch.no_grad()
def render(model,codec,val,scene,index):
    with torch.autocast('cuda',dtype=torch.bfloat16):
        b=prepare(val,[(scene,index)],codec);z=model(b['rough_z'],b['reference_z'],b['mask'],b['observed']);rgb=black(decoded_rgb_for_loss(codec.decode(z)))
    if not torch.isfinite(rgb).all():raise ValueError('Nonfinite painter image')
    return rgb


@torch.no_grad()
def compile_benchmark(model,codec,val):
    original=(model.unet,codec.vae.encoder,codec.vae.decoder)
    batches=[prepare(val,[(scene,index)],codec) for scene in range(2) for index in (0,23,43,63)]
    def fn(b):
        with torch.autocast('cuda',dtype=torch.bfloat16):
            z,_=codec.encode(b['rough_rgb']);z=model(z,b['reference_z'],b['mask'],b['observed']);rgb=black(decoded_rgb_for_loss(codec.decode(z)))
        return z,rgb
    def restore():
        model.unet,codec.vae.encoder,codec.vae.decoder=original
        model.unet.to(memory_format=torch.contiguous_format);codec.vae.to(memory_format=torch.contiguous_format)
    restore();reference=[tuple(x.clone() for x in fn(b)) for b in batches]
    report=dict(eager=timing(lambda:fn(batches[2])),compiled=dict(passed=False),probe_frames=[12,35,55,75],scenes=['047','074'])
    def timeout(*_):raise TimeoutError('Compiled painter arm exceeded180seconds')
    previous=signal.signal(signal.SIGALRM,timeout)
    try:
        signal.alarm(180);torch._dynamo.reset();model.unet.to(memory_format=torch.channels_last);codec.vae.to(memory_format=torch.channels_last)
        model.unet=torch.compile(model.unet,mode='reduce-overhead');codec.vae.encoder=torch.compile(codec.vae.encoder,mode='reduce-overhead');codec.vae.decoder=torch.compile(codec.vae.decoder,mode='reduce-overhead')
        probes=[]
        for b,(z,rgb) in zip(batches,reference):
            current_z,current_rgb=fn(b);probes.append(visual_gate(current_z,z,current_rgb,rgb))
        measured=timing(lambda:fn(batches[2]));report['compiled']=dict(passed=all(x['visual_gate_passed'] for x in probes),probes=probes,**measured)
    except Exception as error:report['compiled']['error']=f'{type(error).__name__}: {str(error)[-1000:]}'
    finally:signal.alarm(0);signal.signal(signal.SIGALRM,previous);restore();torch._dynamo.reset()
    for row in (report['eager'],report['compiled']):
        if 'median_ms' in row:row['component_fps']=1000/row['median_ms']
    return report


@torch.no_grad()
def metrics(images,base,data,criterion):
    values={'content':[],'hole':[],'light_base':[],'light_teacher':[]}
    def masked(x,y,m):return float(((x-y).abs()*m).sum()/(m.sum()*x.shape[1]).clamp_min(1))
    for start in range(0,68,4):
        x=images[start:start+4,:,6:313].cuda();b=base[start:start+4,:,6:313].cuda();t=data['truth'][start:start+4,:,6:313].cuda().float()/255
        with torch.autocast('cuda',dtype=torch.bfloat16):
            fx=criterion.extract(x);fb=criterion.extract(b)
            values['content'].append(float(sum((F.normalize(fx[k].float(),dim=1,eps=1e-6)-F.normalize(fb[k].float(),dim=1,eps=1e-6)).square().sum(1).mean() for k in (8,15,22))/3))
        holes=(~data['pixel_mask'][start:start+4,:,6:313]).cuda().float()
        values['hole'].append(masked(luma(x),luma(b),holes));values['light_base'].append(masked(x,b,light_mask(b)));values['light_teacher'].append(masked(x,t,light_mask(t)))
    average=lambda k:sum(values[k])/len(values[k])
    return dict(vgg_content_vs_reality=average('content'),luma_hole_l1_vs_reality=average('hole'),signal_light_l1_vs_reality=average('light_base'),
        signal_light_l1_vs_teacher=average('light_teacher'),**temporal(images[:,:,6:313],base[:,:,6:313]))


def four_panel_media(out,prefix,val,predictions,labels):
    for scene,identity in enumerate(val.ids):
        frames=[];ego=[]
        for index in range(68):
            rgb=[p[scene][index] for p in predictions]
            frames.append(grid([rgb_image(x) for x in rgb],labels));ego.append(grid([car(x,val.data[scene],index,'reality')[0] for x in rgb],labels))
            if index==43:
                frames[-1].save(out/f'hero_{identity}_{prefix}.png');ego[-1].save(out/f'hero_{identity}_{prefix}_ego.png')
        gif(frames,out/f'unreality_{identity}_{prefix}.gif');gif(ego,out/f'unreality_{identity}_{prefix}_ego.gif')


@torch.no_grad()
def evaluate_v1(model,codec,val,style,criterion,out):
    model.eval();predictions={};benchmarks={}
    for name in ('reality','vangogh','ukiyoe'):
        state=load_file('inputs/v1/'+('vangogh' if name=='reality' else name)+'_lora.safetensors');style.restore(state)
        with style.fused(0. if name=='reality' else .4):
            predictions[name]={s:torch.cat([render(model,codec,val,s,i).cpu() for i in range(68)]) for s in range(2)}
            if name=='vangogh':benchmarks['v1_vangogh_alpha_.4']=compile_benchmark(model,codec,val)
    rows=[dict(scene=identity,variants={name:metrics(images[s],predictions['reality'][s],val.data[s],criterion) for name,images in predictions.items()}) for s,identity in enumerate(val.ids)]
    receipts={name:dict(sha256=hashlib.sha256(Path('inputs/v1/'+name+'_lora.safetensors').read_bytes()).hexdigest(),bytes=Path('inputs/v1/'+name+'_lora.safetensors').stat().st_size) for name in ('vangogh','ukiyoe')}
    atomic_json(out/'v1_alpha04_evaluation.json',dict(scenes=rows,v1_adapters=receipts,baseline='Same-host saved v1 adapters, alpha.4; zero training'))
    atomic_json(out/'latency_benchmark.json',dict(gpu=torch.cuda.get_device_name(0),variants=benchmarks,scope='Warmed merged one-pass encode/refine/decode, excludes reference prep, depth, IO and merge; gatePSNR>=40,L1<=.01'))
    four_panel_media(out,'v1_alpha04_4panel',val,[predictions[k] for k in ('reality','vangogh','ukiyoe')]+[{s:val.data[s]['truth'].float()/255 for s in range(2)}],['Reality','Van Gogh v1 a=.4','Ukiyo-e v1 a=.4','Generated teacher'])
    return predictions


@torch.no_grad()
def evaluate_v2(model,codec,val,style,states,criterion,baseline,out):
    model.eval();predictions={};benchmark=json.loads((out/'latency_benchmark.json').read_text());benchmark['merge_ms']={}
    for name in ('reality','vangogh','ukiyoe'):
        style.restore(states['vangogh' if name=='reality' else name]);begin=time.perf_counter()
        with style.fused(0. if name=='reality' else 1.):
            torch.cuda.synchronize();benchmark['merge_ms'][name]=(time.perf_counter()-begin)*1000
            benchmark['variants'][name+'_v2']=compile_benchmark(model,codec,val)
        atomic_json(out/'latency_benchmark.json',benchmark)
    for name,state in states.items():
        style.restore(state)
        for alpha in (.4,.7,1.):
            with style.fused(alpha):predictions[name,alpha]={s:torch.cat([render(model,codec,val,s,i).cpu() for i in range(68)]) for s in range(2)}
    rows=[]
    for s,identity in enumerate(val.ids):
        blend=[];comparison=[];variants={}
        for name in states:
            blend.append([baseline['reality'][s][43]]+[predictions[name,a][s][43] for a in (.4,.7,1.)])
            comparison.append([baseline['reality'][s][43],baseline[name][s][43],predictions[name,.7][s][43],predictions[name,1.][s][43]])
            variants[name+'_v1_alpha_.4']=metrics(baseline[name][s],baseline['reality'][s],val.data[s],criterion)
            for alpha in (.4,.7,1.):variants[f'{name}_v2_alpha_{alpha}']=metrics(predictions[name,alpha][s],baseline['reality'][s],val.data[s],criterion)
        sheet(out/f'blend_{identity}.png',blend,list(states),['Reality a=0','v2 a=.4','v2 a=.7','v2 a=1'])
        sheet(out/f'v1_vs_v2_{identity}.png',comparison,list(states),['Reality','v1 a=.4','v2 a=.7','v2 a=1'])
        rows.append(dict(scene=identity,variants=variants))
    atomic_json(out/'evaluation.json',dict(scenes=rows,baselines={name:json.loads(Path(f'inputs/baselines/{name}_temporal.json').read_text()) for name in ('controlnet','sd_turbo','painter_v1')},
        scope='Reality-relative soft diagnostics; teacher light metrics separate; no true novel-view GT or zero-hallucination guarantee'))
    four_panel_media(out,'painter_v2_4panel',val,[baseline['reality'],predictions['vangogh',.7],predictions['vangogh',1.],predictions['ukiyoe',1.]],['Reality','Van Gogh v2 a=.7','Van Gogh v2 a=1','Ukiyo-e v2 a=1'])
    from tools.chase_3dgs.explicit_proof import load_depth
    depth,_=load_depth()
    for name,state in states.items():
        style.restore(state)
        with style.fused(.7):
            for s,identity in enumerate(val.ids):
                front=OrbitFrontend(codec.vae,val.data[s],depth);frames=[];angles=[]
                def orbit(index,yaw):
                    raw,mask,observed,cam,_=front.render(index,yaw)
                    with torch.autocast('cuda',dtype=torch.bfloat16):
                        ref=encode_camera_reference(codec,val.data[s],index,0);z,_=codec.encode(raw);z=model(z,ref,mask,observed);rgb=black(decoded_rgb_for_loss(codec.decode(z)))
                    return car(rgb[0],val.data[s],index,'reality',cam)[0]
                for i in range(68):
                    atomic_json(out/'progress.json',dict(stage='v2_orbit',style=name,scene=identity,frame=i+12));frames.append(orbit(i,25))
                gif(frames,out/f'orbit_{identity}_{name}_v2.gif')
                angles=[orbit(43,yaw) for yaw in (-25,-12,0,12,25)]
                sheet(out/f'orbit_{identity}_{name}_v2_angles.png',[angles],[name+' v2 a=.7'],['-25','-12','0','12','25']);del front
