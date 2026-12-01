import json,math,hashlib
from pathlib import Path
from types import SimpleNamespace
import pytest
import torch
from diffusers import LCMScheduler,PixArtTransformer2DModel
from unrealityview.pipeline2.hybrid_model_v2 import scheduler_constants,noisy_input,clean_estimate,PolishingPixArt
from scripts.train_hybrid_flying import learning_rate


def constants():return scheduler_constants(LCMScheduler.from_config(json.loads(Path('configs/hybrid_p25_scheduler_reference.json').read_text())))


def test_real_scheduler_constants_noise_and_epsilon_clean_conversion():
    c=constants();assert c['alpha_bar']==pytest.approx(.6563470363616943)
    s=LCMScheduler(prediction_type='v_prediction')
    with pytest.raises(ValueError,match='epsilon'):scheduler_constants(s)
    rough=torch.randn(1,4,40,64);eps=torch.randn_like(rough);mask=torch.ones(1,1,40,64)
    z=noisy_input(rough,mask,eps,c['a'],c['b'])
    torch.testing.assert_close(clean_estimate(z,eps,c['a'],c['b']),rough,atol=1e-6,rtol=1e-6)
    torch.testing.assert_close(clean_estimate(z,z/c['b'],c['a'],c['b']),torch.zeros_like(rough),atol=1e-6,rtol=0)
    mask[:,:,20:30,20:40]=0;z=noisy_input(rough,mask,eps,c['a'],c['b']);altered=rough.clone();altered[:,:,20:30,20:40]+=999
    torch.testing.assert_close(z,noisy_input(altered,mask,eps,c['a'],c['b']),atol=0,rtol=0)
    torch.testing.assert_close(z[:,:,20:30,20:40],eps[:,:,20:30,20:40])


def test_real_tiny_v2_conditioning_noise_does_not_touch_main_input_gradients_and_fusion():
    torch.set_num_threads(2);torch.manual_seed(17)
    base=PixArtTransformer2DModel(num_attention_heads=6,attention_head_dim=8,num_layers=2,cross_attention_dim=48,caption_channels=48,sample_size=128,in_channels=4,out_channels=8,patch_size=2,norm_type='ada_norm_single',use_additional_conditions=True)
    model=PolishingPixArt(base,constants());assert not hasattr(model,'res_head')
    assert model.cond_embed.weight.count_nonzero()==0 and model.role_emb.weight.count_nonzero()==0
    assert base.transformer_blocks[0].attn1.to_q.lora_b.shape[-1]==32
    rough=torch.randn(1,4,40,64);mask=torch.ones(1,1,40,64);mask[:,:,25:35,30:40]=0
    args=(rough,mask,mask.clone(),torch.randn_like(rough),torch.randn(1,6,4,20,32),torch.randn(1,6,160,6),torch.randn(1,640,6))
    inputs=[];conditions=[];times=[]
    hooks=[base.pos_embed.register_forward_pre_hook(lambda m,a:inputs.append(a[0].detach().clone())),model.cond_embed.register_forward_pre_hook(lambda m,a:conditions.append(a[0].detach().clone())),base.adaln_single.register_forward_pre_hook(lambda m,a:times.append(a[0].detach().clone()))]
    model.eval();perturb=torch.randn_like(rough)
    with torch.no_grad():
        a=model(*args);b=model(*args,input_perturbation=perturb)
    torch.testing.assert_close(a,b,atol=0,rtol=0)
    torch.testing.assert_close(inputs[0],inputs[2],atol=0,rtol=0)
    torch.testing.assert_close(conditions[0][:,:4],rough*mask)
    torch.testing.assert_close(conditions[1][:,:4],(rough+perturb)*mask)
    assert all(t.eq(200).all() for t in times)
    for hook in hooks:hook.remove()
    model.train();model(*args).square().mean().backward()
    assert model.cond_embed.weight.grad.abs().sum()>0
    for block in base.transformer_blocks:
        for name in ('attn1.to_q','attn1.to_k','attn1.to_v','attn1.to_out.0','ff.net.0.proj','ff.net.2'):
            assert block.get_submodule(name).lora_b.grad.abs().sum()>0
    assert base.pos_embed.proj.weight.grad is None
    with torch.no_grad():
        for block in base.transformer_blocks:block.attn1.to_q.lora_b.normal_(std=.001)
        model.eval();before=model(*args);after=model.fuse_lora()(*args)
    torch.testing.assert_close(before,after,atol=5e-5,rtol=5e-5)


def test_v2_warmup_cosine_floor_and_v1_schedule_preserved():
    assert learning_rate(1,3000,2e-4,1e-5)==pytest.approx(2e-4/150)
    assert learning_rate(150,3000,2e-4,1e-5)==pytest.approx(2e-4)
    assert learning_rate(3000,3000,2e-4,1e-5)==pytest.approx(1e-5)
    assert min(learning_rate(s,3000,2e-4,1e-5) for s in range(150,3001))>=1e-5
    for step in (1,149,150,151,1000,2000):
        old=1e-4*(step/150 if step<=150 else .5*(1+math.cos(math.pi*(step-150)/1850)))
        assert learning_rate(step,2000,1e-4)==pytest.approx(old)


def test_v2_publishing_preserves_frozen_v1_and_does_not_copy_weights(tmp_path,monkeypatch):
    from tools.hybrid_p25_v2_report import publish_v2,verify_v1
    repo=tmp_path/'repo';old=repo/'docs/results/pandaset-hybrid-p25-flying-512/README.md';old.parent.mkdir(parents=True);old.write_text('immutable v1')
    hashes={str(old.relative_to(repo)):hashlib.sha256(old.read_bytes()).hexdigest()}
    result=tmp_path/'return';result.mkdir();(result/'step0_sanity.json').write_text(json.dumps(dict(passed=False,step0_val_psnr=14.)))
    (result/'best_val_ema.safetensors').write_bytes(b'PRIVATEWEIGHTS')
    monkeypatch.setattr('tools.hybrid_p25_v2_report.subprocess.check_output',lambda *a,**k:'main\n')
    monkeypatch.setattr('tools.hybrid_p25_v2_report.subprocess.run',lambda *a,**k:SimpleNamespace(returncode=0))
    publish_v2(repo,result,dict(baseline_files=hashes,classification='WORKLOAD_FAILED'),dict(complete=False))
    assert old.read_text()=='immutable v1'
    assert not list((repo/'docs/results/pandaset-hybrid-p25-flying-512-v2').glob('*.safetensors'))
    old.write_text('unexpected modification')
    with pytest.raises(ValueError,match='baseline changed'):verify_v1(repo,hashes)
