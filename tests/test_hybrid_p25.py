import inspect
import numpy as np
import pytest
import torch
from unrealityview.pipeline2.flying_data import ego_local_rays,augment_masks,active_rows
from unrealityview.pipeline2.hybrid_model import HybridPixArt,unpatchify
from unrealityview.pipeline2.hybrid_evaluate import region_metrics
from unrealityview.data.real_world import CV_TO_FLU


def geometry():
    poses=torch.eye(4,dtype=torch.float64).repeat(1,6,1,1);poses[:,:,:3,:3]=torch.tensor(CV_TO_FLU);poses[:,:,0,3]=torch.arange(6)
    target=poses[:,0].clone();target[:,0,3]-=5.5;target[:,2,3]+=3
    k=torch.tensor([[200.,0,128],[0,200,80],[0,0,1.]],dtype=torch.float64).repeat(1,6,1,1)
    kt=torch.tensor([[400.,0,256],[0,400,160],[0,0,1.]],dtype=torch.float64)[None]
    return poses,target,k,kt


def test_ego_local_plucker_is_invariant_to_large_common_world_shift_and_rotation():
    p,t,k,kt=geometry();a,b=ego_local_rays(p,t,k,kt)
    g=torch.eye(4,dtype=torch.float64);g[:3,3]=torch.tensor([600000.,4200000.,100.]);g[:2,:2]=torch.tensor([[0.,-1.],[1.,0.]])
    c,d=ego_local_rays(g@p,g@t,k,kt)
    torch.testing.assert_close(a,c,atol=1e-5,rtol=1e-5);torch.testing.assert_close(b,d,atol=1e-5,rtol=1e-5)
    assert a.shape==(1,6,160,6) and b.shape==(1,640,6) and a[...,3:].abs().max()<10


def test_area_masks_augmentation_and_active_rows_are_exact():
    m=torch.ones(8,1,40,64);obs=m.clone();torch.manual_seed(3);aug,o=augment_masks(m,obs,1.)
    assert (aug==0).any() and torch.equal(aug,o) and m.all()
    assert active_rows({'resize_geometry':{'512':{'top':6,'resized_size':[512,307]}}})==(6,313)
    with pytest.raises(ValueError):active_rows({'resize_geometry':{'512':{'top':0,'resized_size':[512,320]}}})
    x=torch.randn(2,4,40,64);patch=x.reshape(2,4,20,2,32,2).permute(0,2,4,3,5,1).reshape(2,640,16)
    torch.testing.assert_close(unpatchify(patch,40,64,4),x)


@pytest.mark.parametrize('additional_conditions',[False,True])
def test_real_tiny_hybrid_skip_anti_cheat_gradients_and_fused_equivalence(additional_conditions):
    from diffusers import PixArtTransformer2DModel
    torch.set_num_threads(2);torch.manual_seed(19)
    heads=3 if additional_conditions else 2;dim=heads*8
    base=PixArtTransformer2DModel(num_attention_heads=heads,attention_head_dim=8,num_layers=2,cross_attention_dim=dim,caption_channels=dim,sample_size=128 if additional_conditions else 32,in_channels=4,out_channels=8,patch_size=2,norm_type='ada_norm_single',use_additional_conditions=additional_conditions)
    model=HybridPixArt(base,rank=2,alpha=4)
    assert 'z_prev' not in inspect.signature(model.forward).parameters
    assert model.cond_embed.weight.count_nonzero()==0 and model.role_emb.weight.count_nonzero()==0
    x=torch.randn(1,4,40,64);m=torch.ones(1,1,40,64);m[:,:,15:25,25:35]=0
    args=[x,m,m.clone(),torch.randn_like(x),torch.randn(1,6,4,20,32),torch.randn(1,6,160,6),torch.randn(1,640,6)]
    model.eval()
    with torch.no_grad():
        out=model(*args);altered=x.clone();altered[:,:,15:25,25:35]+=10000
        torch.testing.assert_close(out,model(altered,*args[1:]),atol=0,rtol=0)
        model.res_head.weight.zero_();model.res_head.bias.zero_()
        torch.testing.assert_close(model(*args),x*m)
        model.res_head.weight.copy_(torch.eye(4).reshape(4,4,1,1)*.1)
    model.train();model(*args).square().mean().backward()
    for block in base.transformer_blocks:
        assert block.attn1.to_q.lora_b.grad.abs().sum()>0
    assert model.cond_embed.weight.grad.abs().sum()>0 and model.res_head.weight.grad.abs().sum()>0
    assert base.pos_embed.proj.weight.grad is None
    with torch.no_grad():
        for block in base.transformer_blocks:block.attn1.to_q.lora_b.normal_(std=.01)
        model.eval();before=model(*args);after=model.fuse_lora()(*args)
        torch.testing.assert_close(before,after,atol=3e-5,rtol=3e-5)


def test_region_metrics_exclude_empty_regions_and_letterbox_padding():
    target=torch.zeros(2,3,320,512);pred=target.clone();pred[:,:,:6]=100
    metric=region_metrics(pred[:,:,6:313],target[:,:,6:313],torch.ones(2,1,307,512,dtype=torch.bool))
    assert metric['l1']==0
    empty=region_metrics(pred,target,torch.zeros(2,1,320,512,dtype=torch.bool));assert empty['psnr_db'] is None


def test_best_ema_return_verifier_accepts_early_peak_and_rejects_wrong_step_or_nan(tmp_path):
    import json
    from safetensors.torch import save_file
    from scripts.seal_return import seal
    from tools.hybrid_p25_pilot import verify_results
    def write(name,value):(tmp_path/name).write_text(json.dumps(value))
    write('parameters.json',dict(shapes={'adapter':[2,2]}))
    write('validation_curve.json',[dict(step=250,val_vgg=.8),dict(step=500,val_vgg=.9)])
    write('best_checkpoint.json',dict(step=250));save_file({'adapter':torch.ones(2,2)},str(tmp_path/'best_val_ema.safetensors'));seal(tmp_path)
    report=verify_results(tmp_path,'WORKLOAD_FAILED');assert report['checkpoint_verified'] and report['best_step']==250 and not report['complete']
    write('best_checkpoint.json',dict(step=500));seal(tmp_path)
    with pytest.raises(ValueError,match='minimum'):verify_results(tmp_path,'WORKLOAD_FAILED')
    write('best_checkpoint.json',dict(step=250));save_file({'adapter':torch.full((2,2),float('nan'))},str(tmp_path/'best_val_ema.safetensors'));seal(tmp_path)
    with pytest.raises(ValueError,match='tensor contract'):verify_results(tmp_path,'WORKLOAD_FAILED')
