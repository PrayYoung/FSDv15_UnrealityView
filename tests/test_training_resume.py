import json,random
import numpy as np
import pytest
import torch
from safetensors.torch import save_file
from unrealityview.runtime.training_recovery import save_recovery,restore_recovery


class Model(torch.nn.Module):
    def __init__(self):
        super().__init__();self.linear=torch.nn.Linear(4,3);self.dropout=torch.nn.Dropout(.3)
    def adapter_state(self):return {n:p.detach().clone() for n,p in self.named_parameters()}
    @torch.no_grad()
    def restore_adapter(self,state):
        for name,param in self.named_parameters():param.copy_(state[name])
    def forward(self,x):return self.dropout(self.linear(x))


def fixture_checkpoint(root):
    random.seed(13);np.random.seed(13);torch.manual_seed(13)
    model=Model();opt=torch.optim.AdamW(model.parameters(),lr=.001);ema=model.adapter_state()
    def update(m,o,e):
        o.zero_grad();x=torch.randn(5,4)*(random.random()+float(np.random.rand()));loss=m(x).square().mean();loss.backward();o.step()
        with torch.no_grad():
            for n,p in m.named_parameters():e[n].lerp_(p,.008)
        return float(loss)
    for _ in range(4):update(model,opt,ema)
    config={'steps':10,'validation_every':2};curve=[{'step':s,'val_vgg':1/(s+1),'val_psnr':20.} for s in (0,2,4)]
    (root/'best_checkpoint.json').write_text(json.dumps({'step':4,'val_vgg':.2}))
    save_file(model.adapter_state(),str(root/'best_val_ema.safetensors'),metadata={'step':'4'})
    save_recovery(root,model,opt,ema,4,.2,curve,[],'taesd',config)
    return model,opt,ema,config,update


def test_restored_weights_optimizer_ema_and_rng_match_uninterrupted_training(tmp_path):
    model,opt,ema,config,update=fixture_checkpoint(tmp_path)
    expected_losses=[update(model,opt,ema) for _ in range(4)]
    restored_model=Model();restored_opt=torch.optim.AdamW(restored_model.parameters(),lr=.001)
    state=restore_recovery(tmp_path,restored_model,restored_opt,config,'taesd')
    resumed_losses=[update(restored_model,restored_opt,state['ema']) for _ in range(4)]
    assert resumed_losses==expected_losses and state['step']==4
    for n,p in model.named_parameters():
        torch.testing.assert_close(dict(restored_model.named_parameters())[n],p,atol=0,rtol=0)
        torch.testing.assert_close(state['ema'][n],ema[n],atol=0,rtol=0)
    for p,q in zip(model.parameters(),restored_model.parameters()):
        for key in ('step','exp_avg','exp_avg_sq'):torch.testing.assert_close(opt.state[p][key],restored_opt.state[q][key],atol=0,rtol=0)


def test_restore_rejects_recipe_or_codec_changes_before_loading(tmp_path):
    model,opt,ema,config,_=fixture_checkpoint(tmp_path);before=model.adapter_state()
    with pytest.raises(ValueError,match='recipe/codec'):restore_recovery(tmp_path,model,opt,{**config,'steps':20},'taesd')
    with pytest.raises(ValueError,match='recipe/codec'):restore_recovery(tmp_path,model,opt,config,'native_vae')
    for n,p in model.named_parameters():torch.testing.assert_close(p,before[n],atol=0,rtol=0)
