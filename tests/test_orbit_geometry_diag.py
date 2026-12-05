import torch
from torch import nn
from unrealityview.demo.stylizer import single_view_attention
from unrealityview.explicit3d.project import filter_flying_pixels
from unrealityview.demo.orbit import select_angle_matched_camera
from unrealityview.pipeline2.difix_refiner import DifixRefiner


def test_flying_filter_rejects_box_and_ramp_boundaries_preserves_flats():
    depth=torch.full((1,20,30),15.);depth[:,6:14,8:18]=2.
    mask=filter_flying_pixels(depth)
    assert mask[:,:4].all() and mask[:,8:12,10:16].all()
    assert not mask[:,5:7,9:17].any()
    ramp=torch.ones(8,18)*15;ramp[:,5:10]=torch.tensor([2.,3.,5.,8.,12.])
    assert not filter_flying_pixels(ramp)[:,5:10].any()
    assert filter_flying_pixels(torch.full((6,10,12),2.)).all()
    bad=depth.clone();bad[:,10,10]=float('nan');assert not filter_flying_pixels(bad)[:,9:12,9:12].any()


def test_optical_axis_selection_including_ties():
    cameras=torch.eye(4).repeat(3,1,1);cameras[:,:3,2]=torch.tensor([[0.,0,1],[.7,0,.7],[-.7,0,.7]])
    target=torch.eye(4);target[:3,2]=torch.tensor([.65,0,.75])
    assert select_angle_matched_camera(cameras,target)[0]==1
    assert select_angle_matched_camera(cameras,torch.eye(4))[0]==0


def test_single_view_uses_one_batch_and_same_mask_delta():
    class UNet(nn.Module):
        def __init__(self):super().__init__();self.conv_in=nn.Conv2d(4,4,1);self.to_q=nn.Linear(4,4);self.batches=[]
        def forward(self,x,t,encoder_hidden_states,return_dict=False):self.batches.append(len(x));return (self.conv_in(x),)
    class Scheduler:
        def set_timesteps(self,**kwargs):self.timesteps=torch.tensor([199])
        def scale_model_input(self,x,t):return x
        def step(self,eps,t,z,**kwargs):return (z-eps*.1,)
    unet=UNet();model=DifixRefiner(unet,Scheduler(),torch.zeros(1,5,4),rank=2,alpha=2)
    model.mask_embed.weight.data.fill_(.01);rough=torch.rand(1,4,8,8);mask=torch.ones(1,1,8,8)
    paired=model(rough,rough,mask,mask);single=model.forward_single_view(rough,mask,mask)
    torch.testing.assert_close(paired,single);assert unet.batches==[2,1]
    assert model.current_masks is None and model._view_count==2
