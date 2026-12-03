import torch
from unrealityview.demo.orbit import past_point_mask
from unrealityview.explicit3d.project import rasterize,composite_live_first


def test_history_rejects_near_elevated_obstacle_but_keeps_road_and_far_wall():
    # World is expressed through a translated/rotated current ego, not origin-only.
    ego=torch.eye(4);ego[:3,:3]=torch.tensor([[0.,-1,0],[1,0,0],[0,0,1]]);ego[:3,3]=torch.tensor([100.,200.,5.])
    local=torch.tensor([[5.,1.,0.],[6.,0.,-1.60],[20.,2.,1.],[18.,0.,0.],[5.,1.,-1.14]])
    world=local@ego[:3,:3].T+ego[:3,3]
    assert past_point_mask(world,ego).tolist()==[False,True,True,False,False]
    # Separate pixels make it possible to check actual stamping, not just a mask.
    target=torch.eye(4);target[:3,3]=torch.tensor([0.,0.,-10.]);k=torch.tensor([[5.,0,10],[0,5.,10],[0,0,1.]])
    points=torch.tensor([[0.,0.,0.],[0.,2.,-1.6],[20.,0.,1.]])
    colors=torch.eye(3);past,m,_=rasterize(points,colors,target,k,(32,24),past_point_mask(points,torch.eye(4)))
    current=torch.zeros_like(past);live=torch.zeros_like(m);filled,filled_mask=composite_live_first(current,live,past,m)
    assert filled_mask.sum()==2 and filled[:,:,0].sum()==0
    assert filled[:,:,1].sum()>0 and filled[:,:,2].sum()>0
    # Live near-car pixels bypass history eligibility and are never overwritten.
    all_live,all_mask,_=rasterize(points,colors,target,k,(32,24))
    combined,mask=composite_live_first(all_live,all_mask,past,m)
    assert mask.sum()==3 and torch.equal(combined,all_live)
