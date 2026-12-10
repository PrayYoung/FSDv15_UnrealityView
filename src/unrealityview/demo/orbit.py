"""Camera-latent proxy -> pinned metric depth -> causal9timestamp orbit splats."""
import math,time
import numpy as np
import torch
import torch.nn.functional as F
from unrealityview.data.real_world import CV_TO_FLU
from unrealityview.explicit3d.preprocess import preprocess_rgb
from unrealityview.explicit3d.project import project,unproject,rasterize,filter_flying_pixels,align_camera_scales,composite_live_first,pinhole_close_once
from unrealityview.pipeline2.losses import decoded_rgb_for_loss
from unrealityview.demo.ego_car import orbit_camera


def ego_pose(front):
    result=np.asarray(front,dtype=np.float64).copy();result[:3,:3]=result[:3,:3]@CV_TO_FLU.T;return result


def orbit_yaws(count=68):return np.interp(np.arange(count),[0,17,50,count-1],[0,-25,25,0])


def past_point_mask(world,ego):
    """Heuristic history eligibility in current ego FLU; live points bypass it.

    Distant moving objects and depth errors are not detected by this spatial rule.
    """
    ego=torch.as_tensor(ego,device=world.device,dtype=world.dtype)
    local=(world-ego[:3,3])@ego[:3,:3]
    return torch.isfinite(local).all(-1)&((local[...,2]<-1.15)|(torch.linalg.vector_norm(local[...,:2],dim=-1)>18.0))


def project_past(rgb,depth,intrinsics,camera_to_world,target_pose,target_k,size,current_ego,flying_pixel_max_log_diff=None):
    valid=torch.isfinite(depth)&(depth>.05)&(depth<120)
    if flying_pixel_max_log_diff is not None:valid&=filter_flying_pixels(depth,flying_pixel_max_log_diff)
    world=unproject(torch.where(valid,depth,torch.zeros_like(depth)),intrinsics,camera_to_world)
    return rasterize(world,rgb,target_pose,target_k,size,valid&past_point_mask(world,current_ego))


def select_angle_matched_camera(camera_to_world,target_to_world):
    axes=camera_to_world[:,:3,2];target=target_to_world[:3,2]
    scores=(axes*target).sum(-1)/(torch.linalg.vector_norm(axes,dim=-1)*torch.linalg.vector_norm(target)).clamp_min(1e-8)
    return int(scores.argmax()),scores


@torch.no_grad()
def encode_camera_reference(codec,data,index,camera):
    p=next(codec.vae.parameters());latent=data['cameras'][index,camera][None].to(device=p.device,dtype=p.dtype)
    rgb=decoded_rgb_for_loss(codec.decode(latent)).clamp(0,1)
    resized=F.interpolate(rgb.float(),size=(307,512),mode='bilinear',align_corners=False)
    return codec.encode(F.pad(resized,(0,0,6,7)))[0]


class OrbitFrontend:
    def __init__(self,tiny,data,depth_model):self.tiny=tiny;self.data=data;self.depth=depth_model;self.history={};self.timings=[]
    @torch.no_grad()
    def prepare(self,index):
        if index in self.history:return
        started=time.perf_counter()
        with torch.autocast('cuda',dtype=torch.bfloat16):rgb=decoded_rgb_for_loss(self.tiny.decode(self.data['cameras'][index].cuda()).sample).clamp(0,1).float().permute(0,2,3,1)
        batch=preprocess_rgb(rgb,392)
        with torch.autocast('cuda',dtype=torch.float16):depth=self.depth(batch)
        depth=F.interpolate(depth.float()[:,None],(160,256),mode='bilinear',align_corners=True)[:,0]
        if not torch.isfinite(depth).all():raise ValueError('Nonfinite metric depth')
        k=self.data['camera_intrinsics'][index].cuda().float();poses=self.data['camera_to_world'][index].cuda().float();aligned,_,_=align_camera_scales(depth,k,poses)
        self.history[index]=(rgb,aligned,k,poses);torch.cuda.synchronize();self.timings.append((time.perf_counter()-started)*1000)
    @torch.no_grad()
    def render(self,index,yaw,history=True,flying_pixel_max_log_diff=.12):
        for j in range(max(0,index-8) if history else index,index+1):self.prepare(j)
        front=self.data['camera_to_world'][index,0].numpy();ego=ego_pose(front);base=np.linalg.inv(ego)@self.data['target_to_world'][index].numpy();local=orbit_camera(base,float(yaw));target=torch.as_tensor(ego@local,device='cuda',dtype=torch.float32);k=self.data['target_intrinsics'][index].cuda().float()
        rough,observed,depth=project(*self.history[index],target,k,(512,320),flying_pixel_max_log_diff)
        for j in (range(index-1,max(-1,index-9),-1) if history else ()):
            past,m,_=project_past(*self.history[j],target,k,(512,320),ego,flying_pixel_max_log_diff);rough,observed=composite_live_first(rough,observed,past,m)
        rough,mask,_=pinhole_close_once(rough,observed)
        rough[:6]=0;rough[313:]=0;mask[:6]=False;mask[313:]=False;observed[:6]=False;observed[313:]=False
        for old in list(self.history):
            if old<index-8:del self.history[old]
        return rough.permute(2,0,1)[None],F.avg_pool2d(mask.float()[None,None],8),F.avg_pool2d(observed.float()[None,None],8),np.linalg.inv(local),depth
