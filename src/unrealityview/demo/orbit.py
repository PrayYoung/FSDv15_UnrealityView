"""Camera-latent proxy -> pinned metric depth -> causal9timestamp orbit splats."""
import math,time
import numpy as np
import torch
import torch.nn.functional as F
from unrealityview.data.real_world import CV_TO_FLU
from unrealityview.explicit3d.preprocess import preprocess_rgb
from unrealityview.explicit3d.project import project,align_camera_scales,composite_live_first,pinhole_close_once
from unrealityview.pipeline2.losses import decoded_rgb_for_loss
from unrealityview.demo.ego_car import orbit_camera


def ego_pose(front):
    result=np.asarray(front,dtype=np.float64).copy();result[:3,:3]=result[:3,:3]@CV_TO_FLU.T;return result


def orbit_yaws(count=68):return np.interp(np.arange(count),[0,17,50,count-1],[0,-25,25,0])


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
    def render(self,index,yaw):
        for j in range(max(0,index-8),index+1):self.prepare(j)
        front=self.data['camera_to_world'][index,0].numpy();ego=ego_pose(front);base=np.linalg.inv(ego)@self.data['target_to_world'][index].numpy();local=orbit_camera(base,float(yaw));target=torch.as_tensor(ego@local,device='cuda',dtype=torch.float32);k=self.data['target_intrinsics'][index].cuda().float()
        rough,observed,depth=project(*self.history[index],target,k,(512,320))
        for j in range(index-1,max(-1,index-9),-1):
            past,m,_=project(*self.history[j],target,k,(512,320));rough,observed=composite_live_first(rough,observed,past,m)
        rough,mask,_=pinhole_close_once(rough,observed)
        rough[:6]=0;rough[313:]=0;mask[:6]=False;mask[313:]=False;observed[:6]=False;observed[313:]=False
        for old in list(self.history):
            if old<index-8:del self.history[old]
        return rough.permute(2,0,1)[None],F.avg_pool2d(mask.float()[None,None],8),F.avg_pool2d(observed.float()[None,None],8),np.linalg.inv(local),depth
