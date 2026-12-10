"""Experimental frontend subclasses; production OrbitFrontend remains unchanged."""
import time
import numpy as np
import torch
import torch.nn.functional as F
from unrealityview.demo.orbit import OrbitFrontend,ego_pose,past_point_mask,project_past
from unrealityview.demo.ego_car import orbit_camera
from unrealityview.pipeline2.losses import decoded_rgb_for_loss
from unrealityview.explicit3d.preprocess import preprocess_rgb
from unrealityview.explicit3d.project import (
    align_camera_scales,
    align_camera_scales_fast,
    composite_live_first,
    filter_flying_pixels,
    pinhole_close_once,
    project,
    rasterize_batched_history,
    unproject,
)


def graph_connected(count,edges):
    seen={0}
    while True:
        new=seen|{e['b'] for e in edges if e['a'] in seen}|{e['a'] for e in edges if e['b'] in seen}
        if new==seen:return len(seen)==count
        seen=new


class BenchFrontend(OrbitFrontend):
    def __init__(self,tiny,data,depth_model,cameras=(0,1,2,3,4,5),size=392,stride=1):
        super().__init__(tiny,data,depth_model);self.cameras=list(cameras);self.size=size;self.stride=stride;self.graphs=[];self.inputs={}
    @torch.no_grad()
    def prepare(self,index):
        if index in self.history:return
        if self.stride==2 and index%2:
            self.prepare(index-1);self.history[index]=self.history[index-1]
            # Preserve t's world-from-camera poses: reusing its static world
            # cloud and projecting into t+1's target, not reinterpreting depth
            # under t+1's input poses. Moving content is still stale.
            return
        start=time.perf_counter()
        with torch.autocast('cuda',dtype=torch.bfloat16):rgb=decoded_rgb_for_loss(self.tiny.decode(self.data['cameras'][index,self.cameras].cuda()).sample).clamp(0,1).float().permute(0,2,3,1)
        batch=preprocess_rgb(rgb,self.size)
        with torch.autocast('cuda',dtype=torch.float16):raw=self.depth(batch)
        depth=F.interpolate(raw.float()[:,None],(160,256),mode='bilinear',align_corners=True)[:,0]
        if not torch.isfinite(depth).all():raise ValueError('Nonfinite depth candidate')
        k=self.data['camera_intrinsics'][index,self.cameras].cuda().float();poses=self.data['camera_to_world'][index,self.cameras].cuda().float()
        aligned,scales,edges=align_camera_scales(depth,k,poses)
        self.graphs.append(dict(frame=index+12,cameras=self.cameras,edges=edges,connected=graph_connected(len(k),edges),scales=scales.tolist()))
        self.history[index]=(rgb,aligned,k,poses)
        self.inputs[index]=(rgb,batch,depth,k,poses)
        for old in list(self.inputs):
            if old<index-8:del self.inputs[old]
        torch.cuda.synchronize();self.timings.append((time.perf_counter()-start)*1000)


@torch.no_grad()
def coverage(front,index,yaw):
    for j in range(max(0,index-8),index+1):front.prepare(j)
    data=front.data;ego=ego_pose(data['camera_to_world'][index,0].numpy());base=np.linalg.inv(ego)@data['target_to_world'][index].numpy();local=orbit_camera(base,yaw)
    target=torch.as_tensor(ego@local,device='cuda',dtype=torch.float32);k=data['target_intrinsics'][index].cuda().float()
    def color_ids(j):
        rgb,d,ki,pose=front.history[j];colors=torch.tensor([c+1 for c in front.cameras],device=rgb.device,dtype=rgb.dtype)[:,None,None,None].expand_as(rgb)
        return colors,d,ki,pose
    rgb,observed,_=project(*color_ids(index),target,k,(512,320),.12)
    for j in range(index-1,max(-1,index-9),-1):
        past,mask,_=project_past(*color_ids(j),target,k,(512,320),ego,.12);rgb,observed=composite_live_first(rgb,observed,past,mask)
    active=rgb[6:313,:,0];valid=observed[6:313]
    return dict(yaw=yaw,active_pixels=307*512,observed_pixels=int(valid.sum()),
        winning_active_fraction={str(c):float(((active==c+1)&valid).float().mean()) for c in front.cameras},
        note='Exact z-buffer winner provenance across live and causal history; tie/live priority unchanged; pinhole-filled pixels excluded')


class FastOrbitFrontend(OrbitFrontend):
    """Sync-free OrbitFrontend with cached world clouds and batched history splatting."""

    def __init__(
        self,
        tiny,
        data,
        depth_model,
        cameras=(0, 1, 2, 3, 4, 5),
        size=392,
        flying_pixel_max_log_diff=0.12,
        record_graphs=False,
    ):
        super().__init__(tiny, data, depth_model)
        self.cameras = list(cameras)
        self.size = size
        self.flying_pixel_max_log_diff = flying_pixel_max_log_diff
        self.record_graphs = record_graphs
        self.graphs = []
        self.world_cache = {}
        self.inputs = {}
        params = list(tiny.parameters())
        self.device = params[0].device if params else torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self._tiny_dtype = params[0].dtype if params else torch.float32
        self._cams_all = data['cameras'][:, self.cameras].to(self.device)
        self._k_all = data['camera_intrinsics'][:, self.cameras].to(self.device, dtype=torch.float32)
        self._poses_all = data['camera_to_world'][:, self.cameras].to(self.device, dtype=torch.float32)
        self._target_k_all = data['target_intrinsics'].to(self.device, dtype=torch.float32)
        self._front_cpu = data['camera_to_world'][:, 0].detach().cpu().numpy()
        self._target_w2c_cpu = data['target_to_world'].detach().cpu().numpy()

    @torch.no_grad()
    def prepare(self, index):
        if index in self.world_cache:
            return
        cams = self._cams_all[index]
        if self.device.type == 'cuda':
            with torch.autocast('cuda', dtype=torch.bfloat16):
                rgb = decoded_rgb_for_loss(self.tiny.decode(cams).sample).clamp(0, 1).float().permute(0, 2, 3, 1)
            batch = preprocess_rgb(rgb, self.size)
            with torch.autocast('cuda', dtype=torch.float16):
                raw = self.depth(batch)
        else:
            rgb = decoded_rgb_for_loss(self.tiny.decode(cams.to(self._tiny_dtype)).sample).clamp(0, 1).float().permute(0, 2, 3, 1)
            batch = preprocess_rgb(rgb, self.size)
            raw = self.depth(batch)
        depth = F.interpolate(raw.float()[:, None], (160, 256), mode='bilinear', align_corners=True)[:, 0]
        if not torch.isfinite(depth).all():
            raise ValueError('Nonfinite metric depth')
        k = self._k_all[index]
        poses = self._poses_all[index]
        aligned, scales, edges = align_camera_scales_fast(depth, k, poses, record_edges=self.record_graphs)
        if self.record_graphs and edges is not None:
            self.graphs.append(
                dict(
                    frame=index + 12,
                    cameras=self.cameras,
                    edges=edges,
                    connected=graph_connected(len(k), edges),
                    scales=scales.tolist(),
                )
            )
        valid = torch.isfinite(aligned) & (aligned > 0.05) & (aligned < 120.0)
        if self.flying_pixel_max_log_diff is not None:
            valid = valid & filter_flying_pixels(aligned, self.flying_pixel_max_log_diff)
        world = unproject(torch.where(valid, aligned, torch.zeros_like(aligned)), k, poses)
        self.world_cache[index] = (rgb.reshape(-1, 3), world.reshape(-1, 3), valid.reshape(-1))
        self.history[index] = (rgb, aligned, k, poses)
        self.inputs[index] = (rgb, batch, depth, k, poses)
        for old in list(self.inputs):
            if old < index - 8:
                del self.inputs[old]

    @torch.no_grad()
    def render(self, index, yaw, history=True, flying_pixel_max_log_diff=0.12):
        if flying_pixel_max_log_diff != self.flying_pixel_max_log_diff:
            raise ValueError('FastOrbitFrontend requires fixed flying_pixel_max_log_diff matching prepare()')
        for j in range(max(0, index - 8) if history else index, index + 1):
            self.prepare(j)
        indices = [index] + (list(range(index - 1, max(-1, index - 9), -1)) if history else [])
        colors_seq = torch.stack([self.world_cache[j][0] for j in indices], dim=0)
        points_seq = torch.stack([self.world_cache[j][1] for j in indices], dim=0)
        valid_seq = torch.stack([self.world_cache[j][2] for j in indices], dim=0).clone()
        ego = ego_pose(self._front_cpu[index])
        base = np.linalg.inv(ego) @ self._target_w2c_cpu[index]
        local = orbit_camera(base, float(yaw))
        if len(indices) > 1:
            valid_seq[1:] &= past_point_mask(points_seq[1:], ego)
        target = torch.as_tensor(ego @ local, device=self.device, dtype=torch.float32)
        k = self._target_k_all[index]
        rough, observed, depth = rasterize_batched_history(points_seq, colors_seq, valid_seq, target, k, (512, 320))
        rough, mask, _ = pinhole_close_once(rough, observed)
        rough[:6] = 0
        rough[313:] = 0
        mask[:6] = False
        mask[313:] = False
        observed[:6] = False
        observed[313:] = False
        for old in list(self.world_cache):
            if old < index - 8:
                del self.world_cache[old]
        for old in list(self.history):
            if old < index - 8:
                del self.history[old]
        return (
            rough.permute(2, 0, 1)[None],
            F.avg_pool2d(mask.float()[None, None], 8),
            F.avg_pool2d(observed.float()[None, None], 8),
            np.linalg.inv(local),
            depth,
        )
