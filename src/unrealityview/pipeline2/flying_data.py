"""Only the twelve explicitly selected, checksum-verified flying caches."""
import json
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from unrealityview.data.flying_cache import load_scene,decode_images,unpack_mask,CAMERAS
from unrealityview.data.real_world import CV_TO_FLU
from unrealityview.geometry import plucker_rays


def ego_local_rays(cameras,target,camera_k,target_k):
    cameras=cameras.double();target=target.double();front=cameras[:,0]
    ego=torch.eye(4,dtype=torch.float64).expand(len(front),4,4).clone()
    ego[:,:3,:3]=front[:,:3,:3]@torch.as_tensor(CV_TO_FLU,dtype=torch.float64).T
    ego[:,:3,3]=front[:,:3,3];inverse=torch.linalg.inv(ego)
    cam=inverse[:,None]@cameras;tgt=inverse@target
    return (plucker_rays(camera_k.double(),cam,10,16,image_size=(160,256)).float(),
            plucker_rays(target_k.double(),tgt,20,32,image_size=(320,512)).float())


def active_rows(metadata):
    g=metadata['resize_geometry']['512'];top=int(g['top']);height=int(g['resized_size'][1])
    if (top,top+height)!=(6,313):raise ValueError('Unexpected active content rows')
    return top,top+height


def augment_masks(mask,observed,probability=.30):
    m=mask.clone();obs=observed.clone();b,_,h,w=m.shape
    for i in range(b):
        if torch.rand((),device=m.device)>=probability:continue
        bh=int(torch.randint(4,13,(),device=m.device));bw=int(torch.randint(6,21,(),device=m.device))
        if torch.rand((),device=m.device)<.5:y=h-bh;x=(w-bw)//2
        else:y=int(torch.randint(h-bh+1,(),device=m.device));x=int(torch.randint(w-bw+1,(),device=m.device))
        m[i,:,y:y+bh,x:x+bw]=0;obs[i,:,y:y+bh,x:x+bw]=0
    return m,obs


class FlyingScenes:
    def __init__(self,root,selection,split):
        if split not in ('train','val'):raise ValueError('Reserved split forbidden')
        self.ids=[];self.data=[];self.receipts=[];self.directories=[]
        for chunk in selection['chunks']:
            for entry in chunk['scenes']:
                if entry['split']!=split:continue
                path=Path(root)/entry['sequence'];t,meta,q,receipt=load_scene(path,recipe_hash=None,verify_rgb=True)
                if (meta['sequence'],meta['split'])!=(entry['sequence'],split) or meta['camera_names']!=CAMERAS or not q['passed']:raise ValueError('Unapproved cache identity/quality')
                active_rows(meta)
                cr,tr=ego_local_rays(t['camera_to_world'],t['target_to_world'],t['camera_intrinsics'],t['target_intrinsics_512'])
                def rgb(role):return torch.from_numpy(np.stack([np.array(im,copy=True) for im in decode_images(t,role+'_rgb_512')])).permute(0,3,1,2).contiguous()
                m=unpack_mask(t['M_512_packed'],512)[:,None];obs=unpack_mask(t['observed_M_512_packed'],512)[:,None]
                self.data.append(dict(camera_to_world=t['camera_to_world'],target_to_world=t['target_to_world'],camera_intrinsics=t['camera_intrinsics'],target_intrinsics=t['target_intrinsics_512'],rough=t['rough_latents_512'],target=t['target_latents_512'],cameras=t['camera_latents'],camera_rays=cr,target_rays=tr,mask=F.avg_pool2d(m.float(),8).half(),observed=F.avg_pool2d(obs.float(),8).half(),pixel_mask=m,pixel_observed=obs,truth=rgb('target'),rough_rgb=rgb('rough')))
                self.ids.append(entry['sequence']);self.directories.append(path);self.receipts.append(receipt)
        if len(self.ids)!=(10 if split=='train' else 2) or len(set(self.ids))!=len(self.ids):raise ValueError('Frozen scene count/identity mismatch')

    def batch(self,pairs,device):
        keys=('rough','target','cameras','camera_rays','target_rays','mask','observed','truth','rough_rgb','pixel_mask','pixel_observed')
        out={k:torch.stack([self.data[s][k][frame] for s,frame in pairs]).to(device,non_blocking=True) for k in keys}
        for k in out:
            if k not in ('pixel_mask','pixel_observed'):out[k]=out[k].float()
        out['truth']/=255;out['rough_rgb']/=255
        return out

    def front_preview(self,scene,frame):
        from PIL import Image
        index=[12,35,55,75].index(frame)
        with Image.open(self.directories[scene]/'inspection.png') as im:
            preview=im.crop((0,index*220+28,320,index*220+220)).resize((512,307),Image.Resampling.LANCZOS)
        result=Image.new('RGB',(512,320));result.paste(preview,(0,6));return result
