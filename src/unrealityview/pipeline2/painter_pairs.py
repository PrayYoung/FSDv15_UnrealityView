"""Consecutive micro-batches with shared pairwise hole/dropout draws."""
import random
import torch


def consecutive_pairs(scenes=10,frames=68):
    result=[]
    for _ in range(2):
        scene=random.randrange(scenes);index=random.randrange(frames-1)
        result.extend(((scene,index),(scene,index+1)))
    return result


def augment_pairs(batch,hole_probability=.30,reference_dropout=.15):
    if len(batch['rough_rgb'])!=4:raise ValueError('Exactly two pairs required')
    for key in ('rough_rgb','mask','observed','reference_z'):batch[key]=batch[key].clone()
    h,w=batch['mask'].shape[-2:];draws=[]
    for start in (0,2):
        box=None
        if random.random()<hole_probability:
            bh=random.randint(4,12);bw=random.randint(6,20)
            y,x=(h-bh,(w-bw)//2) if random.random()<.5 else (random.randint(0,h-bh),random.randint(0,w-bw))
            batch['rough_rgb'][start:start+2,:,y*8:(y+bh)*8,x*8:(x+bw)*8]=0
            for key in ('mask','observed'):batch[key][start:start+2,:,y:y+bh,x:x+bw]=0
            box=[y,x,bh,bw]
        drop=random.random()<reference_dropout
        if drop:batch['reference_z'][start:start+2]=0
        draws.append(dict(pair_start=start,hole_box=box,reference_dropped=drop))
    return batch,draws
