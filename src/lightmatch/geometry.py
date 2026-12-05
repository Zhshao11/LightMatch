from dataclasses import dataclass
import torch
import torch.nn.functional as F

@dataclass(frozen=True)
class Frame:
    """Explicit original -> input pixel-center affine; resize must include its offset."""
    original_hw: tuple
    original_to_input: torch.Tensor
    def __post_init__(self):
        p=self.original_to_input
        if p.shape != (3,3) or not torch.isfinite(p).all() or not torch.allclose(p[2],p.new_tensor([0,0,1])) or torch.linalg.det(p[:2,:2]).abs()<1e-10:
            raise ValueError('Invalid coordinate frame')
    def restore(self,xy): return transform(xy,torch.linalg.inv(self.original_to_input).to(xy))
    def project(self,xy): return transform(xy,self.original_to_input.to(xy))

def transform(xy,matrix):
    return xy @ matrix[:2,:2].T + matrix[:2,2]

def grid(hw,stride,device):
    y,x=torch.meshgrid(torch.arange(hw[0],device=device),torch.arange(hw[1],device=device),indexing='ij')
    return torch.stack((x,y),-1).reshape(-1,2).float()*stride

def sample_map(value,xy,stride=1):
    # Deterministic bilinear gather, zero outside; feature centers = stride*[x,y].
    # Avoids CUDA grid_sample backward, which has no deterministic implementation.
    if value.shape[0]!=1:raise ValueError('Sampling is pairwise batch=1')
    shape=xy.shape[:-1];h,w=value.shape[-2:];coords=xy.reshape(-1,2)/stride
    lo=coords.floor().long();fraction=coords-lo.to(coords);flat=value[0].flatten(1)
    result=value.new_zeros((coords.shape[0],value.shape[1]))
    for dx,dy in ((0,0),(1,0),(0,1),(1,1)):
        xx=lo[:,0]+dx;yy=lo[:,1]+dy
        valid=(xx>=0)&(xx<w)&(yy>=0)&(yy<h)
        index=(yy.clamp(0,h-1)*w+xx.clamp(0,w-1)).expand(value.shape[1],-1)
        sampled=torch.gather(flat,1,index).T
        weight=(fraction[:,0] if dx else 1-fraction[:,0])*(fraction[:,1] if dy else 1-fraction[:,1])
        result=result+sampled*(weight*valid)[:,None]
    return result.reshape(*shape,value.shape[1])

def supported(mask,xy):
    h,w=mask.shape[-2:]
    inside=((xy>=0)&(xy<=xy.new_tensor([w-1,h-1]))).all(-1)
    return inside & (sample_map(mask.float().reshape(1,1,h,w),xy)[...,0]>.999)

def safe_softmax(logits,valid,dim=-1):
    x=logits.masked_fill(~valid,-1e4)
    p=torch.softmax(x,dim)*valid
    return p/p.sum(dim,keepdim=True).clamp_min(1e-12)
