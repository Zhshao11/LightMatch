import torch
from torch import nn
from lightmatch.geometry import sample_map,supported,safe_softmax

class LocalRefiner(nn.Module):
    def __init__(self,cin,cfg):
        super().__init__();self.cfg=cfg
        w=cfg['window']
        if w<3 or w%2!=1: raise ValueError('Odd local window required')
        y,x=torch.meshgrid(torch.arange(w)-w//2,torch.arange(w)-w//2,indexing='ij')
        self.register_buffer('offsets',torch.stack((x,y),-1).float()*2)
        self.enhance=nn.Sequential(nn.Conv2d(cin,cfg['dim'],3,padding=1),nn.GELU(),nn.Conv2d(cfg['dim'],cfg['dim'],3,padding=1),nn.GELU())
        self.last_enhanced_shape=None
    def sample(self,feat,xy,*,batch_indices=None):
        positions=xy[:,None,None,:]+self.offsets
        patches=sample_map(feat,positions,stride=2,batch_indices=batch_indices).permute(0,3,1,2).contiguous()
        return patches,positions
    def enhance_windows(self,p0,p1):
        self.last_enhanced_shape=list(torch.cat([p0,p1]).shape)
        return self.enhance(p0),self.enhance(p1)
    def readout(self,e0,e1,pos0,pos1,mask0,mask1):
        w=self.cfg['window'];mid=w//2
        query=e0[:,:,mid,mid]
        logits=torch.einsum('kc,kchw->khw',query,e1)/(e0.shape[1]**.5*self.cfg['temperature'])
        allowed=supported(mask1,pos1)&supported(mask0,pos0[:,mid,mid])[:,None,None]
        prob=safe_softmax(logits.flatten(1),allowed.flatten(1))
        target=(prob[...,None]*pos1.flatten(1,2)).sum(1)
        source=pos0[:,mid,mid]
        valid=allowed.flatten(1).any(1)&supported(mask0,source)&supported(mask1,target)
        return dict(source_input=source,target_input=target,local_probability=prob,local_logits=logits.flatten(1),local_allowed=allowed.flatten(1),local_positions=pos1.flatten(1,2),valid=valid,local_score=prob.max(-1).values)
    def forward(self,feat0,feat1,xy0,xy1,mask0,mask1):
        if not len(xy0):
            self.last_enhanced_shape=[0,feat0.shape[1],self.cfg['window'],self.cfg['window']]
            return dict(source_input=xy0,target_input=xy1,valid=torch.empty(0,dtype=torch.bool,device=xy0.device),local_score=xy0.new_empty(0))
        p0,pos0=self.sample(feat0,xy0);p1,pos1=self.sample(feat1,xy1)
        e0,e1=self.enhance_windows(p0,p1)
        return self.readout(e0,e1,pos0,pos1,mask0,mask1)
