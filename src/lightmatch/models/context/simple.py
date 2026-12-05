import torch
from torch import nn
from lightmatch.geometry import safe_softmax

class CrossContext(nn.Module):
    def __init__(self,cin,dim,layers):
        super().__init__()
        if layers!=1: raise ValueError('v0 fixes one cross-context layer')
        self.project=nn.Linear(cin,dim); self.position=nn.Linear(2,dim)
        self.q=nn.Linear(dim,dim); self.k=nn.Linear(dim,dim); self.v=nn.Linear(dim,dim)
        self.norm=nn.LayerNorm(dim); self.ff=nn.Sequential(nn.Linear(dim,dim*2),nn.GELU(),nn.Linear(dim*2,dim))
        self.outnorm=nn.LayerNorm(dim)
    def prepare(self,f):
        xy=f['coarse_xy']; h,w=f['metadata']['input_hw']
        return self.project(f['coarse'].flatten(2).transpose(1,2)[0])+self.position(xy/xy.new_tensor([max(w-1,1),max(h-1,1)]))
    def interact(self,a,b,valid_a,valid_b):
        score=self.q(a)@self.k(b).T/a.shape[-1]**.5
        p=safe_softmax(score,valid_a[:,None]&valid_b[None,:])
        z=self.norm(a+p@self.v(b));return self.outnorm(z+self.ff(z))*valid_a[:,None]
    def forward(self,f0,f1):
        a,b=self.prepare(f0),self.prepare(f1)
        return self.interact(a,b,f0['coarse_valid'],f1['coarse_valid']),self.interact(b,a,f1['coarse_valid'],f0['coarse_valid'])
