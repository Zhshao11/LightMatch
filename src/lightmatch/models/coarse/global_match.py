import torch
from torch import nn
import torch.nn.functional as F

@torch.no_grad()
def select_candidates(confidence,row_prob,col_prob,valid,budget,threshold):
    """Mutual argmax, dustbin rejection; equal scores use lowest flattened pair ID."""
    n,m=confidence.shape
    i=torch.arange(n,device=confidence.device);j=row_prob.argmax(-1)
    bounded=j.clamp_max(m-1)
    keep=(j<m)&(col_prob.argmax(0)[bounded]==i)&valid[i,bounded]&(confidence[i,bounded]>=threshold)
    keep &= (row_prob[i,bounded]>row_prob[:,-1])&(col_prob[i,bounded]>col_prob[-1,bounded])
    i=i[keep];j=j[keep]
    order=torch.argsort(confidence[i,j],descending=True,stable=True)[:budget]
    return torch.stack([i[order],j[order]],-1)

class GlobalMatcher(nn.Module):
    def __init__(self,cin,cfg):
        super().__init__();self.cfg=cfg
        self.project=nn.Linear(cin,cfg['dim']);self.dustbin=nn.Parameter(torch.tensor(float(cfg['dustbin_initial'])))
    def forward(self,a,b,v0,v1):
        a,b=F.normalize(self.project(a),dim=-1),F.normalize(self.project(b),dim=-1)
        logits=a@b.T/self.cfg['temperature'];valid=v0[:,None]&v1[None,:]
        masked=logits.masked_fill(~valid,-1e4)
        row=torch.softmax(torch.cat([masked,self.dustbin.expand(len(a),1)],-1),-1)
        col=torch.softmax(torch.cat([masked,self.dustbin.expand(1,len(b))],0),0)
        conf=row[:,:-1]*col[:-1,:]*valid
        ids=select_candidates(conf,row,col,valid,self.cfg['budget'],self.cfg['threshold'])
        return dict(logits=logits,row_prob=row,col_prob=col,confidence=conf,valid=valid,ids=ids)
