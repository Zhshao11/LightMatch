import torch
import torch.nn.functional as F
from lightmatch.geometry import transform,supported

@torch.no_grad()
def direction_labels(xy0,xy1,mask0,mask1,matrix,cfg):
    projected=transform(xy0,matrix)
    source_valid=supported(mask0,xy0)
    target_valid=supported(mask1,xy1)
    covisible=source_valid&torch.isfinite(projected).all(-1)&supported(mask1,projected)
    distance=torch.cdist(projected,xy1)
    positive=(distance<=cfg['positive_radius_px'])&covisible[:,None]&target_valid[None,:]
    allowed=source_valid[:,None]&target_valid[None,:]&((distance>cfg['ignore_radius_px'])|positive)
    # Covisible with no positive grid support is ignored, not mislabeled as dustbin.
    use=source_valid&(~covisible|positive.any(1))
    labels=torch.cat([positive.float(),(~covisible&source_valid).float()[:,None]],-1)
    labels=labels/labels.sum(-1,keepdim=True).clamp_min(1)
    allowed=torch.cat([allowed,source_valid[:,None]],-1)
    return dict(labels=labels,allowed=allowed,use=use,projected=projected,source_valid=source_valid,covisible=covisible,positive=positive,reliability='nominal_reference_support_only')

def coarse_loss(output,matrix,cfg,dustbin):
    f0,f1=output['features'];logits=output['coarse']['logits']
    left=direction_labels(f0['coarse_xy'],f1['coarse_xy'],f0['mask'],f1['mask'],matrix,cfg)
    right=direction_labels(f1['coarse_xy'],f0['coarse_xy'],f1['mask'],f0['mask'],torch.linalg.inv(matrix),cfg)
    losses=[];denom=0
    for scores,labels in ((logits,left),(logits.T,right)):
        scores=torch.cat([scores,dustbin.expand(len(scores),1)],-1)
        logp=F.log_softmax(scores.masked_fill(~labels['allowed'],-1e4),-1)
        row=-(labels['labels']*logp).sum(-1)
        losses.append(row[labels['use']].sum());denom+=int(labels['use'].sum())
    loss=sum(losses)/max(denom,1)
    return loss,left,denom

@torch.no_grad()
def training_auxiliary_ids(labels,budget):
    # This is TRAINING ONLY and never contributes to inference candidates/recall.
    return torch.nonzero(labels['positive'],as_tuple=False)[:budget]

def fine_loss(fine,matrix,mask0,mask1,cfg):
    anchor=fine['source_input'];zero=anchor.sum()*0
    if not len(anchor):return zero,0
    truth=transform(anchor,matrix)
    positions=fine['local_positions'];low=positions.amin(1);high=positions.amax(1)
    usable=supported(mask0,anchor)&supported(mask1,truth)&((truth>=low)&(truth<=high)).all(-1)
    # Truth must be inside and supported; Gaussian mass is renormalized on valid local positions.
    distance=(positions-truth[:,None]).norm(dim=-1)
    soft=torch.exp(-distance.square()/(2*2.**2))*fine['local_allowed']
    usable &= (soft.sum(-1)>0)
    if not usable.any():return fine['local_logits'].sum()*0,0
    soft=soft/soft.sum(-1,keepdim=True).clamp_min(1e-12)
    logp=F.log_softmax(fine['local_logits'].masked_fill(~fine['local_allowed'],-1e4),-1)
    ce=-(soft*logp).sum(-1)
    regression=F.smooth_l1_loss(fine['target_input'],truth,reduction='none',beta=cfg['fine_beta_px']).sum(-1)/2
    return (ce+regression)[usable].mean(),int(usable.sum())

def training_loss(model,output,matrix):
    cfg=model.config['supervision'];f0,f1=output['features']
    coarse,labels,n=coarse_loss(output,matrix,cfg,model.coarse.dustbin)
    native,n_native=fine_loss(output['fine'],matrix,f0['mask'],f1['mask'],cfg)
    ids=training_auxiliary_ids(labels,cfg['training_auxiliary_budget'])
    aux=model.fine(f0['fine'],f1['fine'],f0['coarse_xy'][ids[:,0]],f1['coarse_xy'][ids[:,1]],f0['mask'],f1['mask'])
    auxiliary,n_aux=fine_loss(aux,matrix,f0['mask'],f1['mask'],cfg)
    fine=(native*n_native+auxiliary*n_aux)/max(n_native+n_aux,1)
    return cfg['coarse_weight']*coarse+cfg['fine_weight']*fine,dict(coarse=float(coarse.detach()),fine=float(fine.detach()),coarse_rows=n,native_fine_targets=n_native,training_only_fine_targets=n_aux,training_only_ids=ids.detach().cpu().tolist())
