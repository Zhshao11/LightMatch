import torch
import torch.nn.functional as F
from lightmatch.geometry import transform,supported
from .sampling import training_auxiliary_ids, spatial_coverage, sampling_seed
from .diagnostics import fine_target_geometry, local_window_report, coarse_label_report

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
    return dict(labels=labels,allowed=allowed,use=use,projected=projected,source_valid=source_valid,covisible=covisible,positive=positive,target_valid=target_valid,reliability='nominal_reference_support_only')

def coarse_loss(output,matrix,cfg,dustbin,supervision_support_masks):
    f0,f1=output['features'];logits=output['coarse']['logits']
    mask0,mask1=supervision_support_masks
    left=direction_labels(f0['coarse_xy'],f1['coarse_xy'],mask0,mask1,matrix,cfg)
    right=direction_labels(f1['coarse_xy'],f0['coarse_xy'],mask1,mask0,torch.linalg.inv(matrix),cfg)
    losses=[];denom=0
    for scores,labels in ((logits,left),(logits.T,right)):
        scores=torch.cat([scores,dustbin.expand(len(scores),1)],-1)
        logp=F.log_softmax(scores.masked_fill(~labels['allowed'],-1e4),-1)
        row=-(labels['labels']*logp).sum(-1)
        losses.append(row[labels['use']].sum());denom+=int(labels['use'].sum())
    loss=sum(losses)/max(denom,1)
    return loss,left,denom


def fine_loss(fine,matrix,mask0,mask1,cfg):
    anchor=fine['source_input'];zero=anchor.sum()*0
    if not len(anchor):return zero,0
    geometry=fine_target_geometry(fine,matrix,mask0,mask1)
    truth=geometry['truth'];usable=geometry['usable']
    distance=(fine['local_positions']-truth[:,None]).norm(dim=-1)
    soft=torch.exp(-distance.square()/(2*cfg['fine_sigma_px']**2))*geometry['label_support']
    usable &= (soft.sum(-1)>0)
    if not usable.any():return fine['local_logits'].sum()*0,0
    soft=soft/soft.sum(-1,keepdim=True).clamp_min(1e-12)
    logp=F.log_softmax(fine['local_logits'].masked_fill(~fine['local_allowed'],-1e4),-1)
    ce=-(soft*logp).sum(-1)
    regression=F.smooth_l1_loss(fine['target_input'],truth,reduction='none',beta=cfg['fine_beta_px']).sum(-1)/2
    return (ce+regression)[usable].mean(),int(usable.sum())

def training_loss(model,output,matrix,*,sampling_identity,supervision_support_masks):
    cfg=model.config['supervision'];f0,f1=output['features']
    if cfg['auxiliary_sampling']!='spatial_stratified_unique_source_v1':
        raise ValueError('Unknown auxiliary sampling algorithm')
    coarse,labels,n=coarse_loss(output,matrix,cfg,model.coarse.dustbin,supervision_support_masks)
    native,n_native=fine_loss(output['fine'],matrix,*supervision_support_masks,cfg)
    ids=training_auxiliary_ids(labels,cfg['training_auxiliary_budget'],source_xy=f0['coarse_xy'],
                               input_hw=f0['metadata']['input_hw'],identity=sampling_identity,
                               strata=tuple(cfg['auxiliary_strata']))
    aux=model.fine(f0['fine'],f1['fine'],f0['coarse_xy'][ids[:,0]],f1['coarse_xy'][ids[:,1]],f0['mask'],f1['mask'])
    auxiliary,n_aux=fine_loss(aux,matrix,*supervision_support_masks,cfg)
    fine=(native*n_native+auxiliary*n_aux)/max(n_native+n_aux,1)
    native_ids=output['coarse_ids']
    native_report=local_window_report(output['fine'],matrix,supervision_support_masks,f0['metadata']['input_hw'],
                        coarse_scores=output['coarse']['confidence'][native_ids[:,0],native_ids[:,1]])
    aux_report=local_window_report(aux,matrix,supervision_support_masks,f0['metadata']['input_hw'])
    eligible=f0['coarse_xy'][labels['positive'].any(-1)]
    aux_report['spatial']=spatial_coverage(f0['coarse_xy'][ids[:,0]],f0['metadata']['input_hw'],
                                          strata=tuple(cfg['auxiliary_strata']),eligible_xy=eligible)
    native_report['loss']=float(native.detach());aux_report['loss']=float(auxiliary.detach())
    return cfg['coarse_weight']*coarse+cfg['fine_weight']*fine,dict(
        coarse=float(coarse.detach()),fine=float(fine.detach()),coarse_rows=n,
        native_fine_targets=n_native,training_only_fine_targets=n_aux,
        training_only_ids=ids.detach().cpu().tolist(),sampling_identity=dict(sampling_identity),
        auxiliary_seed=str(sampling_seed(sampling_identity)),
        native_path=native_report,auxiliary_path=aux_report,
        coarse_labels=coarse_label_report(labels,f0['coarse_xy'],f0['metadata']['input_hw'],cfg))
