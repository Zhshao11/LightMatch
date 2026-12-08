import torch
import torch.nn.functional as F
from lightmatch.geometry import transform,supported
from .sampling import training_auxiliary_ids, spatial_coverage, sampling_seed
from .diagnostics import fine_target_geometry, local_window_report, coarse_label_report
from .proto_losses import matchability_supervision_loss, prototype_regularization_loss, subspace_relational_distillation_loss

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

def coarse_loss(output,matrix,cfg,dustbin,supervision_support_masks,*,return_sum=False):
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
    total=sum(losses)
    loss=total/max(denom,1)
    return (loss,left,denom,total) if return_sum else (loss,left,denom)


def fine_loss(fine,matrix,mask0,mask1,cfg,*,return_sum=False):
    anchor=fine['source_input'];zero=anchor.sum()*0
    if not len(anchor):return (zero,0,zero) if return_sum else (zero,0)
    geometry=fine_target_geometry(fine,matrix,mask0,mask1)
    truth=geometry['truth'];usable=geometry['usable']
    distance=(fine['local_positions']-truth[:,None]).norm(dim=-1)
    soft=torch.exp(-distance.square()/(2*cfg['fine_sigma_px']**2))*geometry['label_support']
    usable &= (soft.sum(-1)>0)
    if not usable.any():
        zero=fine['local_logits'].sum()*0
        return (zero,0,zero) if return_sum else (zero,0)
    soft=soft/soft.sum(-1,keepdim=True).clamp_min(1e-12)
    logp=F.log_softmax(fine['local_logits'].masked_fill(~fine['local_allowed'],-1e4),-1)
    ce=-(soft*logp).sum(-1)
    regression=F.smooth_l1_loss(fine['target_input'],truth,reduction='none',beta=cfg['fine_beta_px']).sum(-1)/2
    terms=(ce+regression)[usable]
    mean=terms.mean();count=int(usable.sum())
    return (mean,count,terms.sum()) if return_sum else (mean,count)

def training_loss(model,output,matrix,*,sampling_identity,supervision_support_masks,diagnostics=True,teacher=None,images=None):
    if 'pair_outputs' in output:
        return training_loss_batch(model,output,matrix,sampling_identity=sampling_identity,
                                   supervision_support_masks=supervision_support_masks,diagnostics=diagnostics,
                                   teacher=teacher,images=images)
    cfg=model.config['supervision'];f0,f1=output['features']
    if cfg['auxiliary_sampling']!='spatial_stratified_unique_source_v1':
        raise ValueError('Unknown auxiliary sampling algorithm')
    coarse,labels,n,coarse_sum=coarse_loss(output,matrix,cfg,model.coarse.dustbin,supervision_support_masks,return_sum=True)
    native,n_native,native_sum=fine_loss(output['fine'],matrix,*supervision_support_masks,cfg,return_sum=True)
    ids=training_auxiliary_ids(labels,cfg['training_auxiliary_budget'],source_xy=f0['coarse_xy'],
                               input_hw=f0['metadata']['input_hw'],identity=sampling_identity,
                               strata=tuple(cfg['auxiliary_strata']))
    aux=model.fine(f0['fine'],f1['fine'],f0['coarse_xy'][ids[:,0]],f1['coarse_xy'][ids[:,1]],f0['mask'],f1['mask'])
    auxiliary,n_aux,aux_sum=fine_loss(aux,matrix,*supervision_support_masks,cfg,return_sum=True)
    fine=(native*n_native+auxiliary*n_aux)/max(n_native+n_aux,1)
    native_ids=output['coarse_ids']
    if diagnostics:
        native_report=local_window_report(output['fine'],matrix,supervision_support_masks,f0['metadata']['input_hw'],
                            coarse_scores=output['coarse']['confidence'][native_ids[:,0],native_ids[:,1]])
        aux_report=local_window_report(aux,matrix,supervision_support_masks,f0['metadata']['input_hw'])
        eligible=f0['coarse_xy'][labels['positive'].any(-1)]
        aux_report['spatial']=spatial_coverage(f0['coarse_xy'][ids[:,0]],f0['metadata']['input_hw'],
                                              strata=tuple(cfg['auxiliary_strata']),eligible_xy=eligible)
    else:
        native_report=dict(windows=len(native_ids),effective_supervised=n_native,
                           effective_supervision_ratio=n_native/len(native_ids) if len(native_ids) else 0.)
        aux_report=dict(windows=len(ids),effective_supervised=n_aux,
                        effective_supervision_ratio=n_aux/len(ids) if len(ids) else 0.)
    native_report['loss']=float(native.detach());aux_report['loss']=float(auxiliary.detach())
    if 'sample_id' in output:
        for report in (native_report,aux_report):report.update(sample_id=output['sample_id'],batch_index=output['batch_index'])
    total_loss=cfg['coarse_weight']*coarse+cfg['fine_weight']*fine
    extra_detail={}
    if 'proto_aux' in output:
        requires_teacher = (model.config['semantic'].get('enabled', False)
                            and cfg.get('distill_weight', 0.2) > 0)
        if requires_teacher and (teacher is None or images is None):
            raise ValueError('Enabled ProtoTrim distillation requires an external frozen teacher and own-side images')
        paux=output['proto_aux']
        m_loss=matchability_supervision_loss(paux,matrix,*supervision_support_masks,cfg)
        p_loss=prototype_regularization_loss(paux)
        img0,img1=(images if images is not None else (None,None))
        d_loss=(subspace_relational_distillation_loss(
            paux,matrix,*supervision_support_masks,teacher=teacher,image0=img0,image1=img1,
            input_hw0=tuple(f0['metadata']['input_hw']),input_hw1=tuple(f1['metadata']['input_hw']),
            temp=cfg.get('distill_temp',0.1),max_anchors=cfg.get('distill_max_anchors',128))
            if requires_teacher else paux['full_sem0'].sum()*0)
        total_loss=total_loss+cfg.get('matchability_weight',0.3)*m_loss+cfg.get('proto_weight',0.1)*p_loss+cfg.get('distill_weight',0.2)*d_loss
        extra_detail=dict(matchability=float(m_loss.detach()),proto_reg=float(p_loss.detach()),distill=float(d_loss.detach()))
    return total_loss,dict(
        coarse=float(coarse.detach()),fine=float(fine.detach()),**extra_detail,coarse_rows=n,
        reduction=dict(coarse_sum=float(coarse_sum.detach()),coarse_count=n,
                       native_fine_sum=float(native_sum.detach()),native_fine_count=n_native,
                       auxiliary_fine_sum=float(aux_sum.detach()),auxiliary_fine_count=n_aux,
                       fine_sum=float((native_sum+aux_sum).detach()),fine_count=n_native+n_aux),
        native_fine_targets=n_native,training_only_fine_targets=n_aux,
        training_only_ids=ids.detach().cpu().tolist(),sampling_identity=dict(sampling_identity),
        auxiliary_seed=str(sampling_seed(sampling_identity)),
        native_path=native_report,auxiliary_path=aux_report,
        coarse_labels=coarse_label_report(labels,f0['coarse_xy'],f0['metadata']['input_hw'],cfg) if diagnostics else None)


def reduce_pair_objectives(losses):
    """Original accumulated training objective: arithmetic mean of per-pair L.

    A real all-empty pair retains its original zero contribution and sample slot.
    No padded window or fake pair is introduced. Per-pair sums/counts are not
    pooled over the batch, which would change the previous training objective.
    """
    if not losses:raise ValueError('No actual samples in batch')
    return sum(losses)/len(losses)


def training_loss_batch(model,output,matrices,*,sampling_identity,supervision_support_masks,diagnostics=True,teacher=None,images=None):
    pairs=output['pair_outputs'];batch=len(pairs)
    if matrices.shape!=(batch,3,3) or len(sampling_identity)!=batch:
        raise ValueError('Batched supervision matrices/identities do not match actual pairs')
    if any(mask.shape[0]!=batch for mask in supervision_support_masks):raise ValueError('Support-mask batch mismatch')
    if [identity['pair_id'] for identity in sampling_identity]!=list(output['sample_ids']):
        raise ValueError('Supervision sample IDs/order differ from model outputs')
    losses=[];details=[]
    for index,pair in enumerate(pairs):
        pair_imgs=tuple(img[index:index+1] for img in images) if images is not None else None
        loss,detail=training_loss(model,pair,matrices[index],sampling_identity=sampling_identity[index],
                    supervision_support_masks=tuple(mask[index:index+1] for mask in supervision_support_masks),diagnostics=diagnostics,
                    teacher=teacher,images=pair_imgs)
        losses.append(loss);detail.update(sample_id=pair['sample_id'],batch_index=index)
        details.append(detail)
    return reduce_pair_objectives(losses),dict(batch_size=batch,sample_ids=list(output['sample_ids']),
        pair_details=details,reduction='mean_of_independently_normalized_pair_objectives',
        real_empty_supervision_pairs=sum(d['coarse_rows']==0 and d['native_fine_targets']+d['training_only_fine_targets']==0 for d in details),
        coarse_rows=sum(d['coarse_rows'] for d in details),
        native_fine_targets=sum(d['native_fine_targets'] for d in details),
        training_only_fine_targets=sum(d['training_only_fine_targets'] for d in details))
