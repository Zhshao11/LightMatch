"""Read-only external diagnostics for LightMatch; no trainable parameters.

Forward captures only requested, detached tensors from the same computation.
Labels, reference support, ranking and metrics are combined *outside* forward.
"""
from __future__ import annotations
from collections import Counter
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch

from lightmatch.geometry import supported, transform
from lightmatch.losses.diagnostics import local_window_report
from lightmatch.losses.sampling import spatial_coverage

SCHEMA_VERSION = 'lightmatch.observation.v1'
OBSERVATION_VERSION = 'observation_foundation_v1'
ITEMS = ('ranking', 'candidate', 'local', 'workload')


@dataclass(frozen=True)
class ObservationRequest:
    mode: str = 'scalar'
    items: tuple = ITEMS
    detail_limit: int = 64
    detail_sample_ids: tuple = ()
    rank_top_k: int = 5
    rank_block_rows: int = 32

    def __post_init__(self):
        if self.mode not in ('scalar', 'detail', 'off'):
            raise ValueError('Observation mode must be scalar, detail, or off')
        if not isinstance(self.detail_limit, int) or not 0 <= self.detail_limit <= 1024:
            raise ValueError('detail_limit must be an integer in [0,1024]')
        if self.rank_top_k != 5 or not 1 <= self.rank_block_rows <= 256:
            raise ValueError('Diagnostic top5 is fixed; block rows must be in [1,256]')
        if set(self.items)-set(ITEMS) or len(self.items)!=len(set(self.items)):
            raise ValueError('Unknown or repeated observation item')
        if not all(isinstance(s,str) and s for s in self.detail_sample_ids):
            raise ValueError('Detail sample IDs must be explicit nonempty strings')


def request_config(request):
    if isinstance(request,ObservationRequest):return request
    if isinstance(request,dict):return ObservationRequest(**request)
    raise TypeError('Expected ObservationRequest or its configuration dictionary')


def observation_enabled(request):
    return request is not None and request_config(request).mode!='off'


def canonical(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':'),ensure_ascii=True,allow_nan=False).encode()).hexdigest()


def stats(values):
    a=np.asarray(values,dtype=np.float64).reshape(-1)
    if not np.isfinite(a).all():raise ValueError('Error statistics require finite values')
    if not len(a):return dict(count=0,sum=None,mean=None,median=None,p90=None,status='no_valid_errors')
    return dict(count=len(a),sum=float(a.sum()),mean=float(a.mean()),
                median=float(np.quantile(a,.5,method='linear')),p90=float(np.quantile(a,.9,method='linear')),status='ok')


def ratio(n,d):return n/d if d else None


def _bounded(rows,limit):
    return dict(rows=rows[:limit],actual_count=min(len(rows),limit),total_count=len(rows),
                limit=limit,truncated=len(rows)>limit)


def _json_safe(value):
    if isinstance(value,torch.Tensor):
        if value.requires_grad or value.grad_fn is not None:raise ValueError('Attached computation graph in observation export')
        return _json_safe(value.cpu().tolist())
    if isinstance(value,np.ndarray):return _json_safe(value.tolist())
    if isinstance(value,dict):return {k:_json_safe(v) for k,v in value.items()}
    if isinstance(value,(tuple,list)):return [_json_safe(v) for v in value]
    if isinstance(value,(float,np.floating)):return float(value) if np.isfinite(value) else None
    if isinstance(value,np.integer):return int(value)
    return value


class ErrorPool:
    """Exact finite errors kept separately for pooled quantiles; no feature graphs.

    Scalar pair records contain only count/sum/quantiles. This external accumulator
    retains actual finite errors and sample IDs; it never retains model tensors.
    """
    def __init__(self):self.values={}
    def add(self,sample_id,values):
        if sample_id in self.values:raise ValueError('Duplicate error-pool sample ID')
        array=np.asarray(values,dtype=np.float64).reshape(-1)
        if not np.isfinite(array).all():raise ValueError('Nonfinite pooling input')
        self.values[sample_id]=array.tolist()
    def summary(self,expected_ids):
        if set(expected_ids)!=set(self.values):raise ValueError('Error pool does not contain the same pair records')
        return stats([v for key in expected_ids for v in self.values[key]])
    def export(self):return dict(schema=SCHEMA_VERSION,unit='original_target_pixels',errors_by_sample=self.values)


@torch.no_grad()
def nominal_labels(output,reference_input,supervision_masks,cfg,*,known_source=None):
    """Reuse existing coarse label rules without changing supervision or inference.

    `known_source=False` is an explicit external unknown annotation. With nominal
    OS geometry, it defaults to valid source reference support; this remains
    proxy geometry, never an assertion of physical cross-modal reliability.
    """
    from lightmatch.losses.supervision import direction_labels
    f0,f1=output['features']
    labels=direction_labels(f0['coarse_xy'],f1['coarse_xy'],*supervision_masks,reference_input,cfg)
    known=labels['source_valid'] if known_source is None else known_source.bool() & labels['source_valid']
    if known.shape!=labels['source_valid'].shape:raise ValueError('Unknown/source grid mismatch')
    labels['known_source']=known.detach()
    return labels


def _classification(valid0,valid1,positive,labels=None):
    positive=positive.detach().bool() & valid0[:,None] & valid1[None,:]
    if labels is None:
        known=valid0.clone();covisible=positive.any(-1)
    else:
        known=labels['known_source'].detach().bool() & valid0
        covisible=labels['covisible'].detach().bool()
    eligible=valid0 & known & covisible & positive.any(-1)
    return positive,dict(eligible=eligible,unknown=valid0 & ~known,
                         unmatchable=valid0 & known & ~covisible,
                         visible_without_positive=valid0 & known & covisible & ~positive.any(-1))


@torch.no_grad()
def coarse_ranking_report(capture,positive,*,labels=None,top_k=5,block_rows=32,detail_limit=0):
    """Same cosine readout before/after; blockwise, deterministic target-ID ties."""
    v0,v1=capture['source_valid0'],capture['source_valid1']
    positive,classes=_classification(v0,v1,positive,labels)
    eligible=classes['eligible'];targets=torch.nonzero(v1).flatten()
    selected=torch.nonzero(eligible).flatten()
    def one(left,right):
        left=torch.nn.functional.normalize(left.detach(),dim=-1)
        right=torch.nn.functional.normalize(right.detach(),dim=-1)
        ranks=[];rows=[]
        for start in range(0,len(selected),block_rows):
            ids=selected[start:start+block_rows]
            scores=left[ids]@right[targets].T
            for offset,source_id in enumerate(ids.tolist()):
                # targets is ascending; stable sorting breaks ties by target ID.
                order=torch.argsort(scores[offset],descending=True,stable=True)
                hits=positive[source_id,targets[order]]
                best=int(torch.nonzero(hits).flatten()[0])+1
                ranks.append(best)
                if len(rows)<detail_limit:
                    rows.append(dict(source_id=source_id,best_legal_positive_rank=best,
                                     top_target_id=int(targets[order[0]])))
        histogram=dict(sorted(Counter(ranks).items()))
        r=np.asarray(ranks,dtype=np.int64)
        return dict(denominator=len(ranks),rank1_numerator=int((r==1).sum()),
                    rank1_ratio=ratio(int((r==1).sum()),len(ranks)),
                    topk_numerator=int((r<=min(5,len(targets))).sum()),
                    topk_ratio=ratio(int((r<=min(5,len(targets))).sum()),len(ranks)),
                    top_k=min(5,len(targets)),best_positive_rank=stats(r),
                    rank_histogram={str(k):v for k,v in histogram.items()},
                    status='ok' if len(ranks) else 'no_reliable_positive',
                    detail=dict(rows=rows,actual_count=len(rows),total_count=len(ranks),
                                limit=detail_limit,truncated=len(ranks)>len(rows)))
    before=one(capture['coarse_before0'],capture['coarse_before1'])
    after=one(capture['coarse_after0'],capture['coarse_after1'])
    return dict(before=before,after=after,source_count=int(v0.sum()),legal_target_count=int(v1.sum()),
                unknown_source_count=int(classes['unknown'].sum()),
                unmatchable_source_count=int(classes['unmatchable'].sum()),
                visible_without_positive_source_count=int(classes['visible_without_positive'].sum()),
                invalid_source_count=int((~v0).sum()),
                readout='L2-normalized cosine; score descending; target ID ascending ties; no dustbin',
                used_for_candidate_selection=False,
                diagnostic_work=dict(dot_products_per_phase=len(selected)*len(targets),
                                     descriptor_dim=int(capture['coarse_before0'].shape[-1]),block_rows=block_rows))


@torch.no_grad()
def actual_sampling_support(positions,allowed,truth):
    """Require the target point's bilinear stencil on the actual regular grid.

    A point in the bounding rectangle but next to a masked/hole sample does not
    pass. Only corners with nonzero bilinear weight are required, hence exact
    valid grid centers and valid boundary centers are accepted. No clamping of
    an outside reference target to an edge label.
    """
    n=positions.shape[0]
    if n==0:
        empty=torch.zeros(0,dtype=torch.bool,device=positions.device)
        return dict(inside_bounds=empty,sampleable=empty,any_support=empty)
    points=positions.shape[1];w=math.isqrt(points)
    if w*w!=points or w<2:raise ValueError('Expected an actual square regular fine grid')
    xstep=positions[:,1,0]-positions[:,0,0]
    ystep=positions[:,w,1]-positions[:,0,1]
    if (xstep<=0).any() or (ystep<=0).any():raise ValueError('Unexpected fine-grid steps')
    xy=(truth-positions[:,0])/torch.stack([xstep,ystep],-1)
    finite=torch.isfinite(xy).all(-1)
    inside=finite & ((xy>=0)&(xy<=w-1)).all(-1)
    safe=torch.where(torch.isfinite(xy),xy,torch.zeros_like(xy))
    low=safe.floor().long();fraction=safe-low
    sampleable=inside.clone()
    batch=torch.arange(n,device=positions.device)
    for dx,dy in ((0,0),(1,0),(0,1),(1,1)):
        index=low+low.new_tensor([dx,dy])
        weight=(fraction[:,0] if dx else 1-fraction[:,0])*(fraction[:,1] if dy else 1-fraction[:,1])
        in_grid=((index>=0)&(index<w)).all(-1)
        flat=index[:,1].clamp(0,w-1)*w+index[:,0].clamp(0,w-1)
        sampleable &= (weight==0) | (in_grid & allowed[batch,flat])
    return dict(inside_bounds=inside,sampleable=sampleable,any_support=allowed.any(-1))


@torch.no_grad()
def window_geometry(output,reference_input,supervision_masks,positive,labels=None):
    f0,f1=output['features'];fine=output['fine'];ids=output['coarse_ids'].detach()
    positive,classes=_classification(f0['coarse_valid'],f1['coarse_valid'],positive,labels)
    truth=transform(fine['source_input'].detach(),reference_input)
    n=len(ids)
    if n:
        support=actual_sampling_support(fine['local_positions'].detach(),fine['local_allowed'].detach(),truth)
        source_support=supported(supervision_masks[0],fine['source_input'].detach())
        target_support=torch.isfinite(truth).all(-1)&supported(supervision_masks[1],truth)
        known=(labels['known_source'][ids[:,0]] if labels is not None else source_support)
        eligible=classes['eligible'][ids[:,0]]
    else:
        empty=torch.zeros(0,dtype=torch.bool,device=truth.device)
        support=dict(inside_bounds=empty,sampleable=empty,any_support=empty)
        source_support=target_support=known=eligible=empty
    # This diagnostic is intentionally stricter than the existing fine loss's
    # rectangle test. The training label/loss code is left unchanged.
    covered=support['sampleable'] & source_support & target_support & known & eligible
    return dict(truth=truth,classes=classes,covered=covered,eligible=eligible,known=known,
                source_supported=source_support,target_supported=target_support,**support)


@torch.no_grad()
def candidate_report(output,positive,reference_input,supervision_masks,*,labels=None,detail_limit=0):
    f0,_=output['features'];ids=output['coarse_ids'].detach();fine=output['fine']
    geo=window_geometry(output,reference_input,supervision_masks,positive,labels)
    eligible=geo['classes']['eligible'];has=torch.zeros_like(eligible);covered=torch.zeros_like(eligible)
    for index,source in enumerate(ids[:,0].tolist()):
        has[source]=True
        if geo['covered'][index]:covered[source]=True
    n=len(ids);denom=int(eligible.sum());num=int((eligible&covered).sum())
    condition=int(geo['covered'].sum())
    details=[]
    for i in range(min(n,detail_limit)):
        details.append(dict(candidate_id=i,source_id=int(ids[i,0]),target_id=int(ids[i,1]),
            source_input_xy=fine['source_input'][i].detach().cpu().tolist(),
            target_prediction_input_xy=_json_safe(fine['target_input'][i].detach()),
            target_window_center_input_xy=output['features'][1]['coarse_xy'][ids[i,1]].detach().cpu().tolist(),
            inside_rectangle=bool(geo['inside_bounds'][i]),actual_grid_support=bool(geo['sampleable'][i]),
            nominal_covered=bool(geo['covered'][i]),output_valid=bool(fine['valid'][i])))
    return dict(path='native',labels='nominal_geometry_only',candidate_count=n,
        unique_source_count=int(torch.unique(ids[:,0]).numel()) if n else 0,
        fixed_eligible_source_count=denom,effective_coverage_numerator=num,effective_coverage_denominator=denom,
        effective_coverage_ratio=ratio(num,denom),no_candidate_eligible_source_count=int((eligible&~has).sum()),
        candidate_without_legal_target_source_count=int((eligible&has&~covered).sum()),
        condition_window_inside_count=condition,condition_window_denominator=n,condition_window_inside_ratio=ratio(condition,n),
        inside_rectangle_count=int(geo['inside_bounds'].sum()),actual_grid_contains_target_count=int(geo['sampleable'].sum()),
        empty_or_unsupported_window_count=int((~geo['any_support']).sum()),
        window_inside_but_supervision_invalid_count=int((geo['sampleable'] & (~geo['source_supported']|~geo['target_supported'])).sum()),
        rectangle_inside_but_grid_support_invalid_count=int((geo['inside_bounds']&~geo['sampleable']).sum()),
        target_outside_window_count=int((~geo['inside_bounds']&torch.isfinite(geo['truth']).all(-1)).sum()),
        unknown_target_count=int((~geo['known']).sum()),
        spatial={key:spatial_coverage(f0['coarse_xy'][mask],f0['metadata']['input_hw']) for key,mask in
                 (('eligible',eligible),('candidate',has),('effective',covered&eligible))},
        detail=dict(rows=details,actual_count=len(details),total_count=n,limit=detail_limit,truncated=n>len(details)))


@torch.no_grad()
def local_report(output,reference_input,supervision_masks,positive,*,labels=None,detail_limit=0,error_pool=None,sample_id=None):
    fine=output['fine'];geo=window_geometry(output,reference_input,supervision_masks,positive,labels)
    prediction=fine['target_input'].detach();finite=torch.isfinite(prediction).all(-1)
    # Errors are in the original target frame. With no Frame, input==original.
    capture=output.get('observation_capture',{})
    p=capture.get('target_input_to_original')
    original_pred=transform(prediction,p) if p is not None else prediction
    original_truth=transform(geo['truth'],p) if p is not None else geo['truth']
    finite &= torch.isfinite(original_pred).all(-1)&torch.isfinite(original_truth).all(-1)
    error=(original_pred-original_truth).norm(dim=-1)
    use=geo['covered']&finite&output['valid'].detach()
    values=error[use].cpu().tolist()
    if error_pool is not None:error_pool.add(sample_id,values)
    # Reuse existing loss-path diagnostics, but strip every unbounded detail list.
    legacy=local_window_report(fine,reference_input,supervision_masks,output['features'][0]['metadata']['input_hw'])
    groups={name:stats(fine['local_score'][mask & torch.isfinite(fine['local_score'])].detach().cpu().tolist()) for name,mask in
            (('inside',geo['covered']),('outside_or_unsupported',~geo['covered']))}
    details=[]
    for i in range(min(len(prediction),detail_limit)):
        details.append(dict(candidate_id=i,output_valid=bool(fine['valid'][i]),
            finite_prediction=bool(finite[i]),nominal_target_covered=bool(geo['covered'][i]),
            prediction_original_target_xy=_json_safe(original_pred[i]),
            error_original_target_px=float(error[i]) if bool(use[i]) else None))
    return dict(path='native',windows=len(prediction),valid_outputs=int(output['valid'].sum()),
        invalid_outputs=int((~output['valid']).sum()),nominal_valid_target_count=int(geo['covered'].sum()),
        targets_inside=int(geo['covered'].sum()),targets_outside_or_unsupported=int((~geo['covered']).sum()),
        training_effective_target_count=legacy['effective_supervised'],
        supervised_error_px=stats(values),error_population='finite valid predictions with nominal target covered by actual grid/support',
        coordinate_system='original target continuous xy',unit='original_target_pixels',
        nonfinite_prediction_count=int((~finite).sum()),
        failure_counts=dict(no_valid_support=int((~geo['any_support']).sum()),
                            target_not_sampleable=int((~geo['sampleable']).sum()),
                            unknown_target=int((~geo['known']).sum()),
                            nonfinite_prediction=int((~finite).sum()),invalid_output=int((~fine['valid']).sum())),
        near_uniform_count=legacy['near_uniform_count'],separated_two_peak_count=legacy['separated_two_peak_count'],
        confidence_by_window_membership=groups,
        detail=dict(rows=details,actual_count=len(details),total_count=len(prediction),limit=detail_limit,truncated=len(prediction)>len(details)))


def _loss_report(detail):
    """Reuse existing native/auxiliary loss diagnostics; never rerun the loss."""
    if detail is None:return dict(status='not_computed',native=None,auxiliary=None)
    result=dict(status='provided_by_existing_training_loss')
    for key,path in (('native','native_path'),('auxiliary','auxiliary_path')):
        d=detail[path]
        result[key]=dict(path=key,windows=d['windows'],effective_target_count=d['effective_supervised'],
                         effective_target_ratio=d['effective_supervision_ratio'],loss=d['loss'],spatial=d['spatial'])
    return result


@torch.no_grad()
def build_observation(output,request,*,source_positive,reference=None,supervision_masks=None,
                      labels=None,sample_id=None,data_identity=None,protocol_sha256=None,config_sha256=None,
                      source_code_commit=None,source_tree_sha256=None,weights_state_sha256=None,
                      error_pool=None,training_detail=None):
    if 'pair_outputs' in output:raise ValueError('Use build_batch_observations for a batched output')
    req=request_config(request)
    if req.mode=='off':return None
    if not sample_id:raise ValueError('Explicit sample identity required')
    if 'sample_id' in output and output['sample_id']!=sample_id:raise ValueError('Output/observation sample ID mismatch')
    if req.mode=='detail' and sample_id not in req.detail_sample_ids:
        raise ValueError('Detail export requires explicit sample allowlist')
    capture=output.get('observation_capture')
    if capture is None:raise ValueError('Enabled capture from the same forward is required')
    limit=req.detail_limit if req.mode=='detail' else 0
    if (set(req.items)&{'candidate','local'}) and (reference is None or supervision_masks is None):
        raise ValueError('Requested label observations require external reference and support')
    result=dict(schema_version=SCHEMA_VERSION,observation_version=OBSERVATION_VERSION,sample_id=sample_id,
        data_identity=data_identity,source_code_commit=source_code_commit,source_tree_sha256=source_tree_sha256,
        weights_state_sha256=weights_state_sha256,protocol_sha256=protocol_sha256,config_sha256=config_sha256,
        mode=req.mode,requested_items=list(req.items),input_hw=[list(capture['input_hw0']),list(capture['input_hw1'])],
        coordinate_system=dict(ranking='source/target coarse grid IDs',windows='input continuous xy',
                               localization='original target continuous xy',geometry='original protocol xy'),
        unit=dict(windows='input_pixels',localization='original_target_pixels'),
        paths=dict(native='inference_only',auxiliary='training_loss_only',fixed='external_frozen_windows_only'),
        output_status=output['status'],native_match_count=int(output['valid'].sum()),
        candidate=None,local=None,coarse_ranking=None,workload=None,geometry=None,
        training_paths=_loss_report(training_detail))
    if 'ranking' in req.items:
        result['coarse_ranking']=coarse_ranking_report(capture,source_positive,labels=labels,
                                                      block_rows=req.rank_block_rows,detail_limit=limit)
    if 'candidate' in req.items:
        result['candidate']=candidate_report(output,source_positive,reference,supervision_masks,labels=labels,detail_limit=limit)
    if 'local' in req.items:
        result['local']=local_report(output,reference,supervision_masks,source_positive,labels=labels,
                                     detail_limit=limit,error_pool=error_pool,sample_id=sample_id)
    if 'workload' in req.items:
        f0,f1=output['features'];k=len(output['coarse_ids'])
        result['workload']=dict(native=dict(valid_coarse_positions=[int(f0['coarse_valid'].sum()),int(f1['coarse_valid'].sum())],
            coarse_correlation_shape=list(output['coarse']['logits'].shape),candidate_count=k,
            local_window_hw=[capture['fine_window_side']]*2,
            input_native_windows=k,local_window_side=capture['fine_window_side'],
            enhanced_local_tensor_shape=output['diagnostics']['enhanced_shape'],
            output_valid_matches=int(output['valid'].sum())),
            diagnostic=(result.get('coarse_ranking') or {}).get('diagnostic_work'),
            timing_scope='observations are excluded from formal speed measurements')
    details=[part.get('detail',{}) for part in (result['candidate'] or {},result['local'] or {})]
    if result['coarse_ranking']:details += [result['coarse_ranking'][phase]['detail'] for phase in ('before','after')]
    result['detail_export']=dict(limit_per_item=limit,exported_rows=sum(d.get('actual_count',0) for d in details),
                                truncated=any(d.get('truncated',False) for d in details))
    return _json_safe(result)


@dataclass(frozen=True)
class FrozenWindows:
    sample_id: str
    window_ids: tuple
    source_ids: tuple
    source_xy: tuple
    target_center_xy: tuple
    fine_stride: int=2
    window_side: int=9
    support_rule: str='image_valid_mask_bilinear_strict_gt_0.999_zero_border'
    @property
    def identity(self):return canonical(self.__dict__)
    def validate(self):
        n=len(self.window_ids)
        if not self.sample_id or len(set(self.window_ids))!=n or any(len(v)!=n for v in (self.source_ids,self.source_xy,self.target_center_xy)):
            raise ValueError('Frozen window identity/order mismatch')
        if self.fine_stride!=2 or self.window_side!=9 or self.support_rule!='image_valid_mask_bilinear_strict_gt_0.999_zero_border':
            raise ValueError('Frozen window scale/support rule differs from v0')
        if any(np.asarray(v).shape!=(n,2) for v in (self.source_xy,self.target_center_xy)) and n:
            raise ValueError('Frozen window coordinates must be Nx2')
        if not np.isfinite(np.asarray(self.source_xy)).all() or not np.isfinite(np.asarray(self.target_center_xy)).all():
            raise ValueError('Nonfinite frozen-window coordinates')


@torch.no_grad()
def fixed_window_diagnostic(model,feature_pair,windows,image_masks,*,detail_limit=64):
    """Offline only: existing local forward, bounded JSON output, no backbone call."""
    windows.validate()
    if model.training:raise ValueError('Fixed-window diagnostics require eval mode')
    if not 0<=detail_limit<=1024:raise ValueError('Invalid fixed-window detail limit')
    f0,f1=feature_pair;device=f0['fine'].device
    source=torch.tensor(windows.source_xy,device=device,dtype=f0['fine'].dtype).reshape(-1,2)
    target=torch.tensor(windows.target_center_xy,device=device,dtype=f1['fine'].dtype).reshape(-1,2)
    ids=torch.tensor(windows.source_ids,device=device,dtype=torch.long)
    if len(ids) and ((ids<0).any() or (ids>=len(f0['coarse_xy'])).any() or not torch.equal(source,f0['coarse_xy'][ids])):
        raise ValueError('Frozen source integer IDs do not match the declared coarse positions')
    previous=model.fine.last_enhanced_shape
    try:fine=model.fine(f0['fine'],f1['fine'],source,target,*image_masks)
    finally:model.fine.last_enhanced_shape=previous
    rows=[]
    for i in range(min(len(source),detail_limit)):
        rows.append(dict(window_id=windows.window_ids[i],source_id=windows.source_ids[i],source_input_xy=windows.source_xy[i],
                         target_center_input_xy=windows.target_center_xy[i],prediction_input_xy=fine['target_input'][i].detach(),
                         valid=bool(fine['valid'][i]),score=float(fine['local_score'][i])))
    return _json_safe(dict(schema_version=SCHEMA_VERSION,path='fixed_common_windows',sample_id=windows.sample_id,
        window_manifest_sha256=windows.identity,scale_xy=[2,2],support_rule=windows.support_rule,window_side=9,
        window_count=len(source),valid_count=int(fine['valid'].sum()),
        detail=dict(rows=rows,actual_count=len(rows),total_count=len(source),limit=detail_limit,truncated=len(source)>len(rows))))


def attach_geometry(record,*,pair_id,predictions,reference,mask0=None,mask1=None,data_identity=None,width=256,height=256):
    from lightmatch.evaluation import registration_metrics as core
    from lightmatch.evaluation.adapter import prediction_arrays
    if record['sample_id']!=pair_id:raise ValueError('Observation/geometry sample identity mismatch')
    if 'sample_id' in predictions and predictions['sample_id']!=pair_id:raise ValueError('Prediction/geometry sample identity mismatch')
    source,target,score=prediction_arrays(predictions)
    try:
        row=core.evaluate_pair(pair_id,source,target,score,reference,mask0=mask0,mask1=mask1,width=width,height=height)
        row.update(geometry_solved=bool(row['solved']),registration_success=bool(row['success_at_5']),
                   metric_status='defined' if row['solved'] else 'geometry_failure',
                   observation_network_input_mask='image_valid_only',public_filter_mask='evaluation_support')
    except ValueError as error:
        row=dict(pair_id=pair_id,geometry_solved=None,registration_success=None,solved=None,rmse_px=None,
                 success_at_5=None,metric_status='invalid_evaluation_reference_or_input',error=str(error))
    result=dict(record,geometry=_json_safe(row),geometry_relation='unchanged_independent_core; no observation enters fitting')
    if data_identity is not None:result['data_identity']=data_identity
    return result


def summarize_observations(records,*,error_pool=None):
    records=list(records);ids=[r['sample_id'] for r in records]
    if len(ids)!=len(set(ids)):raise ValueError('Duplicate observed sample ID')
    def aggregate(path,numerator,denominator):
        available=[r[path] for r in records if r.get(path) is not None]
        n=sum(r[numerator] for r in available);d=sum(r[denominator] for r in available)
        return dict(numerator=n,denominator=d,ratio=ratio(n,d),available_pairs=len(available),missing_pairs=len(records)-len(available))
    summary=dict(schema_version=SCHEMA_VERSION,records=len(records),
        candidate_coverage=aggregate('candidate','effective_coverage_numerator','effective_coverage_denominator'),
        candidate_condition_window=aggregate('candidate','condition_window_inside_count','candidate_count'),
        native_windows=sum((r.get('local') or {}).get('windows',0) for r in records),
        status_counts=dict(Counter(r['output_status'] for r in records)),
        geometry_status_counts=dict(Counter((r.get('geometry') or {}).get('metric_status','not_evaluated') for r in records)))
    if error_pool is not None:
        expected=[r['sample_id'] for r in records if r.get('local') is not None]
        summary['native_supervised_errors']=error_pool.summary(expected)
    else:
        summary['native_supervised_errors']=dict(count=None,sum=None,median=None,p90=None,status='exact_error_pool_not_supplied')
    summary['coarse_ranking']={}
    for phase in ('before','after'):
        rows=[r['coarse_ranking'][phase] for r in records if r.get('coarse_ranking')]
        n=sum(r['denominator'] for r in rows)
        summary['coarse_ranking'][phase]=dict(denominator=n,rank1_numerator=sum(r['rank1_numerator'] for r in rows),
            rank1_ratio=ratio(sum(r['rank1_numerator'] for r in rows),n),
            topk_numerator=sum(r['topk_numerator'] for r in rows),topk_ratio=ratio(sum(r['topk_numerator'] for r in rows),n))
    return summary


def write_jsonl(path,records):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('w',encoding='utf-8') as handle:
        for record in records:handle.write(json.dumps(record,ensure_ascii=False,allow_nan=False,separators=(',',':'))+'\n')


def write_summary(path,summary):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(summary,ensure_ascii=False,allow_nan=False,indent=2)+'\n')


@torch.no_grad()
def build_batch_observations(output,request,*,references,supervision_masks,known_sources=None,
                              data_identities=None,error_pool=None,training_detail=None,**run_identity):
    """Explicit row/ID join; never interpret a flattened cross-pair match set."""
    pairs=output['pair_outputs'];batch=len(pairs)
    if references.shape!=(batch,3,3) or any(mask.shape[0]!=batch for mask in supervision_masks):
        raise ValueError('Observation reference/support batch mismatch')
    if data_identities is not None and set(data_identities)!=set(output['sample_ids']):
        raise ValueError('Observation data identity map does not match the batch')
    records=[]
    for index,pair in enumerate(pairs):
        masks=tuple(mask[index:index+1] for mask in supervision_masks)
        known=None if known_sources is None else known_sources[index]
        # Callers provide unchanged supervision configuration in the identity
        # envelope explicitly; no labels are inferred from candidate outputs.
        config=run_identity['supervision_config']
        labels=nominal_labels(pair,references[index],masks,config,known_source=known)
        identity={k:v for k,v in run_identity.items() if k!='supervision_config'}
        detail=None if training_detail is None else training_detail['pair_details'][index]
        if detail is not None and detail['sample_id']!=pair['sample_id']:raise ValueError('Training/observation identity mismatch')
        record=build_observation(pair,request,source_positive=labels['positive'],labels=labels,
            reference=references[index],supervision_masks=masks,sample_id=pair['sample_id'],
            data_identity=None if data_identities is None else data_identities[pair['sample_id']],
            error_pool=error_pool,training_detail=detail,**identity)
        if record is not None:record['batch_index']=index
        records.append(record)
    return records


@torch.no_grad()
def fixed_window_batch_diagnostic(model,output,manifests,image_masks,*,detail_limit=64):
    pairs={pair['sample_id']:pair for pair in output['pair_outputs']}
    if len({manifest.sample_id for manifest in manifests})!=len(manifests):raise ValueError('Duplicate fixed-window sample')
    records=[]
    for manifest in manifests:
        if manifest.sample_id not in pairs:raise ValueError('Fixed-window sample is absent from current batch')
        pair=pairs[manifest.sample_id];index=pair['batch_index']
        record=fixed_window_diagnostic(model,pair['features'],manifest,
                    tuple(mask[index:index+1] for mask in image_masks),detail_limit=detail_limit)
        record['batch_index']=index;records.append(record)
    return records
