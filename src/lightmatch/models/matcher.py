import time
import torch
from torch import nn
from lightmatch.geometry import Frame,supported
from .backbone.adapter import FeatureBackbone,split_features
from .context.simple import CrossContext
from .context.proto_trim import ProtoTrimContext
from .coarse.global_match import GlobalMatcher
from .fine.local import LocalRefiner

class LightMatch(nn.Module):
    def __init__(self,config):
        super().__init__();self.config=config
        ctx_cfg=dict(config['context'])
        self.context_type=ctx_cfg.pop('type', 'cross')
        if self.context_type=='cross' and config['semantic']['enabled']:
            raise ValueError('Real semantic provider not implemented in v0')
        self.backbone=FeatureBackbone(config['backbone'])
        if self.context_type=='proto_trim':
            self.context=ProtoTrimContext(config['backbone']['channels'][-1],**ctx_cfg)
        elif self.context_type=='cross':
            self.context=CrossContext(config['backbone']['channels'][-1],**ctx_cfg)
        else:
            raise ValueError(f'Unknown context type: {self.context_type}')
        self.coarse=GlobalMatcher(config['context']['dim'],config['coarse'])
        self.fine=LocalRefiner(config['backbone']['channels'][0],config['fine'])
    def _validate(self,image,mask):
        if image.ndim!=4 or (image.shape[0]<1 or image.shape[1]!=1) or min(image.shape[-2:])<16 or not image.is_floating_point() or not torch.isfinite(image).all() or image.min()<0 or image.max()>1:raise ValueError('Expected finite grayscale [B,1,H,W], B>=1 in [0,1], sides >=16')
        if mask is None:mask=torch.ones((image.shape[0],*image.shape[-2:]),dtype=torch.bool,device=image.device)
        if mask.shape!=(image.shape[0],*image.shape[-2:]) or mask.dtype!=torch.bool or mask.device!=image.device:raise ValueError('Mask must be boolean [B,H,W] on image device')
        return mask
    def forward(self,image0,image1,*,image_valid_mask0=None,image_valid_mask1=None,frame0=None,frame1=None,diagnostics=False,observation=None,sample_ids=None):
        # Deliberately no GT/label/dictionary input accepted.
        mask0=self._validate(image0,image_valid_mask0);mask1=self._validate(image1,image_valid_mask1)
        if image0.device!=image1.device:raise ValueError('Image devices differ')
        if image0.shape[0]!=image1.shape[0]:raise ValueError('Input pair batch sizes differ')
        batch=image0.shape[0]
        if sample_ids is not None and (len(sample_ids)!=batch or len(set(sample_ids))!=batch or
                any(not isinstance(value,str) or not value for value in sample_ids)):
            raise ValueError('Unique nonempty sample IDs are required for every batch row')
        if batch>1 and sample_ids is None:raise ValueError('Batched forward requires explicit sample_ids')
        stages={}
        def stage(name,fn):
            if diagnostics and image0.is_cuda:torch.cuda.synchronize(image0.device)
            start=time.perf_counter() if diagnostics else 0
            value=fn()
            if diagnostics:
                if image0.is_cuda:torch.cuda.synchronize(image0.device)
                stages[name]=(time.perf_counter()-start)*1000
            return value
        # Exactly one backbone call per modality, each receiving B actual images.
        f0,f1=stage('feature_extraction',lambda:(self.backbone(image0,mask0,'optical'),self.backbone(image1,mask1,'sar')))
        def pair_frame(frame,index):
            if frame is None or isinstance(frame,Frame):return frame
            if len(frame)!=batch:raise ValueError('Coordinate-frame batch length mismatch')
            return frame[index]
        if batch==1:
            result=self._match_pair(f0,f1,image0,image1,mask0,mask1,pair_frame(frame0,0),pair_frame(frame1,0),stage,observation)
            if diagnostics:
                for name in ('window_sampling','local_enhancement','local_correlation_readout'):stages.setdefault(name,0.)
                result['diagnostics']['stage_ms']=stages
            if sample_ids is not None:result.update(sample_id=sample_ids[0],batch_index=0)
            return result
        pairs=[]
        for index,sample_id in enumerate(sample_ids):
            left,right=split_features(f0,index),split_features(f1,index)
            pair_stages={}
            def pair_stage(name,fn):
                value=stage(name,fn)
                if diagnostics:pair_stages[name]=stages[name]
                return value
            result=self._match_pair(left,right,image0[index:index+1],image1[index:index+1],
                mask0[index:index+1],mask1[index:index+1],pair_frame(frame0,index),pair_frame(frame1,index),
                pair_stage,observation,fine_caches=(f0['fine'],f1['fine']),batch_index=index)
            result.update(sample_id=sample_id,batch_index=index)
            if diagnostics:
                for name in ('window_sampling','local_enhancement','local_correlation_readout'):pair_stages.setdefault(name,0.)
            result['diagnostics']['stage_ms']=pair_stages
            pairs.append(result)
        counts=[len(pair['coarse_ids']) for pair in pairs]
        offsets=[0]
        for count in counts:offsets.append(offsets[-1]+count)
        device=image0.device
        result=dict(batch_size=batch,sample_ids=tuple(sample_ids),pair_outputs=pairs,
                    candidate_offsets=torch.tensor(offsets,device=device,dtype=torch.long),
                    candidate_batch_indices=torch.repeat_interleave(torch.arange(batch,device=device),
                                                torch.tensor(counts,device=device)),
                    coarse_ids=torch.cat([p['coarse_ids'] for p in pairs]),
                    status=[p['status'] for p in pairs],
                    diagnostics=dict(backbone_actual_batch=batch,feature_extraction_ms=stages.get('feature_extraction')))
        for key in ('source_xy','target_xy','confidence','valid'):result[key]=torch.cat([p[key] for p in pairs])
        return result

    def _match_pair(self,f0,f1,image0,image1,mask0,mask1,frame0,frame1,stage,observation,
                    *,fine_caches=None,batch_index=None):
        # Pairwise variable-length path. Context/candidate decisions never see
        # another sample's locations. B=1 keeps the old arithmetic/return keys.
        capture_observation=False
        capture_ranking=False
        if observation is not None:
            from lightmatch.observation import request_config
            observation=request_config(observation)
            capture_observation=observation.mode!='off'
            capture_ranking=capture_observation and 'ranking' in observation.items
        proto_aux=None
        if self.context_type=='proto_trim':
            if capture_ranking:
                a,b,a_before,b_before,proto_aux=stage('coarse_context',lambda:self.context(f0,f1,capture=True,return_aux=True))
            else:
                a,b,proto_aux=stage('coarse_context',lambda:self.context(f0,f1,return_aux=True))
            f0=dict(f0,coarse_xy=proto_aux['xy0'],coarse_valid=proto_aux['valid0'])
            f1=dict(f1,coarse_xy=proto_aux['xy1'],coarse_valid=proto_aux['valid1'])
        else:
            if capture_ranking:
                a,b,a_before,b_before=stage('coarse_context',lambda:self.context(f0,f1,capture=True))
            else:
                a,b=stage('coarse_context',lambda:self.context(f0,f1))
        coarse=stage('coarse_correlation_selection',lambda:self.coarse(a,b,f0['coarse_valid'],f1['coarse_valid']))
        ids=coarse['ids'];xy0=f0['coarse_xy'][ids[:,0]];xy1=f1['coarse_xy'][ids[:,1]]
        if len(ids):
            cache0,cache1=(f0['fine'],f1['fine']) if fine_caches is None else fine_caches
            batch_ids=None if fine_caches is None else torch.full((len(ids),),batch_index,device=xy0.device,dtype=torch.long)
            p0,pos0,p1,pos1=stage('window_sampling',lambda:(*self.fine.sample(cache0,xy0,batch_indices=batch_ids),*self.fine.sample(cache1,xy1,batch_indices=batch_ids)))
            e0,e1=stage('local_enhancement',lambda:self.fine.enhance_windows(p0,p1))
            fine=stage('local_correlation_readout',lambda:self.fine.readout(e0,e1,pos0,pos1,mask0,mask1))
        else:
            fine=self.fine(f0['fine'],f1['fine'],xy0,xy1,mask0,mask1)
        frame0=frame0 or Frame(tuple(image0.shape[-2:]),torch.eye(3,device=image0.device))
        frame1=frame1 or Frame(tuple(image1.shape[-2:]),torch.eye(3,device=image1.device))
        source=frame0.restore(fine['source_input']);target=frame1.restore(fine['target_input'])
        valid=fine['valid']
        for points,frame in ((source,frame0),(target,frame1)):
            h,w=frame.original_hw;valid=valid&torch.isfinite(points).all(-1)&((points>=0)&(points<=points.new_tensor([w-1,h-1]))).all(-1)
        score=coarse['confidence'][ids[:,0],ids[:,1]]*fine['local_score']
        state='ok' if valid.any() else ('all_invalid' if not f0['coarse_valid'].any() or not f1['coarse_valid'].any() else 'no_valid_matches')
        result=dict(source_xy=source,target_xy=target,confidence=score,valid=valid,status=state,coarse_ids=ids,candidate_origin='inference_only',features=(f0,f1),coarse=coarse,fine=fine,diagnostics=dict(input_mask_kind='image_valid_mask_only',local_rejection='not_implemented_support_check_only',stage_ms={},features=[f0['metadata'],f1['metadata']],coarse_matrix_shape=list(coarse['logits'].shape),candidate_count=len(ids),enhanced_shape=self.fine.last_enhanced_shape))
        if proto_aux is not None:
            result['proto_aux']=proto_aux
        if capture_observation:
            result['observation_capture']={
                'source_valid0':f0['coarse_valid'].detach(), 'source_valid1':f1['coarse_valid'].detach(),
                'source_xy0':f0['coarse_xy'].detach(), 'source_xy1':f1['coarse_xy'].detach(),
                'input_hw0':tuple(f0['metadata']['input_hw']), 'input_hw1':tuple(f1['metadata']['input_hw']),
                'fine_window_side':self.fine.cfg['window'],
                'target_input_to_original':torch.linalg.inv(frame1.original_to_input).detach(),
            }
            if capture_ranking:
                result['observation_capture'].update(coarse_before0=a_before.detach(),coarse_before1=b_before.detach(),
                                                     coarse_after0=a.detach(),coarse_after1=b.detach())
        return result
