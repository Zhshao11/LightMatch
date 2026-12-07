import time
import torch
from torch import nn
from lightmatch.geometry import Frame,supported
from .backbone.adapter import FeatureBackbone
from .context.simple import CrossContext
from .coarse.global_match import GlobalMatcher
from .fine.local import LocalRefiner

class LightMatch(nn.Module):
    def __init__(self,config):
        super().__init__();self.config=config
        if config['semantic']['enabled']: raise ValueError('Real semantic provider not implemented in v0')
        self.backbone=FeatureBackbone(config['backbone'])
        self.context=CrossContext(config['backbone']['channels'][-1],**config['context'])
        self.coarse=GlobalMatcher(config['context']['dim'],config['coarse'])
        self.fine=LocalRefiner(config['backbone']['channels'][0],config['fine'])
    def _validate(self,image,mask):
        if image.ndim!=4 or image.shape[:2]!=(1,1) or min(image.shape[-2:])<16 or not image.is_floating_point() or not torch.isfinite(image).all() or image.min()<0 or image.max()>1:raise ValueError('Expected one finite grayscale [1,1,H,W] in [0,1], sides >=16')
        if mask is None:mask=torch.ones((1,*image.shape[-2:]),dtype=torch.bool,device=image.device)
        if mask.shape!=(1,*image.shape[-2:]) or mask.dtype!=torch.bool or mask.device!=image.device:raise ValueError('Mask must be boolean [1,H,W] on image device')
        return mask
    def forward(self,image0,image1,*,image_valid_mask0=None,image_valid_mask1=None,frame0=None,frame1=None,diagnostics=False,observation=None):
        # Deliberately no GT/label/dictionary input accepted.
        mask0=self._validate(image0,image_valid_mask0);mask1=self._validate(image1,image_valid_mask1)
        if image0.device!=image1.device:raise ValueError('Image devices differ')
        stages={}
        def stage(name,fn):
            if diagnostics and image0.is_cuda:torch.cuda.synchronize(image0.device)
            start=time.perf_counter() if diagnostics else 0
            value=fn()
            if diagnostics:
                if image0.is_cuda:torch.cuda.synchronize(image0.device)
                stages[name]=(time.perf_counter()-start)*1000
            return value
        f0,f1=stage('feature_extraction',lambda:(self.backbone(image0,mask0,'optical'),self.backbone(image1,mask1,'sar')))
        capture_observation=False
        capture_ranking=False
        if observation is not None:
            from lightmatch.observation import request_config
            observation=request_config(observation)
            capture_observation=observation.mode!='off'
            capture_ranking=capture_observation and 'ranking' in observation.items
        if capture_ranking:
            a,b,a_before,b_before=stage('coarse_context',lambda:self.context(f0,f1,capture=True))
        else:
            a,b=stage('coarse_context',lambda:self.context(f0,f1))
        coarse=stage('coarse_correlation_selection',lambda:self.coarse(a,b,f0['coarse_valid'],f1['coarse_valid']))
        ids=coarse['ids'];xy0=f0['coarse_xy'][ids[:,0]];xy1=f1['coarse_xy'][ids[:,1]]
        if len(ids):
            p0,pos0,p1,pos1=stage('window_sampling',lambda:(*self.fine.sample(f0['fine'],xy0),*self.fine.sample(f1['fine'],xy1)))
            e0,e1=stage('local_enhancement',lambda:self.fine.enhance_windows(p0,p1))
            fine=stage('local_correlation_readout',lambda:self.fine.readout(e0,e1,pos0,pos1,mask0,mask1))
        else:
            fine=self.fine(f0['fine'],f1['fine'],xy0,xy1,mask0,mask1)
            if diagnostics:stages.update(window_sampling=0.,local_enhancement=0.,local_correlation_readout=0.)
        frame0=frame0 or Frame(tuple(image0.shape[-2:]),torch.eye(3,device=image0.device))
        frame1=frame1 or Frame(tuple(image1.shape[-2:]),torch.eye(3,device=image1.device))
        source=frame0.restore(fine['source_input']);target=frame1.restore(fine['target_input'])
        valid=fine['valid']
        for points,frame in ((source,frame0),(target,frame1)):
            h,w=frame.original_hw;valid=valid&torch.isfinite(points).all(-1)&((points>=0)&(points<=points.new_tensor([w-1,h-1]))).all(-1)
        score=coarse['confidence'][ids[:,0],ids[:,1]]*fine['local_score']
        state='ok' if valid.any() else ('all_invalid' if not f0['coarse_valid'].any() or not f1['coarse_valid'].any() else 'no_valid_matches')
        result=dict(source_xy=source,target_xy=target,confidence=score,valid=valid,status=state,coarse_ids=ids,candidate_origin='inference_only',features=(f0,f1),coarse=coarse,fine=fine,diagnostics=dict(input_mask_kind='image_valid_mask_only',local_rejection='not_implemented_support_check_only',stage_ms=stages,features=[f0['metadata'],f1['metadata']],coarse_matrix_shape=list(coarse['logits'].shape),candidate_count=len(ids),enhanced_shape=self.fine.last_enhanced_shape))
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
