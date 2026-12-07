from . import registration_metrics as core
from dataclasses import dataclass
import numpy as np

@dataclass(frozen=True)
class ResourcePair:
    """Separate inference image validity from protocol-only public filtering.

    mask0/1 properties exist solely for the unchanged metric core's public
    filtering API. prepare_image_pair never reads those properties for this type.
    """
    pair_id: str
    image0: np.ndarray
    image1: np.ndarray
    image_valid_mask0: np.ndarray
    image_valid_mask1: np.ndarray
    evaluation_support_mask0: np.ndarray
    evaluation_support_mask1: np.ndarray
    @property
    def mask0(self):return self.evaluation_support_mask0
    @property
    def mask1(self):return self.evaluation_support_mask1


def prediction_arrays(output):
    if 'pair_outputs' in output:raise ValueError('Split batched predictions before geometry; use batch_prediction_arrays')
    valid=output['valid']
    return tuple(output[k][valid].detach().double().cpu().numpy() for k in ('source_xy','target_xy','confidence'))

def evaluate(output,pair_id,reference,mask0=None,mask1=None):
    source,target,score=prediction_arrays(output)
    return core.evaluate_pair(pair_id,source,target,score,reference,mask0=mask0,mask1=mask1)

def prepare_image_pair(pair,device):
    import torch
    result={}
    for i in (0,1):
        image=np.asarray(getattr(pair,f'image{i}'))
        if image.ndim!=2 or image.dtype!=np.uint8:raise ValueError('Expected CPU uint8 grayscale raster')
        result[f'image{i}']=torch.from_numpy(image.copy())[None,None].float().div_(255).to(device)
        # Legacy InferencePair is allowed only for explicitly synthetic contracts.
        value=(getattr(pair,f'image_valid_mask{i}') if isinstance(pair,ResourcePair)
               else getattr(pair,f'mask{i}'))
        if value is None:value=np.ones(image.shape,dtype=bool)
        value=np.asarray(value)
        if value.shape!=image.shape or value.dtype!=bool:raise ValueError('Explicit boolean image validity required')
        result[f'image_valid_mask{i}']=torch.from_numpy(value.copy())[None].to(device)
    return result


def forward_fn(model,prepared):
    from lightmatch.data.inputs import prediction_inputs
    return prediction_arrays(model(**prediction_inputs(prepared)))


def resource_bundle(model,samples,metadata):
    """No image loading. Reference support is evaluation-only, never in samples."""
    from lightmatch.data.inputs import MASK_POLICY
    if (not metadata.get('resource_scope') or not metadata.get('checkpoint_sha256')
            or metadata.get('input_mask_policy')!=MASK_POLICY):
        raise ValueError('Explicit resource/checkpoint/reference-free image-mask policy required')
    if metadata['resource_scope']=='module_train_partition_quick8_v3':
        import json,numpy as np
        from pathlib import Path
        root=Path(__file__).resolve().parents[3]
        from lightmatch.data.protocol import module_resource_manifest
        manifest=module_resource_manifest(root)
        expected=manifest['pair_ids']
        if metadata.get('resource_manifest_sha256')!=manifest['manifest_sha256']:
            raise ValueError('Resource saved-instance manifest identity mismatch')
        if [p.pair_id for p in samples]!=expected:
            raise ValueError('Resource inputs differ from the frozen ordered module eight instances')
        if any(not isinstance(p,ResourcePair) for p in samples):
            raise ValueError('Module resources require separate image/evaluation mask fields')
        for pair,record in zip(samples,manifest['ordered_instances']):
            support=core.reference_support(record['instance']['A_forward'])
            for i in (0,1):
                image=np.asarray(getattr(pair,f'image{i}'))
                valid=np.asarray(getattr(pair,f'image_valid_mask{i}'))
                evaluation=np.asarray(getattr(pair,f'evaluation_support_mask{i}'))
                if image.shape!=(256,256) or image.dtype!=np.uint8 or valid.shape!=image.shape or valid.dtype!=bool or not valid.all():
                    raise ValueError('Module resource rasters need full reference-free image validity')
                if evaluation.dtype!=bool or not np.array_equal(evaluation,support[i]):
                    raise ValueError('Public-filter support differs from frozen evaluation instance')
    elif metadata['resource_scope']!='synthetic_contract_only':
        raise ValueError('Only the reviewed module-eight track or synthetic contracts are supported here')
    return dict(model=model,samples=samples,prepare_inputs=prepare_image_pair,
                forward_fn=forward_fn,opaque_ops_present=False,opaque_specs=(),metadata=metadata)


def batch_prediction_arrays(output):
    return {pair['sample_id']:prediction_arrays(pair) for pair in output['pair_outputs']}
