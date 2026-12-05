from . import registration_metrics as core

def prediction_arrays(output):
    valid=output['valid']
    return tuple(output[k][valid].detach().double().cpu().numpy() for k in ('source_xy','target_xy','confidence'))

def evaluate(output,pair_id,reference,mask0=None,mask1=None):
    source,target,score=prediction_arrays(output)
    return core.evaluate_pair(pair_id,source,target,score,reference,mask0=mask0,mask1=mask1)

def prepare_image_pair(pair,device):
    # InferencePair.mask fields are explicitly image-valid masks in this adapter.
    tensors=core.prepare_grayscale(pair,device)
    import torch
    result={key:tensors[key] for key in ('image0','image1')}
    for i in (0,1):
        value=tensors.get(f'mask{i}')
        if value is None:value=torch.ones(result[f'image{i}'].shape[0],*result[f'image{i}'].shape[-2:],dtype=torch.bool,device=device)
        if value.ndim==2:value=value[None]
        result[f'image_valid_mask{i}']=value.bool()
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
        if any(mask is not None and not np.asarray(mask).all() for p in samples for mask in (p.mask0,p.mask1)):
            raise ValueError('Unpadded module rasters use full image validity; reference warp support is evaluation-only')
    elif metadata['resource_scope']!='synthetic_contract_only':
        raise ValueError('Only the reviewed module-eight track or synthetic contracts are supported here')
    return dict(model=model,samples=samples,prepare_inputs=prepare_image_pair,
                forward_fn=forward_fn,opaque_ops_present=False,opaque_specs=(),metadata=metadata)
