from . import registration_metrics as core

def prediction_arrays(output):
    valid=output['valid']
    return tuple(output[k][valid].detach().double().cpu().numpy() for k in ('source_xy','target_xy','confidence'))

def evaluate(output,pair_id,reference,mask0=None,mask1=None):
    source,target,score=prediction_arrays(output)
    return core.evaluate_pair(pair_id,source,target,score,reference,mask0=mask0,mask1=mask1)

def forward_fn(model,prepared):
    # For the unmodified resource toolkit: full native forward, no geometry twice.
    for key in ('mask0','mask1'):
        if key in prepared and prepared[key].ndim==2:prepared[key]=prepared[key][None].bool()
    return prediction_arrays(model(**prepared))

def resource_bundle(model,samples,metadata):
    """Caller supplies CPU uint8 InferencePairs after agreeing the resource scope.

    No image loading, synthetic substitution or hidden checkpoint here.
    """
    if not metadata.get('resource_scope') or not metadata.get('checkpoint_sha256'):
        raise ValueError('Explicit resource scope and checkpoint identity required')
    return dict(model=model,samples=samples,prepare_inputs=core.prepare_grayscale,
                forward_fn=forward_fn,opaque_ops_present=False,opaque_specs=(),metadata=metadata)
