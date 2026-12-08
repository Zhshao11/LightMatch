"""Framework-independent contract only. No teacher, image loader or model import.

Actual teacher wrappers remain unimplemented until weight/class provenance is
verified. Inputs here must already be mapped to experiment coordinates by the
official output path. Unit tests use synthetic arrays only.
"""
import hashlib
import numpy as np


def gray_to_rgb_shape_only(gray):
    gray=np.asarray(gray)
    if gray.ndim!=2 or gray.dtype!=np.uint8:raise ValueError('Expected native uint8 grayscale')
    return np.repeat(gray[...,None],3,axis=2)


def postprocess_native(scores,*,kind,class_by_channel,class_contract_verified,
                       image_valid,geometry_valid):
    if not class_contract_verified:raise PermissionError('BLOCKED_CLASS_PROVENANCE')
    scores=np.asarray(scores)
    if scores.ndim!=3 or not np.isfinite(scores).all():raise ValueError('Finite native HWC scores required')
    h,w,c=scores.shape
    if len(class_by_channel)!=c or any(v is None or not isinstance(v,(int,np.integer)) or v < -1 for v in class_by_channel):
        raise ValueError('Every output channel needs an explicit common ID or ignore=-1')
    if kind=='logits':
        shifted=scores-scores.max(axis=-1,keepdims=True);exponential=np.exp(shifted)
        probabilities=exponential/exponential.sum(axis=-1,keepdims=True)
    elif kind=='probabilities':
        if (scores<0).any() or (scores>1).any() or not np.allclose(scores.sum(-1),1.,atol=1e-5,rtol=0):
            raise ValueError('Invalid probability distribution')
        probabilities=scores
    else:raise ValueError('Expected logits or probabilities')
    image_valid=np.asarray(image_valid);geometry_valid=np.asarray(geometry_valid)
    if any(m.shape!=(h,w) or m.dtype!=bool for m in (image_valid,geometry_valid)):
        raise ValueError('Boolean masks must be on the same native grid')
    # Argmax is over ALL channels, including unknown; never renormalize a subset.
    native_id=probabilities.argmax(axis=-1)
    common=np.asarray(class_by_channel,dtype=np.int64)[native_id]
    valid=image_valid&geometry_valid&(common!=-1)
    common=np.where(valid,common,-1)
    return dict(labels=common,semantic_valid=valid,native_class_id=native_id,
                confidence_raw_max=probabilities.max(axis=-1),
                confidence_interpretation='uncalibrated full-channel maximum; validity is separate')


def snapshot_named_state(named_state):
    """Caller must enumerate complete framework state, including BN buffers."""
    result={}
    for name,value in named_state.items():
        a=np.asarray(value)
        result[name]=dict(dtype=str(a.dtype),shape=list(a.shape),sha256=hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest())
    return result


def assert_state_unchanged(before,named_state):
    after=snapshot_named_state(named_state)
    changed=sorted(set(before)^set(after))
    changed+=sorted(k for k in set(before)&set(after) if before[k]!=after[k])
    if changed:raise RuntimeError('ZERO_UPDATE_STATE_CHANGED: '+','.join(changed))
    return dict(all_named_state_unchanged=True,tensors=len(after))
