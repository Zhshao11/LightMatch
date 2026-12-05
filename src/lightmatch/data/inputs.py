"""Keep reference-derived support out of prediction inputs."""
import numpy as np
import torch
from lightmatch.evaluation.registration_metrics import reference_support

IMAGE_KEYS = ('image0', 'image1', 'image_valid_mask0', 'image_valid_mask1')
MASK_POLICY = 'raster_support_only_no_reference_v1'


def split_support_masks(reference, height=256, width=256):
    """Generated raster is the image domain; reference support is a separate label.

    No thresholding of black image pixels: zero intensity is not a NoData label.
    External resize/crop/padding callers must supply their own image-valid masks.
    """
    support = reference_support(reference, width=width, height=height)
    masks = {}
    for side in (0, 1):
        masks[f'image_valid_mask{side}'] = torch.ones(1, height, width, dtype=torch.bool)
        for use in ('supervision', 'evaluation'):
            masks[f'{use}_support_mask{side}'] = torch.from_numpy(
                np.array(support[side], dtype=bool, copy=True))[None]
    return masks


def prediction_inputs(sample, device=None):
    """Explicit allowlist; no matrix, pair supervision, or evaluation support."""
    if any(key not in sample for key in IMAGE_KEYS):
        raise ValueError('Explicit image-valid inference contract is required')
    return {key: sample[key].to(device) if device is not None else sample[key]
            for key in IMAGE_KEYS}


def supervision_masks(sample, device=None):
    return tuple(sample[f'supervision_support_mask{i}'].to(device)
                 if device is not None else sample[f'supervision_support_mask{i}']
                 for i in (0, 1))
