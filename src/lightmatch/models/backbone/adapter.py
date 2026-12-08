import copy
import torch
from torch import nn
from .repvgg import RepVGGBlock
from .directional import RepDirectionBlock
from lightmatch.geometry import grid,supported

class FeatureBackbone(nn.Module):
    """Two independent stems/BN states; trunk conv Parameter objects are shared."""
    def __init__(self,cfg):
        super().__init__()
        if not (cfg['separate_stems'] and cfg['share_trunk_convolutions']) or cfg['share_normalization_statistics'] or cfg['share_normalization_affine'] or cfg['deploy']:
            raise ValueError('v0 supports only audited separate-BN, shared-trunk training form')
        a,b,c=cfg['channels']
        self.optical=nn.ModuleList([RepVGGBlock(1,a,3,2,1),RepVGGBlock(a,b,3,2,1),RepVGGBlock(b,c,3,2,1)])
        self.sar=copy.deepcopy(self.optical)
        if cfg.get('directional_sar_stem', False):
            self.sar[0]=RepDirectionBlock(1,a,stride=2,deploy=False)
        for left,right in zip(self.optical[1:],self.sar[1:]):
            right.rbr_dense.conv.weight=left.rbr_dense.conv.weight
            right.rbr_1x1.conv.weight=left.rbr_1x1.conv.weight
    def forward(self,image,mask,modality):
        layers=self.optical if modality=='optical' else self.sar
        x=image*mask[:,None].to(image)
        shallow=layers[0](x); middle=layers[1](shallow); coarse=layers[2](middle)
        points=grid(coarse.shape[-2:],8,image.device)
        return dict(coarse=coarse,fine=shallow,coarse_xy=points,
                    coarse_valid=(supported(mask,points) if image.shape[0]==1 else torch.stack([supported(mask[i:i+1],points) for i in range(image.shape[0])])),mask=mask,
                    metadata=dict(input_hw=list(image.shape[-2:]),fine_hw=list(shallow.shape[-2:]),middle_hw=list(middle.shape[-2:]),coarse_hw=list(coarse.shape[-2:]),channels=[shallow.shape[1],middle.shape[1],coarse.shape[1]],strides=[2,4,8],center_offset_xy=[0,0]))


def split_features(features,index):
    """A graph-preserving view of a single pair, after the genuinely batched CNN.

    The batch index is retained explicitly. Coarse positions are the common
    per-raster grid, never concatenated across images.
    """
    batch=features['coarse'].shape[0]
    if not 0<=index<batch:raise IndexError('Feature batch index')
    valid=features['coarse_valid']
    return dict(coarse=features['coarse'][index:index+1],fine=features['fine'][index:index+1],
                coarse_xy=features['coarse_xy'],coarse_valid=valid if batch==1 else valid[index],
                mask=features['mask'][index:index+1],metadata=features['metadata'],batch_index=index)
