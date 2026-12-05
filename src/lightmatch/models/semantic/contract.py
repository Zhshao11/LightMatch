from dataclasses import dataclass
from typing import Literal,Protocol
import torch

@dataclass(frozen=True)
class SemanticPacket:
    values: torch.Tensor
    kind: Literal['class_distribution','embedding']
    image_valid: torch.Tensor
    semantic_available: torch.Tensor
    reliability: torch.Tensor
    sample_id: str
    modality: str
    grid_id: str
    preprocessing_id: str
    semantic_space_id: str
    def validate(self):
        if self.kind not in ('class_distribution','embedding') or self.values.ndim!=3: raise ValueError('Semantic representation')
        shape=self.values.shape[1:]
        if any(x.shape!=shape for x in (self.image_valid,self.semantic_available,self.reliability)):raise ValueError('Semantic masks/grid disagree')
        if not all((self.sample_id,self.grid_id,self.preprocessing_id,self.semantic_space_id)) or self.modality not in ('optical','sar'):raise ValueError('Missing semantic identity')
        if self.image_valid.dtype!=torch.bool or self.semantic_available.dtype!=torch.bool:raise ValueError('Mask dtype')
        if (self.semantic_available & ~self.image_valid).any():raise ValueError('Semantic availability exceeds image support')
        if not torch.isfinite(self.values).all() or not torch.isfinite(self.reliability).all() or ((self.reliability<0)|(self.reliability>1)).any():raise ValueError('Invalid semantics')
        if self.kind=='class_distribution' and ((self.values<0).any() or not torch.allclose(self.values.sum(0)[self.semantic_available],torch.ones_like(self.reliability[self.semantic_available]),atol=1e-5)):raise ValueError('Not a distribution')

class SemanticProvider(Protocol):
    def provide(self,image:torch.Tensor,metadata:dict)->SemanticPacket: ...
class ContextProvider(Protocol):
    def __call__(self,features0:dict,features1:dict)->tuple[torch.Tensor,torch.Tensor]: ...
