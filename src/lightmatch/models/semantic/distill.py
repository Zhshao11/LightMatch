import torch
import torch.nn as nn
import torch.nn.functional as F
from lightmatch.geometry import sample_map


class BaseDistillationTeacher(nn.Module):
    """External train-only teacher interface. Never included inside LightMatch state_dict."""

    def extract_grid_features(self, image: torch.Tensor, xy: torch.Tensor, input_hw: tuple, modality: str) -> torch.Tensor:
        raise NotImplementedError


class SyntheticSemanticTeacher(BaseDistillationTeacher):
    """Lightweight deterministic teacher for CPU unit tests and offline verification."""

    def __init__(self, out_dim: int = 64):
        super().__init__()
        self.out_dim = out_dim
        self.register_buffer('proj', torch.linspace(0.5, 2.0, out_dim).view(1, out_dim, 1, 1))

    @torch.no_grad()
    def extract_grid_features(self, image: torch.Tensor, xy: torch.Tensor, input_hw: tuple, modality: str) -> torch.Tensor:
        # Smooth multi-scale grayscale representation mimicking coarse semantic descriptors.
        blurred = F.avg_pool2d(image, kernel_size=7, stride=1, padding=3)
        grad_x = blurred[:, :, :, 1:] - blurred[:, :, :, :-1]
        grad_x = F.pad(grad_x, [0, 1, 0, 0])
        grad_y = blurred[:, :, 1:, :] - blurred[:, :, :-1, :]
        grad_y = F.pad(grad_y, [0, 0, 0, 1])
        mag = (grad_x.square() + grad_y.square() + 1e-6).sqrt()
        base = torch.cat([blurred, mag], dim=1)
        feat = (base[:, :1] * self.proj[:, :self.out_dim // 2])
        feat2 = (base[:, 1:2] * self.proj[:, self.out_dim // 2:])
        fmap = torch.cat([feat, feat2], dim=1)
        sampled = sample_map(fmap, xy, stride=1)  # [N, out_dim]
        return F.normalize(sampled, dim=-1)


class DINOv2SubspaceTeacher(BaseDistillationTeacher):
    """Frozen DINOv2 ViT-S/14 train-only teacher for relational semantic subspace distillation."""

    def __init__(self, weights_path: str, device: str = 'cpu', resize_hw: tuple = (252, 252)):
        super().__init__()
        import timm
        self.resize_hw = tuple(int(v) for v in resize_hw)
        if len(self.resize_hw) != 2 or any(v < 14 or v % 14 for v in self.resize_hw):
            raise ValueError('Teacher resize_hw must contain two positive patch14 multiples')
        self.backbone = timm.create_model(
            'vit_small_patch14_dinov2.lvd142m', pretrained=False, num_classes=0,
            img_size=self.resize_hw,
        )
        state = torch.load(weights_path, map_location='cpu', weights_only=True)
        if 'model' in state:
            state = state['model']
        state = dict(state)
        # Official DINO mask token is unused by timm image inference. Nothing else is omitted.
        dropped = ['mask_token'] if 'mask_token' in state else []
        for key in dropped:
            if tuple(state[key].shape) != (1, self.backbone.num_features):
                raise ValueError('Unexpected DINO mask_token shape')
            del state[key]
        pos = state['pos_embed']
        count = pos.shape[1] - 1
        side = int(round(count ** 0.5))
        if side * side != count:
            raise ValueError('Expected official square DINO patch positional grid')
        th, tw = self.resize_hw[0] // 14, self.resize_hw[1] // 14
        if (side, side) != (th, tw):
            grid = pos[:, 1:].reshape(1, side, side, -1).permute(0, 3, 1, 2)
            grid = F.interpolate(grid, size=(th, tw), mode='bicubic', align_corners=False)
            state['pos_embed'] = torch.cat([pos[:, :1], grid.permute(0, 2, 3, 1).reshape(1, th * tw, -1)], dim=1)
        loaded = self.backbone.load_state_dict(state, strict=True)
        self.load_audit = dict(strict=True, omitted_noninference_keys=dropped,
                               missing=list(loaded.missing_keys), unexpected=list(loaded.unexpected_keys),
                               resize_hw=self.resize_hw, patch_grid=(th, tw))
        for p in self.backbone.parameters():
            p.requires_grad_(False)
        self.backbone.eval().to(device)
        mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)
        self.register_buffer('mean', mean)
        self.register_buffer('std', std)

    @torch.no_grad()
    def extract_grid_features(self, image: torch.Tensor, xy: torch.Tensor, input_hw: tuple, modality: str) -> torch.Tensor:
        if image.ndim != 4 or image.shape[:2] != (1, 1) or tuple(image.shape[-2:]) != tuple(input_hw):
            raise ValueError('Teacher expects own-side grayscale B1 image in declared input coordinates')
        self.backbone.eval()
        rgb = image.repeat(1, 3, 1, 1)
        resized = F.interpolate(rgb, size=self.resize_hw, mode='bilinear', align_corners=False)
        normed = (resized - self.mean.to(image.device)) / self.std.to(image.device)
        tokens = self.backbone.forward_features(normed)
        patch_tokens = tokens[:, self.backbone.num_prefix_tokens:]
        th, tw = self.resize_hw[0] // 14, self.resize_hw[1] // 14
        fmap = patch_tokens.transpose(1, 2).reshape(1, -1, th, tw)
        # Half-pixel resize followed by patch14 centers at 6.5 + 14*j.
        scaled_xy = self.patch_coordinates(xy, input_hw, (th, tw))
        # Explicit border replication outside patch-center hull; no zero feature attenuation.
        scaled_xy = torch.minimum(torch.maximum(scaled_xy, torch.zeros_like(scaled_xy)),
                                  scaled_xy.new_tensor([tw - 1, th - 1]))
        sampled = sample_map(fmap, scaled_xy, stride=1)
        return F.normalize(sampled, dim=-1)

    @staticmethod
    def patch_coordinates(xy, input_hw, grid_hw):
        h, w = input_hw
        th, tw = grid_hw
        return (xy + 0.5) * xy.new_tensor([tw / w, th / h]) - 0.5
