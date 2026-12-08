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
        self.resize_hw = tuple(resize_hw)
        self.backbone = timm.create_model('vit_small_patch14_dinov2.lvd142m', pretrained=False, num_classes=0)
        state = torch.load(weights_path, map_location='cpu', weights_only=True)
        if 'model' in state:
            state = state['model']
        # Adjust positional embedding if resize_hw != default 518
        if 'pos_embed' in state and state['pos_embed'].shape != self.backbone.pos_embed.shape:
            pos = state['pos_embed']
            cls_pos, grid_pos = pos[:, :1], pos[:, 1:]
            gh = gw = int(round(grid_pos.shape[1] ** 0.5))
            th, tw = self.resize_hw[0] // 14, self.resize_hw[1] // 14
            grid_pos = grid_pos.reshape(1, gh, gw, -1).permute(0, 3, 1, 2)
            grid_pos = F.interpolate(grid_pos, size=(th, tw), mode='bicubic', align_corners=False)
            grid_pos = grid_pos.permute(0, 2, 3, 1).reshape(1, th * tw, -1)
            state['pos_embed'] = torch.cat([cls_pos, grid_pos], dim=1)
            # Also resize backbone pos_embed to match
            self.backbone.pos_embed = nn.Parameter(torch.empty_like(state['pos_embed']), requires_grad=False)
            self.backbone.patch_embed.img_size = self.resize_hw
            self.backbone.patch_embed.grid_size = (th, tw)
            self.backbone.patch_embed.num_patches = th * tw
        self.backbone.load_state_dict(state, strict=False)
        for p in self.backbone.parameters():
            p.requires_grad_(False)
        self.backbone.eval().to(device)
        mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)
        self.register_buffer('mean', mean)
        self.register_buffer('std', std)

    @torch.no_grad()
    def extract_grid_features(self, image: torch.Tensor, xy: torch.Tensor, input_hw: tuple, modality: str) -> torch.Tensor:
        # image: [1, 1, H, W] in [0, 1]
        rgb = image.repeat(1, 3, 1, 1)
        resized = F.interpolate(rgb, size=self.resize_hw, mode='bilinear', align_corners=False)
        normed = (resized - self.mean.to(image.device)) / self.std.to(image.device)
        tokens = self.backbone.forward_features(normed)
        patch_tokens = tokens[:, self.backbone.num_prefix_tokens:]
        th, tw = self.resize_hw[0] // 14, self.resize_hw[1] // 14
        fmap = patch_tokens.transpose(1, 2).reshape(1, -1, th, tw)
        # Map input_hw coordinates to patch-grid coordinates (stride=1 in resized grid).
        h_in, w_in = input_hw
        scaled_xy = xy.clone()
        scaled_xy[:, 0] = xy[:, 0] / max(w_in - 1, 1) * (tw - 1)
        scaled_xy[:, 1] = xy[:, 1] / max(h_in - 1, 1) * (th - 1)
        sampled = sample_map(fmap, scaled_xy, stride=1)
        return F.normalize(sampled, dim=-1)
