import math
import torch
from torch import nn
import torch.nn.functional as F
from lightmatch.geometry import supported


class _BidirectionalAxisScan(nn.Module):
    """Deterministic gated axis scan: O(L log L) work, O(log L) Python stages."""

    def __init__(self, channels: int):
        super().__init__()
        self.dwconv = nn.Conv1d(channels, channels, kernel_size=3, padding=1, groups=channels)
        self.gate_proj = nn.Linear(channels, channels * 2)
        self.out_proj = nn.Linear(channels, channels)

    def _scan_seq(self, x: torch.Tensor, decay: torch.Tensor) -> torch.Tensor:
        # Exact parallel Hillis-Steele associative scan for h_t = decay_t * h_{t-1} + (1 - decay_t) * x_t
        # Reduces O(L) Python kernel launches to O(log2 L) steps while staying 100% deterministic.
        length = x.shape[1]
        if length <= 1:
            return (1.0 - decay) * x
        a = decay
        b = (1.0 - decay) * x
        step = 1
        while step < length:
            a_cur = a[:, step:]
            b_cur = b[:, step:]
            new_b = a_cur * b[:, :-step] + b_cur
            new_a = a_cur * a[:, :-step]
            a = torch.cat([a[:, :step], new_a], dim=1)
            b = torch.cat([b[:, :step], new_b], dim=1)
            step *= 2
        return b

    def forward(self, seq: torch.Tensor) -> torch.Tensor:
        # seq: [M, L, C]
        u = F.silu(self.dwconv(seq.transpose(1, 2)).transpose(1, 2))
        gates = self.gate_proj(u)
        a_logit, out_gate = gates.chunk(2, dim=-1)
        decay = torch.sigmoid(a_logit)
        # Run forward and backward scans simultaneously along batch dimension.
        u_bi = torch.cat([u, u.flip(1)], dim=0)
        d_bi = torch.cat([decay, decay.flip(1)], dim=0)
        h_bi = self._scan_seq(u_bi, d_bi)
        fwd, bwd_rev = h_bi.chunk(2, dim=0)
        y = 0.5 * (fwd + bwd_rev.flip(1)) * F.silu(out_gate)
        return self.out_proj(y)


class MambaVisionBlock2D(nn.Module):
    """2D MambaVision-style block: symmetric Conv-SiLU branch + bidirectional row/col state-space scan."""

    def __init__(self, dim: int):
        super().__init__()
        if dim < 4 or dim % 2 != 0:
            raise ValueError('MambaVisionBlock2D requires even dim >= 4')
        half = dim // 2
        self.norm = nn.GroupNorm(min(8, dim), dim)
        self.in_proj = nn.Conv2d(dim, dim, kernel_size=1)
        self.local_branch = nn.Sequential(
            nn.Conv2d(half, half, kernel_size=3, padding=1, groups=half),
            nn.SiLU(),
        )
        self.row_scan = _BidirectionalAxisScan(half)
        self.col_scan = _BidirectionalAxisScan(half)
        self.out_proj = nn.Conv2d(dim, dim, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        half = c // 2
        h_in = self.in_proj(self.norm(x))
        x_ssm, x_loc = h_in[:, :half], h_in[:, half:]

        loc_out = self.local_branch(x_loc)

        # Row-wise scan: [B*H, W, half]
        row_seq = x_ssm.permute(0, 2, 3, 1).reshape(b * h, w, half)
        row_out = self.row_scan(row_seq).reshape(b, h, w, half).permute(0, 3, 1, 2)

        # Col-wise scan: [B*W, H, half]
        col_seq = row_out.permute(0, 3, 2, 1).reshape(b * w, h, half)
        col_out = self.col_scan(col_seq).reshape(b, w, h, half).permute(0, 3, 2, 1)

        return x + self.out_proj(torch.cat([col_out, loc_out], dim=1))


class SemanticMatchabilityCompressor(nn.Module):
    """SG-ATC: Static-shape non-uniform token pruning (Top-K anchors) and background merging."""

    def __init__(self, dim: int, keep_ratio: float = 0.25, bg_bin: int = 4, sketch_groups: int = 16):
        super().__init__()
        if not (0.0 < keep_ratio <= 1.0):
            raise ValueError('keep_ratio must be in (0, 1]')
        self.keep_ratio = float(keep_ratio)
        self.bg_bin = int(bg_bin)
        self.sketch_groups = min(int(sketch_groups), dim)
        hidden = max(16, dim // 2)
        self.predictor = nn.Sequential(
            nn.Conv2d(dim + 1, hidden, kernel_size=1),
            nn.GELU(),
            nn.Conv2d(hidden, 1, kernel_size=1),
        )
        # Fixed deterministic 3x3 box filter for local variance computation.
        self.register_buffer('box_kernel', torch.ones(1, 1, 3, 3) / 9.0, persistent=False)

    def compute_local_sketch_variance(self, feat: torch.Tensor, valid_map: torch.Tensor) -> torch.Tensor:
        b, c, h, w = feat.shape
        g = self.sketch_groups
        usable = (c // g) * g
        sketch = feat[:, :usable].view(b, g, usable // g, h, w).mean(dim=2)  # [B, G, H, W]
        vmask = valid_map[:, None].to(feat.dtype)
        kernel = self.box_kernel.to(device=feat.device, dtype=feat.dtype)
        denom = F.conv2d(vmask, kernel, padding=1).clamp_min(1e-6)
        mean1 = F.conv2d(sketch * vmask, kernel.expand(g, -1, -1, -1), padding=1, groups=g) / denom
        mean2 = F.conv2d((sketch * sketch) * vmask, kernel.expand(g, -1, -1, -1), padding=1, groups=g) / denom
        var = (mean2 - mean1 * mean1).clamp_min(0.0).mean(dim=1, keepdim=True)  # [B, 1, H, W]
        var = var * vmask
        # Per-image min-max normalize over valid tokens.
        flat = var.flatten(2)
        vflat = valid_map.flatten(1)
        vmax = flat.masked_fill(~vflat[:, None], 0.0).amax(dim=-1, keepdim=True).clamp_min(1e-6)
        norm_var = (flat / vmax).view(b, 1, h, w) * vmask
        return norm_var

    def forward(
        self,
        feat: torch.Tensor,
        xy_grid: torch.Tensor,
        valid_flat: torch.Tensor,
    ) -> dict:
        b, c, h, w = feat.shape
        n = h * w
        valid_map = valid_flat.view(b, h, w)
        edge_var = self.compute_local_sketch_variance(feat, valid_map)
        logits_map = self.predictor(torch.cat([feat, edge_var], dim=1)).squeeze(1)  # [B, H, W]
        matchability = torch.sigmoid(logits_map) * valid_map.to(feat.dtype)

        tokens = feat.flatten(2).transpose(1, 2)  # [B, N, C]
        m_flat = matchability.flatten(1)  # [B, N]
        logits_flat = logits_map.flatten(1)  # [B, N]

        k_keep = max(1, min(n, int(round(self.keep_ratio * n))))
        # Stable descending order: equal scores retain ascending original raster ID.
        score_for_topk = m_flat.masked_fill(~valid_flat, -1.0)
        top_idx = torch.argsort(score_for_topk, dim=-1, descending=True, stable=True)[:, :k_keep]

        keep_valid = valid_flat.gather(1, top_idx)
        keep_m = m_flat.gather(1, top_idx)
        keep_tokens = tokens.gather(1, top_idx[..., None].expand(-1, -1, c))
        # Differentiable residual gate so coarse matching gradients refine matchability predictor.
        keep_tokens = keep_tokens * (0.5 + 0.5 * keep_m[..., None]) * keep_valid[..., None].to(feat.dtype)
        keep_xy = xy_grid[top_idx]  # [B, K_keep, 2]

        # Remaining valid tokens merged in deterministic local bins (bg_bin x bg_bin).
        bin_sz = self.bg_bin if min(h, w) >= self.bg_bin else min(2, min(h, w))
        bin_sz = max(1, bin_sz)
        rem_mask = valid_flat.clone()
        rem_mask.scatter_(1, top_idx, torch.zeros_like(keep_valid))

        weights = (1.0 - m_flat + 0.05) * rem_mask.to(feat.dtype)
        w_map = weights.view(b, 1, h, w)
        xy_map = xy_grid.view(1, h, w, 2).permute(0, 3, 1, 2).expand(b, -1, -1, -1)

        pad_h = (bin_sz - h % bin_sz) % bin_sz
        pad_w = (bin_sz - w % bin_sz) % bin_sz
        h_pad, w_pad = h + pad_h, w + pad_w
        gh, gw = h_pad // bin_sz, w_pad // bin_sz

        feat_pad = F.pad(feat * w_map, [0, pad_w, 0, pad_h])
        xy_pad = F.pad(xy_map * w_map, [0, pad_w, 0, pad_h])
        w_pad_map = F.pad(w_map, [0, pad_w, 0, pad_h])

        w_sum = w_pad_map.view(b, 1, gh, bin_sz, gw, bin_sz).sum(dim=(3, 5)).flatten(2).squeeze(1)  # [B, gh*gw]
        bg_valid = w_sum > 1e-5
        denom = w_sum.clamp_min(1e-6)[:, :, None]
        bg_tokens = (
            feat_pad.view(b, c, gh, bin_sz, gw, bin_sz).sum(dim=(3, 5)).flatten(2).transpose(1, 2) / denom
        ) * bg_valid[:, :, None].to(feat.dtype)
        bg_xy = (
            xy_pad.view(b, 2, gh, bin_sz, gw, bin_sz).sum(dim=(3, 5)).flatten(2).transpose(1, 2) / denom
        ) * bg_valid[:, :, None].to(feat.dtype)

        tokens_comp = torch.cat([keep_tokens, bg_tokens], dim=1)
        xy_comp = torch.cat([keep_xy, bg_xy], dim=1)
        valid_comp = torch.cat([keep_valid, bg_valid], dim=1)
        anchor_mask = torch.cat(
            [torch.ones_like(keep_valid), torch.zeros_like(bg_valid)], dim=1
        )

        return dict(
            tokens=tokens_comp,
            xy=xy_comp,
            valid=valid_comp,
            anchor_mask=anchor_mask,
            matchability_logits=logits_flat,
            matchability=m_flat,
            edge_var=edge_var.flatten(1),
            top_idx=top_idx,
            keep_count=k_keep,
            bg_count=gh * gw,
        )


class _ProtoCrossAttention(nn.Module):
    """Lightweight multi-head attention in K_p x K_p prototype space."""

    def __init__(self, dim: int, heads: int = 4):
        super().__init__()
        self.heads = min(heads, dim)
        while dim % self.heads != 0 and self.heads > 1:
            self.heads -= 1
        self.q = nn.Linear(dim, dim)
        self.k = nn.Linear(dim, dim)
        self.v = nn.Linear(dim, dim)
        self.out = nn.Linear(dim, dim)

    def forward(self, q_in: torch.Tensor, kv_in: torch.Tensor, kv_valid: torch.Tensor) -> torch.Tensor:
        b, kq, d = q_in.shape
        kk = kv_in.shape[1]
        hd = d // self.heads
        q = self.q(q_in).view(b, kq, self.heads, hd).transpose(1, 2)
        k = self.k(kv_in).view(b, kk, self.heads, hd).transpose(1, 2)
        v = self.v(kv_in).view(b, kk, self.heads, hd).transpose(1, 2)
        logits = (q @ k.transpose(-2, -1)) / math.sqrt(hd)
        mask = kv_valid[:, None, None, :]  # [B, 1, 1, K]
        logits = logits.masked_fill(~mask, -1e4)
        attn = torch.softmax(logits, dim=-1) * mask.to(logits.dtype)
        attn = attn / attn.sum(dim=-1, keepdim=True).clamp_min(1e-12)
        out = (attn @ v).transpose(1, 2).reshape(b, kq, d)
        return self.out(out)


class SemanticPrototypeRouter(nn.Module):
    """O(N' * K_p) cross-modal semantic prototype bottleneck routing with co-visibility gating."""

    def __init__(self, dim: int, dim_sem: int, num_prototypes: int = 32, layers: int = 2, heads: int = 4, temp: float = 0.1):
        super().__init__()
        if dim_sem <= 0 or dim_sem >= dim:
            raise ValueError('dim_sem must be strictly inside (0, dim)')
        self.dim = dim
        self.dim_sem = dim_sem
        self.dim_struct = dim - dim_sem
        if layers < 1:
            raise ValueError('At least one routing layer is required')
        self.num_prototypes = num_prototypes
        self.layers = layers
        self.temp = temp

        self.prototypes = nn.Parameter(torch.empty(num_prototypes, dim_sem))
        nn.init.orthogonal_(self.prototypes)

        self.blocks = nn.ModuleList()
        for _ in range(layers):
            self.blocks.append(nn.ModuleDict(dict(
                tok_k=nn.Linear(dim_sem, dim_sem),
                tok_v=nn.Linear(dim_sem, dim_sem),
                proto_q=nn.Linear(dim_sem, dim_sem),
                proto_cross=_ProtoCrossAttention(dim_sem, heads=heads),
                gate_mlp=nn.Sequential(
                    nn.Linear(dim_sem * 3, dim_sem),
                    nn.GELU(),
                    nn.Linear(dim_sem, 1),
                ),
                norm_sem=nn.LayerNorm(dim_sem),
                ffn_sem=nn.Sequential(
                    nn.Linear(dim_sem, dim_sem * 2),
                    nn.GELU(),
                    nn.Linear(dim_sem * 2, dim_sem),
                ),
                norm_sem2=nn.LayerNorm(dim_sem),
                sem_to_struct=nn.Sequential(
                    nn.Linear(dim_sem, self.dim_struct),
                    nn.Sigmoid(),
                ),
                ffn_struct=nn.Sequential(
                    nn.Linear(self.dim_struct, self.dim_struct * 2),
                    nn.GELU(),
                    nn.Linear(self.dim_struct * 2, self.dim_struct),
                ),
                norm_struct=nn.LayerNorm(self.dim_struct),
            )))

    def forward(
        self,
        x0: torch.Tensor,
        x1: torch.Tensor,
        valid0: torch.Tensor,
        valid1: torch.Tensor,
    ) -> tuple:
        sem0, str0 = x0[..., :self.dim_sem], x0[..., self.dim_sem:]
        sem1, str1 = x1[..., :self.dim_sem], x1[..., self.dim_sem:]

        assign0_list, assign1_list, gates = [], [], []
        b = x0.shape[0]
        for blk in self.blocks:
            q_p = F.normalize(blk['proto_q'](self.prototypes), dim=-1).unsqueeze(0).expand(b, -1, -1)  # [B, Kp, Ds]
            k0 = F.normalize(blk['tok_k'](sem0), dim=-1)
            k1 = F.normalize(blk['tok_k'](sem1), dim=-1)
            v0 = blk['tok_v'](sem0)
            v1 = blk['tok_v'](sem1)

            # Token -> Prototype assignment probabilities, normalized over prototypes per token
            logits_a0 = torch.bmm(q_p, k0.transpose(1, 2)) / self.temp  # [B, Kp, N']
            logits_a1 = torch.bmm(q_p, k1.transpose(1, 2)) / self.temp
            a0 = torch.softmax(logits_a0, dim=1) * valid0[:, None, :].to(x0.dtype)
            a1 = torch.softmax(logits_a1, dim=1) * valid1[:, None, :].to(x0.dtype)

            w0_sum = a0.sum(dim=-1, keepdim=True)
            w1_sum = a1.sum(dim=-1, keepdim=True)
            p_valid0 = w0_sum.squeeze(-1) > 1e-5
            p_valid1 = w1_sum.squeeze(-1) > 1e-5
            p_covis = p_valid0 & p_valid1

            z0 = torch.bmm(a0, v0) / w0_sum.clamp_min(1e-6)  # [B, Kp, Ds]
            z1 = torch.bmm(a1, v1) / w1_sum.clamp_min(1e-6)

            # Prototype-space bidirectional cross-modal exchange (O(Kp^2))
            z0_cross = blk['proto_cross'](z0, z1, p_valid1)
            z1_cross = blk['proto_cross'](z1, z0, p_valid0)

            gate = torch.sigmoid(blk['gate_mlp'](torch.cat([z0, z1, (z0 - z1).abs()], dim=-1)))
            gate = gate * p_covis[..., None].to(x0.dtype)

            # Broadcast aligned semantic updates back to tokens (O(N' * Kp))
            delta0 = torch.bmm(a0.transpose(1, 2), gate * z0_cross)
            delta1 = torch.bmm(a1.transpose(1, 2), gate * z1_cross)

            sem0 = blk['norm_sem'](sem0 + delta0)
            sem0 = blk['norm_sem2'](sem0 + blk['ffn_sem'](sem0)) * valid0[..., None].to(x0.dtype)
            sem1 = blk['norm_sem'](sem1 + delta1)
            sem1 = blk['norm_sem2'](sem1 + blk['ffn_sem'](sem1)) * valid1[..., None].to(x0.dtype)

            # Semantic-gated structural refinement (coarse structural subspace only)
            g_str0 = 0.5 + 0.5 * blk['sem_to_struct'](sem0)
            g_str1 = 0.5 + 0.5 * blk['sem_to_struct'](sem1)
            str0 = blk['norm_struct'](str0 + g_str0 * blk['ffn_struct'](str0)) * valid0[..., None].to(x0.dtype)
            str1 = blk['norm_struct'](str1 + g_str1 * blk['ffn_struct'](str1)) * valid1[..., None].to(x0.dtype)

            assign0_list.append(a0)
            assign1_list.append(a1)
            gates.append(gate)

        out0 = torch.cat([sem0, str0], dim=-1)
        out1 = torch.cat([sem1, str1], dim=-1)
        return out0, out1, dict(
            assign0=assign0_list[-1],
            assign1=assign1_list[-1],
            gates=gates[-1],
            prototypes=self.prototypes,
            sem0_comp=sem0,
            sem1_comp=sem1,
            str0_comp=str0,
            str1_comp=str1,
        )


class ProtoTrimContext(nn.Module):
    """Full Scheme-A ContextProvider: Rep/Conv projection -> MambaVision -> SG-ATC -> SP-Routing."""

    def __init__(
        self,
        cin: int,
        dim: int = 64,
        dim_sem: int = 32,
        mamba_layers: int = 1,
        router_layers: int = 2,
        num_prototypes: int = 32,
        keep_ratio: float = 0.25,
        bg_bin: int = 4,
        heads: int = 4,
        proto_temp: float = 0.1,
    ):
        super().__init__()
        self.cin = cin
        self.dim = dim
        self.dim_sem = dim_sem
        self.dim_struct = dim - dim_sem

        self.in_proj = nn.Sequential(
            nn.Conv2d(cin, dim, kernel_size=1),
            nn.GroupNorm(min(8, dim), dim),
            nn.GELU(),
        )
        self.mamba = nn.ModuleList([MambaVisionBlock2D(dim) for _ in range(mamba_layers)])
        self.compressor = SemanticMatchabilityCompressor(dim, keep_ratio=keep_ratio, bg_bin=bg_bin)
        self.router = SemanticPrototypeRouter(
            dim=dim,
            dim_sem=dim_sem,
            num_prototypes=num_prototypes,
            layers=router_layers,
            heads=heads,
            temp=proto_temp,
        )

    def _encode_side(self, f: dict) -> tuple:
        x = self.in_proj(f['coarse'])
        for blk in self.mamba:
            x = blk(x)
        # Preserve uncompressed full-grid semantic/structural subspaces for training-only distillation.
        full_tokens = x.flatten(2).transpose(1, 2)  # [1, N, D]
        valid_flat = f['coarse_valid'].unsqueeze(0) if f['coarse_valid'].ndim == 1 else f['coarse_valid']
        comp = self.compressor(x, f['coarse_xy'], valid_flat)
        # A weighted centroid may fall in a hole even if contributing pixels are valid.
        # Check the predicted coordinate against image support, never GT support.
        for index in range(len(comp['tokens'])):
            comp['valid'][index] = comp['valid'][index] & supported(f['mask'][index:index+1], comp['xy'][index])
        return comp, full_tokens

    def forward(self, f0: dict, f1: dict, *, capture: bool = False, return_aux: bool = False):
        comp0, full0 = self._encode_side(f0)
        comp1, full1 = self._encode_side(f1)

        out0, out1, router_aux = self.router(comp0['tokens'], comp1['tokens'], comp0['valid'], comp1['valid'])

        # Single-pair contract expects [N', D] tensors matching GlobalMatcher input shape.
        a = out0[0]
        b = out1[0]
        aux = dict(
            xy0=comp0['xy'][0],
            xy1=comp1['xy'][0],
            valid0=comp0['valid'][0],
            valid1=comp1['valid'][0],
            anchor_mask0=comp0['anchor_mask'][0],
            anchor_mask1=comp1['anchor_mask'][0],
            matchability_logits0=comp0['matchability_logits'][0],
            matchability_logits1=comp1['matchability_logits'][0],
            matchability0=comp0['matchability'][0],
            matchability1=comp1['matchability'][0],
            edge_var0=comp0['edge_var'][0],
            edge_var1=comp1['edge_var'][0],
            full_xy0=f0['coarse_xy'],
            full_xy1=f1['coarse_xy'],
            full_valid0=f0['coarse_valid'],
            full_valid1=f1['coarse_valid'],
            full_hw0=tuple(f0['coarse'].shape[-2:]),
            full_hw1=tuple(f1['coarse'].shape[-2:]),
            full_sem0=full0[0, :, :self.dim_sem],
            full_sem1=full1[0, :, :self.dim_sem],
            full_struct0=full0[0, :, self.dim_sem:],
            full_struct1=full1[0, :, self.dim_sem:],
            assign0=router_aux['assign0'][0],
            assign1=router_aux['assign1'][0],
            gates=router_aux['gates'][0],
            prototypes=router_aux['prototypes'],
            dim_sem=self.dim_sem,
            keep_count0=comp0['keep_count'],
            bg_count0=comp0['bg_count'],
        )
        if capture and return_aux:
            return a, b, comp0['tokens'][0], comp1['tokens'][0], aux
        if capture:
            return a, b, comp0['tokens'][0], comp1['tokens'][0]
        if return_aux:
            return a, b, aux
        return a, b
