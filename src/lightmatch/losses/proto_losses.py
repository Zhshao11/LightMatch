import torch
import torch.nn.functional as F
from lightmatch.geometry import transform, supported, sample_map


def matchability_supervision_loss(proto_aux, matrix, mask0, mask1, cfg):
    """Supervise SG-ATC matchability predictor with covisible geometric-structural anchors."""
    xy0 = proto_aux['full_xy0']
    xy1 = proto_aux['full_xy1']
    v0 = proto_aux['full_valid0'] & supported(mask0, xy0)
    v1 = proto_aux['full_valid1'] & supported(mask1, xy1)

    def _side_loss(src_xy, tgt_xy, src_mask, tgt_mask, mat, src_valid, tgt_valid, logits, edge_var):
        if not src_valid.any():
            return logits.sum() * 0.0
        with torch.no_grad():
            proj = transform(src_xy, mat)
            covis = src_valid & torch.isfinite(proj).all(-1) & supported(tgt_mask, proj)
            if tgt_valid.any():
                dist = torch.cdist(proj, tgt_xy)
                has_pos = (dist <= cfg['positive_radius_px']) & tgt_valid[None, :]
                pos_any = covis & has_pos.any(dim=1)
            else:
                pos_any = torch.zeros_like(covis)
            # Combine covisible match existence with local structural richness so flat/homogenous regions score lower.
            target = pos_any.float() * (0.4 + 0.6 * edge_var.detach().clamp(0.0, 1.0))
        bce = F.binary_cross_entropy_with_logits(logits[src_valid], target[src_valid])
        return bce

    l0 = _side_loss(xy0, xy1, mask0, mask1, matrix, v0, v1, proto_aux['matchability_logits0'], proto_aux['edge_var0'])
    inv_m = torch.linalg.inv(matrix)
    l1 = _side_loss(xy1, xy0, mask1, mask0, inv_m, v1, v0, proto_aux['matchability_logits1'], proto_aux['edge_var1'])
    return 0.5 * (l0 + l1)


def prototype_regularization_loss(proto_aux):
    """Prototype orthogonality + per-pair marginal load balancing.

    Penalizes single-prototype monopoly; does not penalize all-uniform token assignments.
    """
    prototypes = proto_aux['prototypes']  # [Kp, Ds]
    kp = prototypes.shape[0]
    p_norm = F.normalize(prototypes, dim=-1)
    gram = p_norm @ p_norm.T
    eye = torch.eye(kp, device=prototypes.device, dtype=prototypes.dtype)
    ortho = (gram - eye).square().mean()

    def _balance(assign, valid):
        if not valid.any():
            return assign.sum() * 0.0
        mean_a = (assign * valid[None, :].to(assign.dtype)).sum(dim=-1) / valid.sum().clamp_min(1)
        mean_a = mean_a.clamp_min(1e-6)
        # Uniform distribution entropy = log(Kp); minimize (log(Kp) - H(mean_a)) = sum(p log p) + log(Kp)
        return ((mean_a * mean_a.log()).sum() + torch.log(mean_a.new_tensor(float(kp)))).clamp_min(0)

    bal0 = _balance(proto_aux['assign0'], proto_aux['valid0'])
    bal1 = _balance(proto_aux['assign1'], proto_aux['valid1'])
    return ortho + 0.5 * (bal0 + bal1)


def subspace_relational_distillation_loss(
    proto_aux,
    matrix,
    mask0,
    mask1,
    teacher=None,
    image0=None,
    image1=None,
    input_hw0=None,
    input_hw1=None,
    temp: float = 0.1,
    max_anchors: int = 128,
):
    """Train-only relational affinity KL distillation strictly on semantic subspace (F_sem).

    Structural subspace F_struct receives zero teacher distillation to preserve fine localization.
    """
    if teacher is None or image0 is None or image1 is None:
        return proto_aux['full_sem0'].sum() * 0.0

    xy0 = proto_aux['full_xy0']
    xy1 = proto_aux['full_xy1']
    v0 = proto_aux['full_valid0'] & supported(mask0, xy0)
    v1 = proto_aux['full_valid1'] & supported(mask1, xy1)
    with torch.no_grad():
        proj = transform(xy0, matrix)
        covis = v0 & torch.isfinite(proj).all(-1) & supported(mask1, proj)
        if not covis.any() or not v1.any():
            return proto_aux['full_sem0'].sum() * 0.0
        covis_idx = torch.nonzero(covis, as_tuple=False).squeeze(-1)
        # Uniform deterministic strided subsampling if > max_anchors
        if len(covis_idx) > max_anchors:
            step = torch.linspace(0, len(covis_idx) - 1, max_anchors, device=covis_idx.device).long()
            covis_idx = covis_idx[step]
        anc_xy0 = xy0[covis_idx]
        anc_xy1 = proj[covis_idx]
        t0 = teacher.extract_grid_features(image0, anc_xy0, input_hw0, 'optical')
        t1 = teacher.extract_grid_features(image1, anc_xy1, input_hw1, 'sar')
        teacher_logits = (t0 @ t1.T) / temp
        teacher_prob = F.softmax(teacher_logits, dim=-1)

    # Sample student and teacher at the same projected continuous target coordinates.
    # Full semantic grid has regular stride8 centers; reject invalid interpolation stencils.
    h1, w1 = proto_aux['full_hw1']
    fmap = proto_aux['full_sem1'].T.reshape(1, -1, h1, w1)
    validmap = v1.to(fmap.dtype).reshape(1, 1, h1, w1)
    sampleable = sample_map(validmap, anc_xy1, stride=8)[:, 0] > .999
    if not sampleable.any():
        return (proto_aux['full_sem0'].sum() + proto_aux['full_sem1'].sum()) * 0.0
    s0 = F.normalize(proto_aux['full_sem0'][covis_idx][sampleable], dim=-1)
    s1 = F.normalize(sample_map(fmap, anc_xy1, stride=8)[sampleable], dim=-1)
    # Keep the same eligible anchors in both axes of the relation matrix.
    teacher_logits = teacher_logits[sampleable][:, sampleable]
    teacher_prob = F.softmax(teacher_logits, dim=-1)

    student_logits = (s0 @ s1.T) / temp
    loss_01 = F.kl_div(F.log_softmax(student_logits, dim=-1), teacher_prob, reduction='batchmean')
    loss_10 = F.kl_div(
        F.log_softmax(student_logits.T, dim=-1),
        F.softmax(teacher_logits.T, dim=-1),
        reduction='batchmean',
    )
    return 0.5 * (loss_01 + loss_10)
