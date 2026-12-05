"""Post-forward nominal-geometry diagnostics. Never changes selection or output."""
import math
import torch
from lightmatch.geometry import transform, supported
from .sampling import spatial_coverage


def distribution(values):
    values = values.detach().float().cpu()
    return dict(count=len(values), mean=float(values.mean()) if len(values) else None,
                minimum=float(values.min()) if len(values) else None,
                median=float(values.median()) if len(values) else None,
                maximum=float(values.max()) if len(values) else None,
                values=values.tolist())


@torch.no_grad()
def fine_target_geometry(fine, matrix, mask0, mask1):
    source = fine['source_input']
    truth = transform(source, matrix)
    if not len(source):
        empty = torch.zeros(0, dtype=torch.bool, device=source.device)
        return dict(truth=truth, inside=empty, source_supported=empty,
                    target_supported=empty, usable=empty)
    positions = fine['local_positions']
    inside = ((truth >= positions.amin(1)) & (truth <= positions.amax(1))).all(-1)
    src = supported(mask0, source)
    tgt = torch.isfinite(truth).all(-1) & supported(mask1, truth)
    label_support = fine['local_allowed'] & supported(mask1, positions)
    usable = src & tgt & inside & label_support.any(-1)
    return dict(truth=truth, inside=inside, source_supported=src,
                target_supported=tgt, usable=usable, label_support=label_support)


@torch.no_grad()
def local_window_report(fine, matrix, masks, input_hw, *, coarse_scores=None, strata=(4, 4)):
    geometry = fine_target_geometry(fine, matrix, *masks)
    n = len(fine['source_input'])
    result = dict(windows=n, targets_inside=int(geometry['inside'].sum()),
                  targets_outside=n-int(geometry['inside'].sum()),
                  effective_supervised=int(geometry['usable'].sum()),
                  effective_supervision_ratio=float(geometry['usable'].float().mean()) if n else 0.,
                  spatial=spatial_coverage(fine['source_input'], input_hw, strata=strata),
                  semantics='nominal_geometry_diagnostic_only_not_physical_ground_truth')
    groups = {}
    for name, use in (('inside', geometry['inside']), ('outside', ~geometry['inside'])):
        score = fine['local_score'][use]
        groups[name] = dict(local_score=distribution(score))
        if coarse_scores is not None:
            groups[name]['final_confidence'] = distribution((fine['local_score']*coarse_scores)[use])
    result['confidence_by_window_membership'] = groups
    if not n:
        result.update(near_uniform_count=0, separated_two_peak_count=0, per_window=[])
        return result
    probability = fine['local_probability'].detach()
    allowed = fine['local_allowed']
    valid_count = allowed.sum(-1)
    entropy = -(probability * probability.clamp_min(1e-12).log()).sum(-1)
    normalized_entropy = entropy / valid_count.clamp_min(2).float().log()
    uniform = (valid_count > 1) & (normalized_entropy >= .95)
    error = (fine['target_input']-geometry['truth']).norm(dim=-1)
    two_peak = []
    # A diagnostic definition, not a match threshold: two nonadjacent local maxima
    # >=80% of the largest probability and separated by >=4 input pixels.
    w = math.isqrt(probability.shape[-1])
    maxima = torch.nn.functional.max_pool2d(probability.reshape(n, 1, w, w), 3, 1, 1).flatten(1)
    peaks = (probability >= maxima) & allowed & (probability >= .8*probability.max(-1).values[:, None])
    for index,(p, peak, positions) in enumerate(zip(probability, peaks, fine['local_positions'])):
        indices = torch.nonzero(peak).flatten()
        separated = not bool(uniform[index]) and len(indices) > 1 and bool((torch.cdist(positions[indices], positions[indices]) >= 4).any())
        two_peak.append(separated)
    result.update(near_uniform_count=int(uniform.sum()), separated_two_peak_count=sum(two_peak),
                  valid_outputs_with_target_outside=int((fine['valid'] & ~geometry['inside']).sum()),
                  per_window=[dict(target_inside=bool(geometry['inside'][i]),
                                   supervised=bool(geometry['usable'][i]),
                                   source_supported=bool(geometry['source_supported'][i]),
                                   target_supported=bool(geometry['target_supported'][i]),
                                   normalized_entropy=float(normalized_entropy[i]),
                                   near_uniform=bool(uniform[i]), separated_two_peak=two_peak[i],
                                   local_score=float(fine['local_score'][i]),
                                   nominal_error_px=float(error[i]),
                                   output_valid=bool(fine['valid'][i])) for i in range(n)])
    return result


@torch.no_grad()
def coarse_label_report(labels, source_xy, input_hw, cfg):
    source_valid = labels['source_valid']
    counts = labels['positive'].sum(-1)[source_valid]
    unique, frequencies = torch.unique(counts, return_counts=True)
    considered = source_valid[:, None] & labels['target_valid'][None, :]
    ignored = considered & ~labels['allowed'][:, :-1]
    src_count = int(source_valid.sum())
    positive_sources = labels['positive'].any(-1)
    return dict(valid_source_positions=src_count,
                positive_targets_per_source_histogram={str(int(x)):int(y) for x,y in zip(unique, frequencies)},
                positive_edges=int(labels['positive'].sum()),
                positive_source_count=int(positive_sources.sum()),
                positive_source_fraction=int(positive_sources.sum())/src_count if src_count else 0.,
                covisible_without_positive_rows=int((labels['covisible'] & ~positive_sources).sum()),
                ignore_edge_fraction=int(ignored.sum())/int(considered.sum()) if considered.any() else 0.,
                dustbin_row_fraction=int((source_valid & ~labels['covisible']).sum())/src_count if src_count else 0.,
                positive_spatial=spatial_coverage(source_xy[positive_sources],input_hw,strata=tuple(cfg['auxiliary_strata'])),
                thresholds=dict(positive_radius=cfg['positive_radius_px'],ignore_radius=cfg['ignore_radius_px'],
                                unit='input_target_pixels; real unresized OS inputs equal original256 pixels',
                                reliability='nominal_geometry_only'))
