"""Stateless, per-presentation auxiliary sampling. Never used in inference."""
import hashlib
import numpy as np
import torch


def sampling_seed(identity):
    if (set(identity) != {'seed', 'pair_id', 'presentation_token'}
            or not isinstance(identity['seed'], int)
            or not isinstance(identity['presentation_token'], int)
            or identity['presentation_token'] < 0
            or not isinstance(identity['pair_id'], str) or not identity['pair_id']):
        raise ValueError('Training seed, pair_id, and nonnegative parent presentation token required')
    token = f"{identity['seed']}/{identity['pair_id']}/{identity['presentation_token']}/LightMatch-aux-v1"
    return int.from_bytes(hashlib.sha256(token.encode()).digest()[:8], 'little')


def cell_ids(xy, input_hw, strata=(4, 4)):
    h, w = input_hw
    gh, gw = strata
    if min(h, w, gh, gw) < 1:
        raise ValueError('Invalid image or stratification dimensions')
    x = (xy[:, 0] / w * gw).floor().long().clamp(0, gw - 1)
    y = (xy[:, 1] / h * gh).floor().long().clamp(0, gh - 1)
    return y * gw + x


def spatial_coverage(xy, input_hw, *, strata=(4, 4), eligible_xy=None):
    cells = cell_ids(xy, input_hw, strata)
    occupied = len(torch.unique(cells))
    eligible = (len(torch.unique(cell_ids(eligible_xy, input_hw, strata)))
                if eligible_xy is not None else strata[0] * strata[1])
    unique = len(torch.unique(xy, dim=0))
    return dict(windows=len(xy), unique_source_positions=unique,
                duplicate_source_ratio=(len(xy) - unique) / len(xy) if len(xy) else 0.,
                occupied_cells=occupied, total_cells=strata[0] * strata[1],
                full_image_cell_coverage=occupied / (strata[0] * strata[1]),
                eligible_cells=eligible,
                eligible_cell_coverage=occupied / eligible if eligible else 0.,
                xy_min=xy.amin(0).cpu().tolist() if len(xy) else None,
                xy_max=xy.amax(0).cpu().tolist() if len(xy) else None)


@torch.no_grad()
def training_auxiliary_ids(labels, budget, *, source_xy, input_hw, identity, strata=(4, 4)):
    """Round-robin shuffled spatial strata, without replacement over source IDs.

    Each selected source gets one uniformly chosen legal positive target. Empty
    strata are skipped. If budget exceeds eligible sources, return fewer windows.
    Local NumPy RNG avoids consuming Python/NumPy/Torch global RNG state.
    """
    if budget < 0:
        raise ValueError('Negative auxiliary budget')
    rng = np.random.default_rng(sampling_seed(identity))
    positive = labels['positive'].detach().cpu().numpy()
    sources = np.flatnonzero(positive.any(1))
    cells = cell_ids(source_xy, input_hw, strata).detach().cpu().numpy()
    groups = {int(c): list(rng.permutation(sources[cells[sources] == c]))
              for c in np.unique(cells[sources])}
    selected = []
    while len(selected) < min(budget, len(sources)):
        for cell in rng.permutation(sorted(groups)):
            pool = groups[int(cell)]
            if pool:
                source = int(pool.pop())
                targets = np.flatnonzero(positive[source])
                selected.append((source, int(rng.choice(targets))))
                if len(selected) == min(budget, len(sources)):
                    break
    return torch.tensor(selected, device=labels['positive'].device, dtype=torch.long).reshape(-1, 2)
