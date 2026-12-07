"""Read-only, bounded observations for the existing LightMatch forward path.

The model only captures detached coarse tensors when an ObservationRequest is
explicitly supplied. Reference geometry, supervision masks, and metric code are
accepted here, outside ``LightMatch.forward``.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch

from lightmatch.geometry import supported, transform
from lightmatch.losses.diagnostics import fine_target_geometry, local_window_report
from lightmatch.losses.sampling import spatial_coverage

SCHEMA_VERSION = "lightmatch.observation.v1"
OBSERVATION_VERSION = "observation_foundation_v1"


@dataclass(frozen=True)
class ObservationRequest:
    mode: str = "scalar"  # scalar | detail | off
    detail_limit: int = 64
    rank_top_k: int = 5

    def __post_init__(self):
        if self.mode not in ("scalar", "detail", "off"):
            raise ValueError("mode must be scalar, detail, or off")
        if self.detail_limit < 0 or self.rank_top_k < 1:
            raise ValueError("detail_limit must be nonnegative and rank_top_k positive")


def observation_enabled(request: ObservationRequest | dict | None) -> bool:
    if request is None:
        return False
    mode = request.mode if isinstance(request, ObservationRequest) else request.get("mode", "scalar")
    return mode != "off"


def _request(request):
    if request is None:
        return ObservationRequest()
    return request if isinstance(request, ObservationRequest) else ObservationRequest(**request)


def _detach_cpu(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu()
    return value


def _scalar(value):
    value = float(value)
    if not np.isfinite(value):
        raise ValueError("observation scalar is non-finite")
    return value


def _stats(values):
    values = torch.as_tensor(values, dtype=torch.float64).flatten()
    values = values[torch.isfinite(values)]
    if not len(values):
        return {"count": 0, "sum": None, "mean": None, "median": None, "p90": None}
    return {"count": int(len(values)), "sum": _scalar(values.sum()),
            "mean": _scalar(values.mean()), "median": _scalar(torch.quantile(values, .5)),
            "p90": _scalar(torch.quantile(values, .9))}


def _stable_ranks(scores, valid):
    """Ranks are one-based, descending score, ascending target ID ties."""
    order = torch.argsort(scores.masked_fill(~valid, -torch.inf), descending=True, stable=True)
    ranks = torch.empty_like(order)
    ranks[order] = torch.arange(1, len(order) + 1, device=order.device)
    return ranks


@torch.no_grad()
def _rank_one(features0, features1, valid0, valid1, positive, top_k):
    if not len(features0) or not len(features1):
        return dict(source_count=0, positive_source_count=0, unknown_source_count=0,
                    rank1_numerator=0, topk_numerator=0, denominator=0,
                    best_positive_ranks=[], status="empty")
    scores = torch.nn.functional.normalize(features0, dim=-1) @ torch.nn.functional.normalize(features1, dim=-1).T
    allowed = valid0[:, None] & valid1[None, :]
    source_reliable = positive.any(-1) & valid0
    unknown = valid0 & ~positive.any(-1)
    ranks = []
    for i in torch.nonzero(source_reliable, as_tuple=False).flatten().tolist():
        order_rank = _stable_ranks(scores[i], allowed[i])
        best = int(order_rank[positive[i] & valid1].min())
        ranks.append(best)
    ranks_t = torch.as_tensor(ranks, dtype=torch.long)
    k = min(top_k, int(positive.shape[1]))
    return dict(source_count=int(valid0.sum()), positive_source_count=len(ranks),
                unknown_source_count=int(unknown.sum()), rank1_numerator=int((ranks_t == 1).sum()),
                topk_numerator=int((ranks_t <= k).sum()), denominator=len(ranks),
                best_positive_ranks=ranks, top_k=k, status="ok" if ranks else "no_reliable_positive")


def _ranking_pair(before, after, valid0, valid1, positive, top_k):
    return {"before": _rank_one(before, after.new_tensor([]) if False else before, valid0, valid1, positive, top_k)}


@torch.no_grad()
def coarse_ranking_report(capture, positive, *, top_k=5):
    """Compare pre/post interaction descriptors with identical diagnostic readout."""
    positive = positive.bool().detach()
    v0, v1 = capture["source_valid0"].bool(), capture["source_valid1"].bool()
    def one(left, right):
        return _rank_one(left, right, v0, v1, positive, top_k)
    return dict(before=one(capture["coarse_before0"], capture["coarse_before1"]),
                after=one(capture["coarse_after0"], capture["coarse_after1"]),
                readout="cosine_normalized_descriptors; stable descending score, target ID ascending ties",
                used_for_candidate_selection=False,
                source_set="same valid source positions with at least one supplied positive target")


def _ratio(numerator, denominator):
    return None if denominator == 0 else _scalar(numerator / denominator)


@torch.no_grad()
def candidate_report(output, positive, matrix, supervision_masks, *, strata=(4, 4), detail_limit=0):
    """Report only actual inference candidates; auxiliary IDs never enter here."""
    f0, f1 = output["features"]
    ids = output["coarse_ids"].detach()
    fine = output["fine"]
    geom = fine_target_geometry(fine, matrix, *supervision_masks)
    positive = positive.bool().detach()
    eligible = positive.any(-1) & f0["coarse_valid"]
    candidate_source = ids[:, 0] if len(ids) else ids.new_empty(0)
    source_has_candidate = torch.zeros(len(eligible), dtype=torch.bool, device=eligible.device)
    source_has_valid = torch.zeros(len(eligible), dtype=torch.bool, device=eligible.device)
    for row, source_id in enumerate(candidate_source.tolist()):
        if 0 <= source_id < len(eligible) and eligible[source_id]:
            source_has_candidate[source_id] = True
            if bool(geom["usable"][row]):
                source_has_valid[source_id] = True
    candidate_count = len(ids)
    usable = geom["usable"]
    inside = geom["inside"]
    support_invalid = inside & ~geom["target_supported"]
    details = []
    limit = min(detail_limit, candidate_count)
    for i in range(limit):
        details.append(dict(candidate_id=i, source_id=int(ids[i, 0]), target_id=int(ids[i, 1]),
                            source_xy=fine["source_input"][i].detach().cpu().tolist(),
                            target_xy=fine["target_input"][i].detach().cpu().tolist(),
                            valid=bool(fine["valid"][i]), target_inside=bool(inside[i]),
                            support_valid=bool(geom["target_supported"][i])))
    return dict(
        path="native_inference_candidates",
        candidate_count=candidate_count,
        unique_source_count=int(torch.unique(candidate_source).numel()) if candidate_count else 0,
        valid_output_count=int(fine["valid"].sum()),
        fixed_eligible_source_count=int(eligible.sum()),
        source_with_candidate_count=int(source_has_candidate.sum()),
        source_with_valid_coverage_count=int(source_has_valid.sum()),
        effective_coverage_numerator=int(source_has_valid.sum()),
        effective_coverage_denominator=int(eligible.sum()),
        effective_coverage_ratio=_ratio(int(source_has_valid.sum()), int(eligible.sum())),
        no_candidate_eligible_source_count=int((eligible & ~source_has_candidate).sum()),
        candidate_without_legal_target_source_count=int((source_has_candidate & ~source_has_valid).sum()),
        condition_window_inside_count=int(inside.sum()),
        condition_window_inside_ratio=_ratio(int(inside.sum()), candidate_count),
        empty_or_unsupported_window_count=int((~geom["target_supported"]).sum()),
        window_inside_but_supervision_invalid_count=int(support_invalid.sum()),
        target_outside_window_count=int((~inside).sum()),
        unknown_or_unreliable_target_count=int((~geom["target_supported"]).sum()),
        spatial=dict(eligible=spatial_coverage(f0["coarse_xy"][eligible], f0["metadata"]["input_hw"], strata=strata),
                     candidate=spatial_coverage(f0["coarse_xy"][source_has_candidate], f0["metadata"]["input_hw"], strata=strata),
                     effective=spatial_coverage(f0["coarse_xy"][source_has_valid], f0["metadata"]["input_hw"], strata=strata)),
        details=details,
        detail_actual_count=limit,
        detail_limit=detail_limit,
        detail_truncated=limit < candidate_count,
        labels="nominal_geometry_only",
    )


@torch.no_grad()
def local_report(output, matrix, supervision_masks, *, detail_limit=0):
    if not len(output["fine"]["source_input"]):
        return dict(windows=0, targets_inside=0, targets_outside=0,
                    effective_supervised=0, effective_supervision_ratio=None,
                    supervised_error_px=_stats([]), nonfinite_prediction_count=0,
                    failure_counts={"no_valid_support": 0, "target_outside_window": 0,
                                    "nonfinite_prediction": 0}, detail=[],
                    detail_actual_count=0, detail_truncated=False,
                    status="empty_native_windows")
    report = local_window_report(output["fine"], matrix, supervision_masks,
                                 output["features"][0]["metadata"]["input_hw"],
                                 coarse_scores=output["coarse"]["confidence"][output["coarse_ids"][:, 0], output["coarse_ids"][:, 1]])
    geom = fine_target_geometry(output["fine"], matrix, *supervision_masks)
    errors = (output["fine"]["target_input"] - geom["truth"]).norm(dim=-1)
    report["supervised_error_px"] = _stats(errors[geom["usable"]])
    report["nonfinite_prediction_count"] = int((~torch.isfinite(output["fine"]["target_input"]).all(-1)).sum())
    report["failure_counts"] = {
        "no_valid_support": int((~geom["target_supported"]).sum()),
        "target_outside_window": int((~geom["inside"]).sum()),
        "nonfinite_prediction": report["nonfinite_prediction_count"],
    }
    if detail_limit:
        report["detail"] = report.get("per_window", [])[:detail_limit]
        report["detail_actual_count"] = min(detail_limit, report["windows"])
        report["detail_truncated"] = report["windows"] > detail_limit
    else:
        report["detail"] = []
        report["detail_actual_count"] = 0
        report["detail_truncated"] = bool(report["windows"])
    return report


@torch.no_grad()
def fixed_window_diagnostic(model, feature_pair, source_xy, target_xy, image_masks, *,
                            detail_limit=64, sample_id=None, scale_xy=(2.0, 2.0),
                            support_rule="image_valid_mask_only"):
    """Run the existing sample → enhance → readout path on a frozen window list."""
    f0, f1 = feature_pair
    source_xy, target_xy = source_xy.detach(), target_xy.detach()
    p0, pos0 = model.fine.sample(f0["fine"], source_xy)
    p1, pos1 = model.fine.sample(f1["fine"], target_xy)
    e0, e1 = model.fine.enhance_windows(p0, p1)
    fine = model.fine.readout(e0, e1, pos0, pos1, *image_masks)
    result = {key: _detach_cpu(value) for key, value in fine.items()}
    result.update(path="fixed_common_windows", source_xy=_detach_cpu(source_xy), target_center_xy=_detach_cpu(target_xy),
                  window_count=len(source_xy), detail_actual_count=min(detail_limit, len(source_xy)),
                  detail_limit=detail_limit, detail_truncated=len(source_xy) > detail_limit,
                  window_identity=dict(sample_id=sample_id, source_xy_order="continuous_xy",
                                       target_center_xy_order="continuous_xy", scale_xy=list(scale_xy),
                                       support_rule=support_rule))
    if detail_limit:
        result["detail"] = [dict(source_xy=result["source_input"][i].tolist(),
                                 target_xy=result["target_input"][i].tolist(),
                                 valid=bool(result["valid"][i]), score=_scalar(result["local_score"][i]))
                             for i in range(result["detail_actual_count"])]
    else:
        result["detail"] = []
    return result


def attach_geometry(record, *, pair_id, predictions, reference, mask0=None, mask1=None, data_identity=None):
    """Attach the unchanged independent metric-core result to an observation."""
    from lightmatch.evaluation.adapter import evaluate
    try:
        geometry = evaluate(predictions, pair_id, reference, mask0=mask0, mask1=mask1)
    except (ValueError, RuntimeError) as error:
        geometry = dict(pair_id=pair_id, solved=False, rmse_px=None,
                        success_at_5=False, evaluation_points=0,
                        geometry_failure_reason=type(error).__name__ + ': ' + str(error))
    record = dict(record)
    record["geometry"] = geometry
    record["sample_id"] = pair_id
    record["data_identity"] = data_identity
    record["geometry_relation"] = "independent_metric_core; observation did not enter fitting"
    return record


def build_observation(output, request, *, source_positive, reference=None, supervision_masks=None,
                      sample_id=None, data_identity=None, protocol_sha256=None, config_sha256=None,
                      source_code_commit=None, detail_limit=None):
    """Create a JSON-safe observation from one captured forward output."""
    req = _request(request)
    if not observation_enabled(req):
        return None
    if "observation_capture" not in output:
        raise ValueError("Forward must be called with the same enabled observation request")
    capture = output["observation_capture"]
    limit = req.detail_limit if detail_limit is None else detail_limit
    result = dict(schema_version=SCHEMA_VERSION, observation_version=OBSERVATION_VERSION,
                  sample_id=sample_id, data_identity=data_identity,
                  source_code_commit=source_code_commit, protocol_sha256=protocol_sha256,
                  config_sha256=config_sha256, mode=req.mode,
                  coordinate_system="continuous xy pixels; source fixed coarse center, target local refined",
                  units="input/original pixels after Frame restoration",
                  paths={"native": "inference_only", "auxiliary": "training_loss_only", "fixed": "external_window_list_only"},
                  native_match_count=int(output["valid"].sum()), output_status=output["status"],
                  coarse_ranking=coarse_ranking_report(capture, source_positive, top_k=req.rank_top_k),
                  candidate=None, local=None, fixed_window=None,
                  details_truncated=False)
    if supervision_masks is not None and reference is not None:
        result["candidate"] = candidate_report(output, source_positive, reference, supervision_masks,
                                                detail_limit=limit)
        result["local"] = local_report(output, reference, supervision_masks, detail_limit=limit)
    else:
        result["label_status"] = "not_attached"
    result["detail_actual_count"] = sum(len(v.get("details", [])) for v in (result["candidate"] or {},))
    result["details_truncated"] = bool((result["candidate"] or {}).get("detail_truncated", False)
                                       or (result["local"] or {}).get("detail_truncated", False))
    return result


def summarize_observations(records):
    """Aggregate numerator/denominator fields, not ratios of per-sample ratios."""
    records = list(records)
    if not records:
        return dict(schema_version=SCHEMA_VERSION, records=0, status="empty")
    def add(path, numerator, denominator):
        n = sum(int(r.get(path, {}).get(numerator, 0) or 0) for r in records if r.get(path))
        d = sum(int(r.get(path, {}).get(denominator, 0) or 0) for r in records if r.get(path))
        return dict(numerator=n, denominator=d, ratio=_ratio(n, d))
    return dict(schema_version=SCHEMA_VERSION, records=len(records),
                candidate_coverage=add("candidate", "effective_coverage_numerator", "effective_coverage_denominator"),
                candidate_condition_window=add("candidate", "condition_window_inside_count", "candidate_count"),
                native_windows=sum(int((r.get("local") or {}).get("windows", 0)) for r in records),
                native_supervised_errors=_stats(torch.cat([torch.tensor([])] + [
                    torch.tensor((r.get("local") or {}).get("supervised_error_px", {}).get("values", []), dtype=torch.float64)
                    for r in records])),
                status_counts={status: sum(r.get("output_status") == status for r in records)
                              for status in sorted({r.get("output_status") for r in records})})


def write_jsonl(path, records):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n")


def write_summary(path, summary):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(summary, ensure_ascii=False, allow_nan=False, indent=2) + "\n", encoding="utf-8")
