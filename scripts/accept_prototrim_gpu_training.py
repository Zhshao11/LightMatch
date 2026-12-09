"""Bounded synthetic-only full-loss GPU gate; never invokes a dataset loader."""
import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
BASELINE = "4b685c25f768515b9971cc327141899c161aa9c6"
FIXTURES = ("valid", "partial_support", "all_invalid")
sys.path.insert(0, str(ROOT / "src"))


def write(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def canonical(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()


def source_hashes():
    return {
        str(p.relative_to(ROOT)): digest(p)
        for folder in ("src", "configs", "protocols")
        for p in sorted((ROOT / folder).rglob("*"))
        if p.is_file() and "__pycache__" not in p.parts and p.suffix != ".pyc"
    }


def occupancy():
    fields = "index,uuid,name,memory.used,memory.total,utilization.gpu"
    gpu = subprocess.check_output(
        ["nvidia-smi", f"--query-gpu={fields}", "--format=csv,noheader"], text=True
    )
    apps = subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=gpu_uuid,pid,used_memory", "--format=csv,noheader"],
        text=True,
    )
    return {"gpu_csv": gpu.strip(), "compute_apps_csv": apps.strip()}


def assert_free(uuid, record):
    if uuid not in record["gpu_csv"]:
        raise RuntimeError("Selected GPU UUID absent")
    if any(row.split(",")[0].strip() == uuid for row in record["compute_apps_csv"].splitlines()):
        raise RuntimeError("Selected GPU has another compute process; do not allocate or evict")


def frozen_config(scan):
    cfg = json.loads((ROOT / "configs/prototrim_v1.json").read_text())
    cfg["semantic"]["enabled"] = False
    cfg["supervision"]["distill_weight"] = 0.0
    cfg["context"]["mamba_layers"] = scan
    assert cfg["context"]["router_layers"] == 2 and cfg["backbone"]["deploy"] is False
    return cfg


def prepare(out, uuid):
    if out.exists():
        raise RuntimeError("Refuse to overwrite an existing run")
    if git("status", "--porcelain"):
        raise RuntimeError("Commit the acceptance code before execution")
    out.mkdir(parents=True)
    hashes = source_hashes()
    # Byte-for-byte model/config/protocol identity against the audited delivery.
    for path, value in hashes.items():
        blob = subprocess.check_output(["git", "show", f"{BASELINE}:{path}"], cwd=ROOT)
        if hashlib.sha256(blob).hexdigest() != value:
            raise RuntimeError("Baseline source mismatch: " + path)
    resource = occupancy()
    assert_free(uuid, resource)
    configs = {str(scan): frozen_config(scan) for scan in (1, 0)}
    for scan, cfg in configs.items():
        write(out / f"config_scan_{scan}.json", cfg)
    plan = dict(
        schema="prototrim_gpu_training_gate.v1",
        baseline_delivery_commit=BASELINE,
        execution_commit=git("rev-parse", "HEAD"),
        execution_worktree_status=git("status", "--porcelain", "--untracked-files=no"),
        source_hashes=hashes,
        source_hashes_sha256=canonical(hashes),
        script_sha256=digest(__file__),
        config_sha256={scan: canonical(cfg) for scan, cfg in configs.items()},
        config_file_sha256={scan: digest(out / f"config_scan_{scan}.json") for scan in configs},
        common_changes_from_delivery={"semantic.enabled": False, "supervision.distill_weight": 0.0},
        only_between_variant_change="context.mamba_layers: 1 versus 0",
        size=256, actual_batch=4, accumulation=1, model_mode="train",
        unfused=True, router_layers=2, teacher=None, observation="off", diagnostics=False,
        initialization="seeded original CPU PyTorch construction; no checkpoint load",
        seed=configs["1"]["seed"], fixture_seed=20261209,
        identical_shared_initial_parameters_and_persistent_buffers=True,
        fixture_order=list(FIXTURES), variant_order=[1, 0],
        optimizer=dict(name="AdamW", lr=0.0003, betas=[0.9, 0.999], eps=1e-8,
                       weight_decay=0.01, groups="all unique trainable parameters"),
        precision="FP32; AMP disabled; CUDA matmul and cuDNN TF32 disabled",
        determinism="deterministic_algorithms=True, cuDNN benchmark=False, CUBLAS_WORKSPACE_CONFIG=:4096:8",
        max_optimizer_steps=6, steps_per_fresh_case=1,
        loss="unaltered training_loss; mean of four independently normalized complete pair objectives",
        full_loss_components=["coarse", "native+auxiliary fine", "matchability", "proto_reg", "distill=0"],
        normal_fixture_requires_fine_targets_per_pair=True,
        expected_gradient_policy="per-path positive finite gradient and changed parameter for nonempty fixtures; "
                                 "all-invalid permits zeros/unused gradients and requires finite backward/update",
        memory_unit="MiB", memory_boundary="reset before CUDA model/input allocation; through complete loss, "
                                                "backward and lazy AdamW state allocation; CPU audit snapshots",
        failure_policy="stop at first failed case; no batch/precision/config fallback",
        real_image_reads=0, real_teacher_inference=0, real_parameter_updates=0,
        real_training=False, validation_test_access=False, test316_sealed=True,
        size512="not executed: no frozen 512 training plan; 256 gate is not 512 evidence",
        selected_gpu_uuid=uuid, resource_before=resource,
    )
    write(out / "run_plan.json", plan)
    return plan


def run_all(out, uuid):
    plan = prepare(out, uuid)
    records = []
    for fixture in FIXTURES:
        for scan in (1, 0):
            before = occupancy()
            try:
                assert_free(uuid, before)
            except Exception as exc:
                write(out / "STOP.json", dict(status="RESOURCE_BLOCKED", error=str(exc), occupancy=before))
                return 2
            case = out / f"{fixture}_scan_{scan}"
            case.mkdir()
            write(case / "resource_before.json", before)
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=uuid, CUBLAS_WORKSPACE_CONFIG=":4096:8",
                       OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
                       PYTHONDONTWRITEBYTECODE="1")
            command = [sys.executable, str(Path(__file__).resolve()), "--case", str(case),
                       "--scan", str(scan), "--fixture", fixture]
            with (case / "stdout.log").open("w") as log:
                rc = subprocess.run(command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT).returncode
            write(case / "resource_after.json", occupancy())
            result_path = case / "result.json"
            result = json.loads(result_path.read_text()) if result_path.exists() else {"status": "PROCESS_FAILED"}
            records.append(dict(fixture=fixture, scan=scan, returncode=rc, result=result))
            write(out / "index.json", records)
            print(f"{fixture} scan={scan}: {result['status']}", flush=True)
            if rc or result["status"] != "PASS":
                write(out / "STOP.json", dict(status="FAILED", fixture=fixture, scan=scan, returncode=rc))
                return 1
    # Every fresh case/variant must share the same surviving initial state and fixture tensors.
    assert len({r["result"]["common_initial_state_sha256"] for r in records}) == 1
    for fixture in FIXTURES:
        pair = [r["result"] for r in records if r["fixture"] == fixture]
        assert pair[0]["fixture_sha256"] == pair[1]["fixture_sha256"]
    write(out / "summary.json", dict(
        status="PASS", execution_commit=plan["execution_commit"], cases=6, optimizer_steps=6,
        common_initial_state_identical=True, paired_fixture_tensors_identical=True,
        real_image_reads=0, teacher_inference=0, real_parameter_updates=0,
        synthetic_optimizer_steps=6, no_512_claim=True, no_real_training=True,
        no_accuracy_or_timing_claim=True,
    ))
    return 0


def tensor_hash(items):
    h = hashlib.sha256()
    for name, tensor in sorted(items):
        h.update(name.encode())
        h.update(str(tensor.dtype).encode())
        h.update(str(tuple(tensor.shape)).encode())
        h.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def case_run(case, scan, fixture):
    import torch
    import numpy as np
    import random
    from lightmatch.models.matcher import LightMatch
    from lightmatch.losses.supervision import training_loss

    counts = dict(real_image_read_attempts=0, teacher_calls=0, optimizer_steps=0)
    # Fail closed on image decoders. No dataset module or real sample path is opened.
    def reject_image(*args, **kwargs):
        counts["real_image_read_attempts"] += 1
        raise RuntimeError("Image decoding prohibited")
    from PIL import Image
    import cv2
    Image.open = reject_image
    cv2.imread = reject_image
    cv2.imdecode = reject_image
    cv2.imreadmulti = reject_image
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True)
    plan = json.loads((case.parent / "run_plan.json").read_text())
    assert git("rev-parse", "HEAD") == plan["execution_commit"]
    assert source_hashes() == plan["source_hashes"]
    cfg = json.loads((case.parent / f"config_scan_{scan}.json").read_text())
    assert canonical(cfg) == plan["config_sha256"][str(scan)]
    seed = cfg["seed"]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    # Build canonical scan-on CPU state first; strictly load every surviving key into no-scan.
    base = LightMatch(frozen_config(1))
    canonical_state = {k: v.detach().clone() for k, v in base.state_dict().items()}
    if scan:
        model = base
    else:
        model = LightMatch(cfg)
        filtered = {k: v for k, v in canonical_state.items() if not k.startswith("context.mamba.")}
        model.load_state_dict(filtered, strict=True)
        del base
    common_hash = tensor_hash((k, v) for k, v in model.state_dict().items()
                              if not k.startswith("context.mamba."))
    initial_hash = tensor_hash(model.state_dict().items())
    assert not cfg["semantic"]["enabled"] and cfg["supervision"]["distill_weight"] == 0
    assert not any("teacher" in k for k in model.state_dict())
    assert all(not getattr(m, "deploy", False) for m in model.modules())
    assert len(model.context.router.blocks) == 2 and len(model.context.mamba) == scan
    del canonical_state

    B, H = plan["actual_batch"], plan["size"]
    generator = torch.Generator().manual_seed(plan["fixture_seed"])
    image0 = torch.rand(B, 1, H, H, generator=generator)
    image1 = torch.zeros_like(image0)
    image_masks = [torch.ones(B, H, H, dtype=torch.bool) for _ in range(2)]
    matrices = torch.eye(3).repeat(B, 1, 1)
    translations = [(2, 0), (-2, 2), (0, -2), (2, 2)]
    for i, (dx, dy) in enumerate(translations):
        matrices[i, :2, 2] = torch.tensor([dx, dy])
        sx, sy = max(0, -dx), max(0, -dy)
        tx, ty = max(0, dx), max(0, dy)
        w, h = H - abs(dx), H - abs(dy)
        image1[i, :, ty:ty+h, tx:tx+w] = image0[i, :, sy:sy+h, sx:sx+w]
        # These are known padding/collection masks of each own raster, not overlap masks.
        image_masks[1][i] = False
        image_masks[1][i, ty:ty+h, tx:tx+w] = True
    if fixture == "partial_support":
        for i in range(B):
            image_masks[0][i, 48+i*4:80+i*4, 48:96] = False
            image_masks[1][i, 120:160, 112+i*4:144+i*4] = False
    elif fixture == "all_invalid":
        image_masks = [torch.zeros_like(m) for m in image_masks]
    # Label-only support is separate and is never passed into the model.
    supports = [m.clone() for m in image_masks]
    if fixture == "partial_support":
        supports[0][:, 184:208, 48:112] = False
        supports[1][:, 24:48, 152:216] = False
    fixture_hash = tensor_hash([("image0", image0), ("image1", image1), ("matrices", matrices)]
                              + [(f"image_mask{i}", m) for i, m in enumerate(image_masks)]
                              + [(f"supervision_support{i}", m) for i, m in enumerate(supports)])
    sample_ids = [f"synthetic_{fixture}_{i}" for i in range(B)]
    identities = [dict(seed=seed, pair_id=s, presentation_token=0) for s in sample_ids]
    from lightmatch.losses.sampling import sampling_seed
    for identity in identities:
        sampling_seed(identity)  # Validate the public contract before creating a CUDA context.
    parameters_before = {n: p.detach().clone() for n, p in model.named_parameters()}
    buffers_before = {n: v.detach().clone() for n, v in model.named_buffers()}
    torch.cuda.init()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    memory = {}

    def snapshot(stage):
        torch.cuda.synchronize()
        memory[stage] = {k: fn() / (1024**2) for k, fn in (
            ("allocated_MiB", torch.cuda.memory_allocated),
            ("reserved_MiB", torch.cuda.memory_reserved),
            ("peak_allocated_MiB", torch.cuda.max_memory_allocated),
            ("peak_reserved_MiB", torch.cuda.max_memory_reserved))}

    def finite_tree(value):
        if isinstance(value, torch.Tensor):
            if value.is_floating_point():
                assert bool(torch.isfinite(value).all()), "Nonfinite tensor"
        elif isinstance(value, dict):
            for v in value.values():
                finite_tree(v)
        elif isinstance(value, (tuple, list)):
            for v in value:
                finite_tree(v)

    snapshot("before_allocation")
    model = model.cuda().train()
    # Reassert tied Parameter identity after device conversion.
    for left, right in zip(model.backbone.optical[1:], model.backbone.sar[1:]):
        assert left.rbr_dense.conv.weight is right.rbr_dense.conv.weight
        assert left.rbr_1x1.conv.weight is right.rbr_1x1.conv.weight
    image0, image1, matrices = image0.cuda(), image1.cuda(), matrices.cuda()
    image_masks = [m.cuda() for m in image_masks]
    supports = [m.cuda() for m in supports]
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0003, betas=(0.9, 0.999),
                                 eps=1e-8, weight_decay=0.01)
    assert not optimizer.state
    optimizer.zero_grad(set_to_none=True)
    snapshot("model_inputs_optimizer_no_moments")
    write(case / "progress.json", dict(stage="before_forward", optimizer_steps=0))
    backbone_calls = []
    hook = model.backbone.register_forward_pre_hook(
        lambda m, args: backbone_calls.append({"shape": list(args[0].shape), "modality": args[2]}))
    started = time.perf_counter()
    output = model(image0, image1, image_valid_mask0=image_masks[0],
                   image_valid_mask1=image_masks[1], sample_ids=sample_ids,
                   diagnostics=False, observation=None)
    hook.remove()
    assert backbone_calls == [{"shape": [4, 1, 256, 256], "modality": "optical"},
                              {"shape": [4, 1, 256, 256], "modality": "sar"}]
    snapshot("after_forward")
    write(case / "progress.json", dict(stage="after_forward_before_loss", optimizer_steps=0))
    finite_tree(output)
    loss, details = training_loss(
        model, output, matrices, sampling_identity=identities,
        supervision_support_masks=tuple(supports), diagnostics=False,
        teacher=None, images=(image0, image1))
    snapshot("after_full_training_loss")
    write(case / "progress.json", dict(stage="after_full_loss_before_backward", optimizer_steps=0,
                                      loss=float(loss.detach()), memory=memory, counts=counts))
    assert loss.requires_grad and bool(torch.isfinite(loss))
    assert all(d["distill"] == 0.0 for d in details["pair_details"])
    expected = sum(
        d["coarse"] + d["fine"] + 0.3*d["matchability"] + 0.1*d["proto_reg"]
        for d in details["pair_details"]) / B
    assert abs(float(loss.detach()) - expected) <= 1e-5
    if fixture != "all_invalid":
        assert all(d["coarse_rows"] > 0 and
                   d["native_fine_targets"] + d["training_only_fine_targets"] > 0
                   for d in details["pair_details"]), "Normal fixture missing real fine supervision"
    else:
        assert details["real_empty_supervision_pairs"] == B
        assert details["coarse_rows"] == details["native_fine_targets"] == details["training_only_fine_targets"] == 0
    loss.backward()
    snapshot("after_backward")
    write(case / "progress.json", dict(stage="after_backward_before_step", optimizer_steps=0,
                                      loss=float(loss.detach()), memory=memory, counts=counts))
    gradients = {}
    for n, p in model.named_parameters():
        if p.grad is None:
            gradients[n] = dict(present=False, finite=True, nonzero_elements=0, l1=0.0, l2=0.0)
        else:
            g = p.grad.detach().cpu()
            assert bool(torch.isfinite(g).all()), "Nonfinite gradient: " + n
            gradients[n] = dict(present=True, finite=True,
                                nonzero_elements=int(torch.count_nonzero(g)),
                                l1=float(g.abs().sum()), l2=float(g.norm()))
    expected_prefixes = [
        "backbone.optical.0.", "backbone.sar.0.", "backbone.optical.1.", "backbone.sar.1.",
        "backbone.optical.2.", "backbone.sar.2.", "context.in_proj.",
        "context.compressor.predictor.", "context.router.prototypes",
        "context.router.blocks.0.", "context.router.blocks.1.",
        "coarse.project.", "coarse.dustbin", "fine.enhance.",
    ] + (["context.mamba.0."] if scan else [])
    if fixture != "all_invalid":
        for prefix in expected_prefixes:
            selected = [r for n, r in gradients.items() if n.startswith(prefix)]
            assert selected and any(r["present"] and r["nonzero_elements"] > 0 for r in selected), \
                "Missing expected gradient path: " + prefix
    # Exactly one isolated update, including lazy first/second-moment allocation.
    write(case / "progress.json", dict(stage="optimizer_step_attempt", optimizer_steps=0,
                                      memory=memory, counts=counts))
    optimizer.step()
    counts["optimizer_steps"] += 1
    snapshot("after_optimizer_step")
    write(case / "progress.json", dict(stage="after_step", optimizer_steps=1, memory=memory, counts=counts))
    finite_tree(model.state_dict())
    finite_tree(optimizer.state_dict())
    parameters = {}
    for n, p in model.named_parameters():
        now = p.detach().cpu()
        delta = now - parameters_before[n]
        parameters[n] = dict(**gradients[n], changed_elements=int(torch.count_nonzero(delta)),
                             update_l1=float(delta.abs().sum()), update_max_abs=float(delta.abs().max()))
    path_results = {}
    for prefix in expected_prefixes:
        selected = [r for n, r in parameters.items() if n.startswith(prefix)]
        path_results[prefix] = dict(
            parameter_tensors=len(selected), gradient_tensors=sum(r["present"] for r in selected),
            nonzero_gradient_tensors=sum(r["nonzero_elements"] > 0 for r in selected),
            changed_tensors=sum(r["changed_elements"] > 0 for r in selected),
            gradient_l1=sum(r["l1"] for r in selected),
            update_l1=sum(r["update_l1"] for r in selected),
            required_nonzero=(fixture != "all_invalid"),
        )
        if fixture != "all_invalid":
            assert path_results[prefix]["changed_tensors"] > 0, "Expected path did not update: " + prefix
    buffers = {}
    for n, v in model.named_buffers():
        now = v.detach().cpu()
        buffers[n] = dict(changed=not torch.equal(now, buffers_before[n]),
                          finite=bool(torch.isfinite(now).all()))
    for n, v in model.named_buffers():
        if n.endswith("num_batches_tracked"):
            assert int(v.detach().cpu() - buffers_before[n]) == 1
    snapshot("after_finiteness_audit")
    checkpoint = case / "isolated_state.pt"
    torch.save(dict(model={k: v.detach().cpu() for k, v in model.state_dict().items()},
                    optimizer=optimizer.state_dict(), initial_state_sha256=initial_hash,
                    config=cfg, fixture=fixture, optimizer_steps=1), checkpoint)
    assert counts["optimizer_steps"] == 1 and counts["real_image_read_attempts"] == 0
    assert not any(k.startswith("lightmatch.data") for k in sys.modules)
    write(case / "parameters.json", parameters)
    write(case / "buffers.json", buffers)
    write(case / "loss_details.json", details)
    result = dict(
        status="PASS", fixture=fixture, scan=scan, size=H, actual_batch=B,
        seed=seed, initial_state_sha256=initial_hash, common_initial_state_sha256=common_hash,
        fixture_sha256=fixture_hash, config_sha256=canonical(cfg),
        execution_commit=plan["execution_commit"],
        environment=dict(python=sys.version, torch=torch.__version__, cuda=torch.version.cuda,
                         cudnn=torch.backends.cudnn.version(), device=torch.cuda.get_device_name(),
                         gpu_uuid=os.environ["CUDA_VISIBLE_DEVICES"], tf32_matmul=False,
                         tf32_cudnn=False, AMP=False, deterministic_algorithms=True,
                         cublas_workspace_config=os.environ["CUBLAS_WORKSPACE_CONFIG"]),
        precision_dtypes=sorted({str(p.dtype) for p in model.parameters()}),
        backbone_calls=backbone_calls,
        parameter_count=sum(p.numel() for p in model.parameters()),
        loss=float(loss.detach()), loss_reconstruction=expected,
        coarse_rows=details["coarse_rows"], native_fine_targets=details["native_fine_targets"],
        auxiliary_fine_targets=details["training_only_fine_targets"],
        native_candidates=[len(p["coarse_ids"]) for p in output["pair_outputs"]],
        supervision_counts_per_pair=[
            dict(coarse=d["coarse_rows"], native=d["native_fine_targets"],
                 auxiliary=d["training_only_fine_targets"]) for d in details["pair_details"]],
        path_gradients_and_updates=path_results,
        all_gradients_parameters_buffers_optimizer_finite=True,
        gradient_present_tensors=sum(r["present"] for r in parameters.values()),
        gradient_nonzero_tensors=sum(r["nonzero_elements"] > 0 for r in parameters.values()),
        changed_parameter_tensors=sum(r["changed_elements"] > 0 for r in parameters.values()),
        optimizer_state_parameters=len(optimizer.state), optimizer_state_lazy_allocated=True,
        memory=memory, memory_unit="MiB", elapsed_full_case_seconds=time.perf_counter()-started,
        elapsed_is_not_a_benchmark=True,
        counts=counts, real_training_updates=0, dataset_loader_imported=False,
        teacher_explicitly_disabled=True, unfused=True, router_layers=2,
        final_state_sha256=tensor_hash(model.state_dict().items()),
        checkpoint_file_sha256=digest(checkpoint),
        checkpoint_storage=str(checkpoint), persisted_state="post-update synthetic model and AdamW",
        initial_state_storage="reproducible CPU seeded construction; full state hash, no pretrained load",
        all_invalid_note="No geometric/fine/matchability supervision; prototype orthogonality may "
                         "remain nonzero. Zero-grad tensors may change through AdamW weight decay."
                         if fixture == "all_invalid" else None,
    )
    write(case / "result.json", result)
    print(json.dumps(result, ensure_ascii=False, allow_nan=False), flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path)
    p.add_argument("--gpu-uuid")
    p.add_argument("--case", type=Path)
    p.add_argument("--scan", type=int, choices=(0, 1))
    p.add_argument("--fixture", choices=FIXTURES)
    args = p.parse_args()
    if args.case:
        try:
            case_run(args.case, args.scan, args.fixture)
            return 0
        except Exception:
            error = traceback.format_exc()
            write(args.case / "result.json", dict(status="FAIL", error=error))
            print(error, flush=True)
            return 1
    if not args.out or not args.gpu_uuid:
        p.error("--out and --gpu-uuid required")
    return run_all(args.out.resolve(), args.gpu_uuid)


if __name__ == "__main__":
    raise SystemExit(main())
