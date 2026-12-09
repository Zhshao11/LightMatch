"""Frozen A/B ProtoTrim training. No model/loss/metric definitions live here."""
import argparse
import copy
import datetime
import gzip
import hashlib
import json
import os
from pathlib import Path
import random
import shutil
import subprocess
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "outputs/prototrim_training_protocol_v1"
ANCHOR = "dbad6532d2f6fcc20d462782b1b22ff65d9d0b96"
sys.path.insert(0, str(ROOT / "src"))


def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def write(path, value):
    from lightmatch.fixed_recipe import atomic_json
    atomic_json(path, value)


def read(path):
    return json.loads(Path(path).read_text())


def append(path, value):
    with Path(path).open("a") as f:
        f.write(json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n")
        f.flush()


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def canonical(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     ensure_ascii=True).encode()).hexdigest()


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()


def cpu_state_hash(state):
    h = hashlib.sha256()
    for k, v in sorted(state.items()):
        h.update(k.encode())
        h.update(str(v.dtype).encode())
        h.update(str(tuple(v.shape)).encode())
        h.update(v.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def configure():
    import torch
    import cv2
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True)


def reseed(seed=2026, cuda=False):
    import numpy as np
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if cuda:
        torch.cuda.manual_seed_all(seed)


def frozen_configs():
    planned = read(PROTOCOL / "planned_group_configs.json")
    result = copy.deepcopy(planned["configs"])
    for label, cfg in result.items():
        if canonical(cfg) != planned["config_sha256"][label]:
            raise ValueError("Planned configuration identity differs")
        # The human launch authorization enables execution without changing the recipe.
        cfg["execution"]["allow_formal_training"] = True
        cfg["execution"]["protocol_only"] = False
    check = copy.deepcopy(result["A"])
    check["context"]["mamba_layers"] = 0
    if check != result["B"]:
        raise ValueError("Groups differ beyond the frozen scan switch")
    return result


def build_initial_models(configs):
    import torch
    from lightmatch.models.matcher import LightMatch
    reseed()
    a = LightMatch(configs["A"])
    b = LightMatch(configs["B"])
    source = a.state_dict()
    target = b.state_dict()
    extra = set(source) - set(target)
    if not extra or any(not k.startswith("context.mamba.") for k in extra):
        raise ValueError("Unexpected scan-specific state keys")
    if set(target) - set(source):
        raise ValueError("B has unexpected state keys")
    filtered = {k: source[k] for k in target}
    b.load_state_dict(filtered, strict=True)
    for k, value in b.state_dict().items():
        if value.shape != source[k].shape or not torch.equal(value, source[k]):
            raise ValueError("Unequal common initial state: " + k)
    ab, bb = dict(a.named_buffers()), dict(b.named_buffers())
    for k in set(ab) & set(bb):
        if not torch.equal(ab[k], bb[k]):
            raise ValueError("Unequal common buffer: " + k)
    check_aliases(a)
    check_aliases(b)
    return {"A": a, "B": b}, cpu_state_hash(filtered), sorted(extra)


def check_aliases(model):
    for left, right in zip(model.backbone.optical[1:], model.backbone.sar[1:]):
        if left.rbr_dense.conv.weight is not right.rbr_dense.conv.weight:
            raise ValueError("Shared dense Parameter alias lost")
        if left.rbr_1x1.conv.weight is not right.rbr_1x1.conv.weight:
            raise ValueError("Shared 1x1 Parameter alias lost")


def coverage_guard(details):
    if details["coarse_rows"] == 0:
        raise RuntimeError("Full batch has zero effective coarse supervision")
    if details["native_fine_targets"] + details["training_only_fine_targets"] == 0:
        raise RuntimeError("Full batch has zero effective fine supervision")


def finite_tree(value):
    import torch
    if isinstance(value, torch.Tensor):
        return not value.is_floating_point() or bool(torch.isfinite(value).all())
    if isinstance(value, dict):
        return all(finite_tree(v) for v in value.values())
    if isinstance(value, (list, tuple)):
        return all(finite_tree(v) for v in value)
    return True


def reconcile_log(path, committed):
    """Recovery checkpoint contains its last record; restore a lost final append."""
    if not Path(path).exists():
        rows = []
    else:
        rows = []
        for line in Path(path).read_text().splitlines():
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                break  # A torn final append is uncommitted.
    count = committed["updates"]
    rows = [r for r in rows if r["update"] < count]
    by_update = {}
    for row in rows:
        if row["update"] in by_update and by_update[row["update"]] != row:
            raise RuntimeError("Conflicting duplicate update records")
        by_update[row["update"]] = row
    if count and count - 1 not in by_update:
        last = committed.get("last_record")
        if last is None or last["update"] != count - 1:
            raise RuntimeError("Committed update missing its recoverable log record")
        by_update[count - 1] = last
    if set(by_update) != set(range(count)):
        raise RuntimeError("Training update log has an unrecoverable gap")
    temporary = Path(path).with_suffix(".reconciled")
    with temporary.open("w") as f:
        for u in range(count):
            f.write(json.dumps(by_update[u], separators=(",", ":"), allow_nan=False) + "\n")
    temporary.replace(path)


def dataset(plan):
    from lightmatch.data.osdataset import OSData
    return OSData(ROOT, plan["dataset_root"], Path(plan["reference_root"]) / "plan.json",
                  mode="formal_train")


def protect(plan):
    if git("rev-parse", "HEAD") != plan["execution_commit"]:
        raise ValueError("Execution commit changed")
    for name, expected in plan["source_hashes"].items():
        if sha(ROOT / name) != expected:
            raise ValueError("Runtime source/config/protocol changed: " + name)
    for name, expected in plan["reference_hashes"].items():
        if sha(Path(plan["reference_root"]) / name) != expected:
            raise ValueError("Reference metadata changed: " + name)


def stop_check(out):
    if (out / "STOP.json").exists():
        raise RuntimeError("Paired run stop marker exists; no automatic recipe fallback")


def prepare(args):
    import numpy as np
    import torch
    import cv2
    from lightmatch.data.osdataset import OSData
    from lightmatch.evaluation import registration_metrics as core
    from lightmatch.fixed_recipe import update_lr
    if args.run.exists():
        raise FileExistsError("Run already exists; never overwrite a historical run")
    if git("status", "--porcelain"):
        raise RuntimeError("Commit execution source before preparing")
    lock = read(PROTOCOL / "protocol_lock.json")
    for path, expected in lock["files"].items():
        if sha(PROTOCOL / path) != expected:
            raise ValueError("Frozen training protocol lock differs: " + path)
    frozen = read(PROTOCOL / "protocol.json")
    for path, expected in frozen["source_config_protocol_hashes"].items():
        if sha(ROOT / path) != expected:
            raise ValueError("Audited source/config/protocol differs: " + path)
    for gpu in (args.gpu_a, args.gpu_b):
        core.gpu_exclusive(gpu)
    if args.gpu_a == args.gpu_b:
        raise ValueError("Concurrent workers require two distinct idle GPUs")
    if shutil.disk_usage(ROOT).free < 8 * 1024**3:
        raise RuntimeError("Need at least 8 GiB available storage")
    ds = OSData(ROOT, args.dataset, Path(args.references) / "plan.json", mode="formal_train")
    if [len(ds.roles[k]) for k in ("module_train", "module_val", "module_test")] != [1500, 176, 316]:
        raise ValueError("Frozen split counts differ")
    # The existing dataset guard raises before opening any test image.
    try:
        ds.load("module_test", ds.roles["module_test"][0])
    except PermissionError:
        pass
    else:
        raise RuntimeError("Test image guard is not active")
    configs = frozen_configs()
    models, shared_hash, extra = build_initial_models(configs)
    args.run.mkdir(parents=True)
    groups = {}
    for label in ("A", "B"):
        directory = args.run / label
        directory.mkdir()
        state = {k: v.detach().cpu() for k, v in models[label].state_dict().items()}
        torch.save(state, directory / "original_cpu_state.pt")
        write(directory / "config.json", configs[label])
        groups[label] = dict(
            config=configs[label], config_sha256=canonical(configs[label]),
            original_state_sha256=cpu_state_hash(state),
            original_state_file_sha256=sha(directory / "original_cpu_state.pt"),
            gpu_uuid=args.gpu_a if label == "A" else args.gpu_b,
            parameter_names=[n for n, p in models[label].named_parameters() if p.requires_grad],
            parameter_count=sum(p.numel() for p in models[label].parameters()),
        )
    hashes = {p: sha(ROOT / p) for p in git("ls-files", "src", "scripts", "tests", "configs",
                                           "protocols").splitlines()}
    hashes.update({str(p.relative_to(ROOT)): sha(p) for p in PROTOCOL.glob("*") if p.is_file()})
    trajectory = [update_lr(u, 375) for u in range(11250)]
    write(args.run / "lr_plan.json", dict(S=375, T=11250, W=375, trajectory=trajectory))
    plan = dict(
        schema="lightmatch.prototrim.paired_actual_train.v1", status="FROZEN_READY",
        authorization="Human explicitly requested training on bl_tunnel, existing environment first",
        frozen_protocol_commit="bd2e5449f9937bf3da0dc23b19b8d9b0a4973525",
        frozen_protocol_sha256=sha(PROTOCOL / "protocol.json"),
        frozen_protocol_lock_sha256=sha(PROTOCOL / "protocol_lock.json"),
        anchor=ANCHOR, execution_commit=git("rev-parse", "HEAD"), worktree_status="",
        source_hashes=hashes, source_tree_sha256=canonical(hashes),
        reference_hashes={p.name: sha(p) for p in Path(args.references).glob("*.json")},
        dataset_root=str(Path(args.dataset).resolve()),
        reference_root=str(Path(args.references).resolve()), datasets=ds.audit,
        dataset_transfer_verification_file=str(Path(args.references).parent / "verification.json"),
        dataset_transfer_verification_sha256=sha(Path(args.references).parent / "verification.json"),
        groups=groups, common_original_state_sha256=shared_hash, scan_only_keys=extra,
        only_runtime_overrides_from_planned_config={
            "execution.allow_formal_training": True, "execution.protocol_only": False},
        original_initialization="new CPU seed2026 random A; strict-load all original common keys to B; no trained checkpoint",
        optimizer=dict(name="AdamW", betas=[0.9, 0.999], eps=1e-8, weight_decay=1e-4,
                       all_unique_trainable_parameters=True, new_independent_history=True),
        lr=dict(minimum=1e-6, peak=1e-4, S=375, W=375, T=11250,
                apply_before_step=True, trajectory_file_sha256=sha(args.run / "lr_plan.json")),
        budget=dict(epochs=30, updates_per_group=11250, total_updates=22500, batch=4,
                    accumulation=False, dropped_per_epoch=0, early_stop_for_performance=False),
        seeds=dict(model_and_training=2026, parent_stream_and_augmentation=20261204),
        selection=frozen["selection"], stopping_rules=frozen["stopping_rules"],
        precision=dict(dtype="FP32", AMP=False, TF32=False, deterministic=True,
                       cudnn_benchmark=False, CUBLAS_WORKSPACE_CONFIG=":4096:8"),
        test316=dict(sealed=True, image_read=False, inference=False, timing=False, metrics=False),
        environment=dict(python=sys.version, executable=sys.executable, torch=torch.__version__,
                         numpy=np.__version__, opencv=cv2.__version__, cuda=torch.version.cuda,
                         cudnn=torch.backends.cudnn.version(), cpu_threads=2,
                         new_environment_created=False),
        gpu_metadata={g: core.gpu_metadata(g) for g in (args.gpu_a, args.gpu_b)},
        storage_free_bytes=shutil.disk_usage(args.run).free, estimated_storage_bytes=8 * 1024**3,
        actual_timing="separate training, validation, checkpoint IO and full-run wall seconds per group; equal update budget, not equal wall time",
        created_at_utc=now(),
    )
    write(args.run / "run_plan.json", plan)
    write(args.run / "status.json", dict(status="PREPARED", timestamp_utc=now(),
                                        model_updates=0, tests316_sealed=True))
    print("PLAN_FROZEN", plan["execution_commit"], shared_hash, flush=True)


def identity_for(plan, label, out):
    return dict(code_commit=plan["execution_commit"], source_tree_sha256=plan["source_tree_sha256"],
                config_sha256=plan["groups"][label]["config_sha256"],
                protocol_sha256=plan["groups"][label]["config"]["protocol_sha256"],
                data_identity=plan["datasets"]["identity"], run_plan_sha256=sha(out / "run_plan.json"))


def worker(args):
    wall_start = time.perf_counter()
    import torch
    from lightmatch.models.matcher import LightMatch
    from lightmatch.batching import collate_training_pairs
    from lightmatch.data.inputs import prediction_inputs
    from lightmatch.losses.supervision import training_loss
    from lightmatch.losses.sampling import spatial_coverage
    from lightmatch.geometry import supported
    from lightmatch.identity import state_hash
    from lightmatch.fixed_recipe import (update_lr, capture_rng, save_run_checkpoint,
                                         load_run_checkpoint, frozen_validation)
    from lightmatch.evaluation import registration_metrics as core
    from lightmatch.evaluation.adapter import evaluate
    from lightmatch.evaluation.module_summary import summarize_module
    out = args.run
    label = args.group
    directory = out / label
    plan = read(out / "run_plan.json")
    group = plan["groups"][label]
    cfg = group["config"]
    gpu = group["gpu_uuid"]
    protect(plan)
    core.gpu_exclusive(gpu)
    if os.environ.get("CUDA_VISIBLE_DEVICES") != gpu:
        raise ValueError("Worker CUDA device does not match frozen group device")
    ds = dataset(plan)
    identity = identity_for(plan, label, out)
    reseed()
    model = LightMatch(cfg)
    initial = directory / "original_cpu_state.pt"
    if sha(initial) != group["original_state_file_sha256"]:
        raise ValueError("Original initialization file changed")
    model.load_state_dict(torch.load(initial, map_location="cpu", weights_only=True), strict=True)
    if state_hash(model) != group["original_state_sha256"]:
        raise ValueError("Original initialization state changed")
    model.to("cuda:0")
    check_aliases(model)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-6, betas=(0.9, 0.999),
                            eps=1e-8, weight_decay=1e-4)
    reseed(cuda=True)
    progress = dict(epoch=0, next_batch=0, updates=0, presentations=0, phase="train",
                    best_successes=-1, best_epoch=None, best_sr=None,
                    timing=dict(training_seconds=0., validation_seconds=0., checkpoint_seconds=0.),
                    epoch_candidate_total=0, epoch_native_target_total=0, last_record=None)
    recovery = directory / "recovery.pt"
    if args.resume:
        progress = load_run_checkpoint(recovery, model, opt, identity, "cuda:0")
        reconcile_log(directory / "training_updates.jsonl", progress)
        append(directory / "resume_events.jsonl", dict(at=now(),progress_updates=progress["updates"],
                  incomplete_batch_policy="replay from persisted cleared boundary under original token"))
    else:
        if (directory / "step0.pt").exists() or recovery.exists():
            raise FileExistsError("Existing worker state requires explicit resume")
        if opt.state:
            raise ValueError("Original optimizer state is not empty")
        save_run_checkpoint(directory / "step0.pt", model, opt, progress, identity, "cuda:0")
        shutil.copyfile(directory / "step0.pt", recovery)
        common = {k: v for k, v in model.state_dict().items() if not k.startswith("context.mamba.")}
        if cpu_state_hash(common) != plan["common_original_state_sha256"]:
            raise ValueError("CUDA original common state differs")
        write(directory / "step0_identity.json", dict(
            original_state_sha256=state_hash(model), checkpoint_sha256=sha(directory / "step0.pt"),
            shared_initial_sha256=cpu_state_hash(common), optimizer_state_empty=True,
            RNG_sha256=hashlib.sha256(torch.get_rng_state().numpy().tobytes()).hexdigest(),
            cuda_rng_sha256=hashlib.sha256(torch.cuda.get_rng_state().cpu().numpy().tobytes()).hexdigest(),
            run_plan_sha256=identity["run_plan_sha256"], execution_commit=plan["execution_commit"],
            updates=0, group=label, gpu_uuid=gpu, device=torch.cuda.get_device_name()))
    write(directory / "ready.json", dict(group=label, pid=os.getpid(), updates=progress["updates"]))
    # Supervisor checks both fresh step0 identities before releasing either group.
    deadline = time.monotonic() + 180
    while not (out / "GO.json").exists():
        stop_check(out)
        if time.monotonic() > deadline:
            raise TimeoutError("Other worker did not reach original step0 barrier")
        time.sleep(0.25)
    model.train()
    groups = read(ROOT / "protocols/subsets/groups.json")
    torch.cuda.reset_peak_memory_stats()
    while progress["epoch"] < 30:
        stop_check(out)
        epoch = progress["epoch"]
        protect(plan)
        core.gpu_exclusive(gpu)
        presentations = list(ds.presentations(epoch))
        if len(presentations) != 1500:
            raise ValueError("Epoch does not present all frozen1500 pairs")
        schedule_hash = canonical([[pos, row["pair_id"], token] for pos, row, token in presentations])
        write(directory / f"schedule_epoch_{epoch+1:02d}.json",
              dict(epoch=epoch+1, ordered_sample_token_sha256=schedule_hash, pairs=1500))
        other = out / ("B" if label == "A" else "A") / f"schedule_epoch_{epoch+1:02d}.json"
        if other.exists() and read(other)["ordered_sample_token_sha256"] != schedule_hash:
            raise RuntimeError("Paired sample order/presentation tokens diverged")
        if progress["phase"] == "train":
            for batch in range(progress["next_batch"], 375):
                stop_check(out)
                u = progress["updates"]
                if u != epoch*375+batch:
                    raise RuntimeError("Update schedule cursor inconsistent")
                if u % 25 == 0:
                    core.gpu_exclusive(gpu)
                selected = presentations[batch*4:(batch+1)*4]
                current = dict(epoch=epoch+1, batch=batch, update=u,
                               pair_ids=[r["pair_id"] for _, r, _ in selected],
                               presentation_tokens=[token for _, _, token in selected])
                torch.cuda.synchronize()
                started = time.perf_counter()
                samples = [dict(ds.load("module_train", row, token=token), presentation_token=token)
                           for _, row, token in selected]
                inputs, matrices, masks, identities = collate_training_pairs(samples, device="cuda:0", seed=2026)
                if inputs["image0"].shape != (4, 1, 256, 256):
                    raise ValueError("Actual batch/input shape changed")
                output = model(**inputs, diagnostics=False, observation=None)
                loss, details = training_loss(model, output, matrices, sampling_identity=identities,
                        supervision_support_masks=masks, diagnostics=False, teacher=None,
                        images=(inputs["image0"], inputs["image1"]))
                if not bool(torch.isfinite(loss)):
                    raise FloatingPointError("Nonfinite full training loss")
                coverage_guard(details)
                if any(d["distill"] != 0 for d in details["pair_details"]):
                    raise RuntimeError("Disabled distillation produced nonzero loss")
                loss.backward()
                if not all(finite_tree(p.grad) for p in model.parameters() if p.grad is not None):
                    raise FloatingPointError("Nonfinite training gradient")
                lr = update_lr(u, 375)
                for param_group in opt.param_groups:
                    param_group["lr"] = lr
                stop_check(out)
                opt.step()
                opt.zero_grad(set_to_none=True)
                if not finite_tree(model.state_dict()) or not finite_tree(opt.state_dict()):
                    raise FloatingPointError("Nonfinite model/buffer/optimizer after update")
                # Detached scalar/spatial counts only; no full feature/correlation export.
                pair_records = []
                for index, (pair, detail) in enumerate(zip(output["pair_outputs"], details["pair_details"])):
                    f0, _ = pair["features"]
                    ids = torch.tensor(detail["training_only_ids"], device=matrices.device,
                                       dtype=torch.long).reshape(-1, 2)
                    pair_records.append(dict(
                        **detail,
                        native_spatial=spatial_coverage(pair["fine"]["source_input"].detach(),
                                                        (256, 256), strata=(4, 4)),
                        auxiliary_spatial=spatial_coverage(f0["coarse_xy"][ids[:, 0]].detach(),
                                                           (256, 256), strata=(4, 4)),
                        matchability_valid_source_counts=[
                            int((pair["proto_aux"][f"full_valid{s}"] &
                                 supported(masks[s][index:index+1], pair["proto_aux"][f"full_xy{s}"])).sum())
                            for s in (0, 1)]))
                candidates = [len(pair["coarse_ids"]) for pair in output["pair_outputs"]]
                torch.cuda.synchronize()
                train_seconds = time.perf_counter()-started
                record = dict(**current, group=label, lr=lr, loss=float(loss.detach()),
                    pair_details=pair_records, native_candidates=candidates,
                    coarse_rows=details["coarse_rows"], native_targets=details["native_fine_targets"],
                    auxiliary_targets=details["training_only_fine_targets"],
                    empty_supervision_pairs=details["real_empty_supervision_pairs"],
                    allocated_peak_MiB=torch.cuda.max_memory_allocated()/2**20,
                    reserved_peak_MiB=torch.cuda.max_memory_reserved()/2**20,
                    training_seconds=train_seconds)
                progress.update(next_batch=batch+1, updates=u+1, presentations=progress["presentations"]+4)
                progress["epoch_candidate_total"] += sum(candidates)
                progress["epoch_native_target_total"] += details["native_fine_targets"]
                progress["timing"]["training_seconds"] += train_seconds
                progress["last_record"] = record
                if batch == 374:
                    progress["phase"] = "validate"
                io_start = time.perf_counter()
                save_run_checkpoint(recovery, model, opt, progress, identity, "cuda:0")
                append(directory / "training_updates.jsonl", record)
                progress["timing"]["checkpoint_seconds"] += time.perf_counter()-io_start
                if (u+1) % 25 == 0 or u == 0:
                    write(directory / "status.json", dict(status="RUNNING", group=label,
                          epoch=epoch+1, next_batch=batch+1, updates=u+1, last_loss=record["loss"],
                          native_targets=record["native_targets"], auxiliary_targets=record["auxiliary_targets"],
                          last_lr=lr, updated_at_utc=now()))
                    print(f"{label} epoch={epoch+1}/30 update={u+1}/11250 loss={record['loss']:.6f}", flush=True)
                del samples, inputs, matrices, masks, output, details, loss, pair_records, pair, f0, record
        if progress["epoch_candidate_total"] == 0 or progress["epoch_native_target_total"] == 0:
            raise RuntimeError("Epoch has zero native candidates or native effective fine targets")
        io_start = time.perf_counter()
        save_run_checkpoint(directory / f"epoch_{epoch+1:02d}_train.pt", model, opt, progress, identity, "cuda:0")
        progress["timing"]["checkpoint_seconds"] += time.perf_counter()-io_start
        torch.cuda.synchronize()
        validation_start = time.perf_counter()
        rows = []
        with frozen_validation(model, "cuda:0"):
            for row in ds.roles["module_val"]:
                stop_check(out)
                sample = ds.load("module_val", row)
                prediction = model(**prediction_inputs(sample, "cuda:0"), diagnostics=False, observation=None)
                rows.append(evaluate(prediction, row["pair_id"], sample["reference"].numpy(),
                            sample["evaluation_support_mask0"][0].numpy(),
                            sample["evaluation_support_mask1"][0].numpy()))
        torch.cuda.synchronize()
        summary = summarize_module(rows, [r["pair_id"] for r in ds.roles["module_val"]], groups)
        validation_seconds = time.perf_counter()-validation_start
        successes = sum(r["rmse_px"] is not None and r["rmse_px"] < 5 for r in rows)
        better = successes > progress["best_successes"]
        if better:
            progress.update(best_successes=successes, best_epoch=epoch+1,
                            best_sr=100*successes/176)
        progress["timing"]["validation_seconds"] += validation_seconds
        epoch_record = dict(group=label, epoch=epoch+1, updates=progress["updates"],
            successful_pairs=successes, strict_SR5_percent=100*successes/176,
            selected_as_best=better, best_epoch=progress["best_epoch"], validation=summary,
            candidate_total=progress["epoch_candidate_total"],
            native_fine_targets=progress["epoch_native_target_total"],
            schedule_sha256=schedule_hash, validation_seconds=validation_seconds,
            timing=progress["timing"], invocation_wall_seconds=time.perf_counter()-wall_start,
            source_commit=plan["execution_commit"], model_state_sha256=state_hash(model))
        io_start = time.perf_counter()
        write(directory / f"validation_epoch_{epoch+1:02d}.json", dict(rows=rows, **epoch_record))
        write(directory / f"epoch_{epoch+1:02d}.json", epoch_record)
        progress.update(epoch=epoch+1, next_batch=0, phase="train",
                        epoch_candidate_total=0, epoch_native_target_total=0)
        save_run_checkpoint(directory / f"epoch_{epoch+1:02d}.pt", model, opt, progress, identity, "cuda:0")
        shutil.copyfile(directory / f"epoch_{epoch+1:02d}.pt", directory / "last.pt")
        if better:
            shutil.copyfile(directory / f"epoch_{epoch+1:02d}.pt", directory / "best.pt")
        save_run_checkpoint(recovery, model, opt, progress, identity, "cuda:0")
        progress["timing"]["checkpoint_seconds"] += time.perf_counter()-io_start
        write(directory / "status.json", dict(status="TRAINING_COMPLETE" if epoch == 29 else "RUNNING",
              group=label, epochs_complete=epoch+1, updates=progress["updates"],
              best_epoch=progress["best_epoch"], best_SR5=progress["best_sr"], updated_at_utc=now()))
        print(f"{label} EPOCH {epoch+1} SR@5={100*successes/176:.6f}% best={progress['best_epoch']}", flush=True)
    if progress["updates"] != 11250:
        raise RuntimeError("Unexpected final update budget")
    selected = max([read(directory / f"epoch_{e:02d}.json") for e in range(1, 31)],
                   key=lambda row: (row["successful_pairs"], -row["epoch"]))
    if selected["epoch"] != progress["best_epoch"]:
        raise ValueError("Best selection differs from complete epoch history")
    best = torch.load(directory / "best.pt", map_location="cpu", weights_only=False)
    write(directory / "evaluation_lock.json", dict(group=label, best_epoch=selected["epoch"],
        successful_pairs=selected["successful_pairs"], strict_SR5_percent=selected["strict_SR5_percent"],
        checkpoint_sha256=sha(directory / "best.pt"), weights_state_sha256=cpu_state_hash(best["model"]),
        run_plan_sha256=identity["run_plan_sha256"], config_sha256=identity["config_sha256"],
        test_execution=False, test316_sealed=True, source_commit=plan["execution_commit"]))
    with gzip.open(directory / "training_updates.jsonl.gz", "wb") as f:
        f.write((directory / "training_updates.jsonl").read_bytes())
    write(directory / "checkpoint_identities.json", {
        name: dict(path=str(directory / name), sha256=sha(directory / name))
        for name in ["step0.pt", "best.pt", "last.pt"] +
                    [f"epoch_{e:02d}.pt" for e in range(1, 31)]})
    write(directory / "worker_timing.json", dict(
        group=label, completed_update_and_validation_totals=progress["timing"],
        current_invocation_total_wall_seconds=time.perf_counter()-wall_start,
        total_wall_boundary="worker function entry including original preparation/barrier, through final checkpoint hashing",
        comparison="fixed11250 updates; no equal-wall-time budget or system speed claim"))
    print(f"{label} COMPLETE: fixed30 epochs; test316 remains sealed", flush=True)


def supervise(args):
    plan = read(args.run / "run_plan.json")
    protect(plan)
    stop_check(args.run)
    children = {}
    logs = []
    try:
        for label in ("A", "B"):
            ready = args.run / label / "ready.json"
            if ready.exists():
                if not args.resume:
                    raise FileExistsError("Existing workers require explicit resume")
                ready.unlink()
        for label in ("A", "B"):
            gpu = plan["groups"][label]["gpu_uuid"]
            from lightmatch.evaluation import registration_metrics as core
            core.gpu_exclusive(gpu)
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpu, CUBLAS_WORKSPACE_CONFIG=":4096:8",
                       OMP_NUM_THREADS="2", MKL_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2",
                       PYTHONDONTWRITEBYTECODE="1")
            log = (args.run / label / "console.log").open("a")
            logs.append(log)
            cmd = [sys.executable, str(Path(__file__).resolve()), "worker", "--run", str(args.run),
                   "--group", label]
            if args.resume:
                cmd.append("--resume")
            children[label] = subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=log,
                                               stderr=subprocess.STDOUT)
        write(args.run / "processes.json", dict(supervisor_pid=os.getpid(),
              workers={k: v.pid for k, v in children.items()}, started_at_utc=now()))
        deadline = time.monotonic()+180
        while True:
            if all((args.run / k / "ready.json").exists() for k in children):
                break
            if any(proc.poll() is not None and
                   (proc.returncode != 0 or not (args.run / label / "ready.json").exists())
                   for label, proc in children.items()):
                raise RuntimeError("Worker exited before its original state was ready")
            if time.monotonic() > deadline:
                raise TimeoutError("Workers not ready")
            time.sleep(0.25)
        a, b = [read(args.run / k / "step0_identity.json") for k in ("A", "B")]
        for key in ("shared_initial_sha256", "RNG_sha256", "cuda_rng_sha256"):
            if a[key] != b[key]:
                raise ValueError("Original common state/RNG differs: " + key)
        if not (args.run / "GO.json").exists():
            write(args.run / "GO.json", dict(shared_original_state_verified=True,
                  independent_empty_optimizer_histories=True, original_CPU_CUDA_RNG_equal=True,
                  run_plan_sha256=sha(args.run / "run_plan.json"), released_at_utc=now()))
        write(args.run / "status.json", dict(status="TRAINING", timestamp_utc=now(),
                                            workers={k: v.pid for k, v in children.items()}))
        while any(proc.poll() is None for proc in children.values()):
            failed = {k: p.returncode for k, p in children.items()
                      if p.poll() is not None and p.returncode != 0}
            if failed:
                write(args.run / "STOP.json", dict(status="WORKER_FAILED", workers=failed, at=now()))
            time.sleep(2)
        failed = {k: p.returncode for k, p in children.items() if p.returncode}
        if failed:
            raise RuntimeError("Paired training stopped: " + str(failed))
        # Only compare schedules actually produced by both full runs, never candidate counts.
        for epoch in range(1, 31):
            schedules = [read(args.run / k / f"schedule_epoch_{epoch:02d}.json") for k in ("A", "B")]
            if schedules[0] != schedules[1]:
                raise ValueError("Final paired epoch schedules differ")
        write(args.run / "status.json", dict(status="COMPLETE", groups=["A", "B"],
              updates_per_group=11250, total_updates=22500, test316_sealed=True,
              completed_at_utc=now()))
    finally:
        for log in logs:
            log.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("prepare", "supervise", "worker"))
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--gpu-a")
    parser.add_argument("--gpu-b")
    parser.add_argument("--dataset")
    parser.add_argument("--references")
    parser.add_argument("--group", choices=("A", "B"))
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    args.run = args.run.resolve()
    configure()
    handle = None
    try:
        if args.mode in ("worker", "supervise"):
            import fcntl
            lock_dir = args.run / args.group if args.group else args.run
            handle = (lock_dir / f"{args.mode}.lock").open("a")
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        globals()[args.mode](args)
        return 0
    except BlockingIOError:
        print("Run/worker is already active; duplicate launch rejected without stopping it.", flush=True)
        return 2
    except Exception:
        error = traceback.format_exc()
        if args.run.exists():
            target = args.run / args.group if args.group else args.run
            current = None
            frame = sys.exc_info()[2]
            while frame is not None:
                if "current" in frame.tb_frame.f_locals:
                    current = frame.tb_frame.f_locals["current"]
                frame = frame.tb_next
            write(target / f"failure_{time.time_ns()}.json",
                  dict(mode=args.mode, error=error, at=now(), current_batch=current,
                       recovery_checkpoint_exists=(target / "recovery.pt").exists(),
                       no_recipe_fallback=True))
            write(args.run / "STOP.json", dict(status="FAILURE", group=args.group,
                                              mode=args.mode, at=now()))
        print(error, flush=True)
        return 1
    finally:
        if handle is not None:
            handle.close()


if __name__ == "__main__":
    raise SystemExit(main())
