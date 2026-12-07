"""Observation off/on GPU parity smoke; synthetic only, at most one update each."""
import json, os, subprocess, sys, time, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
inventory = subprocess.check_output(['nvidia-smi', '--query-gpu=uuid,memory.used,memory.total', '--format=csv,noheader'], text=True)
processes = subprocess.check_output(['nvidia-smi', '--query-compute-apps=gpu_uuid,pid', '--format=csv,noheader'], text=True)
uuids = [line.split(',')[0].strip() for line in inventory.splitlines() if line.strip()]
busy = {line.split(',')[0].strip() for line in processes.splitlines() if line.strip()}
chosen = next((gpu for gpu in uuids if gpu not in busy), None)
output = ROOT / 'outputs/observation_foundation_v1/gpu_smoke.json'
output.parent.mkdir(parents=True, exist_ok=True)
if chosen is None:
    result = dict(status='blocked_no_exclusive_gpu', inventory=inventory, processes=processes,
                  optimizer_steps=0, real_image_decodes=0, resource_eight_instances_loaded=False)
    output.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2)); raise SystemExit(0)
os.environ.update(CUDA_VISIBLE_DEVICES=chosen, CUDA_DEVICE_ORDER='PCI_BUS_ID',
                  CUBLAS_WORKSPACE_CONFIG=':4096:8', OMP_NUM_THREADS='4',
                  OPENBLAS_NUM_THREADS='4', MKL_NUM_THREADS='4')
sys.path[:0] = [str(ROOT / 'src'), str(ROOT / 'scripts')]
from common import setup, synthetic, write_json
import numpy as np
import torch
from lightmatch.models.matcher import LightMatch
from lightmatch.losses.supervision import training_loss
from lightmatch.observation import ObservationRequest
from lightmatch.evaluation.registration_metrics import gpu_exclusive, gpu_metadata
from lightmatch.identity import state_hash

gpu_exclusive(chosen)
cfg = setup(); device = 'cuda:0'
torch.use_deterministic_algorithms(True)
base = LightMatch(cfg).to(device)
data, matrix = synthetic(device, 256)
mask1 = data['image_valid_mask1'].clone(); mask1[:, :, :2] = False
masks = (data['image_valid_mask0'], mask1)
identity = dict(seed=cfg['seed'], pair_id='synthetic/observation-gpu', presentation_token=0)

def run(observation):
    model = LightMatch(cfg).to(device); model.load_state_dict(base.state_dict()); model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg['optimizer']['lr'], weight_decay=cfg['optimizer']['weight_decay'])
    before = state_hash(model); gpu_exclusive(chosen)
    out = model(**data, observation=observation)
    loss, detail = training_loss(model, out, matrix, sampling_identity=identity, supervision_support_masks=masks)
    if not torch.isfinite(loss): raise FloatingPointError('nonfinite loss')
    loss.backward(); torch.cuda.synchronize()
    gradients = {}
    for branch in ('backbone', 'context', 'coarse', 'fine'):
        values = [p.grad for name, p in model.named_parameters() if name.startswith(branch + '.') and p.grad is not None]
        if not values or not all(torch.isfinite(g).all().item() for g in values): raise FloatingPointError(branch)
        gradients[branch] = float(torch.stack([g.detach().double().square().sum() for g in values]).sum().sqrt())
    optimizer.step(); torch.cuda.synchronize()
    after = state_hash(model)
    return dict(loss=float(loss.detach()), gradients=gradients, state_before=before, state_after=after,
                details=detail, output=out, model=model, optimizer=optimizer)

torch.cuda.reset_peak_memory_stats(); start = time.perf_counter()
plain = run(None); observed = run(ObservationRequest(mode='scalar'))
gpu_exclusive(chosen)
for key in ('source_xy', 'target_xy', 'confidence', 'valid', 'coarse_ids'):
    if not torch.equal(plain['output'][key], observed['output'][key]): raise RuntimeError('output mismatch: ' + key)
for branch in plain['gradients']:
    if not np.isfinite(plain['gradients'][branch]) or not np.isfinite(observed['gradients'][branch]): raise FloatingPointError(branch)
result = dict(status='passed', physical_gpu=chosen, gpu_metadata=gpu_metadata(chosen), precision='FP32',
              autocast=False, TF32=False, input_shape=[1, 1, 256, 256],
              off=dict(loss=plain['loss'], gradients=plain['gradients'], state_before=plain['state_before'], state_after=plain['state_after']),
              on=dict(loss=observed['loss'], gradients=observed['gradients'], state_before=observed['state_before'], state_after=observed['state_after']),
              output_equal=True, optimizer_steps=2, peak_allocated_MiB=torch.cuda.max_memory_allocated()/2**20,
              peak_reserved_MiB=torch.cuda.max_memory_reserved()/2**20,
              device_total_MiB=torch.cuda.get_device_properties(0).total_memory/2**20,
              elapsed_ms=(time.perf_counter()-start)*1000, real_image_decodes=0,
              resource_eight_instances_loaded=False, formal_training=False,
              created_learnable_parameters=0,
              timestamp_utc=datetime.datetime.now(datetime.timezone.utc).isoformat())
write_json(output, result); print(json.dumps({k:v for k,v in result.items() if k not in ('off','on')}, indent=2))
