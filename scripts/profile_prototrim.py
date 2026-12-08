import sys
import time
from pathlib import Path
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT / 'scripts'))

from common import setup
from lightmatch.models.matcher import LightMatch


def benchmark(cfg_path: str, hw: tuple, device: str, warmup: int = 5, iters: int = 20):
    cfg = setup(cfg_path)
    model = LightMatch(cfg).to(device).eval()
    params = sum(p.numel() for p in model.parameters()) / 1e6
    img0 = torch.rand(1, 1, hw[0], hw[1], device=device)
    img1 = torch.rand(1, 1, hw[0], hw[1], device=device)
    m0 = torch.ones(1, hw[0], hw[1], dtype=torch.bool, device=device)
    m1 = torch.ones(1, hw[0], hw[1], dtype=torch.bool, device=device)

    with torch.inference_mode():
        for _ in range(warmup):
            _ = model(img0, img1, image_valid_mask0=m0, image_valid_mask1=m1)
    if device.startswith('cuda'):
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()

    stage_totals = {}
    t0 = time.perf_counter()
    with torch.inference_mode():
        for _ in range(iters):
            out = model(img0, img1, image_valid_mask0=m0, image_valid_mask1=m1, diagnostics=True)
            for k, v in out['diagnostics']['stage_ms'].items():
                stage_totals[k] = stage_totals.get(k, 0.0) + v
    if device.startswith('cuda'):
        torch.cuda.synchronize()
    total_ms = (time.perf_counter() - t0) * 1000.0 / iters
    peak_mb = torch.cuda.max_memory_allocated() / (1024 ** 2) if device.startswith('cuda') else 0.0
    stages = {k: round(v / iters, 3) for k, v in stage_totals.items()}
    return dict(
        config=cfg_path,
        hw=hw,
        device=device,
        params_M=round(params, 4),
        coarse_matrix=out['diagnostics']['coarse_matrix_shape'],
        total_ms=round(total_ms, 3),
        fps=round(1000.0 / max(total_ms, 1e-6), 2),
        peak_vram_MB=round(peak_mb, 2),
        stage_ms=stages,
    )


if __name__ == '__main__':
    dev = 'cuda:0' if torch.cuda.is_available() else 'cpu'
    for hw in [(256, 256), (512, 512)]:
        print(f'=== Resolution {hw[0]}x{hw[1]} on {dev} ===')
        for cfg in ('configs/foundation_v0.json', 'configs/prototrim_v1.json'):
            res = benchmark(cfg, hw, dev)
            print(res)
