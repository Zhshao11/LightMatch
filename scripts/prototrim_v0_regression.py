"""Run from a specified original/new checkout; hashes only; no optimizer or image files."""
import argparse,hashlib,json,sys
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--root',required=True);p.add_argument('--out',required=True);a=p.parse_args()
root=Path(a.root);sys.path[:0]=[str(root/'src'),str(root/'scripts')]
import torch
from common import setup,synthetic
from lightmatch.models.matcher import LightMatch
from lightmatch.losses.supervision import training_loss
cfg=setup();torch.set_num_threads(1);model=LightMatch(cfg).eval();data,H=synthetic(size=64)
out=model(**data);loss,detail=training_loss(model,out,H,sampling_identity=dict(seed=cfg['seed'],pair_id='regression',presentation_token=0),supervision_support_masks=(data['image_valid_mask0'],data['image_valid_mask1']),diagnostics=False)
loss.backward()
def h(t):return hashlib.sha256(t.detach().numpy().tobytes()).hexdigest()
r=dict(state={k:h(v)for k,v in model.state_dict().items()},outputs={k:h(out[k])for k in ['source_xy','target_xy','confidence','valid','coarse_ids']},coarse_logits=h(out['coarse']['logits']),loss=float(loss.detach()),grads={k:None if v.grad is None else h(v.grad)for k,v in model.named_parameters()},all_grad_finite=all(v.grad is None or torch.isfinite(v.grad).all().item()for v in model.parameters()),optimizer_steps=0,real_image_reads=0)
Path(a.out).write_text(json.dumps(r,indent=2)+'\n');print('V0 snapshot complete',a.out)
