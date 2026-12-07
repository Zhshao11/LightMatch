"""Fixed-run execution helpers, independent of model/supervision definitions."""
import math,random
from contextlib import contextmanager
from pathlib import Path
import numpy as np
import torch
from lightmatch.identity import canonical,state_hash


def update_lr(update,batches_per_epoch,epochs=30,minimum=1e-6,peak=1e-4):
    s=batches_per_epoch;t=epochs*s;w=s
    if s<2 or epochs<2 or not 0<=update<t:raise ValueError('Invalid fixed schedule index/budget')
    if update<w:return minimum+(peak-minimum)*update/(w-1)
    p=(update-w)/(t-1-w)
    return minimum+.5*(peak-minimum)*(1+math.cos(math.pi*p))


def capture_rng(device):
    device=torch.device(device)
    return dict(python=random.getstate(),numpy=np.random.get_state(),torch=torch.get_rng_state(),
                cuda=torch.cuda.get_rng_state(device) if device.type=='cuda' else None)


def restore_rng(state,device):
    random.setstate(state['python']);np.random.set_state(state['numpy']);torch.set_rng_state(state['torch'])
    if state['cuda'] is not None:torch.cuda.set_rng_state(state['cuda'],torch.device(device))


@contextmanager
def frozen_validation(model,device):
    rng=capture_rng(device);modes={m:m.training for m in model.modules()};before=state_hash(model)
    model.eval()
    try:
        with torch.no_grad():yield
    finally:
        after=state_hash(model)
        restore_rng(rng,device)
        for module,training in modes.items():module.training=training
        if after!=before:raise RuntimeError('Validation changed parameters or buffers')


def atomic_json(path,value):
    import json
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+'.tmp')
    tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n');tmp.replace(path)


def save_run_checkpoint(path,model,optimizer,progress,identity,device):
    if any(p.grad is not None for p in model.parameters()):raise ValueError('Checkpoint only at cleared update boundary')
    state=dict(model=model.state_dict(),optimizer=optimizer.state_dict(),progress=dict(progress),
               identity=dict(identity,weights_state_sha256=state_hash(model)),rng=capture_rng(device),
               schedule=dict(next_update=progress['updates']))
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_name(path.name+'.tmp')
    torch.save(state,tmp);tmp.replace(path)


def load_run_checkpoint(path,model,optimizer,identity,device):
    state=torch.load(path,map_location='cpu',weights_only=False)
    for key in ('code_commit','source_tree_sha256','config_sha256','protocol_sha256','data_identity','run_plan_sha256'):
        if state['identity'][key]!=identity[key]:raise ValueError('Run checkpoint identity differs: '+key)
    if state['schedule']['next_update']!=state['progress']['updates']:raise ValueError('Schedule cursor mismatch')
    model.load_state_dict(state['model'])
    if state_hash(model)!=state['identity']['weights_state_sha256']:raise ValueError('Corrupt checkpoint weights')
    optimizer.load_state_dict(state['optimizer'])
    restore_rng(state['rng'],device)
    return dict(state['progress'])
