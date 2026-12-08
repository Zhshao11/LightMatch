import hashlib,json,subprocess
from pathlib import Path
import torch

def sha256(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def canonical(value):return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':'),ensure_ascii=True).encode()).hexdigest()
def load_config(path,root):
    cfg=json.loads(Path(path).read_text())
    if cfg['schema'] not in ('lightmatch.v0', 'lightmatch.v1') or cfg['protocol_sha256']!=sha256(Path(root)/'protocols/module_v3.json'):raise ValueError('Configuration/protocol identity mismatch')
    sources=json.loads((Path(root)/'protocols/SOURCES.json').read_text())
    for source in sources:
        if 'snapshot' in source and sha256(Path(root)/source['snapshot'])!=source['sha256']:raise ValueError('Protocol/metric snapshot changed')
    return cfg

def state_hash(model):
    h=hashlib.sha256()
    for key,value in sorted(model.state_dict().items()):
        h.update(key.encode());h.update(str(value.dtype).encode());h.update(str(tuple(value.shape)).encode());h.update(value.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()

def run_identity(root,config,model,data_identity):
    root=Path(root)
    try:code=subprocess.check_output(['git','rev-parse','HEAD'],cwd=root,text=True,stderr=subprocess.DEVNULL).strip()
    except subprocess.CalledProcessError:code='uncommitted'
    paths=sorted(p for base in ('src','scripts','tests','configs','protocols') for p in (root/base).rglob('*') if p.is_file() and '__pycache__' not in p.parts)
    return dict(code_commit=code,source_tree_sha256=canonical({str(p.relative_to(root)):sha256(p) for p in paths}),protocol_sha256=sha256(root/'protocols/module_v3.json'),config_sha256=canonical(config),data_identity=data_identity,weights_state_sha256=state_hash(model),git_dirty=subprocess.check_output(['git','status','--porcelain'],cwd=root,text=True).strip()!='')

def save_checkpoint(path,model,optimizer,scheduler,identity,cursor):
    import random,numpy as np
    if cursor.get('accumulation',0)!=0 or any(p.grad is not None for group in optimizer.param_groups for p in group['params']):
        raise ValueError('Checkpoints require an effective-batch boundary and cleared gradients')
    if identity['weights_state_sha256']!=state_hash(model):raise ValueError('Stale checkpoint weight identity')
    cuda_devices=sorted({p.device.index for p in model.parameters() if p.is_cuda})
    cuda_rng={device:torch.cuda.get_rng_state(device) for device in cuda_devices}
    state=dict(model=model.state_dict(),optimizer=optimizer.state_dict(),scheduler=scheduler.state_dict(),identity=identity,cursor=cursor,torch_rng=torch.get_rng_state(),numpy_rng=np.random.get_state(),python_rng=random.getstate(),cuda_rng=cuda_rng)
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_name(path.name+'.tmp')
    torch.save(state,temporary);temporary.replace(path)

def load_checkpoint(path,model,optimizer,scheduler,expected_identity):
    import random,numpy as np
    state=torch.load(path,map_location='cpu',weights_only=False)
    for key in ('protocol_sha256','config_sha256','data_identity','source_tree_sha256'):
        if state['identity'][key]!=expected_identity[key]:raise ValueError('Checkpoint identity mismatch: '+key)
    if state['cursor'].get('accumulation',0)!=0:raise ValueError('Only completed effective-batch checkpoints supported')
    devices={p.device.index for p in model.parameters() if p.is_cuda}
    if set(state['cuda_rng'])!=devices:raise ValueError('Resume CUDA device/RNG scope mismatch')
    model.load_state_dict(state['model'])
    if state_hash(model)!=state['identity']['weights_state_sha256']:raise ValueError('Checkpoint weight identity mismatch')
    optimizer.load_state_dict(state['optimizer']);scheduler.load_state_dict(state['scheduler'])
    torch.set_rng_state(state['torch_rng']);np.random.set_state(state['numpy_rng']);random.setstate(state['python_rng'])
    for device,rng in state['cuda_rng'].items():torch.cuda.set_rng_state(rng,device)
    return state['cursor']
