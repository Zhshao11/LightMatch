"""CPU-only restricted inspection -> neutral NPZ -> strict complete loading, never forward."""
import argparse, collections, hashlib, importlib.metadata, json, os, platform, resource, socket, sys, time
from pathlib import Path
os.environ['CUDA_VISIBLE_DEVICES'] = ''
os.environ['OMP_NUM_THREADS'] = os.environ['MKL_NUM_THREADS'] = os.environ['OPENBLAS_NUM_THREADS'] = '1'
import numpy as np
import torch

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(1024*1024), b''): h.update(b)
    return h.hexdigest()
def tensor_sha(t):
    a=t.detach().cpu().numpy()
    return hashlib.sha256(json.dumps(dict(shape=list(a.shape),dtype=str(a.dtype)),sort_keys=True).encode()+a.tobytes()).hexdigest()
def env():
    versions={}
    for n in ('torch','torchvision','numpy','segmentation-models-pytorch','pretrainedmodels','efficientnet-pytorch','timm'):
        try: versions[n]=importlib.metadata.version(n)
        except importlib.metadata.PackageNotFoundError: pass
    return dict(python=sys.version, packages=versions, device='cpu', cuda_visible_devices=os.environ['CUDA_VISIBLE_DEVICES'])
def inspect(args, result):
    raw=Path(args.checkpoint)
    if sha(raw)!=args.expected_sha256: raise ValueError('Checkpoint SHA mismatch')
    # Modern torch restricted unpickler only. No allowlist or unsafe fallback.
    state=torch.load(str(raw),map_location='cpu',weights_only=True)
    if not isinstance(state, (dict,collections.OrderedDict)) or not state: raise ValueError('Expected direct nonempty state_dict')
    if not all(isinstance(k,str) and isinstance(v,torch.Tensor) for k,v in state.items()): raise ValueError('Non-tensor state entry')
    prefix=all(k.startswith('module.') for k in state)
    if any(k.startswith('module.') for k in state) and not prefix: raise ValueError('Mixed DataParallel prefix')
    arrays={}; inventory=[]
    for k,t in state.items():
        if t.layout!=torch.strided or t.device.type!='cpu': raise ValueError('Unexpected tensor layout/device')
        if (t.is_floating_point() or t.is_complex()) and not bool(torch.isfinite(t).all()): raise ValueError('Nonfinite tensor: '+k)
        norm=k[7:] if prefix else k
        if norm in arrays: raise ValueError('Key normalization collision')
        arrays[norm]=t.detach().numpy().copy(order='C')
        if arrays[norm].dtype.hasobject: raise ValueError('Object array rejected')
        inventory.append(dict(original_key=k,key=norm,shape=list(t.shape),dtype=str(t.dtype),numel=t.numel(),sha256=tensor_sha(t)))
    stem=arrays['encoder._conv_stem.weight']; head=arrays['segmentation_head.0.weight']
    if stem.shape!=(48,args.channels,3,3) or head.shape!=(9,16,3,3): raise ValueError('Stem/head shape does not match frozen contract')
    if not (any('.cSE.' in k for k in arrays) and any('.sSE.' in k for k in arrays)):
        raise ValueError('Missing scSE cSE/sSE branches')
    neutral=Path(args.neutral); neutral.parent.mkdir(parents=True,exist_ok=True)
    if neutral.exists(): raise FileExistsError(neutral)
    np.savez(str(neutral),**arrays)
    result.update(status='INSPECTED',checkpoint_sha256=args.expected_sha256,checkpoint_bytes=raw.stat().st_size,
                  checkpoint_format=type(state).__name__,data_parallel_prefix_removed=prefix,strict_key_inventory=inventory,
                  tensor_count=len(arrays),stem_shape=list(stem.shape),head_shape=list(head.shape),
                  all_checkpoint_tensors_finite=True,neutral_sha256=sha(neutral),neutral_path=str(neutral.resolve()),
                  restricted_load='torch.load(weights_only=True,map_location=cpu); no allowlists/fallback')
def load(args,result):
    expected={'torch':'1.10.2','torchvision':'0.11.3','numpy':'1.23.4','segmentation-models-pytorch':'0.2.0','pretrainedmodels':'0.7.4','efficientnet-pytorch':'0.6.3','timm':'0.4.12'}
    versions=env()['packages']
    if sys.version_info[:2]!=(3,8): raise ValueError('Frozen Python3.8 required')
    for k,v in expected.items():
        if versions.get(k,'').split('+')[0]!=v: raise ValueError('Frozen package version mismatch: '+k)
    source=json.loads(Path(args.inspection).read_text())
    if source['status']!='INSPECTED' or sha(args.neutral)!=source['neutral_sha256']: raise ValueError('Neutral archive identity mismatch')
    state=collections.OrderedDict()
    with np.load(args.neutral,allow_pickle=False) as data:
        for k in data.files:
            arr=data[k]
            if arr.dtype.hasobject: raise ValueError('Object dtype rejected')
            state[k]=torch.from_numpy(arr.copy(order='C'))
    inv={r['key']:r for r in source['strict_key_inventory']}
    if set(state)!=set(inv) or any(tensor_sha(t)!=inv[k]['sha256'] for k,t in state.items()): raise ValueError('Neutral tensor identity mismatch')
    network_events=[]
    def denied(*a,**kw):
        network_events.append('blocked');raise RuntimeError('Network forbidden during model import/construction/loading')
    socket.socket.connect=denied;socket.socket.connect_ex=denied;socket.create_connection=denied
    import segmentation_models_pytorch as smp
    torch.manual_seed(2026);torch.set_num_threads(1)
    model=smp.Unet(encoder_name='efficientnet-b4',encoder_depth=5,encoder_weights=None,
                   decoder_use_batchnorm=True,decoder_channels=(256,128,64,32,16),decoder_attention_type='scse',
                   in_channels=args.channels,classes=9,activation=None,aux_params=None)
    forward_calls=[]
    def prohibit_forward(*a):
        forward_calls.append(1);raise RuntimeError('Forward prohibited in this stage')
    hook=model.register_forward_pre_hook(prohibit_forward)
    expected_keys=set(model.state_dict());supplied_keys=set(state)
    result.update(missing_before_load=sorted(expected_keys-supplied_keys),unexpected_before_load=sorted(supplied_keys-expected_keys))
    if expected_keys!=supplied_keys: raise ValueError('Complete key set mismatch before strict load')
    loaded=model.load_state_dict(state,strict=True);model.eval()
    hashes={k:tensor_sha(t)for k,t in model.state_dict().items()}
    unequal=[k for k in hashes if hashes[k]!=inv[k]['sha256']]
    if unequal: raise ValueError('Loaded state differs: '+repr(unequal))
    if any(m.training for m in model.modules()):raise ValueError('eval state failure')
    result.update(status='STRICT_LOAD_PASSED',strict=True,missing_keys=list(loaded.missing_keys),unexpected_keys=list(loaded.unexpected_keys),
                  all_loaded_tensors_equal_checkpoint=True,all_loaded_tensors_finite=True,
                  state_tensor_count=len(hashes),parameter_tensors=len(list(model.parameters())),
                  parameters=sum(t.numel()for t in model.parameters()),persistent_buffer_count=len(list(model.buffers())),
                  bn_state_keys=[k for k in hashes if k.endswith(('running_mean','running_var','num_batches_tracked'))],
                  loaded_tensor_sha256=hashes,checkpoint_sha256=source['checkpoint_sha256'],neutral_sha256=source['neutral_sha256'],
                  encoder_weights=None,extra_pretrained_downloads=0,network_attempts=len(network_events),eval_all_modules=True,
                  forward_calls=len(forward_calls),parameter_updates=0)
    hook.remove()
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('mode',choices=('inspect','load'));a.add_argument('--side',required=True);a.add_argument('--channels',type=int,required=True)
    for n in ('checkpoint','expected-sha256','neutral','inspection','output','commit'):a.add_argument('--'+n,required=n in ('neutral','output','commit'))
    args=a.parse_args();out=Path(args.output)
    if out.exists():raise FileExistsError(out)
    out.parent.mkdir(parents=True,exist_ok=True)
    result=dict(mode=args.mode,side=args.side,execution_commit=args.commit,environment=env(),status='STARTED',teacher_forwards=0,real_image_reads=0,parameter_updates=0)
    start=time.monotonic()
    try:
        torch.set_num_threads(1)
        (inspect if args.mode=='inspect' else load)(args,result)
    except Exception as e:
        result.update(status='FAILED',error=repr(e))
        import traceback;result['traceback']=traceback.format_exc()
    result.update(elapsed_s=time.monotonic()-start,max_rss_kib_linux=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    out.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items()if k not in ('strict_key_inventory','loaded_tensor_sha256','bn_state_keys')},indent=2))
    if result['status']=='FAILED':raise SystemExit(1)
