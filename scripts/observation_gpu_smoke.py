"""FP32 observation parity; max two GPU updates per acceptance output directory.

--gradient-only performs no optimizer.step and can verify a later observer-only
change without exceeding an earlier two-update acceptance budget.
"""
import argparse,json,os,subprocess,sys,datetime,copy
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];out=ROOT/'outputs/observation_foundation_v1';out.mkdir(parents=True,exist_ok=True)
p=argparse.ArgumentParser();p.add_argument('--gradient-only',action='store_true');args=p.parse_args()
if not args.gradient_only and (out/'preliminary_gpu_update_parity.json').exists():
    raise RuntimeError('Two-update GPU evidence already exists; only --gradient-only permitted in this directory')
inventory=subprocess.check_output(['nvidia-smi','--query-gpu=uuid,memory.used,memory.total','--format=csv,noheader'],text=True)
processes=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid','--format=csv,noheader'],text=True)
busy={line.split(',')[0].strip() for line in processes.splitlines() if line.strip()}
uuids=[line.split(',')[0].strip() for line in inventory.splitlines() if line.strip()]
chosen=next((gpu for gpu in uuids if gpu not in busy),None)
if chosen is None:
    (out/'gpu_parity.json').write_text(json.dumps(dict(status='not_executed_no_exclusive_gpu',inventory=inventory,processes=processes,
        optimizer_steps=0,real_image_decodes=0),indent=2)+'\n');print('GPU unavailable; no computation executed.');sys.exit(0)
os.environ.update(CUDA_VISIBLE_DEVICES=chosen,CUDA_DEVICE_ORDER='PCI_BUS_ID',CUBLAS_WORKSPACE_CONFIG=':4096:8',
                  OMP_NUM_THREADS='4',OPENBLAS_NUM_THREADS='4',MKL_NUM_THREADS='4')
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts')]
from common import setup,synthetic,write_json
import torch,numpy as np,random
from lightmatch.models.matcher import LightMatch
from lightmatch.losses.supervision import training_loss
from lightmatch.observation import ObservationRequest,build_observation,nominal_labels,ErrorPool
from lightmatch.evaluation.registration_metrics import gpu_exclusive,gpu_metadata
from lightmatch.identity import run_identity,state_hash

def equal(a,b):
    if isinstance(a,torch.Tensor):return torch.equal(a,b)
    if isinstance(a,np.ndarray):return np.array_equal(a,b)
    if isinstance(a,dict):return set(a)==set(b) and all(equal(a[k],b[k]) for k in a)
    if isinstance(a,(tuple,list)):return len(a)==len(b) and all(equal(x,y) for x,y in zip(a,b))
    return a==b

gpu_exclusive(chosen);cfg=setup();base=LightMatch(cfg).to('cuda:0');data,matrix=synthetic('cuda:0',256)
mask1=data['image_valid_mask1'].clone();mask1[:,:,:2]=False;masks=(data['image_valid_mask0'],mask1)
sampling=dict(seed=cfg['seed'],pair_id='synthetic/observation-gpu',presentation_token=0)
models=[copy.deepcopy(base).train(),copy.deepcopy(base).train()]
opts=[torch.optim.AdamW(m.parameters(),lr=cfg['optimizer']['lr'],weight_decay=cfg['optimizer']['weight_decay']) for m in models]
outputs=[];losses=[];grads=[];rng=[];reports=[]
torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats()
for model,opt,request in zip(models,opts,(None,ObservationRequest())):
    gpu_exclusive(chosen)
    before_rng=(random.getstate(),np.random.get_state(),torch.get_rng_state().clone(),torch.cuda.get_rng_state(0).clone())
    prediction=model(**data,observation=request)
    loss,detail=training_loss(model,prediction,matrix,sampling_identity=sampling,supervision_support_masks=masks)
    if request is not None:
        labels=nominal_labels(prediction,matrix,masks,cfg['supervision'])
        build_observation(prediction,request,source_positive=labels['positive'],labels=labels,reference=matrix,
                          supervision_masks=masks,sample_id='synthetic/observation-gpu',error_pool=ErrorPool(),training_detail=detail)
    if not torch.isfinite(loss):raise FloatingPointError('Nonfinite loss')
    loss.backward();torch.cuda.synchronize()
    grad={name:p.grad.detach().cpu().clone() if p.grad is not None else None for name,p in model.named_parameters()}
    if not all(v is None or torch.isfinite(v).all() for v in grad.values()):raise FloatingPointError('Nonfinite gradient')
    branches={branch:float(sum(v.double().square().sum() for name,v in grad.items() if name.startswith(branch+'.') and v is not None).sqrt()) for branch in ('backbone','context','coarse','fine')}
    if not all(np.isfinite(v) and v>0 for v in branches.values()):raise RuntimeError('Missing branch gradient')
    if not args.gradient_only:opt.step()
    if not all(torch.isfinite(p).all() for p in model.parameters()):raise FloatingPointError('Nonfinite parameters')
    after_rng=(random.getstate(),np.random.get_state(),torch.get_rng_state().clone(),torch.cuda.get_rng_state(0).clone())
    rng.append(equal(before_rng,after_rng));grads.append(grad);losses.append(loss.detach().cpu())
    outputs.append({k:prediction[k].detach().cpu() for k in ('source_xy','target_xy','confidence','valid','coarse_ids')})
    reports.append(dict(loss=float(loss.detach()),gradients=branches,state_sha256=state_hash(model)))
checks=dict(output_equal=equal(*outputs),loss_equal=equal(*losses),every_parameter_gradient_equal=equal(*grads),
            parameter_and_buffer_state_equal=equal(models[0].state_dict(),models[1].state_dict()),
            optimizer_state_equal=equal(opts[0].state_dict(),opts[1].state_dict()),rng_unchanged=all(rng))
if not all(checks.values()):raise RuntimeError('Strict CUDA observation parity failed: '+str(checks))
torch.cuda.synchronize();gpu_exclusive(chosen)
result=dict(status='passed',identity=run_identity(ROOT,cfg,models[1],dict(kind='synthetic_cuda_parity',size=256)),
    physical_gpu=chosen,gpu_metadata=gpu_metadata(chosen),checks=checks,off=reports[0],on=reports[1],
    precision='FP32',TF32=False,autocast=False,deterministic_algorithms=True,
    input_shape=[1,1,256,256],optimizer_steps=0 if args.gradient_only else 2,
    optimizer_state_note='empty states (gradient-only)' if args.gradient_only else 'full updated AdamW states',
    peak_allocated_MiB=torch.cuda.max_memory_allocated()/2**20,peak_reserved_MiB=torch.cuda.max_memory_reserved()/2**20,
    real_image_decodes=0,exclusive_gpu_checks_passed=True,timestamp_utc=datetime.datetime.now(datetime.timezone.utc).isoformat())
write_json(out/'gpu_parity.json',result);print(json.dumps(result,indent=2))
