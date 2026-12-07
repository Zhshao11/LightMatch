"""One actual-B4 FP32 update per off/on branch, no data I/O or formal training."""
import os,sys,json,subprocess,datetime,copy
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];out=ROOT/'outputs/foundation_batch4_v1';out.mkdir(parents=True,exist_ok=True)
if (out/'gpu_result.json').exists():raise RuntimeError('GPU result already exists; do not repeat two-update acceptance')
inventory=subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid,memory.used,memory.total','--format=csv,noheader'],text=True)
processes=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid','--format=csv,noheader'],text=True)
busy={line.split(',')[0].strip() for line in processes.splitlines() if line.strip()}
choices=[line.split(',')[1].strip() for line in inventory.splitlines() if line.strip()]
chosen=next((gpu for gpu in choices if gpu not in busy),None)
if chosen is None:
    (out/'gpu_unavailable.json').write_text(json.dumps(dict(status='not_executed_no_exclusive_GPU',inventory=inventory,
        processes=processes,optimizer_steps=0,real_image_decodes=0),indent=2)+'\n')
    print('No exclusive GPU, no synthetic updates executed.');sys.exit(0)
os.environ.update(CUDA_VISIBLE_DEVICES=chosen,CUDA_DEVICE_ORDER='PCI_BUS_ID',CUBLAS_WORKSPACE_CONFIG=':4096:8',
                  OMP_NUM_THREADS='4',MKL_NUM_THREADS='4',OPENBLAS_NUM_THREADS='4')
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts'),str(ROOT/'tests')]
from common import setup,write_json
from test_batch4 import synthetic_batch,ATOL,RTOL
import random,numpy as np,torch
from lightmatch.models.matcher import LightMatch
from lightmatch.losses.supervision import training_loss
from lightmatch.observation import ObservationRequest,build_batch_observations,ErrorPool
from lightmatch.evaluation.registration_metrics import gpu_exclusive,gpu_metadata
from lightmatch.identity import run_identity,state_hash


def equal(a,b):
    if isinstance(a,torch.Tensor):return torch.equal(a,b)
    if isinstance(a,np.ndarray):return np.array_equal(a,b)
    if isinstance(a,dict):return set(a)==set(b) and all(equal(a[k],b[k]) for k in a)
    if isinstance(a,(list,tuple)):return len(a)==len(b) and all(equal(x,y) for x,y in zip(a,b))
    return a==b

record=dict(status='running',physical_gpu=chosen,optimizer_steps=0,real_image_decodes=0,
            real_backwards=0,formal_training=False,precision='FP32',AMP=False,TF32=False)
try:
    gpu_exclusive(chosen);cfg=setup();base=LightMatch(cfg).to('cuda:0').eval()
    data,matrices,masks,ids=synthetic_batch(4,256,'cuda:0',mixed=True)
    with torch.no_grad():
        batch_output=base(**data);errors={}
        for index,pair in enumerate(batch_output['pair_outputs']):
            single={key:value[index:index+1] for key,value in data.items() if key!='sample_ids'}
            separate=base(**single)
            for key in ('coarse_ids','valid'):
                if not torch.equal(pair[key],separate[key]):raise RuntimeError('Discrete batched/independent eval mismatch: '+key)
            for key in ('source_xy','target_xy','confidence'):
                torch.testing.assert_close(pair[key],separate[key],atol=ATOL,rtol=RTOL)
                errors[key]=max(errors.get(key,0.),float((pair[key]-separate[key]).abs().max()) if pair[key].numel() else 0.)
        counts=[len(pair['coarse_ids']) for pair in batch_output['pair_outputs']]
    del batch_output,separate
    models=[copy.deepcopy(base).train(),copy.deepcopy(base).train()];del base
    opts=[torch.optim.AdamW(m.parameters(),lr=cfg['optimizer']['lr'],weight_decay=cfg['optimizer']['weight_decay']) for m in models]
    initial=state_hash(models[0]);snapshots=[];gradients=[];losses=[];details=[];rng_checks=[];backbone_shapes=[]
    torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats()
    for model,opt,request in zip(models,opts,(None,ObservationRequest())):
        gpu_exclusive(chosen)
        before=(random.getstate(),np.random.get_state(),torch.get_rng_state().clone(),torch.cuda.get_rng_state(0).clone())
        hook=model.backbone.register_forward_pre_hook(lambda _,args:backbone_shapes.append(list(args[0].shape)))
        output=model(**data,observation=request);hook.remove()
        loss,detail=training_loss(model,output,matrices,sampling_identity=ids,supervision_support_masks=masks)
        if request is not None:
            build_batch_observations(output,request,references=matrices,supervision_masks=masks,
                supervision_config=cfg['supervision'],error_pool=ErrorPool(),training_detail=detail)
        if not torch.isfinite(loss):raise FloatingPointError('Nonfinite B4 loss')
        loss.backward();torch.cuda.synchronize()
        grad={name:p.grad.detach().cpu().clone() if p.grad is not None else None for name,p in model.named_parameters()}
        if not all(v is None or torch.isfinite(v).all() for v in grad.values()):raise FloatingPointError('Nonfinite parameter gradient')
        norms={branch:float(sum(g.double().square().sum() for name,g in grad.items() if name.startswith(branch+'.') and g is not None).sqrt()) for branch in ('backbone','context','coarse','fine')}
        if not all(np.isfinite(value) and value>0 for value in norms.values()):raise RuntimeError('Missing expected branch gradient')
        snapshots.append({k:output[k].detach().cpu() for k in ('source_xy','target_xy','confidence','valid','coarse_ids','candidate_batch_indices','candidate_offsets')})
        gradients.append(grad);losses.append(float(loss.detach()));details.append(dict(norms=norms,loss=detail))
        after=(random.getstate(),np.random.get_state(),torch.get_rng_state().clone(),torch.cuda.get_rng_state(0).clone())
        rng_checks.append(equal(before,after));del output,loss
    checks=dict(off_on_outputs_exact=equal(*snapshots),off_on_loss_exact=losses[0]==losses[1],
        off_on_every_parameter_gradient_exact=equal(*gradients),off_on_BN_buffers_exact=equal(models[0].state_dict(),models[1].state_dict()),
        RNG_unchanged=all(rng_checks),actual_B4_backbone=backbone_shapes==[[4,1,256,256]]*4)
    if not all(checks.values()):raise RuntimeError('Strict pre-update parity failed: '+str(checks))
    before_params={name:p.detach().cpu().clone() for name,p in models[0].named_parameters()}
    for model,opt in zip(models,opts):
        gpu_exclusive(chosen);opt.step();record['optimizer_steps']+=1
        if not all(torch.isfinite(p).all() for p in model.parameters()):raise FloatingPointError('Nonfinite updated parameters')
        if not all(not v.is_floating_point() or torch.isfinite(v).all() for v in model.buffers()):raise FloatingPointError('Nonfinite buffer')
        if not all(not isinstance(v,torch.Tensor) or torch.isfinite(v).all() for state in opt.state.values() for v in state.values()):raise FloatingPointError('Nonfinite optimizer state')
    checks.update(updated_model_and_buffers_exact=equal(models[0].state_dict(),models[1].state_dict()),
                  updated_optimizer_state_exact=equal(opts[0].state_dict(),opts[1].state_dict()))
    changed={branch:sum(not torch.equal(before_params[name],p.detach().cpu()) for name,p in models[0].named_parameters() if name.startswith(branch+'.')) for branch in ('backbone','context','coarse','fine')}
    if not all(checks.values()) or not all(changed.values()):raise RuntimeError('Post-update equality/parameter change failed')
    torch.cuda.synchronize();gpu_exclusive(chosen)
    record.update(status='passed',identity=run_identity(ROOT,cfg,models[1],dict(kind='synthetic_actual_B4',shape=[4,1,256,256],seed=cfg['seed'])),
        gpu_metadata=gpu_metadata(chosen),checks=checks,losses=losses,gradients=[detail['norms'] for detail in details],
        changed_parameter_tensors=changed,initial_weights_sha256=initial,final_weights_sha256=state_hash(models[1]),
        eval_independent_candidate_counts=counts,eval_max_absolute_errors=errors,
        eval_predeclared_tolerance=dict(atol=ATOL,rtol=RTOL,discrete='exact'),
        backbone_call_shapes=backbone_shapes,
        peak_allocated_MiB=torch.cuda.max_memory_allocated()/2**20,peak_reserved_MiB=torch.cuda.max_memory_reserved()/2**20,
        device_total_MiB=torch.cuda.get_device_properties(0).total_memory/2**20,
        all_loss_gradients_parameters_buffers_optimizer_finite=True,details=details,
        exclusive_GPU_checks_passed=True)
except Exception as error:
    record.update(status='failed',error_type=type(error).__name__,error=str(error))
    raise
finally:
    record['timestamp_utc']=datetime.datetime.now(datetime.timezone.utc).isoformat()
    write_json(out/'gpu_result.json',record)
    print(json.dumps({k:v for k,v in record.items() if k!='details'},indent=2))
