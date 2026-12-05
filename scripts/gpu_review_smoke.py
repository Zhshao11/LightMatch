"""Try one bounded synthetic CUDA forward/backward only on an idle device."""
import argparse,json,os,subprocess,sys
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--physical-gpu');args=p.parse_args()
root=Path(__file__).resolve().parents[1];out=root/'outputs/pretrain_review_v1/gpu_smoke.json';out.parent.mkdir(parents=True,exist_ok=True)
inventory=subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid,memory.used','--format=csv,noheader'],text=True)
processes=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid','--format=csv,noheader'],text=True)
uuids=[line.split(',')[1].strip() for line in inventory.splitlines()]
busy={line.split(',')[0].strip() for line in processes.splitlines() if line.strip()}
chosen=args.physical_gpu or next((value for value in uuids if value not in busy),None)
if chosen is None or chosen in busy:
    out.write_text(json.dumps(dict(status='blocked_no_exclusive_gpu',inventory=inventory,processes=processes,
        optimizer_steps=0,real_image_decodes=0,CUDA_allocations=0),indent=2)+'\n')
    print('GPU synthetic smoke blocked: all eligible devices have other compute processes.');sys.exit(0)
if chosen not in uuids:raise ValueError('Unknown physical GPU UUID')
os.environ['CUDA_VISIBLE_DEVICES']=chosen
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
from common import *
import time
from lightmatch.models.matcher import LightMatch
from lightmatch.losses.supervision import training_loss
from lightmatch.evaluation.registration_metrics import gpu_exclusive,gpu_metadata
from lightmatch.identity import run_identity
gpu_exclusive(chosen);cfg=setup();model=LightMatch(cfg).to('cuda:0');data,matrix=synthetic('cuda:0')
parameters={n:p.detach().clone() for n,p in model.named_parameters()}
model.eval()
with torch.inference_mode():model(**data)
torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats();model.train();start=time.perf_counter()
output=model(**data);mask1=data['image_valid_mask1'].clone();mask1[:,:,:2]=False
loss,detail=training_loss(model,output,matrix,sampling_identity=dict(seed=cfg['seed'],pair_id='synthetic/gpu',presentation_token=0),
                         supervision_support_masks=(data['image_valid_mask0'],mask1));loss.backward();torch.cuda.synchronize()
grads={name:float(sum((p.grad.square().sum() for p in module.parameters() if p.grad is not None),torch.tensor(0.,device='cuda:0')).sqrt()) for name,module in [('backbone',model.backbone),('context',model.context),('coarse',model.coarse),('fine',model.fine)]}
if not torch.isfinite(loss) or not all(np.isfinite(v) and v>0 for v in grads.values()):raise RuntimeError('Invalid GPU branch gradients')
if any(not torch.equal(parameters[n],p.detach()) for n,p in model.named_parameters()):raise RuntimeError('Unexpected GPU parameter update')
gpu_exclusive(chosen)
write_json(out,dict(status='passed',identity=run_identity(ROOT,cfg,model,dict(kind='synthetic_gpu',size=64)),physical_gpu=chosen,
    gpu_metadata=gpu_metadata(chosen),loss=float(loss.detach()),gradients=grads,elapsed_forward_backward_ms=(time.perf_counter()-start)*1000,
    peak_allocated_MiB=torch.cuda.max_memory_allocated()/2**20,peak_reserved_MiB=torch.cuda.max_memory_reserved()/2**20,
    optimizer_objects=0,optimizer_steps=0,real_image_decodes=0,details=detail))
print('GPU synthetic forward/backward passed; zero optimizer steps.')
