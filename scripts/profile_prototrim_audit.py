"""Frozen synthetic CPU timings; pure end-to-end separated from synchronized diagnostics."""
import argparse,copy,gc,hashlib,json,os,platform,resource,subprocess,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts')]
os.environ['CUDA_VISIBLE_DEVICES']='';os.environ['OMP_NUM_THREADS']=os.environ['MKL_NUM_THREADS']=os.environ['OPENBLAS_NUM_THREADS']='1'
import numpy as np
import torch
from common import setup
from lightmatch.models.matcher import LightMatch
from lightmatch.models.backbone.repvgg import RepVGGBlock
from lightmatch.models.backbone.directional import RepDirectionBlock

def state_hash(model):
 h=hashlib.sha256()
 for k,v in model.state_dict().items():h.update(k.encode());h.update(v.detach().cpu().numpy().tobytes())
 return h.hexdigest()
def stats(x):
 return dict(n=len(x),median_ms=float(np.median(x)),p90_ms=float(np.percentile(x,90)),p95_ms=float(np.percentile(x,95)),min_ms=min(x),max_ms=max(x))
def build(name,fused):
 on=setup('configs/prototrim_v1.json');torch.set_num_threads(1);torch.manual_seed(2026)
 ref=LightMatch(on).eval()
 if name=='v1_on':m=ref
 elif name=='v1_off':
  off=copy.deepcopy(on);off['context']['mamba_layers']=0;m=LightMatch(off).eval()
  # Identical surviving parameters/buffers, not merely the same seed after differing allocation.
  m.load_state_dict({k:v for k,v in ref.state_dict().items()if not k.startswith('context.mamba.')},strict=True)
 else:
  torch.manual_seed(2026);m=LightMatch(setup('configs/foundation_v0.json')).eval();torch.set_num_threads(1)
 del ref
 before=state_hash(m);params_before=sum(p.numel()for p in m.parameters())
 if fused:
  for mod in list(m.backbone.modules()):
   if isinstance(mod,(RepVGGBlock,RepDirectionBlock)):mod.switch_to_deploy()
 return m,before,params_before

def worker(a):
 torch.set_num_threads(1);m,unfused_hash,params_before=build(a.variant,a.fused)
 gen=torch.Generator().manual_seed(20261209+a.size)
 imgs=[torch.rand(1,1,a.size,a.size,generator=gen)for _ in range(2)]
 data=dict(image0=imgs[0],image1=imgs[1]);input_hash=hashlib.sha256(b''.join(x.numpy().tobytes()for x in imgs)).hexdigest()
 fusion={}
 if a.fused:
  original,_,_=build(a.variant,False)
  with torch.inference_mode():
   x=original(**data);y=m(**data)
  fusion={'coarse_logit_max_error':float((x['coarse']['logits']-y['coarse']['logits']).abs().max()),'candidate_ids_equal':torch.equal(x['coarse_ids'],y['coarse_ids'])}
  try:
   torch.testing.assert_close(x['coarse']['logits'],y['coarse']['logits'],atol=5e-5,rtol=5e-5)
   if not fusion['candidate_ids_equal']:raise RuntimeError('Fusion changed discrete candidate IDs')
   for key in ['source_xy','target_xy','confidence']:torch.testing.assert_close(x[key],y[key],atol=1e-4,rtol=1e-4)
  except (AssertionError,RuntimeError) as err:
   # Preserve failed equivalence; never widen tolerance or time this failed deployment.
   fusion['error']=str(err)
   with torch.inference_mode():
    mask=torch.ones(1,a.size,a.size,dtype=torch.bool)
    errors={}
    for side,image in zip(('optical','sar'),imgs):
     before=original.backbone(image,mask,side);after=m.backbone(image,mask,side)
     errors[side]=float((before['coarse']-after['coarse']).abs().max())
    fusion['backbone_coarse_max_errors']=errors
   if a.variant.startswith('v1'):
    for side in (0,1):
     u=x['proto_aux'];v=y['proto_aux'];k=u['keep_count0']
     xy_key='xy'+str(side)
     fusion['keep_order_coordinate_mismatches_side'+str(side)]=int((u[xy_key][:k]!=v[xy_key][:k]).any(-1).sum())
     left={tuple(t)for t in u[xy_key][:k].tolist()};right={tuple(t)for t in v[xy_key][:k].tolist()}
     fusion['keep_membership_symmetric_difference_side'+str(side)]=len(left^right)
   Path(a.out).write_text(json.dumps(dict(status='FUSION_NOT_EQUIVALENT_NOT_TIMED',variant=a.variant,size=a.size,fused=True,round=a.round,order=a.order,
      source_commit=os.popen('git rev-parse HEAD').read().strip(),input_sha256=input_hash,unfused_state_sha256=unfused_hash,fusion_equivalence=fusion,
      real_image_reads=0,optimizer_steps=0,tolerance_unchanged=True),indent=2)+'\n')
   print('FUSION_NOT_EQUIVALENT_NOT_TIMED',a.variant,a.size);return
  del x,y,original;gc.collect()
 start_state=state_hash(m)
 # Pure forward: diagnostics=False, no hooks, same warmup call path as timed calls.
 pure=[];counts=[];validcounts=[];shapes=[]
 with torch.inference_mode():
  for _ in range(a.warmup):out=m(**data,diagnostics=False);del out
  gc.collect()
  for _ in range(a.iters):
   t=time.perf_counter();out=m(**data,diagnostics=False);pure.append((time.perf_counter()-t)*1000)
   counts.append(len(out['coarse_ids']));validcounts.append(int(out['valid'].sum()));shapes.append(out['diagnostics']['coarse_matrix_shape']);del out
 # Diagnostics are an entirely separate pass. CPU wall timer hooks are never installed in pure pass.
 details={};active={};handles=[]
 def install(module,name):
  def pre(mod,args):active[name]=time.perf_counter()
  def post(mod,args,out):details[name]=details.get(name,0)+(time.perf_counter()-active[name])*1000
  handles.extend([module.register_forward_pre_hook(pre),module.register_forward_hook(post)])
 if a.variant.startswith('v1'):
  install(m.context.in_proj,'context_projection');install(m.context.compressor,'compression');install(m.context.router,'routing')
  for i,b in enumerate(m.context.mamba):install(b,'scan_'+str(i))
 else:install(m.context,'v0_context')
 diagnostic=[];stages={};candidate_diag=[]
 with torch.inference_mode():
  for _ in range(a.warmup):out=m(**data,diagnostics=True);del out
  gc.collect()
  for _ in range(a.iters):
   details.clear();t=time.perf_counter();out=m(**data,diagnostics=True);diagnostic.append((time.perf_counter()-t)*1000)
   item=dict(out['diagnostics']['stage_ms']);item.update(details)
   item['scan']=sum(v for k,v in details.items()if k.startswith('scan_'))
   item['fine_total']=sum(item.get(k,0.)for k in ('window_sampling','local_enhancement','local_correlation_readout'))
   for k,v in item.items():stages.setdefault(k,[]).append(v)
   candidate_diag.append(len(out['coarse_ids']));del out
 for h in handles:h.remove()
 if start_state!=state_hash(m):raise RuntimeError('Inference mutated state')
 # Fixed64 fine-only synthetic workload: separate microbenchmark, not pipeline candidate forcing.
 h=a.size;xy=torch.stack([torch.linspace(16,h-17,64),torch.linspace(h-17,16,64)],-1)
 mask=torch.ones(1,h,h,dtype=torch.bool)
 with torch.inference_mode():
  f0=m.backbone(imgs[0],mask,'optical')['fine'];f1=m.backbone(imgs[1],mask,'sar')['fine']
  for _ in range(a.warmup):z=m.fine(f0,f1,xy,xy,mask,mask);del z
  fine=[]
  for _ in range(a.iters):
   t=time.perf_counter();z=m.fine(f0,f1,xy,xy,mask,mask);fine.append((time.perf_counter()-t)*1000);del z
 result=dict(variant=a.variant,size=a.size,fused=a.fused,order=a.order,round=a.round,device='cpu',threads=1,fp32=True,amp=False,tf32=False,
             warmup_per_path=a.warmup,iters_per_path=a.iters,input_sha256=input_hash,unfused_state_sha256=unfused_hash,parameter_count_unfused=params_before,
             parameter_count_measured=sum(p.numel()for p in m.parameters()),pure=stats(pure),diagnostic=stats(diagnostic),stages={k:stats(v)for k,v in stages.items()},
             raw_pure_ms=pure,raw_diagnostic_ms=diagnostic,raw_stage_ms=stages,candidate_counts=counts,refinement_window_counts=counts,valid_refined_counts=validcounts,
             diagnostic_candidate_counts=candidate_diag,coarse_matrix_shapes=shapes,peak_process_rss_MiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,
             memory_scope='fresh CPU worker ru_maxrss including imports, models, diagnostic and fine microbenchmark; NOT VRAM or model-only allocation',
             cuda_allocated_MiB=None,fixed64_fine_only=stats(fine),fixed64_not_pipeline_workload=True,fusion_equivalence=fusion,state_unchanged=True,
             source_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),real_image_reads=0,optimizer_steps=0)
 Path(a.out).write_text(json.dumps(result,indent=2)+'\n');print(json.dumps({k:result[k]for k in ['variant','size','fused','pure','candidate_counts','peak_process_rss_MiB']})[:1800])

def run(a):
 out=Path(a.out);out.mkdir(parents=True,exist_ok=False)
 prior=Path(a.prior)if a.prior else None
 # Identical CPU input and common v1 state. Reverse entire config order in second block.
 orders=[['v0','v1_on','v1_off'],['v1_off','v1_on','v0']]
 jobs=[]
 for round in range(2):
  for size in (256,512):
   for fused in (False,True):
    for variant in orders[round]:
     target=out/('%s_%s_%s_round%s.json'%(variant,size,'fused'if fused else'unfused',round))
     if prior is not None and (prior/target.name).exists():
      prior_record=json.loads((prior/target.name).read_text())
      if 'pure' in prior_record:
       jobs.append(str((prior/target.name).resolve()));print('PRESERVED_COMPLETED',target.name,flush=True);continue
     cmd=[sys.executable,__file__,'worker','--variant',variant,'--size',str(size),'--iters',str(a.iters),'--warmup',str(a.warmup),'--round',str(round),'--order',','.join(orders[round]),'--out',str(target)]
     if fused:cmd.append('--fused')
     p=subprocess.run(cmd,cwd=ROOT,capture_output=True,text=True)
     (target.with_suffix('.stdout.txt')).write_text(p.stdout);(target.with_suffix('.stderr.txt')).write_text(p.stderr)
     if p.returncode:raise RuntimeError('Benchmark worker failed: '+str(target))
     jobs.append(str(target));print('COMPLETED',target.name,flush=True)
 (out/'index.json').write_text(json.dumps(dict(jobs=jobs,iters=a.iters,warmup=a.warmup,orders=orders,device='CPU',GPU_status='BLOCKED_ALL_GPUS_HAVE_OTHER_COMPUTE_PROCESSES',claim='synthetic model timings only; no registration accuracy/system speedup'),indent=2)+'\n')
if __name__=='__main__':
 p=argparse.ArgumentParser();s=p.add_subparsers(dest='command',required=True)
 a=s.add_parser('run');a.add_argument('--out',required=True);a.add_argument('--iters',type=int,default=100);a.add_argument('--warmup',type=int,default=10);a.add_argument('--prior')
 b=s.add_parser('worker');b.add_argument('--out',required=True);b.add_argument('--iters',type=int,default=100);b.add_argument('--warmup',type=int,default=10);b.add_argument('--variant',choices=['v0','v1_on','v1_off']);b.add_argument('--size',type=int);b.add_argument('--fused',action='store_true');b.add_argument('--round',type=int);b.add_argument('--order')
 a=p.parse_args();(run if a.command=='run'else worker)(a)
