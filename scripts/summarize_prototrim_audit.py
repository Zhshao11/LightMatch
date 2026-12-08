from pathlib import Path
import json,csv,sys
import numpy as np
p=Path(sys.argv[1]);dest=Path(sys.argv[2]);dest.mkdir(parents=True,exist_ok=True)
index=json.loads((p/'index.json').read_text())
files=[p.parent/Path(j).parent.name/Path(j).name for j in index['jobs']]
all_records=[json.loads(f.read_text())for f in files]
assert len(all_records)==24
raw=[d for d in all_records if 'pure' in d]
failures=[d for d in all_records if 'pure' not in d]
assert all(len(d['raw_pure_ms'])==len(d['raw_diagnostic_ms'])==100 for d in raw)
for size in [256,512]:assert len({d['input_sha256']for d in raw if d['size']==size})==1
rows=[];stage_rows=[];order_rows=[]
for size in [256,512]:
 for fused in [False,True]:
  for v in ['v0','v1_on','v1_off']:
   ds=[d for d in raw if d['size']==size and d['fused']==fused and d['variant']==v];
   if not ds:continue
   pure=sum([d['raw_pure_ms']for d in ds],[]);diag=sum([d['raw_diagnostic_ms']for d in ds],[])
   def q(a,p):return float(np.percentile(a,p))
   counts=sorted(set(sum([d['candidate_counts']for d in ds],[])));refined=sorted(set(sum([d['refinement_window_counts']for d in ds],[])))
   item=dict(size=size,variant=v,fused=fused,samples=len(pure),pure_median_ms=q(pure,50),pure_p90_ms=q(pure,90),pure_p95_ms=q(pure,95),diagnostic_median_ms=q(diag,50),diagnostic_p95_ms=q(diag,95),candidate_counts=str(counts),fine_window_counts=str(refined),valid_counts=str(sorted(set(sum([d['valid_refined_counts']for d in ds],[])))),process_rss_min_MiB=min(d['peak_process_rss_MiB']for d in ds),process_rss_max_MiB=max(d['peak_process_rss_MiB']for d in ds),params_measured=ds[0]['parameter_count_measured'],params_unfused=ds[0]['parameter_count_unfused'],order0_pure_median_ms=ds[0]['pure']['median_ms'],order1_pure_median_ms=ds[-1]['pure']['median_ms'],fixed64_fine_median_ms=float(np.median([d['fixed64_fine_only']['median_ms']for d in ds])))
   rows.append(item)
   for key in sorted(set().union(*(d['raw_stage_ms'].keys()for d in ds))):
    a=sum([d['raw_stage_ms'].get(key,[])for d in ds],[])
    stage_rows.append(dict(size=size,variant=v,fused=fused,stage=key,samples=len(a),median_ms=q(a,50),p95_ms=q(a,95)))
   for d in ds:order_rows.append(dict(size=size,variant=v,fused=fused,round=d['round'],order=d['order'],pure_p50_ms=d['pure']['median_ms'],pure_p95_ms=d['pure']['p95_ms'],diagnostic_p50_ms=d['diagnostic']['median_ms']))
for name,rs in [('performance_summary.csv',rows),('stage_summary.csv',stage_rows),('order_summary.csv',order_rows)]:
 with (dest/name).open('w',newline='')as f:
  w=csv.DictWriter(f,fieldnames=list(rs[0]),lineterminator='\n');w.writeheader();w.writerows(rs)
comparisons=[]
for size in [256,512]:
 for fused in [False,True]:
  on=next((d for d in rows if d['size']==size and d['fused']==fused and d['variant']=='v1_on'),None)
  off=next((d for d in rows if d['size']==size and d['fused']==fused and d['variant']=='v1_off'),None)
  if on is None or off is None:
   comparisons.append(dict(size=size,fused=fused,status='FUSION_FAILED_NO_COMPARISON'));continue
  comparisons.append(dict(size=size,fused=fused,on_p50_ms=on['pure_median_ms'],off_p50_ms=off['pure_median_ms'],relative_p50_latency_reduction=1-off['pure_median_ms']/on['pure_median_ms'],on_candidate_counts=on['candidate_counts'],off_candidate_counts=off['candidate_counts'],GPU_inference='not measured'))
summary=dict(device='CPU',raw_jobs=len(all_records),timed_jobs=len(raw),fusion_failures=failures,pure_samples_total=len(raw)*100,diagnostic_samples_total=len(raw)*100,fixed64_microbench_samples_total=len(raw)*100,warmup_per_path_per_job=10,rows=rows,stage_rows=stage_rows,scan_comparisons=comparisons,not_accuracy_or_formal_system_speedup=True,all_inference_states_unchanged=all(d['state_unchanged']for d in raw),timed_fused_equivalence_all=all(d['fusion_equivalence']['candidate_ids_equal']for d in raw if d['fused']),GPU_status='NOT_RUN_ALL_GPUS_BUSY')
(dest/'performance_summary.json').write_text(json.dumps(summary,indent=2)+'\n')
print(json.dumps(comparisons,indent=2))
