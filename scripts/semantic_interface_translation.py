"""Deliver the teacher-blocked, fully tested independent diagnostic foundation.

This entry point deliberately has no real-image execution bypass. Qualified
teacher adapters require their own explicit source/input/class audit first.
"""
import argparse
import csv
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import unittest

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'tests')]
import numpy as np
import scipy
import yaml
from lightmatch.experiments.semantic_access import make_sample_manifest,Train30Access
from lightmatch.experiments.semantic_translation import (
    freeze_pair,run_pair,aggregate_trials,project,translation,array_digest)


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def write(path,value):path.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
def write_csv(path,rows,fields):
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader()
        for row in rows:w.writerow({k:json.dumps(row[k],separators=(',',':')) if isinstance(row.get(k),(dict,list,tuple)) else row.get(k,'') for k in fields})


def main():
    p=argparse.ArgumentParser();p.add_argument('--run-id',default='run_20261208_seed2026');args=p.parse_args()
    if Path(args.run_id).name!=args.run_id:raise ValueError('Run ID must be a single directory name')
    out=ROOT/'outputs/semantic_interface_translation_v1'/args.run_id
    out.mkdir(parents=True,exist_ok=False);(out/'tests').mkdir();(out/'figures').mkdir()
    cfg_path=ROOT/'configs/semantic_interface_translation_v1.yaml';cfg=yaml.safe_load(cfg_path.read_text())
    teacher_path=ROOT/'docs/semantic_interface_translation_v1/teacher_evidence.json';teacher=json.loads(teacher_path.read_text())
    if cfg['teacher']['status']!='BLOCKED_TEACHER' or teacher['status']!='BLOCKED_TEACHER':raise ValueError('No qualified teacher adapter implemented; do not bypass teacher audit')
    if cfg['execution']['real_image_reads_enabled']:raise PermissionError('Real execution forbidden while teacher is blocked')
    before=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()
    protected=subprocess.check_output(['git','diff',before,'--','src/lightmatch/models','src/lightmatch/losses','src/lightmatch/data','src/lightmatch/evaluation','configs/foundation_v0.json','configs/foundation_train30_seed2026.json'],cwd=ROOT,text=True)
    if protected.strip():raise ValueError('Protected baseline files changed')
    shutil.copyfile(cfg_path,out/'config.yaml');shutil.copyfile(teacher_path,out/'teacher_manifest.json')
    shutil.copyfile(ROOT/'docs/semantic_interface_translation_v1/coordinate_audit.md',out/'coordinate_audit.md')
    shutil.copyfile(ROOT/'tests/test_semantic_translation.py',out/'tests/test_semantic_translation.py')
    # Only the new suite is allowed: historical suites perform parameter updates.
    suite=unittest.defaultTestLoader.loadTestsFromName('test_semantic_translation');stream=io.StringIO()
    result=unittest.TextTestRunner(stream=stream,verbosity=2).run(suite)
    (out/'tests/tests.log').write_text(stream.getvalue())
    write(out/'tests/tests.json',dict(tests=result.testsRun,failures=len(result.failures),errors=len(result.errors),skips=len(result.skipped),
        tests_source_sha256=sha(ROOT/'tests/test_semantic_translation.py'),real_image_reads=0,torch_imported='torch' in sys.modules,parameter_updates=0))
    if not result.wasSuccessful():
        write(out/'status.json',dict(status='BLOCKED_TESTS',teacher_status=teacher['status'],real_images_read=0));raise RuntimeError('Synthetic test gate failed')
    subset_path=ROOT/'protocols/subsets/subset_plan.json';subset=json.loads(subset_path.read_text())
    frozen=json.loads((ROOT/'protocols/subsets/freeze.json').read_text())
    if sha(subset_path)!=frozen['files']['subsets/subset_plan.json']:raise ValueError('Frozen subset byte identity differs')
    manifest=make_sample_manifest(subset,seed=cfg['seed'],count=cfg['sample_count']);write(out/'sample_manifest.json',manifest)
    (out/'access_log.jsonl').write_text('')
    access=Train30Access(manifest,ROOT/'.local/NOT_ACCESSED_DATASET',out/'access_log.jsonl')
    write(out/'access_audit.json',access.audit())
    write(out/'run_identity.json',dict(execution_commit=before,worktree_status=subprocess.check_output(['git','status','--short'],cwd=ROOT,text=True),
        files_sha256={str(p.relative_to(ROOT)):sha(p) for p in [cfg_path,teacher_path,subset_path,Path(__file__).resolve(),ROOT/'src/lightmatch/experiments/semantic_translation.py',ROOT/'src/lightmatch/experiments/semantic_access.py',ROOT/'tests/test_semantic_translation.py']},
        sample_manifest_sha256=sha(out/'sample_manifest.json'),python=sys.version,numpy=np.__version__,scipy=scipy.__version__,yaml=yaml.__version__,
        CPU_only=True,GPU_contexts=0,teacher_forwards=0,matcher_forwards=0,parameter_updates=0,real_images_read=0))
    # Honest empty real-result tables; coverage is unknown rather than zero.
    write_csv(out/'results_per_trial.csv',[],['sample_id','trial','method','magnitude','angle_deg','delta','correction','initial_error_px','final_error_px','objective','nfev','success','solver_status','message','seconds','query_counts','common_pair_count','optical_queries','sar_queries','change'])
    write_csv(out/'results_per_pair.csv',[],['sample_id','magnitude','method','directions','mean_error_px','mean_initial_error_px','improved_fraction','unchanged_fraction','worsened_fraction','common_pair_count'])
    write_csv(out/'coverage.csv',[dict(sample_id=r['pair_id'],status='BLOCKED_TEACHER',evaluated=False) for r in manifest['samples']],
              ['sample_id','status','evaluated','common_pair_count','optical_queries','sar_queries'])
    write(out/'summary.json',dict(status='BLOCKED_TEACHER',planned_pairs=30,evaluated_real_pairs=0,common_interface_coverage=None,
        multiple_common_pair_count=None,real_method_comparison=None,real_figures=None,synthetic_results_are_not_real_evidence=True))
    # Separate deterministic synthetic demonstration, never in the real CSVs.
    from test_semantic_translation import labels
    optical=labels();sar=np.rot90(optical,k=-1).copy();truth=np.array([[0.,-1.,63.],[1.,0.,0.],[0.,0.,1.]])
    pair=freeze_pair(optical,sar,sample_id='SYNTHETIC_DEMONSTRATION',seed=2026)
    rows=run_pair(pair,truth,sample_id='SYNTHETIC_DEMONSTRATION');paired,summary=aggregate_trials(rows,['SYNTHETIC_DEMONSTRATION'])
    write(out/'tests/synthetic_demonstration.json',dict(population='SYNTHETIC_ONLY',truth=truth.tolist(),label_hashes=[array_digest(optical),array_digest(sar)],rows=rows,pair_rows=paired,summary=summary))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    fig,axes=plt.subplots(2,3,figsize=(12,8),constrained_layout=True)
    axes[0,0].imshow(optical,vmin=0,vmax=4,cmap='tab10');axes[0,0].set_title('Synthetic optical classes')
    axes[0,1].imshow(sar,vmin=0,vmax=4,cmap='tab10');axes[0,1].set_title('Synthetic SAR classes (90 deg)')
    methods=[('GT',truth)]+[(method,np.asarray(next(r for r in rows if r['magnitude']==10 and r['angle_deg']==0 and r['method']==method)['matrix'])) for method in ('A','B','C')]
    for ax,(method,matrix) in zip([axes[0,2],*axes[1]],methods):
        for source,target in zip(pair.optical.contours,pair.sar.contours):
            q=project(source,matrix);ax.scatter(target[:,0],target[:,1],s=5,c='black',alpha=.5);ax.scatter(q[:,0],q[:,1],s=3,c='tab:red',alpha=.5)
        ax.set(xlim=(-20,84),ylim=(84,-20),aspect='equal',title=f'{method}: target black / warped source red')
    fig.legend(handles=[Line2D([],[],marker='s',linestyle='',color=plt.get_cmap('tab10')(i/4),label=f'Synthetic class {i}') for i in range(5)],loc='outside lower center',ncol=5)
    fig.suptitle('SYNTHETIC ENGINEERING ONLY | fixed target translation (10,0) | NOT REAL SEMANTIC EVIDENCE')
    fig.savefig(out/'figures/synthetic_engineering.png',dpi=140);plt.close(fig)
    (out/'figures/README.md').write_text('真实图像可视化未生成：BLOCKED_TEACHER，实际图像访问为0。synthetic_engineering.png仅展示预设合成fixture，不属于固定30对，不用于方法有效性判断。真实首3样本及最大改善/恶化展示规则已在config.yaml预登记，但本轮没有可用真实预测。\n')
    write(out/'status.json',dict(status='BLOCKED_TEACHER',engineering_tests='PASSED',synthetic_tests=result.testsRun,
        real_images_read=0,validation_test_images_read=0,teacher_forwards=0,parameter_updates=0,research_feasibility='NOT_EVALUATED',stop_reason='No audited independent optical/SAR land-cover segmentation teacher pair'))
    print(json.dumps(dict(output=str(out),status='BLOCKED_TEACHER',engineering_tests=result.testsRun,real_images_read=0),ensure_ascii=False),flush=True)


if __name__=='__main__':main()
