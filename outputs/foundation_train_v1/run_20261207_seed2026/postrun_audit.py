"""Read-only metadata/log audit; never load images or run a model."""
import csv,gzip,hashlib,json,math
from pathlib import Path
import torch

OUT=Path(__file__).resolve().parent
ROOT=OUT.parents[2]
STORAGE=ROOT/'.local/foundation_train30_seed2026'
def read(path):return json.loads(Path(path).read_text())
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def write(name,value):
    (OUT/name).write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n')

def main():
    plan=read(OUT/'run_plan.json');lock=read(OUT/'evaluation_lock.json')
    assert lock['run_plan_sha256']==sha(OUT/'run_plan.json')
    assert lock['test_execution'] is False
    assert sha(STORAGE/'best.pt')==lock['best_checkpoint_sha256']
    checkpoints=read(OUT/'checkpoint_identities.json')
    entries=[checkpoints[name] for name in ('step0.pt','best.pt','last.pt')]+checkpoints['epoch_checkpoints']
    def finite_tensors(value):
        if isinstance(value,torch.Tensor):return bool(torch.isfinite(value).all())
        if isinstance(value,dict):return all(finite_tensors(v) for v in value.values())
        if isinstance(value,(tuple,list)):return all(finite_tensors(v) for v in value)
        return True
    for entry in entries:
        assert sha(entry['path'])==entry['sha256']
        state=torch.load(entry['path'],map_location='cpu',weights_only=False)
        for key in ('code_commit','source_tree_sha256','config_sha256','protocol_sha256','data_identity'):
            assert state['identity'][key]==plan['identity'][key]
        assert state['identity']['run_plan_sha256']==sha(OUT/'run_plan.json')
        assert state['schedule']['next_update']==state['progress']['updates']
        assert set(state['rng'])=={'python','numpy','torch','cuda'}
        assert finite_tensors(state['model']) and finite_tensors(state['optimizer'])
        assert all(v.dtype in (torch.float32,torch.int64) for v in state['model'].values())
    for path,digest in plan['source_files_sha256'].items():assert sha(ROOT/path)==digest,path
    for path,digest in plan['data_metadata_sha256'].items():assert sha(path)==digest,path
    with gzip.open(OUT/'training_updates.jsonl.gz','rt') as f:records=[json.loads(line) for line in f]
    assert len(records)==11250
    assert [r['update'] for r in records]==list(range(11250))
    parent_path=next(path for path in plan['data_metadata_sha256'] if not Path(path).is_relative_to(ROOT))
    parent=read(parent_path)['train'];roles=read(ROOT/'protocols/subsets/subset_plan.json')['roles']
    train_ids={r['pair_id'] for r in roles['module_train']}
    val_ids=[r['pair_id'] for r in roles['module_val']]
    test_ids={r['pair_id'] for r in roles['module_test']}
    epoch_streams=[]
    for epoch in range(30):
        permutation=torch.randperm(8044,generator=torch.Generator().manual_seed(20261204+epoch)).tolist()
        expected=[(parent[i]['pair_id'],epoch*8044+position) for position,i in enumerate(permutation) if parent[i]['pair_id'] in train_ids]
        actual=[(pair,token) for row in records[epoch*375:(epoch+1)*375] for pair,token in zip(row['pairs'],row['tokens'])]
        assert actual==expected
        assert len(actual)==len({p for p,_ in actual})==1500
        assert not ({p for p,_ in actual}&test_ids)
        raw=read(STORAGE/f'validation_epoch_{epoch+1:02d}.json')
        assert [r['pair_id'] for r in raw['rows']]==val_ids
        e=read(OUT/f'epoch_{epoch+1:02d}.json')
        assert e['validation']==raw['summary']
        assert e['source_code_commit']==plan['identity']['code_commit']
        assert e['config_sha256']==plan['identity']['config_sha256']
        assert e['protocol_sha256']==plan['identity']['protocol_sha256']
        assert e['selection_successes']==sum(r['rmse_px'] is not None and r['rmse_px']<5 for r in raw['rows'])
        epoch_streams.append(dict(epoch=epoch+1,training_presentations=len(actual),unique_training_pairs=len({p for p,_ in actual}),development_pairs=len(raw['rows']),dropped=0))
    for row in records:
        u=row['update'];p=(u-375)/(11250-1-375)
        expected=1e-6+(1e-4-1e-6)*u/374 if u<375 else 1e-6+.5*(1e-4-1e-6)*(1+math.cos(math.pi*p))
        assert row['lr']==expected
        assert len(row['pairs'])==len(row['tokens'])==len(row['reductions'])==4
        assert all(math.isfinite(row[k]) for k in ('loss','coarse_loss','fine_loss','lr'))
    history=read(OUT/'epoch_selection.json')['epochs']
    chosen=max(history,key=lambda e:(e['selection_successes'],-e['epoch']))
    assert chosen['epoch']==lock['best_epoch']
    best=read(OUT/'development_best_accuracy.json')
    assert best['epoch']==best['best_epoch']==chosen['epoch']
    assert [r['pair_id'] for r in best['rows']]==val_ids
    with gzip.open(OUT/'development_diagnostics.jsonl.gz','rt') as f:diagnostics=[json.loads(line) for line in f]
    assert [r['sample_id'] for r in diagnostics]==val_ids
    for row,accuracy in zip(diagnostics,best['rows']):
        for key in ('source_tree_sha256','protocol_sha256','config_sha256'):assert row[key]==plan['identity'][key]
        assert row['source_code_commit']==plan['identity']['code_commit']
        assert row['weights_state_sha256']==lock['best_weights_state_sha256']
        assert row['training_paths']['status']=='not_computed'
        assert all(row['geometry'][key]==value for key,value in accuracy.items()),row['sample_id']
    resource=read(OUT/'resources.json')
    assert resource['lock_sha256']==sha(OUT/'evaluation_lock.json')
    assert resource['checkpoint_sha256']==lock['best_checkpoint_sha256']
    assert len(resource['speed']['records'])==len(resource['network_forward']['records'])==24
    assert len(resource['sample_ids'])==8 and set(resource['sample_ids'])<=set(val_ids)
    assert not (set(resource['sample_ids'])&test_ids)
    path_totals={}
    for path,label in [('native_fine','native'),('auxiliary_fine','auxiliary')]:
        count=sum(pair[path+'_count'] for row in records for pair in row['reductions'])
        total=sum(pair[path+'_sum'] for row in records for pair in row['reductions'])
        windows=sum(sum(row[label+'_windows']) for row in records)
        path_totals[label]=dict(windows=windows,effective_supervision_count=count,effective_ratio=count/windows if windows else None,
            loss_sum=total,count_weighted_loss_for_diagnosis=total/count if count else None,
            aggregation='diagnostic corpus sum/count, not the per-pair-then-batch training objective')
    relations={}
    for success in (False,True):
        group=[r for r in diagnostics if r['geometry']['success_at_5']==success]
        eligible=sum(r['candidate']['effective_coverage_denominator'] for r in group)
        coverage=sum(r['candidate']['effective_coverage_numerator'] for r in group)
        windows=sum(r['candidate']['candidate_count'] for r in group)
        inside=sum(r['candidate']['condition_window_inside_count'] for r in group)
        relations['success' if success else 'failure']=dict(pairs=len(group),eligible_sources=eligible,covered_sources=coverage,
            source_coverage=coverage/eligible if eligible else None,native_windows=windows,target_inside_windows=inside,
            conditional_window_inside=inside/windows if windows else None)
    write('diagnostic_geometry_relation.json',dict(identity={**lock['identity'],'weights_state_sha256':lock['best_weights_state_sha256']},weights_state_sha256=lock['best_weights_state_sha256'],groups=relations,
        purpose='descriptive association only, never checkpoint selection or tuning'))
    write('identity_semantics.json',dict(run_identity=plan['identity'],
        best_evaluation_identity={**lock['identity'],'weights_state_sha256':lock['best_weights_state_sha256']},
        explanation='run_plan.identity and evaluation_lock.identity retain the pretraining run/initialization identity; evaluation_lock.best_weights_state_sha256 identifies the selected weights. Development accuracy/diagnostics and checkpoint identities contain their actual weights hash. Do not use the initial run hash as the best weights hash.'))
    write('run_audit.json',dict(passed=True,read_only=True,image_decodes=0,model_forwards=0,optimizer_steps=0,
        execution_commit=plan['identity']['code_commit'],run_plan_sha256=sha(OUT/'run_plan.json'),total_updates=len(records),
        training_presentations=45000,unique_training_pairs=1500,validation_passes=30,development_pairs_per_pass=176,
        diagnostic_pairs=176,diagnostic_accuracy_exactly_matches_locked_epoch=True,resource_population=8,sealed_test_images=0,
        observed_empty_supervision_pairs=sum(r['real_empty_supervision_pairs'] for r in records),
        observed_no_candidate_pairs=sum(r['no_candidate_pairs'] for r in records),
        peak_allocated_MiB=max(r['peak_allocated_MiB'] for r in records),peak_reserved_MiB=max(r['peak_reserved_MiB'] for r in records),
        resume_events=len((OUT/'resume_events.jsonl').read_text().splitlines()) if (OUT/'resume_events.jsonl').exists() else 0,
        recorded_failures=[p.name for p in sorted(OUT.glob('failure_*.json'))],best_epoch=chosen['epoch'],epoch_streams=epoch_streams,
        full_checkpoint_entries_checked=len(entries),checkpoint_model_optimizer_tensors_finite=True,checkpoint_model_FP32=True,
        loss_paths=path_totals,training_spatial_diagnostics='disabled with heavy training observations; development native coverage diagnosed independently'))
    csv_rows=read(OUT/'training_curve.json')
    with (OUT/'training_curve.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(csv_rows[0]));writer.writeheader();writer.writerows(csv_rows)
    path_curve=[]
    for epoch in range(30):
        group=records[epoch*375:(epoch+1)*375];item=dict(epoch=epoch+1)
        for label in ('native','auxiliary'):
            count=sum(sum(pair[label+'_fine_count'] for pair in r['reductions']) for r in group)
            total=sum(sum(pair[label+'_fine_sum'] for pair in r['reductions']) for r in group)
            windows=sum(sum(r[label+'_windows']) for r in group)
            item[label]=dict(windows=windows,effective_count=count,effective_ratio=count/windows if windows else None,
                count_weighted_loss=total/count if count else None)
        path_curve.append(item)
    write('training_path_curve.json',path_curve)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    epochs=list(range(1,31));fig,axes=plt.subplots(2,2,figsize=(12,8),constrained_layout=True)
    for key,label in [('loss_mean','total'),('coarse_mean','coarse'),('fine_mean','fine')]:
        axes[0,0].plot(epochs,[r[key] for r in csv_rows],label=label)
    axes[0,0].set(title='Training objective (mean of pair objectives)',xlabel='Epoch',ylabel='Loss');axes[0,0].legend()
    axes[0,1].plot(epochs,[r['validation_sr5'] for r in csv_rows],marker='o',markersize=3)
    axes[0,1].axvline(lock['best_epoch'],color='tab:red',linestyle='--',label='Selected best')
    axes[0,1].set(title='Development validation: all 176 pairs',xlabel='Epoch',ylabel='Strict SR@5px (%)');axes[0,1].legend()
    axes[1,0].plot([r['update'] for r in records],[r['lr'] for r in records])
    axes[1,0].set(title='Actual learning rate before each update',xlabel='Update (zero-based)',ylabel='Learning rate')
    for label in ('native','auxiliary'):
        axes[1,1].plot(epochs,[r[label]['effective_ratio'] for r in path_curve],label=label)
    axes[1,1].set(title='Training effective supervision / windows',xlabel='Epoch',ylabel='Ratio',ylim=(0,1.02));axes[1,1].legend()
    for axis in axes.flat:axis.grid(alpha=.25)
    fig.suptitle('LightMatch base | seed 2026 | actual B4 FP32 | fixed 30 epochs | no test evaluation')
    fig.savefig(OUT/'training_curves.png',dpi=160);plt.close(fig)
    print('Read-only postrun audit passed; no image or model access.')

if __name__=='__main__':main()
