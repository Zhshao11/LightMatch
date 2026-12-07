"""Single fixed-recipe run. Test images are never unlocked by this runner."""
import argparse,os,sys,json,subprocess,math,time,shutil,traceback,datetime,random,gzip,csv
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('mode',choices=['prepare','train','finish','resources','diagnostics']);p.add_argument('--gpu',required=True);p.add_argument('--resume',action='store_true');args=p.parse_args()
os.environ.update(CUDA_VISIBLE_DEVICES=args.gpu,CUDA_DEVICE_ORDER='PCI_BUS_ID',CUBLAS_WORKSPACE_CONFIG=':4096:8',OMP_NUM_THREADS='4',MKL_NUM_THREADS='4',OPENBLAS_NUM_THREADS='4')
from common import *
from lightmatch.fixed_recipe import update_lr,frozen_validation,atomic_json,save_run_checkpoint,load_run_checkpoint,capture_rng,restore_rng
from lightmatch.identity import canonical,sha256,state_hash,run_identity
from lightmatch.models.matcher import LightMatch
from lightmatch.data.osdataset import OSData
from lightmatch.data.inputs import prediction_inputs,supervision_masks
from lightmatch.batching import collate_training_pairs
from lightmatch.losses.supervision import training_loss
from lightmatch.evaluation import registration_metrics as core
from lightmatch.evaluation.adapter import evaluate,prediction_arrays,ResourcePair,resource_bundle
from lightmatch.evaluation.module_summary import summarize_module

OUT=ROOT/'outputs/foundation_train_v1/run_20261207_seed2026'
STORAGE=ROOT/'.local/foundation_train30_seed2026'
CONFIG='configs/foundation_train30_seed2026.json'
DEVICE='cuda:0'
BASE='f419880a3cd158d42465f284983fd2fed1f872d4'
PLAN=OUT/'run_plan.json'


def now():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def write_event(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('a') as f:f.write(json.dumps(value,ensure_ascii=False,allow_nan=False,separators=(',',':'))+'\n');f.flush()
def finite(values):
    values=list(values)
    return not values or bool(torch.stack([torch.isfinite(value).all() for value in values]).all())
def datasets():
    return OSData(ROOT,os.environ['DATASET_ROOT'],str(Path(os.environ['FULL_REFERENCE_DIR'])/'plan.json'),mode='formal_train')
def config_model():
    cfg=setup(CONFIG);model=LightMatch(cfg).to(DEVICE)
    return cfg,model
def optimizer(model,cfg):
    c=cfg['optimizer']
    return torch.optim.AdamW(model.parameters(),lr=c['lr_min'],betas=tuple(c['betas']),eps=c['eps'],weight_decay=c['weight_decay'])
def source_identity(cfg,model,ds):return run_identity(ROOT,cfg,model,ds.audit['identity'])
def protect_source(plan):
    for path,expected in plan['source_files_sha256'].items():
        if sha256(ROOT/path)!=expected:raise ValueError('Frozen runtime source changed: '+path)
    for path,expected in plan['data_metadata_sha256'].items():
        if sha256(path)!=expected:raise ValueError('Frozen data metadata changed: '+path)
    if sha256(ROOT/CONFIG)!=plan['config_file_sha256']:raise ValueError('Frozen config changed')
def plan_identity(cfg,model,ds):
    plan=json.loads(PLAN.read_text());protect_source(plan)
    identity=source_identity(cfg,model,ds)
    for key in ('code_commit','source_tree_sha256','config_sha256','protocol_sha256','data_identity'):
        if identity[key]!=plan['identity'][key]:raise ValueError('Runtime identity differs from frozen plan: '+key)
    return plan,{**plan['identity'],'run_plan_sha256':sha256(PLAN)}
def load_best(cfg,model,ds):
    plan,identity=plan_identity(cfg,model,ds);lock=json.loads((OUT/'evaluation_lock.json').read_text())
    if lock['run_plan_sha256']!=sha256(PLAN) or sha256(STORAGE/'best.pt')!=lock['best_checkpoint_sha256']:raise ValueError('Evaluation lock differs')
    state=torch.load(STORAGE/'best.pt',map_location='cpu',weights_only=False)
    model.load_state_dict(state['model']);model.eval()
    if state_hash(model)!=lock['best_weights_state_sha256']:raise ValueError('Best state differs from lock')
    return plan,lock


def prepare():
    if PLAN.exists() or (STORAGE/'step0.pt').exists():raise FileExistsError('Run already exists; do not overwrite')
    core.gpu_exclusive(args.gpu);cfg,model=config_model();ds=datasets()
    base_cfg=json.loads(subprocess.check_output(['git','show',BASE+':configs/foundation_v0.json'],cwd=ROOT,text=True))
    for key in ('backbone','context','coarse','fine','semantic','supervision','input_mask_policy','protocol_sha256'):
        if cfg[key]!=base_cfg[key]:raise ValueError('Algorithm configuration differs: '+key)
    # Model and loss equations are protected; only the diagnostics switch is allowed.
    protected=['src/lightmatch/models','src/lightmatch/geometry.py','src/lightmatch/losses/sampling.py','src/lightmatch/losses/diagnostics.py']
    if subprocess.check_output(['git','diff',BASE,'--',*protected],cwd=ROOT,text=True).strip():raise ValueError('Approved model/labels changed')
    if subprocess.check_output(['git','diff','--','src','scripts','tests','configs','protocols'],cwd=ROOT,text=True).strip():raise ValueError('Uncommitted runtime code')
    try:ds.load('module_test',ds.roles['module_test'][0])
    except PermissionError:test_guard=True
    else:raise RuntimeError('Test images must remain sealed')
    if [len(ds.roles[k]) for k in ('module_train','module_val','module_test')]!=[1500,176,316]:raise ValueError('Frozen counts differ')
    opt=optimizer(model,cfg);batches=len(ds.roles['module_train'])//4
    if batches<2:raise ValueError('Insufficient training batches')
    total=30*batches
    identity=source_identity(cfg,model,ds)
    source_files={str(path.relative_to(ROOT)):sha256(path) for folder in ('src','scripts','tests','configs','protocols') for path in sorted((ROOT/folder).rglob('*')) if path.is_file() and '__pycache__' not in path.parts}
    metadata={str(Path(os.environ['FULL_REFERENCE_DIR'])/'plan.json'):sha256(Path(os.environ['FULL_REFERENCE_DIR'])/'plan.json')}
    metadata.update({str(ROOT/'protocols/subsets'/name):sha256(ROOT/'protocols/subsets'/name) for name in ('subset_plan.json','membership.json','groups.json','evaluation_instances.json','freeze.json')})
    storage_required=4*1024**3
    if shutil.disk_usage(STORAGE.parent).free<storage_required:raise RuntimeError('Need 4GiB free working storage')
    schedule=[dict(update=u,lr=update_lr(u,batches)) for u in range(total)]
    OUT.mkdir(parents=True,exist_ok=True);STORAGE.mkdir(parents=True,exist_ok=True)
    atomic_json(OUT/'lr_plan.json',dict(S=batches,T=total,W=batches,updates=schedule))
    parameter_names=[name for name,value in model.named_parameters() if value.requires_grad]
    protocol=json.loads((ROOT/'protocols/module_v3.json').read_text())
    plan=dict(schema='lightmatch.fixed_train30_dev_only.v1',status='frozen_ready',created_at_utc=now(),identity=identity,
        reference_commit=BASE,source_files_sha256=source_files,source_worktree_status=subprocess.check_output(['git','status','--short'],cwd=ROOT,text=True),
        expanded_config=cfg,config_file_sha256=sha256(ROOT/CONFIG),data_metadata_sha256=metadata,
        initialization=dict(source='fresh_PyTorch_random_seed2026',loaded_checkpoint=None,real_updates_before_start=0,
            weights_state_sha256=state_hash(model),step0_checkpoint=str(STORAGE/'step0.pt')),
        datasets=ds.audit,train_pairs=1500,development_pairs=176,sealed_test_pairs=316,test_image_guard_verified=test_guard,
        batch=dict(actual=4,accumulation=False,shuffle=True,shuffle_implementation='frozen8044_parent_randperm_then_filter',drop_last=True,dropped_per_epoch=1500%4,validation_drop_last=False),
        updates=dict(S=batches,T=total,W=batches),epochs=30,early_stopping=False,extra_epochs=False,
        optimizer=dict(**cfg['optimizer'],parameter_names=parameter_names,weight_decay_scope='all_trainable_parameters_including_bias_and_norm',scheduler_stack=None),
        learning_rate=dict(trajectory_sha256=sha256(OUT/'lr_plan.json'),apply='immediately_before_each_optimizer_step',warmup_start=1e-6,warmup_end=1e-4,final=1e-6),
        augmentation=protocol['training_data_stream'],supervision=cfg['supervision'],gradient_handling=dict(clipping=False,EMA=False,AMP=False,TF32=False),
        seeds=dict(initialization_global_training_and_auxiliary=2026,frozen_data_stream=20261204,evaluation_bootstrap=20261204),
        selection=dict(metric='SR@5px',definition='independent16x16_probe_RMSE_strictly_less_than_5px',denominator=176,tie='earliest_epoch',success_count_comparison='strictly_more_successful_pairs'),
        geometry=protocol['common_geometry'],metrics_core_sha256=sha256(ROOT/'src/lightmatch/evaluation/registration_metrics.py'),
        resource_protocol=protocol['resource_measurement'],resource_scope='module_train_partition_quick8_v3',
        resource_FPS='24 divided by sum of serial E2E invocation loops; network-only calls excluded from E2E denominator',
        diagnostics=dict(development_passes_after_best_lock=1,mode='scalar',test=False,heavy_training_diagnostics=False),
        test_policy='sealed_no_image_read_no_forward_no_automatic_test',physical_gpu=args.gpu,gpu_metadata=core.gpu_metadata(args.gpu),
        precision=dict(dtype='FP32',AMP=False,TF32=False,cudnn_benchmark=False,deterministic_algorithms=True,CUBLAS_WORKSPACE_CONFIG=os.environ['CUBLAS_WORKSPACE_CONFIG']),
        environment=dict(python=sys.version,torch=torch.__version__,numpy=np.__version__,opencv=cv2.__version__,torch_threads=torch.get_num_threads(),opencv_threads=cv2.getNumThreads()),
        storage=dict(checkpoint_directory=str(STORAGE),small_artifacts=str(OUT),estimated_peak_required_bytes=storage_required,available_bytes=shutil.disk_usage(STORAGE).free),
        user_overrides_to_protocol_budget=dict(epochs='30 rather than module-v3 suggested2',training_global_seed='2026',optimizer='fixed user recipe',test='cancelled and sealed'))
    atomic_json(PLAN,plan);identity={**identity,'run_plan_sha256':sha256(PLAN)}
    progress=dict(epoch=0,next_batch=0,updates=0,presentations=0,phase='train',best_successes=-1,best_epoch=None,best_sr=None)
    save_run_checkpoint(STORAGE/'step0.pt',model,opt,progress,identity,DEVICE)
    shutil.copyfile(STORAGE/'step0.pt',STORAGE/'recovery.pt')
    atomic_json(OUT/'step0_identity.json',dict(code_commit=identity['code_commit'],run_plan_sha256=identity['run_plan_sha256'],weights_state_sha256=state_hash(model),checkpoint_sha256=sha256(STORAGE/'step0.pt'),seed=2026,real_updates=0))
    atomic_json(OUT/'status.json',dict(status='prepared',progress=progress,timestamp_utc=now()))
    print('Frozen plan and fresh step0 saved:',identity['code_commit'],state_hash(model),flush=True)


def validate(model,ds,cfg,epoch):
    rows=[]
    with frozen_validation(model,DEVICE):
        for row in ds.roles['module_val']:
            sample=ds.load('module_val',row)
            prediction=model(**prediction_inputs(sample,DEVICE))
            result=evaluate(prediction,row['pair_id'],sample['reference'].numpy(),sample['evaluation_support_mask0'][0].numpy(),sample['evaluation_support_mask1'][0].numpy())
            rows.append(result)
    groups=json.loads((ROOT/'protocols/subsets/groups.json').read_text())
    summary=summarize_module(rows,[row['pair_id'] for row in ds.roles['module_val']],groups)
    summary['failure_status_counts']={key:sum(row['filter_status']==key for row in rows) for key in sorted({row['filter_status'] for row in rows})}
    atomic_json(STORAGE/f'validation_epoch_{epoch+1:02d}.json',dict(epoch=epoch+1,summary=summary,rows=rows))
    return rows,summary


def train():
    core.gpu_exclusive(args.gpu);cfg,model=config_model();ds=datasets();plan,identity=plan_identity(cfg,model,ds);opt=optimizer(model,cfg)
    if (OUT/'status.json').exists() and json.loads((OUT/'status.json').read_text())['status']=='training_complete':raise RuntimeError('Budget complete; no more training')
    if not args.resume and json.loads((OUT/'status.json').read_text())['status']!='prepared':raise RuntimeError('Explicit --resume required for interrupted run')
    progress=load_run_checkpoint(STORAGE/'recovery.pt',model,opt,identity,DEVICE)
    if args.resume:
        write_event(OUT/'resume_events.jsonl',dict(at=now(),restored_progress=progress,checkpoint_sha256=sha256(STORAGE/'recovery.pt'),uncommitted_batch_policy='recompute only from persisted next_update boundary'))
    s=plan['updates']['S'];total=plan['updates']['T'];epoch_started=time.perf_counter();torch.cuda.reset_peak_memory_stats()
    while progress['epoch']<30:
        epoch=progress['epoch'];model.train();protect_source(plan);core.gpu_exclusive(args.gpu)
        schedule=list(ds.presentations(epoch));used=s*4;dropped=len(schedule)-used
        if len(schedule)!=1500 or dropped!=0:raise ValueError('Unexpected epoch sample count/drop_last')
        if progress['phase']=='train':
            for batch_id in range(progress['next_batch'],s):
                update=progress['updates']
                if update!=epoch*s+batch_id:raise RuntimeError('Update/epoch schedule cursor mismatch')
                group=schedule[batch_id*4:(batch_id+1)*4]
                current=dict(epoch=epoch+1,batch=batch_id,update=update,pairs=[r['pair_id'] for _,r,_ in group],tokens=[token for _,_,token in group])
                start=time.perf_counter()
                samples=[dict(ds.load('module_train',row,token=token),presentation_token=token) for _,row,token in group]
                inputs,matrices,masks,identities=collate_training_pairs(samples,device=DEVICE,seed=2026)
                output=model(**inputs)
                loss,details=training_loss(model,output,matrices,sampling_identity=identities,supervision_support_masks=masks,diagnostics=False)
                if not torch.isfinite(loss):raise FloatingPointError('Nonfinite training loss')
                loss.backward()
                if not finite(p.grad for p in model.parameters() if p.grad is not None):raise FloatingPointError('Nonfinite training gradient')
                lr=update_lr(update,s)
                for group_opt in opt.param_groups:group_opt['lr']=lr
                opt.step();opt.zero_grad(set_to_none=True)
                if not finite(model.parameters()) or not finite(v for v in model.buffers() if v.is_floating_point()):raise FloatingPointError('Nonfinite model state after update')
                pd=details['pair_details'];counts=[len(pair['coarse_ids']) for pair in output['pair_outputs']]
                record=dict(**current,lr=lr,loss=float(loss.detach()),coarse_loss=sum(p['coarse'] for p in pd)/4,fine_loss=sum(p['fine'] for p in pd)/4,
                    coarse_rows=details['coarse_rows'],native_targets=details['native_fine_targets'],auxiliary_targets=details['training_only_fine_targets'],
                    real_empty_supervision_pairs=details['real_empty_supervision_pairs'],native_candidates=counts,
                    no_candidate_pairs=sum(count==0 for count in counts),
                    reductions=[p['reduction'] for p in pd],
                    native_losses=[p['native_path']['loss'] for p in pd],auxiliary_losses=[p['auxiliary_path']['loss'] for p in pd],
                    native_windows=[p['native_path']['windows'] for p in pd],auxiliary_windows=[p['auxiliary_path']['windows'] for p in pd],
                    peak_allocated_MiB=torch.cuda.max_memory_allocated()/2**20,
                    peak_reserved_MiB=torch.cuda.max_memory_reserved()/2**20,
                    seconds=time.perf_counter()-start)
                progress.update(next_batch=batch_id+1,updates=update+1,presentations=progress['presentations']+4)
                if batch_id+1==s:progress['phase']='validate'
                save_run_checkpoint(STORAGE/'recovery.pt',model,opt,progress,identity,DEVICE)
                write_event(STORAGE/'training_updates.jsonl',record)
                if (update+1)%25==0:
                    core.gpu_exclusive(args.gpu)
                    atomic_json(OUT/'status.json',dict(status='running',progress=progress,last_loss=record['loss'],last_lr=lr,timestamp_utc=now()))
                    print(f"epoch={epoch+1:02d}/30 batch={batch_id+1:03d}/{s} updates={update+1}/{total} loss={record['loss']:.5f} lr={lr:.9g}",flush=True)
                del output,loss,details,samples,inputs,matrices,masks,pd
        save_run_checkpoint(STORAGE/f'epoch_{epoch+1:02d}_train.pt',model,opt,progress,identity,DEVICE)
        rows,summary=validate(model,ds,cfg,epoch)
        successes=sum(row['rmse_px'] is not None and row['rmse_px']<5 for row in rows)
        better=successes>progress['best_successes']
        if better:progress.update(best_successes=successes,best_epoch=epoch+1,best_sr=summary['SR_percent'])
        epoch_record=dict(epoch=epoch+1,updates=progress['updates'],train_pairs=1500,dropped=dropped,
            validation=summary,selection_successes=successes,selected_as_best=better,best_epoch=progress['best_epoch'],
            best_sr=progress['best_sr'],epoch_seconds=time.perf_counter()-epoch_started,timestamp_utc=now(),
            model_state_sha256=state_hash(model),source_code_commit=identity['code_commit'],config_sha256=identity['config_sha256'],protocol_sha256=identity['protocol_sha256'])
        atomic_json(OUT/f'epoch_{epoch+1:02d}.json',epoch_record)
        progress.update(epoch=epoch+1,next_batch=0,phase='train')
        save_run_checkpoint(STORAGE/f'epoch_{epoch+1:02d}.pt',model,opt,progress,identity,DEVICE)
        save_run_checkpoint(STORAGE/'recovery.pt',model,opt,progress,identity,DEVICE)
        shutil.copyfile(STORAGE/f'epoch_{epoch+1:02d}.pt',STORAGE/'last.pt')
        if better:shutil.copyfile(STORAGE/f'epoch_{epoch+1:02d}.pt',STORAGE/'best.pt')
        atomic_json(OUT/'status.json',dict(status='running' if progress['epoch']<30 else 'training_complete',progress=progress,timestamp_utc=now()))
        print(f"EPOCH {epoch+1:02d} COMPLETE SR@5={summary['SR_percent']:.6f}% ({successes}/176) best_epoch={progress['best_epoch']}",flush=True)
        epoch_started=time.perf_counter()
    if progress['updates']!=total:raise RuntimeError('Budget ended at unexpected number of updates')
    finish()


def finish():
    cfg,model=config_model();ds=datasets();plan,identity=plan_identity(cfg,model,ds)
    status=json.loads((OUT/'status.json').read_text());progress=status['progress']
    if progress['epoch']!=30 or progress['updates']!=11250:raise RuntimeError('Training budget not complete')
    epochs=[json.loads((OUT/f'epoch_{i:02d}.json').read_text()) for i in range(1,31)]
    selected=max(epochs,key=lambda e:(e['selection_successes'],-e['epoch']))
    if selected['epoch']!=progress['best_epoch']:raise ValueError('Best selection disagrees with complete validation history')
    state=torch.load(STORAGE/'best.pt',map_location='cpu',weights_only=False);model.load_state_dict(state['model'])
    lock=dict(schema='lightmatch.development_best_lock.v1',run_plan_sha256=sha256(PLAN),identity=identity,best_epoch=selected['epoch'],
        selection_metric='SR@5px',selection_successes=selected['selection_successes'],selection_denominator=176,selection_sr=selected['validation']['SR_percent'],
        best_checkpoint=str(STORAGE/'best.pt'),best_checkpoint_sha256=sha256(STORAGE/'best.pt'),best_weights_state_sha256=state_hash(model),
        inference_config=cfg,inference_config_sha256=canonical(cfg),metrics_core_sha256=plan['metrics_core_sha256'],
        resource_profile=plan['resource_protocol'],physical_gpu=plan['physical_gpu'],test_execution=False,test_policy='316 sealed; no automatic test',locked_at_utc=now())
    if (OUT/'evaluation_lock.json').exists():
        old=json.loads((OUT/'evaluation_lock.json').read_text())
        for key in ('best_epoch','best_checkpoint_sha256','best_weights_state_sha256','inference_config_sha256'):
            if old[key]!=lock[key]:raise ValueError('Existing best lock mismatch')
    else:atomic_json(OUT/'evaluation_lock.json',lock)
    best_rows=json.loads((STORAGE/f"validation_epoch_{selected['epoch']:02d}.json").read_text())
    atomic_json(OUT/'development_best_accuracy.json',dict(identity={**identity,'weights_state_sha256':state_hash(model)},best_epoch=selected['epoch'],**best_rows))
    atomic_json(OUT/'epoch_selection.json',dict(metric='SR@5px',test_used=False,tie='keep_earlier',epochs=epochs,chosen_epoch=selected['epoch']))
    checkpoint_manifest={name:dict(path=str(STORAGE/name),sha256=sha256(STORAGE/name)) for name in ('step0.pt','best.pt','last.pt')}
    checkpoint_manifest['epoch_checkpoints']=[dict(path=str(STORAGE/f'epoch_{i:02d}.pt'),sha256=sha256(STORAGE/f'epoch_{i:02d}.pt')) for i in range(1,31)]
    atomic_json(OUT/'checkpoint_identities.json',checkpoint_manifest)
    records=[json.loads(line) for line in (STORAGE/'training_updates.jsonl').read_text().splitlines()]
    unique={r['update']:r for r in records}
    if set(unique)!=set(range(11250)):raise ValueError('Training log update IDs incomplete')
    records=[unique[u] for u in range(11250)]
    if any(r['lr']!=update_lr(r['update'],375) for r in records):raise ValueError('Actual LR trajectory mismatch')
    with gzip.open(OUT/'training_updates.jsonl.gz','wt') as f:
        for record in records:f.write(json.dumps(record,separators=(',',':'),allow_nan=False)+'\n')
    curve=[]
    for e in range(30):
        group=records[e*375:(e+1)*375]
        curve.append(dict(epoch=e+1,loss_mean=sum(r['loss'] for r in group)/375,
            coarse_mean=sum(r['coarse_loss'] for r in group)/375,fine_mean=sum(r['fine_loss'] for r in group)/375,
            lr_first=group[0]['lr'],lr_last=group[-1]['lr'],coarse_rows=sum(r['coarse_rows'] for r in group),
            native_targets=sum(r['native_targets'] for r in group),auxiliary_targets=sum(r['auxiliary_targets'] for r in group),
            empty_supervision_pairs=sum(r['real_empty_supervision_pairs'] for r in group),no_candidate_pairs=sum(r['no_candidate_pairs'] for r in group),
            validation_sr5=epochs[e]['validation']['SR_percent'],validation_rmse=epochs[e]['validation']['RMSE_pixel']))
    atomic_json(OUT/'training_curve.json',curve)
    print('30 epochs complete; best locked; test remains sealed.',flush=True)


def resources():
    core.gpu_exclusive(args.gpu);cfg,model=config_model();ds=datasets();plan,lock=load_best(cfg,model,ds)
    if args.gpu!=plan['physical_gpu']:raise ValueError('Resource device differs from frozen plan')
    if (OUT/'resources.json').exists():raise FileExistsError('Resource results exist; do not cherry-pick reruns')
    from lightmatch.data.protocol import module_resource_manifest
    manifest=module_resource_manifest(ROOT);lookup={r['pair_id']:r for r in ds.roles['module_val']};samples=[]
    for sample_id in manifest['pair_ids']:
        sample=ds.load('module_val',lookup[sample_id])
        image0=(sample['image0'][0,0]*255).round().byte().numpy();image1=(sample['image1'][0,0]*255).round().byte().numpy()
        samples.append(ResourcePair(sample_id,image0,image1,sample['image_valid_mask0'][0].numpy(),sample['image_valid_mask1'][0].numpy(),sample['evaluation_support_mask0'][0].numpy(),sample['evaluation_support_mask1'][0].numpy()))
    bundle=resource_bundle(model,samples,dict(resource_scope=manifest['profile_id'],checkpoint_sha256=lock['best_checkpoint_sha256'],input_mask_policy=cfg['input_mask_policy'],resource_manifest_sha256=manifest['manifest_sha256']))
    prepare=bundle['prepare_inputs'];forward=bundle['forward_fn'];records=[];network_records=[];serial_seconds=0.;peak_a=peak_r=0.
    import resource as sys_resource
    def sync():torch.cuda.synchronize()
    def e2e(sample):
        source,target,score=forward(model,prepare(sample,DEVICE))
        p,q,_,_=core.filter_initial_matches(source,target,score,mask0=sample.mask0,mask1=sample.mask1)
        indices,estimate,status=core.common_affine_output(p,q)
        return len(indices),status
    with torch.inference_mode():
        for sample in samples:
            core.gpu_exclusive(args.gpu)
            e2e(sample);resident=prepare(sample,DEVICE);model(**resident);sync();torch.cuda.reset_peak_memory_stats()
            for repeat in range(3):
                sync();serial_start=time.perf_counter();start=time.perf_counter();count,status=e2e(sample);sync();elapsed=time.perf_counter()-start
                records.append(dict(pair_id=sample.pair_id,round=0,repeat=repeat,E2E_ms=elapsed*1000,accepted_matches=count,status=status))
                serial_seconds+=time.perf_counter()-serial_start
                begin,end=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
                begin.record();prediction=model(**resident);end.record();end.synchronize()
                network_records.append(dict(pair_id=sample.pair_id,round=0,repeat=repeat,network_ms=begin.elapsed_time(end)))
                del prediction
            peak_a=max(peak_a,torch.cuda.max_memory_allocated()/2**20);peak_r=max(peak_r,torch.cuda.max_memory_reserved()/2**20)
            del resident;core.gpu_exclusive(args.gpu)
    # Counting is separate, after timing, and uses the full dynamic native path.
    flops=core.measure_flops(model,samples,prepare,forward,device=DEVICE)
    parameters=core.count_parameters(model)
    milliseconds=np.asarray([r['E2E_ms'] for r in records]);network=np.asarray([r['network_ms'] for r in network_records])
    result=dict(profile=manifest['profile_id'],sample_ids=manifest['pair_ids'],resource_manifest_sha256=manifest['manifest_sha256'],
        lock_sha256=sha256(OUT/'evaluation_lock.json'),checkpoint_sha256=lock['best_checkpoint_sha256'],parameters=parameters,flops=flops,
        speed=dict(Speed_FPS=24/serial_seconds,timed_serial_E2E_seconds=serial_seconds,measurements=24,
            median_ms=float(np.median(milliseconds)),P90_ms=float(np.quantile(milliseconds,.9)),mean_ms=float(milliseconds.mean()),records=records),
        network_forward=dict(records=network_records,median_ms=float(np.median(network)),P90_ms=float(np.quantile(network,.9)),mean_ms=float(network.mean()),
            timing='CUDA events around full native forward; CPU launch/control gaps may contribute to stream elapsed time'),
        peak_allocated_MiB=peak_a,peak_reserved_MiB=peak_r,CPU_peak_RSS_MiB=sys_resource.getrusage(sys_resource.RUSAGE_SELF).ru_maxrss/1024,
        physical_gpu=args.gpu,gpu_metadata=core.gpu_metadata(args.gpu),observation=False,optimizer_objects=0,precision='FP32',TF32=False,
        scope='module8 development engineering resource proxy, not full24 benchmark',
        excluded_ops='elementwise, normalization, softmax, bilinear gather/interpolation, indexing/sorting, transfers, CPU geometry; no opaque custom CUDA kernel')
    accuracy=json.loads((OUT/'development_best_accuracy.json').read_text())['summary']
    result['eight_metrics']=core.table_row('LightMatch-base-seed2026-development',accuracy,parameters,flops,result['speed'])
    atomic_json(OUT/'resources.json',result);print(json.dumps(result['eight_metrics'],indent=2),flush=True)


def diagnostics():
    from lightmatch.observation import ObservationRequest,ErrorPool,build_observation,nominal_labels,attach_geometry,summarize_observations,write_jsonl
    cfg,model=config_model();ds=datasets();plan,lock=load_best(cfg,model,ds)
    if (OUT/'development_diagnostics.jsonl.gz').exists():raise FileExistsError('Diagnostic pass already exists')
    identity=source_identity(cfg,model,ds);identity['weights_state_sha256']=lock['best_weights_state_sha256'];pool=ErrorPool();records=[]
    with torch.no_grad():
        for row in ds.roles['module_val']:
            sample=ds.load('module_val',row);request=ObservationRequest(mode='scalar')
            output=model(**prediction_inputs(sample,DEVICE),observation=request)
            masks=supervision_masks(sample,DEVICE);reference=sample['reference'].to(DEVICE)
            labels=nominal_labels(output,reference,masks,cfg['supervision'])
            record=build_observation(output,request,source_positive=labels['positive'],labels=labels,reference=reference,
                supervision_masks=masks,sample_id=row['pair_id'],data_identity=dict(pair_id=row['pair_id'],optical_sha256=row['optical_sha256'],sar_sha256=row['sar_sha256']),
                protocol_sha256=identity['protocol_sha256'],config_sha256=identity['config_sha256'],source_code_commit=identity['code_commit'],source_tree_sha256=identity['source_tree_sha256'],weights_state_sha256=identity['weights_state_sha256'],error_pool=pool)
            record=attach_geometry(record,pair_id=row['pair_id'],predictions=output,reference=sample['reference'].numpy(),mask0=sample['evaluation_support_mask0'][0].numpy(),mask1=sample['evaluation_support_mask1'][0].numpy())
            records.append(record)
    with gzip.open(OUT/'development_diagnostics.jsonl.gz','wt') as f:
        for record in records:f.write(json.dumps(record,ensure_ascii=False,allow_nan=False,separators=(',',':'))+'\n')
    atomic_json(OUT/'development_diagnostics_summary.json',summarize_observations(records,error_pool=pool))
    with gzip.open(OUT/'development_error_pool.json.gz','wt') as f:json.dump(pool.export(),f,allow_nan=False)
    atomic_json(OUT/'diagnostic_identity.json',dict(identity=identity,lock_sha256=sha256(OUT/'evaluation_lock.json'),pairs=176,passes=1,test_images=0,auxiliary_candidates_used=False,selection_used=False))
    print('One independent development diagnostic pass complete; no test access.',flush=True)

if __name__=='__main__':
    OUT.mkdir(parents=True,exist_ok=True)
    try:globals()[args.mode]()
    except Exception as error:
        saved_status=json.loads((OUT/'status.json').read_text()) if (OUT/'status.json').exists() else None
        frames=[];tb=error.__traceback__
        while tb is not None:
            if 'current' in tb.tb_frame.f_locals:frames.append(tb.tb_frame.f_locals['current'])
            tb=tb.tb_next
        atomic_json(OUT/f'failure_{args.mode}_{datetime.datetime.now().strftime("%Y%m%dT%H%M%S")}.json',dict(mode=args.mode,time=now(),error_type=type(error).__name__,error=str(error),traceback=traceback.format_exc(),last_status=saved_status,current_batch=frames[-1] if frames else None,automatic_recipe_change=False))
        print(traceback.format_exc(),flush=True);sys.exit(1)
