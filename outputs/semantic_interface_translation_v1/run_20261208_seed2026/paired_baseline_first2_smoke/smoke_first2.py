"""Fixed first2, single-side workers, exactly <=4 CPU single-view zero-update forwards."""
import argparse, hashlib, io, json, os, random, resource, socket, subprocess, sys, time
from pathlib import Path
os.environ['CUDA_VISIBLE_DEVICES']=''
os.environ['OMP_NUM_THREADS']=os.environ['MKL_NUM_THREADS']=os.environ['OPENBLAS_NUM_THREADS']='1'
import numpy as np
import torch
from PIL import Image, ImageDraw
IDS=('osdataset/256/train/1118','osdataset/256/train/1545')
MANIFEST_SHA='f2247fe7150050dc08dc97f0e339d3f226cb849c225405e558cf9ff6469330e9'
CLASSES=('background/complement','Bareland','Grass','Pavement','Road','Tree','Water','Cropland','buildings')
PALETTE=np.array([[0,0,0],[128,0,0],[0,255,36],[148,148,148],[255,255,255],[34,97,38],[0,69,255],[75,181,73],[222,31,7]],dtype=np.uint8)

def sha_file(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(1048576),b''):h.update(b)
    return h.hexdigest()
def canonical(x):return hashlib.sha256(json.dumps(x,sort_keys=True,separators=(',',':')).encode()).hexdigest()
def save_json(path,x):
    path=Path(path)
    if path.exists():raise FileExistsError(path)
    path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(x,indent=2)+'\n')
def tensor_hash(t):
    a=t.detach().cpu().numpy()
    return hashlib.sha256(json.dumps(dict(shape=list(a.shape),dtype=str(a.dtype)),sort_keys=True).encode()+a.tobytes()).hexdigest()
def state_snapshot(model):
    return {'state_dict':{k:{'sha256':tensor_hash(t),'shape':list(t.shape),'dtype':str(t.dtype)}for k,t in model.state_dict().items()},
            'all_named_buffers':{k:{'sha256':tensor_hash(t),'shape':list(t.shape),'dtype':str(t.dtype)}for k,t in model.named_buffers()},
            'requires_grad':{k:t.requires_grad for k,t in model.named_parameters()},
            'training_flags':{k:m.training for k,m in model.named_modules()}}
def rng_snapshot():
    n=np.random.get_state()
    return {'python':canonical(random.getstate()),'numpy':canonical([n[0],n[1].tolist(),int(n[2]),int(n[3]),float(n[4])]),
            'torch_cpu':hashlib.sha256(torch.get_rng_state().numpy().tobytes()).hexdigest()}
def stats(a):
    a=np.asarray(a)
    return {'min':float(a.min()),'max':float(a.max()),'mean':float(a.mean()),
            'quantiles_0_25_50_75_100':[float(v)for v in np.percentile(a,[0,25,50,75,100])]}
def deny_network():
    def denied(*a,**kw):raise RuntimeError('Network forbidden during smoke')
    socket.socket.connect=denied;socket.socket.connect_ex=denied;socket.create_connection=denied

def decode_one(row,root,access_log,counters):
    # Only slim single-side first2 entries reach this function; reject before file resolution/I/O.
    if set(row)!={'pair_id','relative_path','sha256'} or row['pair_id']not in IDS:raise PermissionError('Outside first2 single-side contract')
    rel=Path(row['relative_path']);root=Path(root).resolve();path=(root/rel).resolve()
    if rel.is_absolute()or os.path.commonpath([str(root),str(path)])!=str(root):raise PermissionError('Path escape')
    pair_token=row['pair_id'].rsplit('/',1)[1]
    if '/OSdataset/256/train/'not in '/'+str(rel)or rel.name not in ('sar'+pair_token+'.png','opt'+pair_token+'.png'):
        raise PermissionError('Not fixed native train path')
    rec={'pair_id':row['pair_id'],'relative_path':str(rel),'expected_sha256':row['sha256'],'role':'module_train','event':'source_file_read_attempt'}
    with access_log.open('a')as f:f.write(json.dumps(rec)+'\n')
    counters['source_read_attempts']+=1
    raw=path.read_bytes();actual=hashlib.sha256(raw).hexdigest()
    if actual!=row['sha256']:raise ValueError('Image identity mismatch')
    counters['pixel_decode_attempts']+=1
    with Image.open(io.BytesIO(raw))as im:
        mode=im.mode;size=im.size
        if im.format!='PNG'or mode!='L'or size!=(256,256):raise ValueError('Expected native L uint8 PNG256; no silent conversion')
        arr=np.array(im,dtype=np.uint8,copy=True)
    if arr.shape!=(256,256):raise ValueError('Native shape mismatch')
    counters['pixel_decodes_succeeded']+=1
    return arr,{'native_mode':mode,'native_size_wh':list(size),'native_dtype':str(arr.dtype),'native_stats':stats(arr),
                'image_sha256':actual,'source_bytes_read':len(raw),'source_file_reads':1,'decoder':'Pillow native L; no color conversion'}

def visualize(native,pred,valid,path,side,pair_id):
    gray=np.repeat(native[:,:,None],3,axis=2);colors=PALETTE[pred]
    overlay=np.rint(.55*gray.astype(np.float32)+.45*colors.astype(np.float32)).astype(np.uint8)
    overlay[~valid]=gray[~valid]
    canvas=Image.new('RGB',(768,306),'white');d=ImageDraw.Draw(canvas)
    headings=[side.upper()+' native gray', '9-class full argmax', 'Overlay (0 = no semantic support)']
    for j,(arr,title)in enumerate(zip((gray,colors,overlay),headings)):
        canvas.paste(Image.fromarray(arr),(j*256,28));d.text((j*256+4,8),title,fill='black')
    d.text((4,289),pair_id+' | UNVALIDATED SEMANTICS | single view / no correction',fill='black')
    canvas.save(path)

def verify_runtime(plan):
    import importlib.metadata as m
    if sys.version_info[:2]!=(3,8):raise ValueError('Expected frozen Python3.8')
    for k,v in plan['packages'].items():
        if m.version(k)!=v:raise ValueError('Package drift: '+k)
    if sha_file(plan['environment_snapshot_path'])!=plan['environment_snapshot_sha256']:raise ValueError('Prior runtime snapshot identity')
    old=json.loads(Path(plan['environment_snapshot_path']).read_text())
    for r in old['installed_model_python_sources']:
        f=Path(sys.prefix)/'lib/python3.8/site-packages'/r['path']
        if sha_file(f)!=r['sha256']:raise ValueError('Model dependency source drift: '+r['path'])

def worker(args):
    spec=json.loads(Path(args.spec).read_text())
    if set(spec)!= {'side','rows','rows_sha256','teacher','runtime','settings','dataset_root','execution_commit'}:raise ValueError('Unexpected worker inputs')
    side=spec['side'];rows=spec['rows'];settings=spec['settings'];out=Path(args.out)
    if side not in ('sar','optical')or [r['pair_id']for r in rows]!=list(IDS)or canonical(rows)!=spec['rows_sha256']:
        raise PermissionError('Only own-side first2 input order accepted')
    if settings!={'seed':2026,'device':'cpu','precision':'float32','batch':1,'max_forwards':2,'single_view':True,'probability_sum_atol':1e-5}:
        raise ValueError('Frozen settings mismatch')
    # Also reject path swaps: each worker only receives its own modality paths.
    for r in rows:
        pref='sar'if side=='sar'else'opt'
        if Path(r['relative_path']).name!=pref+r['pair_id'].rsplit('/',1)[1]+'.png':raise PermissionError('Cross-side path supplied')
    out.mkdir(parents=True,exist_ok=False);access_log=out/'access_log.jsonl';access_log.touch(exist_ok=False)
    counters={'source_read_attempts':0,'pixel_decode_attempts':0,'pixel_decodes_succeeded':0,'teacher_forward_attempts':0,'teacher_forwards_completed':0,'backward_calls':0,'optimizer_steps':0}
    result={'schema':'paired_teacher_first2_worker.v1','side':side,'execution_commit':spec['execution_commit'],'status':'STARTED','counters':counters,
            'samples':[],'tta':False,'single_view':True,'class_names':CLASSES,'geometry_input':False,'other_modality_input':False,'state_checks':[]}
    model=None;baseline=None;start=time.monotonic()
    try:
        verify_runtime(spec['runtime']);deny_network()
        torch.set_num_threads(1);random.seed(2026);np.random.seed(2026);torch.manual_seed(2026)
        torch.use_deterministic_algorithms(True)
        teacher=spec['teacher'];channels=1 if side=='sar'else 3
        if sha_file(teacher['raw_checkpoint_path'])!=teacher['raw_checkpoint_sha256']:raise ValueError('Raw checkpoint identity drift')
        inspection=json.loads(Path(teacher['inspection_path']).read_text())
        if inspection['status']!='INSPECTED'or sha_file(teacher['neutral_path'])!=inspection['neutral_sha256']:raise ValueError('Neutral identity drift')
        state={}
        with np.load(teacher['neutral_path'],allow_pickle=False)as z:
            for k in z.files:
                a=z[k]
                if a.dtype.hasobject:raise ValueError('Object array prohibited')
                state[k]=torch.from_numpy(a.copy(order='C'))
        expected={r['key']:r['sha256']for r in inspection['strict_key_inventory']}
        if {k:tensor_hash(v)for k,v in state.items()}!=expected:raise ValueError('Neutral tensors differ from original checkpoint')
        import segmentation_models_pytorch as smp
        model=smp.Unet(encoder_name='efficientnet-b4',encoder_depth=5,encoder_weights=None,decoder_use_batchnorm=True,
                       decoder_channels=(256,128,64,32,16),decoder_attention_type='scse',in_channels=channels,classes=9,activation=None,aux_params=None)
        loaded=model.load_state_dict(state,strict=True)
        if loaded.missing_keys or loaded.unexpected_keys:raise ValueError('Incomplete strict load')
        model.eval();model.requires_grad_(False)
        if {k:tensor_hash(v)for k,v in model.state_dict().items()}!=expected:raise ValueError('Loaded state mismatch')
        baseline=state_snapshot(model);baseline_rng=rng_snapshot();save_json(out/'state_before.json',baseline);save_json(out/'rng_before.json',baseline_rng)
        def guard(m,inputs):
            if counters['teacher_forward_attempts']>=2:raise RuntimeError('Real forward budget exceeded')
            counters['teacher_forward_attempts']+=1
            if any(n.training for n in m.modules())or torch.is_grad_enabled():raise RuntimeError('Training or grad enabled')
            x=inputs[0]
            if tuple(x.shape)!=(1,channels,256,256)or x.dtype!=torch.float32 or x.device.type!='cpu':raise ValueError('Frozen tensor contract')
        hook=model.register_forward_pre_hook(guard)
        result['checkpoint_sha256']=teacher['raw_checkpoint_sha256'];result['strict_load']=True
        result['preprocess']={'scale':'uint8/255','gray_repeat':side=='optical','normalization_mean_std':None,'extra_intensity_transform':None,'resize_crop_pad':None,
                              'experiment_to_input_matrix':[[1,0,0],[0,1,0],[0,0,1]],'output_to_experiment_matrix':[[1,0,0],[0,1,0],[0,0,1]]}
        for index,row in enumerate(rows):
            native,info=decode_one(row,spec['dataset_root'],access_log,counters)
            rec={'pair_id':row['pair_id'],'index':index,'native_input':info,'status':'STARTED'};result['samples'].append(rec)
            arr=native[None,:,:]if channels==1 else np.repeat(native[None,:,:],3,axis=0)
            x=torch.from_numpy(arr.copy()).unsqueeze(0).float().div(255)
            if not bool(torch.isfinite(x).all())or float(x.min())<0 or float(x.max())>1:raise ValueError('Input range/finite failure')
            before=state_snapshot(model);rng=rng_snapshot()
            if before!=baseline or rng!=baseline_rng:raise ValueError('State/RNG changed before forward')
            t=time.monotonic()
            with torch.inference_mode():logits=model(x)
            counters['teacher_forwards_completed']+=1
            elapsed=time.monotonic()-t
            if tuple(logits.shape)!=(1,9,256,256)or logits.dtype!=torch.float32:raise ValueError('Output contract failure')
            if not bool(torch.isfinite(logits).all()):raise ValueError('Nonfinite logits')
            prob=torch.softmax(logits,dim=1)
            if not bool(torch.isfinite(prob).all()):raise ValueError('Nonfinite probabilities')
            sumerr=float((prob.sum(1)-1).abs().max())
            if sumerr>1e-5:raise ValueError('Probability sum tolerance failure')
            after=state_snapshot(model);rng_after=rng_snapshot()
            stable=after==baseline and before==after and rng_after==rng
            check={'pair_id':row['pair_id'],'all_parameters_and_state_dict_equal':after['state_dict']==baseline['state_dict'],
                   'all_named_buffers_equal':after['all_named_buffers']==baseline['all_named_buffers'],'eval_and_requires_grad_unchanged':after['training_flags']==baseline['training_flags']and after['requires_grad']==baseline['requires_grad'],
                   'rng_unchanged':rng_after==rng,'state_tensor_count':len(after['state_dict']),'all_named_buffer_count':len(after['all_named_buffers'])}
            result['state_checks'].append(check)
            if not stable:raise ValueError('Model state, BN or RNG changed')
            a=prob[0].cpu().numpy();pred=a.argmax(axis=0).astype(np.uint8);valid=pred!=0
            counts=np.bincount(pred.ravel(),minlength=9);entropy=-(a*np.log(np.maximum(a,1e-12))).sum(axis=0)
            rec.update(status='NUMERICAL_INTERFACE_PASS',tensor_shape=list(x.shape),tensor_dtype=str(x.dtype),tensor_range=[float(x.min()),float(x.max())],
                       logits_shape=list(logits.shape),logits_stats=stats(logits.detach().numpy()),probability_sum_max_error=sumerr,
                       confidence_stats_uncalibrated=stats(a.max(axis=0)),entropy_stats=stats(entropy),class_pixel_counts=counts.tolist(),
                       class_pixel_fractions=(counts/65536).tolist(),invalid_fraction=float((~valid).mean()),valid_pixels=int(valid.sum()),
                       predicted_raw_class_ids=np.flatnonzero(counts).tolist(),predicted_landcover_ids=[int(i)for i in np.flatnonzero(counts)if i>0],
                       elapsed_forward_s_not_benchmark=elapsed,all_input_output_finite=True,state_and_rng_unchanged=True,
                       output_coordinates='native256 integer pixel centers (x=col,y=row), identity mapping')
            stem=row['pair_id'].rsplit('/',1)[1]
            Image.fromarray(pred,mode='L').save(out/(stem+'_raw_class_id.png'))
            Image.fromarray((valid*255).astype(np.uint8),mode='L').save(out/(stem+'_semantic_valid.png'))
            visualize(native,pred,valid,out/(stem+'_overview.png'),side,row['pair_id'])
            # Only exact degeneracy stops; no post-hoc threshold or confidence filtering.
            degenerate=len(np.flatnonzero(counts))==1
            if degenerate:rec['status']='STOPPED_EXACT_SINGLE_CLASS_DEGENERACY'
            save_json(out/(stem+'_numeric.json'),rec)
            if degenerate:raise ValueError('Exact single-class/ignore degeneration; no retry or threshold adjustment')
        hook.remove();result['status']='FIRST2_NUMERICAL_INTERFACE_PASS'
    except Exception as e:
        import traceback
        result.update(status='FAILED_STOPPED',error=repr(e),traceback=traceback.format_exc())
    finally:
        if model is not None and baseline is not None:
            final=state_snapshot(model);save_json(out/'state_after.json',final);save_json(out/'rng_after.json',rng_snapshot())
            result['final_state_equal_before']=final==baseline
        result.update(elapsed_s=time.monotonic()-start,max_rss_kib_linux=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        save_json(out/'worker_result.json',result)
    print(json.dumps({'side':side,'status':result['status'],'counters':counters,'error':result.get('error'),'classes':[s.get('predicted_raw_class_ids')for s in result['samples']]},indent=2))
    return 0 if result['status']=='FIRST2_NUMERICAL_INTERFACE_PASS'else 1

def coordinator(args):
    cfg=json.loads(Path(args.plan).read_text());out=Path(args.out)
    out.mkdir(parents=True,exist_ok=False)
    if sha_file(cfg['sample_manifest_path'])!=MANIFEST_SHA:raise ValueError('Frozen manifest drift')
    if sha_file(cfg['pair_contract_path'])!=cfg['pair_contract_sha256']:raise ValueError('Paired source contract drift')
    if sha_file(cfg['weight_summary_path'])!=cfg['weight_summary_sha256']:raise ValueError('Prior strict-load identity drift')
    manifest=json.loads(Path(cfg['sample_manifest_path']).read_text());rows=manifest['samples'][:2]
    if [r['pair_id']for r in rows]!=list(IDS)or any(r['split']!='train'for r in rows):raise PermissionError('Frozen first2 train order mismatch')
    # Deny all requests outside the exact selected two and side, before source-file I/O.
    save_json(out/'executed_plan.json',dict(cfg,execution_commit=args.commit,source_sha256=sha_file(__file__)))
    results=[]
    for side in ('sar','optical'):
        slim=[{'pair_id':r['pair_id'],'relative_path':r[side+'_path'],'sha256':r[side+'_sha256']}for r in rows]
        spec={'side':side,'rows':slim,'rows_sha256':canonical(slim),'teacher':cfg['teachers'][side],'runtime':cfg['runtime'],
              'settings':cfg['settings'],'dataset_root':cfg['dataset_root'],'execution_commit':args.commit}
        spec_path=out/(side+'_worker_inputs.json');save_json(spec_path,spec)
        proc=subprocess.run([sys.executable,str(Path(__file__).resolve()),'worker','--spec',str(spec_path.resolve()),'--out',str((out/side).resolve())],
                            capture_output=True,text=True,env=dict(os.environ))
        (out/(side+'_stdout.txt')).write_text(proc.stdout);(out/(side+'_stderr.txt')).write_text(proc.stderr)
        f=out/side/'worker_result.json'
        result=json.loads(f.read_text())if f.exists()else{'side':side,'status':'WORKER_PROCESS_FAILED','returncode':proc.returncode,'counters':{}}
        results.append(result)
        if proc.returncode or result['status']!='FIRST2_NUMERICAL_INTERFACE_PASS':break
    counts={k:sum(r['counters'].get(k,0)for r in results)for k in ('source_read_attempts','pixel_decode_attempts','pixel_decodes_succeeded','teacher_forward_attempts','teacher_forwards_completed','backward_calls','optimizer_steps')}
    allpass=len(results)==2 and all(r['status']=='FIRST2_NUMERICAL_INTERFACE_PASS'for r in results)
    summary={'schema':'paired_baseline_first2_smoke_result.v1','status':'FIRST2_NUMERICAL_INTERFACE_PASS'if allpass else'FAILED_STOPPED',
             'experiment_status':'BLOCKED_TEACHER','remaining_gate':'semantic validity and interface usefulness unverified','execution_commit':args.commit,'sample_ids':IDS,
             'single_view':True,'official_four_flip_ensemble_used':False,'precision':'FP32','device':'CPU','counters':counts,
             'correction_trials':0,'validation_test_image_reads':0,'remaining28_image_reads':0,'new_weight_or_dataset_downloads':0,
             'parameter_updates':0,'workers':[{'side':r['side'],'status':r['status'],'final_state_equal_before':r.get('final_state_equal_before')}for r in results],
             'semantic_accuracy_evaluated':False,'grayscale_semantics_validated':False,'registration_metrics_computed':False,
             'next_execution_authorized':False}
    save_json(out/'summary.json',summary);print(json.dumps(summary,indent=2));return 0 if allpass else 1

if __name__=='__main__':
    p=argparse.ArgumentParser();sub=p.add_subparsers(dest='mode',required=True)
    c=sub.add_parser('run');c.add_argument('--plan',required=True);c.add_argument('--out',required=True);c.add_argument('--commit',required=True)
    w=sub.add_parser('worker');w.add_argument('--spec',required=True);w.add_argument('--out',required=True)
    a=p.parse_args();raise SystemExit(coordinator(a)if a.mode=='run'else worker(a))
