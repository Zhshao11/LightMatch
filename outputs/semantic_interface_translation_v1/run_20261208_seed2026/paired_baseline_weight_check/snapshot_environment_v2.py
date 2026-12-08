import hashlib,importlib.metadata as metadata,json,subprocess,sys
from pathlib import Path
base=Path('/mnt/sda/zhushihao/LightMatch')
run=base/'.local/paired_baseline_weight_check_v1'
out=base/'outputs/semantic_interface_translation_v1/run_20261208_seed2026/paired_baseline_weight_check'
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
locked=subprocess.check_output([sys.executable,'-m','pip','freeze','--all'],text=True)
(out/'environment_v2.lock.txt').write_text(locked)
check=subprocess.run([sys.executable,'-m','pip','check'],capture_output=True,text=True)
(out/'pip_check_v2.txt').write_text(check.stdout+check.stderr)
sources=[]
site=Path(sys.prefix)/'lib/python3.8/site-packages'
for pkg in ['segmentation_models_pytorch','efficientnet_pytorch','pretrainedmodels','timm']:
 for f in sorted((site/pkg).rglob('*.py')):sources.append(dict(path=str(f.relative_to(site)),bytes=f.stat().st_size,sha256=sha(f)))
packages=[dict(name=d.metadata['Name'],version=d.version)for d in metadata.distributions()]
artifacts=[dict(file=f.name,bytes=f.stat().st_size,sha256=sha(f))for f in sorted((run/'wheelhouse').iterdir())if f.is_file()and not f.name.startswith('._')]
logs={}
for name in ['pip_download.log','pip_download_local_transport.log','pip_install.log','pip_download_six.log','pip_install_six.log']:
 f=run/name
 if f.exists():(out/name).write_bytes(f.read_bytes());logs[name]=sha(f)
snapshot={'python':sys.version,'sys_prefix':sys.prefix,'packages':packages,'package_artifacts':artifacts,'installed_model_python_sources':sources,'pip_check_exit':check.returncode,'pip_check':check.stdout+check.stderr,'logs_sha256':logs,'verification_script_sha256':sha(run/'execution_v2/verify_checkpoints.py'),'model_not_constructed_by_snapshot':True}
f=out/'environment_snapshot_v2_before_load.json'
if f.exists():raise FileExistsError(f)
f.write_text(json.dumps(snapshot,indent=2)+'\n')
print(json.dumps({'snapshot':str(f),'model_source_file_count':len(sources),'packages':packages,'pip_check':check.stdout+check.stderr,'pip_check_exit':check.returncode},indent=2))
if check.returncode:raise SystemExit(check.returncode)
