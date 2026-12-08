"""Targeted synthetic suite; no historical output paths, no images or optimizer steps."""
import argparse,hashlib,io,json,os,sys,time,unittest
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts')]
os.environ['CUDA_VISIBLE_DEVICES']='';os.environ['OMP_NUM_THREADS']=os.environ['MKL_NUM_THREADS']=os.environ['OPENBLAS_NUM_THREADS']='1'
import torch

def main():
 p=argparse.ArgumentParser();p.add_argument('--out',required=True);a=p.parse_args();out=Path(a.out);out.mkdir(parents=True,exist_ok=False)
 steps=[];reads=[]
 def reject_step(*args,**kw):steps.append('attempt');raise RuntimeError('Optimizer updates prohibited in correctness audit')
 torch.optim.AdamW.step=reject_step;torch.optim.Adam.step=reject_step;torch.optim.SGD.step=reject_step
 from PIL import Image
 def reject_image(*args,**kw):reads.append('attempt');raise RuntimeError('Image file access prohibited in synthetic audit')
 Image.open=reject_image
 import cv2
 cv2.imread=reject_image
 torch.set_num_threads(1)
 suite=unittest.defaultTestLoader.discover(str(ROOT/'tests'),pattern='test_prototrim*.py')
 stream=io.StringIO();t=time.perf_counter();result=unittest.TextTestRunner(stream=stream,verbosity=2).run(suite)
 (out/'tests.log').write_text(stream.getvalue());print(stream.getvalue())
 r=dict(tests=result.testsRun,failures=len(result.failures),errors=len(result.errors),skipped=len(result.skipped),elapsed_s=time.perf_counter()-t,
        optimizer_attempts=len(steps),real_image_access_attempts=len(reads),device='CPU',test_pattern='test_prototrim*.py',source_commit=os.popen('git rev-parse HEAD').read().strip())
 (out/'tests.json').write_text(json.dumps(r,indent=2)+'\n');print(json.dumps(r));return not result.wasSuccessful()
if __name__=='__main__':raise SystemExit(main())
