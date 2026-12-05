from common import *
import argparse,unittest,io,time,functools
from lightmatch.identity import run_identity
from lightmatch.models.matcher import LightMatch

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output-dir',default='outputs/pretrain_review_v1');args=p.parse_args()
    cfg=setup();stream=io.StringIO();start=time.perf_counter();step_records=[];active_test=[None]
    class Result(unittest.TextTestResult):
        def startTest(self,test):
            active_test[0]=test.id();super().startTest(test)
    original_step=torch.optim.AdamW.step
    @functools.wraps(original_step)
    def counted_step(optimizer,*args,**kwargs):
        if len(step_records)>=5:raise RuntimeError('Synthetic test optimizer-step cap exceeded')
        result=original_step(optimizer,*args,**kwargs)
        step_records.append(dict(test=active_test[0],index=len(step_records)+1))
        return result
    torch.optim.AdamW.step=counted_step
    try:
        suite=unittest.defaultTestLoader.discover(str(ROOT/'tests'))
        result=unittest.TextTestRunner(stream=stream,verbosity=2,resultclass=Result).run(suite)
    finally:torch.optim.AdamW.step=original_step
    output=ROOT/args.output_dir;output.mkdir(parents=True,exist_ok=True)
    log=stream.getvalue();print(log);(output/'tests.log').write_text(log)
    setup()
    record=dict(tests=result.testsRun,failures=len(result.failures),errors=len(result.errors),skipped=len(result.skipped),
        seconds=time.perf_counter()-start,identity=run_identity(ROOT,cfg,LightMatch(cfg),'synthetic_and_manifest_metadata_only'),
        synthetic_optimizer_steps=len(step_records),optimizer_step_log=step_records,real_image_decodes=0)
    write_json(output/'tests.json',record)
    sys.exit(0 if result.wasSuccessful() else 1)
