"""CPU unique-test acceptance; redirect legacy test evidence away from history."""
from common import *
import argparse,unittest,io,functools,contextlib
from unittest.mock import patch
from lightmatch.identity import run_identity
from lightmatch.models.matcher import LightMatch

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--read-only',action='store_true');a=p.parse_args()
    cfg=setup();out=ROOT/'outputs/observation_foundation_v1';out.mkdir(parents=True,exist_ok=True)
    suite=unittest.defaultTestLoader.discover(str(ROOT/'tests'))
    def flatten(s):
        for t in s:
            if isinstance(t,unittest.TestSuite):yield from flatten(t)
            else:yield t
    tests=list(flatten(suite));step_tests=('test_07_','test_j_','test_03_cpu_training')
    if a.read_only:tests=[t for t in tests if not any(v in t.id() for v in step_tests)]
    if len({t.id() for t in tests})!=len(tests):raise RuntimeError('Duplicate tests')
    original_write=Path.write_text
    def protected_write(path,*args,**kwargs):
        if 'outputs' in path.parts and ('foundation_v0' in path.parts or 'pretrain_review_v1' in path.parts):
            path=out/('regression_'+path.name)
        return original_write(path,*args,**kwargs)
    original_step=torch.optim.AdamW.step;steps=[];current=[None]
    def step(opt,*args,**kwargs):
        value=original_step(opt,*args,**kwargs);steps.append(current[0]);return value
    class Result(unittest.TextTestResult):
        def startTest(self,t):current[0]=t.id();super().startTest(t)
    stream=io.StringIO()
    with patch.object(Path,'write_text',protected_write),patch.object(torch.optim.AdamW,'step',step):
        result=unittest.TextTestRunner(stream=stream,verbosity=2,resultclass=Result).run(unittest.TestSuite(tests))
    name='readonly_tests' if a.read_only else 'tests'
    (out/(name+'.log')).write_text(stream.getvalue());print(stream.getvalue())
    setup()
    write_json(out/(name+'.json'),dict(identity=run_identity(ROOT,cfg,LightMatch(cfg),'CPU_unique_tests_synthetic_metadata_only'),
        unique_tests=result.testsRun,test_ids=[t.id() for t in tests],failures=len(result.failures),errors=len(result.errors),
        skipped=len(result.skipped),synthetic_optimizer_steps=len(steps),optimizer_step_test_ids=steps,real_image_decodes=0))
    sys.exit(0 if result.wasSuccessful() else 1)
