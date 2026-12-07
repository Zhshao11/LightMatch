"""Run existing and fixed-recipe tests without overwriting historical evidence."""
from common import *
import unittest,io
from unittest.mock import patch
from lightmatch.identity import run_identity
from lightmatch.models.matcher import LightMatch
out=ROOT/'outputs/foundation_train_v1/run_20261207_seed2026';out.mkdir(parents=True,exist_ok=True)
suite=unittest.defaultTestLoader.discover(str(ROOT/'tests'))
def flat(s):
    for t in s:
        if isinstance(t,unittest.TestSuite):yield from flat(t)
        else:yield t
tests=list(flat(suite))
if len(tests)!=len({t.id() for t in tests}):raise ValueError('Duplicate test IDs')
original_write=Path.write_text;original_step=torch.optim.AdamW.step;steps=[];active=[None]
def write(path,*args,**kwargs):
    if 'outputs' in path.parts and 'run_20261207_seed2026' not in path.parts:path=out/('regression_'+path.name)
    return original_write(path,*args,**kwargs)
def step(opt,*args,**kwargs):
    result=original_step(opt,*args,**kwargs);steps.append(active[0]);return result
class Result(unittest.TextTestResult):
    def startTest(self,t):active[0]=t.id();super().startTest(t)
stream=io.StringIO()
with patch.object(Path,'write_text',write),patch.object(torch.optim.AdamW,'step',step):
    result=unittest.TextTestRunner(stream=stream,verbosity=2,resultclass=Result).run(unittest.TestSuite(tests))
(out/'tests.log').write_text(stream.getvalue());print(stream.getvalue());cfg=setup()
write_json(out/'tests.json',dict(identity=run_identity(ROOT,cfg,LightMatch(cfg),'synthetic_CPU_runtime_acceptance'),unique_tests=result.testsRun,
 failures=len(result.failures),errors=len(result.errors),skipped=len(result.skipped),test_ids=[t.id() for t in tests],CPU_synthetic_optimizer_steps=len(steps),step_test_ids=steps,real_image_decodes=0))
sys.exit(not result.wasSuccessful())
