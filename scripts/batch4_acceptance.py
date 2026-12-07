"""Synthetic CPU acceptance; preserve every historical output file."""
from common import *
import argparse,unittest,io
from unittest.mock import patch
from lightmatch.models.matcher import LightMatch
from lightmatch.identity import run_identity

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--read-only',action='store_true');args=parser.parse_args()
    cfg=setup();out=ROOT/'outputs/foundation_batch4_v1';out.mkdir(parents=True,exist_ok=True)
    suite=unittest.defaultTestLoader.discover(str(ROOT/'tests'))
    def flatten(s):
        for t in s:
            if isinstance(t,unittest.TestSuite):yield from flatten(t)
            else:yield t
    tests=list(flatten(suite))
    excluded=('test_07_gradients','test_j_full','test_03_cpu_training','test_10_actual_training')
    if args.read_only:tests=[t for t in tests if not any(x in t.id() for x in excluded)]
    if len(tests)!=len({t.id() for t in tests}):raise ValueError('Repeated test IDs')
    active=[None];steps=[];original_step=torch.optim.AdamW.step;original_write=Path.write_text
    def step(opt,*a,**kw):
        value=original_step(opt,*a,**kw);steps.append(active[0]);return value
    def write(path,*a,**kw):
        if 'outputs' in path.parts and 'foundation_batch4_v1' not in path.parts:path=out/('regression_'+path.name)
        return original_write(path,*a,**kw)
    class Result(unittest.TextTestResult):
        def startTest(self,t):active[0]=t.id();super().startTest(t)
    stream=io.StringIO()
    with patch.object(Path,'write_text',write),patch.object(torch.optim.AdamW,'step',step):
        result=unittest.TextTestRunner(stream=stream,verbosity=2,resultclass=Result).run(unittest.TestSuite(tests))
    name='readonly_tests' if args.read_only else 'tests';(out/(name+'.log')).write_text(stream.getvalue());print(stream.getvalue())
    setup();write_json(out/(name+'.json'),dict(identity=run_identity(ROOT,cfg,LightMatch(cfg),'synthetic_CPU_batch_acceptance'),
        unique_tests=result.testsRun,failures=len(result.failures),errors=len(result.errors),skipped=len(result.skipped),
        test_ids=[t.id() for t in tests],CPU_optimizer_steps=len(steps),optimizer_step_test_ids=steps,
        real_image_decodes=0,declared_tolerance=dict(atol=1e-5,rtol=1e-4,discrete='exact')))
    sys.exit(not result.wasSuccessful())
