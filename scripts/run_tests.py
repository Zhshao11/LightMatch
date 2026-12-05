from common import *
import unittest,io,time
from lightmatch.identity import run_identity
from lightmatch.models.matcher import LightMatch
if __name__=='__main__':
    cfg=setup();stream=io.StringIO();start=time.perf_counter()
    suite=unittest.defaultTestLoader.discover(str(ROOT/'tests'))
    result=unittest.TextTestRunner(stream=stream,verbosity=2).run(suite)
    log=stream.getvalue();print(log);(ROOT/'outputs/foundation_v0/tests.log').write_text(log)
    record=dict(tests=result.testsRun,failures=len(result.failures),errors=len(result.errors),skipped=len(result.skipped),seconds=time.perf_counter()-start,identity=run_identity(ROOT,cfg,LightMatch(cfg),'synthetic_and_manifest_metadata_only'),synthetic_optimizer_steps=1,real_image_decodes=0)
    write_json(ROOT/'outputs/foundation_v0/tests.json',record)
    sys.exit(0 if result.wasSuccessful() else 1)
