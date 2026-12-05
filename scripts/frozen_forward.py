from common import *
import argparse
from lightmatch.models.matcher import LightMatch
from lightmatch.data.osdataset import OSData
from lightmatch.identity import run_identity,state_hash
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--execute',action='store_true');p.add_argument('--pairs',type=int,default=4);p.add_argument('--device',default='cpu');a=p.parse_args();cfg=setup()
    if not 1<=a.pairs<=4:raise ValueError('Maximum four training pairs')
    if not a.execute:print('Safe preflight; pass --execute to decode <=4 module_train pairs');sys.exit(0)
    ds=OSData(ROOT,os.environ['DATASET_ROOT'],os.environ['FULL_REFERENCE_DIR']+'/plan.json')
    model=LightMatch(cfg).to(a.device).eval();before=state_hash(model);records=[]
    with torch.inference_mode():
        for position,row,token in list(ds.presentations(0))[:a.pairs]:
            s=ds.load('module_train',row,token=token)
            out=model(**{k:v.to(a.device) for k,v in s.items() if k in ('image0','image1','mask0','mask1')})
            records.append(dict(pair_id=s['pair_id'],parent_position=position,token=token,status=out['status'],valid_matches=int(out['valid'].sum()),diagnostics=out['diagnostics']))
    if before!=state_hash(model):raise RuntimeError('Frozen forward changed weights/buffers')
    result=dict(identity=run_identity(ROOT,cfg,model,ds.audit['identity']),pairs=records,image_access_log=ds.decoded,parameter_updates=0,backward_calls=0,optimizer_objects=0,state_unchanged=True)
    write_json(ROOT/'outputs/foundation_v0/frozen_forward.json',result);print(json.dumps(result,indent=2))
