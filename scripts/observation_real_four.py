"""One off/on eval+no_grad pass on ONLY the four previously accessed train IDs."""
from common import *
from lightmatch.data.osdataset import OSData
from lightmatch.data.inputs import prediction_inputs,supervision_masks
from lightmatch.identity import sha256,canonical,state_hash,run_identity
from lightmatch.models.matcher import LightMatch
from lightmatch.observation import (ObservationRequest,nominal_labels,build_observation,ErrorPool,
                                    attach_geometry,summarize_observations,write_jsonl)
import subprocess

if __name__=='__main__':
    out=ROOT/'outputs/observation_foundation_v1';out.mkdir(parents=True,exist_ok=True)
    expected=[('osdataset/256/train/6694',1),('osdataset/256/train/3510',11),
              ('osdataset/256/train/143',20),('osdataset/256/train/4530',23)]
    # Check against the *committed historical evidence* before any image I/O.
    raw=subprocess.check_output(['git','show','1a23933712b10269740caf41085140526b216261:outputs/foundation_v0/frozen_forward.json'],cwd=ROOT)
    historical=json.loads(raw)
    if [(p['pair_id'],p['token']) for p in historical['pairs']]!=expected:
        write_json(out/'real_four_run.json',dict(status='blocked_original_four_identity_mismatch',real_image_decodes=0))
        sys.exit(0)
    cfg=setup();ds=OSData(ROOT,os.environ['DATASET_ROOT'],os.environ['FULL_REFERENCE_DIR']+'/plan.json')
    schedule=list(ds.presentations(0));selected=[(pos,row,token) for pos,row,token in schedule if row['pair_id'] in {x[0] for x in expected}]
    if [(row['pair_id'],token) for pos,row,token in selected]!=expected:raise ValueError('Parent presentation identity mismatch')
    model=LightMatch(cfg).eval();before=state_hash(model);identity=run_identity(ROOT,cfg,model,ds.audit['identity'])
    pool=ErrorPool();records=[];pairs=[]
    with torch.no_grad():
        for pos,row,token in selected:
            sample=ds.load('module_train',row,token=token);inputs=prediction_inputs(sample)
            plain=model(**inputs)
            request=ObservationRequest(mode='scalar');observed=model(**inputs,observation=request)
            for key in ('source_xy','target_xy','confidence','valid','coarse_ids'):
                if not torch.equal(plain[key],observed[key]):raise RuntimeError('Real frozen off/on mismatch: '+key)
            masks=supervision_masks(sample)
            labels=nominal_labels(observed,sample['reference'],masks,cfg['supervision'])
            record=build_observation(observed,request,source_positive=labels['positive'],labels=labels,reference=sample['reference'],
                supervision_masks=masks,sample_id=row['pair_id'],data_identity=dict(pair_id=row['pair_id'],
                    optical_sha256=row['optical_sha256'],sar_sha256=row['sar_sha256'],presentation_token=token,
                    nominal_reference_sha256=canonical(sample['reference'].tolist())),
                protocol_sha256=identity['protocol_sha256'],config_sha256=identity['config_sha256'],
                source_code_commit=identity['code_commit'],source_tree_sha256=identity['source_tree_sha256'],
                weights_state_sha256=identity['weights_state_sha256'],error_pool=pool)
            record=attach_geometry(record,pair_id=row['pair_id'],predictions=observed,reference=sample['reference'],
                mask0=sample['evaluation_support_mask0'][0].numpy(),mask1=sample['evaluation_support_mask1'][0].numpy())
            records.append(record);pairs.append(dict(pair_id=row['pair_id'],token=token,off_on_prediction_equal=True))
    if state_hash(model)!=before:raise RuntimeError('Frozen observation changed model state')
    write_jsonl(out/'real_four_observations.jsonl',records)
    write_json(out/'real_four_summary.json',summarize_observations(records,error_pool=pool))
    write_json(out/'real_four_error_pool.json',pool.export())
    write_json(out/'real_four_run.json',dict(status='passed',identity=identity,pairs=pairs,
        historical_manifest_sha256=__import__('hashlib').sha256(raw).hexdigest(),decoded_images=ds.decoded,
        forward_calls=8,off_passes_per_pair=1,on_passes_per_pair=1,state_unchanged=True,
        backwards=0,optimizer_objects=0,optimizer_steps=0,validation_image_decodes=0,test_image_decodes=0,
        statement='Random initialization wiring only, not method accuracy or generalization results'))
    print('Four historical train identities: exactly one frozen off/on pass each, zero real updates.')
