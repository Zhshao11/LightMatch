"""Reproducible bounded observations from synthetic images only (zero updates)."""
from common import *
from lightmatch.models.matcher import LightMatch
from lightmatch.observation import (ObservationRequest,ErrorPool,FrozenWindows,build_observation,nominal_labels,
    attach_geometry,fixed_window_diagnostic,summarize_observations,write_jsonl,write_summary)
from lightmatch.identity import run_identity


def run():
    cfg=setup();model=LightMatch(cfg).eval();records=[];pool=ErrorPool()
    identity=run_identity(ROOT,cfg,model,dict(kind='synthetic_translation_x2_and_invalid',size=64,seed=cfg['seed']))
    for invalid in (False,True):
        sample_id='synthetic/all_invalid' if invalid else 'synthetic/random_translation'
        data,reference=synthetic('cpu',64)
        # Image validity may be empty, while evaluation reference remains valid.
        support0=torch.ones_like(data['image_valid_mask0']);support1=support0.clone();support1[:,:,:2]=False
        if invalid:data['image_valid_mask0'].zero_();data['image_valid_mask1'].zero_()
        request=ObservationRequest(mode='detail',detail_limit=4,detail_sample_ids=(sample_id,))
        with torch.inference_mode():
            output=model(**data,observation=request)
            labels=nominal_labels(output,reference,(support0,support1),cfg['supervision'])
            record=build_observation(output,request,source_positive=labels['positive'],labels=labels,
                reference=reference,supervision_masks=(support0,support1),sample_id=sample_id,
                data_identity=dict(kind='synthetic',shape=[64,64],seed=cfg['seed'],reference_sha256=canonical_matrix(reference)),
                protocol_sha256=identity['protocol_sha256'],config_sha256=identity['config_sha256'],
                source_code_commit=identity['code_commit'],source_tree_sha256=identity['source_tree_sha256'],
                weights_state_sha256=identity['weights_state_sha256'],error_pool=pool)
            record=attach_geometry(record,pair_id=sample_id,predictions=output,reference=reference,
                                   mask0=support0[0].numpy(),mask1=support1[0].numpy(),width=64,height=64)
            if not invalid:
                windows=FrozenWindows(sample_id,('w0','w1','w2'),(9,18,27),
                    ((8.,8.),(16.,16.),(24.,24.)),((8.,8.),(16.,16.),(24.,24.)))
                record['fixed_window']=fixed_window_diagnostic(model,output['features'],windows,
                    (data['image_valid_mask0'],data['image_valid_mask1']),detail_limit=2)
        records.append(record)
    output_dir=ROOT/'outputs/observation_foundation_v1'
    write_jsonl(output_dir/'synthetic_observations.jsonl',records)
    write_summary(output_dir/'synthetic_summary.json',summarize_observations(records,error_pool=pool))
    write_json(output_dir/'synthetic_error_pool.json',pool.export())
    write_json(output_dir/'bounded_detail_example.json',records[0])
    write_json(output_dir/'synthetic_run.json',dict(identity=identity,records=len(records),
        real_image_decodes=0,optimizer_steps=0,formal_training=False,resource_eight_instances_loaded=False))
    print('Wrote two synthetic observations, exact pooled summary and bounded detail example; zero updates.')


def canonical_matrix(matrix):
    from lightmatch.identity import canonical
    return canonical(matrix.tolist())

if __name__=='__main__':run()
