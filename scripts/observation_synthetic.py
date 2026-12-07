"""Generate bounded synthetic observation records; never reads OSdataset images."""
from common import *
import json
from lightmatch.models.matcher import LightMatch
from lightmatch.observation import (ObservationRequest, build_observation,
    attach_geometry, fixed_window_diagnostic, summarize_observations, write_jsonl,
    write_summary)
from lightmatch.losses.supervision import direction_labels
from lightmatch.evaluation.adapter import prediction_arrays


def case(model, cfg, *, all_invalid=False):
    data, reference = synthetic('cpu', 64)
    if all_invalid:
        data['image_valid_mask0'].zero_()
        data['image_valid_mask1'].zero_()
        label_masks=(data['image_valid_mask0'], data['image_valid_mask1'])
        sample_id='synthetic/all_invalid'
    else:
        label_masks=(torch.ones_like(data['image_valid_mask0']),
                     torch.ones_like(data['image_valid_mask1']))
        sample_id='synthetic/random_translation'
    request=ObservationRequest(mode='detail', detail_limit=4, rank_top_k=5)
    model.eval()
    with torch.inference_mode():
        output=model(**data, observation=request)
        f0,f1=output['features']
        labels=direction_labels(f0['coarse_xy'], f1['coarse_xy'], *label_masks,
                                 reference, cfg['supervision'])
        record=build_observation(output, request, source_positive=labels['positive'],
                                 reference=reference, supervision_masks=label_masks,
                                 sample_id=sample_id, data_identity={'kind':'synthetic','size':64},
                                 protocol_sha256=cfg['protocol_sha256'],
                                 config_sha256='synthetic_config_runtime',
                                 source_code_commit='runtime')
        record=attach_geometry(record, pair_id=sample_id, predictions=output,
                               reference=reference, mask0=label_masks[0][0].numpy(),
                               mask1=label_masks[1][0].numpy(),
                               data_identity={'kind':'synthetic','size':64})
        if not all_invalid and len(f0['coarse_xy']):
            fixed=fixed_window_diagnostic(model, (f0,f1), f0['coarse_xy'][:4],
                                          f1['coarse_xy'][:4],
                                          (data['image_valid_mask0'],data['image_valid_mask1']),
                                          detail_limit=2)
            record['fixed_window']=dict(path=fixed['path'],window_count=fixed['window_count'],
                                        valid_count=int(fixed['valid'].sum()),
                                        detail_actual_count=fixed['detail_actual_count'],
                                        detail_truncated=fixed['detail_truncated'],
                                        detail=fixed['detail'])
        return record


if __name__ == '__main__':
    cfg=setup()
    model=LightMatch(cfg)
    records=[case(model,cfg),case(model,cfg,all_invalid=True)]
    output=ROOT/'outputs/observation_foundation_v1'
    write_jsonl(output/'synthetic_observations.jsonl',records)
    write_summary(output/'synthetic_summary.json',summarize_observations(records))
    write_json(output/'synthetic_run.json',dict(schema='lightmatch.observation.v1',records=len(records),
        real_image_decodes=0,optimizer_steps=0,formal_training=False,
        resource_eight_instances_loaded=False,observation_mode='detail',
        detail_limits=[r['candidate']['detail_limit'] if r.get('candidate') else 0 for r in records]))
    print(json.dumps(dict(records=len(records),real_image_decodes=0,optimizer_steps=0),indent=2))
