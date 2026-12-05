"""Metadata and fixed synthetic diagnostics only; no real image decoding/updates."""
from common import *
from lightmatch.data.protocol import module_resource_manifest
from lightmatch.data.inputs import split_support_masks,prediction_inputs,supervision_masks,MASK_POLICY
from lightmatch.models.matcher import LightMatch
from lightmatch.losses.supervision import training_loss,direction_labels
from lightmatch.losses.sampling import spatial_coverage,training_auxiliary_ids
from lightmatch.geometry import grid
from lightmatch.identity import run_identity

if __name__=='__main__':
    cfg=setup();model=LightMatch(cfg).eval();resource=module_resource_manifest(ROOT)
    matrices={'identity':np.eye(2,3),
              'half_coarse_translation':np.array([[1.,0,4],[0,1,4]]),
              'known_affine':np.array([[1.,.04,5],[-.03,.98,8]])}
    records=[]
    for index,(name,matrix) in enumerate(matrices.items()):
        image=np.random.default_rng(cfg['seed']+index).integers(0,256,(256,256),dtype=np.uint8)
        target=cv2.warpAffine(image,matrix,(256,256),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT,borderValue=0)
        sample=dict(image0=torch.from_numpy(image)[None,None].float()/255,
                    image1=torch.from_numpy(target)[None,None].float()/255,
                    **split_support_masks(matrix),reference=torch.tensor(np.vstack([matrix,[0,0,1]]),dtype=torch.float32))
        presentation=dict(seed=cfg['seed'],pair_id='synthetic/audit/'+name,presentation_token=index)
        with torch.no_grad():
            output=model(**prediction_inputs(sample))
            loss,detail=training_loss(model,output,sample['reference'],sampling_identity=presentation,
                                      supervision_support_masks=supervision_masks(sample))
        f0,f1=output['features']
        labels=direction_labels(f0['coarse_xy'],f1['coarse_xy'],*supervision_masks(sample),sample['reference'],cfg['supervision'])
        old=torch.nonzero(labels['positive'])[:cfg['supervision']['training_auxiliary_budget']]
        eligible=f0['coarse_xy'][labels['positive'].any(-1)]
        records.append(dict(case=name,matrix=matrix.tolist(),loss=float(loss),
                            source_grid_xy=f0['coarse_xy'].tolist(),
                            positive_targets_per_source=labels['positive'].sum(-1).tolist(),
                            legacy_sampling_spatial=spatial_coverage(f0['coarse_xy'][old[:,0]],(256,256),eligible_xy=eligible),
                            **detail))
    # This deliberately constructed counterexample is independent of random model output.
    positions=grid((9,9),2,'cpu').reshape(1,81,2)+8
    source=torch.tensor([[16.,16.]])
    counterexamples=[]
    for name,probability in [('uniform',torch.ones(1,81)/81),('two_separated_peaks',torch.zeros(1,81))]:
        if name=='two_separated_peaks':probability[0,4*9]=.5;probability[0,4*9+8]=.5
        fine=dict(source_input=source,target_input=(probability[...,None]*positions).sum(1),
                  local_positions=positions,local_probability=probability,
                  local_allowed=torch.ones(1,81,dtype=torch.bool),local_score=probability.max(-1).values,
                  valid=torch.ones(1,dtype=torch.bool))
        # Reference target is left endpoint (8,16); expectation is center (16,16).
        matrix=torch.tensor([[1.,0,-8],[0,1,0],[0,0,1.]])
        from lightmatch.losses.diagnostics import local_window_report
        counterexamples.append(dict(case=name,expected_xy=fine['target_input'].tolist(),
            diagnostic=local_window_report(fine,matrix,(torch.ones(1,32,32,dtype=torch.bool),)*2,(32,32))))
    result=dict(identity=run_identity(ROOT,cfg,model,dict(kind='fixed_synthetic_geometry_audit',cases=list(matrices))),
                mask_policy=MASK_POLICY,resource_manifest=resource,cases=records,
                controlled_expectation_counterexamples=counterexamples,
                real_image_decodes=0,optimizer_steps=0,threshold_search=False)
    write_json(ROOT/'outputs/pretrain_review_v1/geometry_audit.json',result)
    print(json.dumps(dict(cases=len(records),resource_ids=resource['pair_ids'],optimizer_steps=0),indent=2))
