import copy,json,random,sys,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts')]
import numpy as np,torch
from common import setup,synthetic
from lightmatch.geometry import Frame,grid
from lightmatch.identity import state_hash
from lightmatch.models.matcher import LightMatch
from lightmatch.observation import (ObservationRequest,ErrorPool,FrozenWindows,build_observation,nominal_labels,
    coarse_ranking_report,candidate_report,local_report,actual_sampling_support,fixed_window_diagnostic,
    attach_geometry,summarize_observations,write_jsonl,stats)


def same(test,a,b):
    if isinstance(a,torch.Tensor):test.assertTrue(torch.equal(a,b))
    elif isinstance(a,np.ndarray):np.testing.assert_array_equal(a,b)
    elif isinstance(a,dict):
        test.assertEqual(set(a),set(b))
        for k in a:same(test,a[k],b[k])
    elif isinstance(a,(tuple,list)):
        test.assertEqual(len(a),len(b))
        for x,y in zip(a,b):same(test,x,y)
    else:test.assertEqual(a,b)


def fixture(source_ids=(0,1,2),centers=None):
    # Three fixed source positions, identity labels and 3x3 windows at step2.
    xy=torch.tensor([[8.,8],[24.,8],[40.,8]])
    ids=torch.tensor([[s,s] for s in source_ids],dtype=torch.long).reshape(-1,2)
    n=len(ids);src=xy[ids[:,0]]
    center=src if centers is None else torch.tensor(centers,dtype=torch.float32).reshape(-1,2)
    positions=grid((3,3),2,'cpu')[None]+center[:,None]-2
    allowed=torch.ones(n,9,dtype=torch.bool);p=torch.ones(n,9)/9
    valid=torch.ones(n,dtype=torch.bool)
    mask=torch.ones(1,64,64,dtype=torch.bool)
    features=dict(coarse_xy=xy,coarse_valid=torch.ones(3,dtype=torch.bool),mask=mask,metadata=dict(input_hw=(64,64)))
    fine=dict(source_input=src,target_input=center.clone(),local_positions=positions,local_allowed=allowed,
              local_probability=p,local_score=p.max(-1).values if n else torch.empty(0),valid=valid)
    return dict(features=(features,features),fine=fine,coarse_ids=ids,valid=valid,
                coarse=dict(confidence=torch.ones(3,3)),source_xy=src,target_xy=center.clone(),
                confidence=torch.ones(n),status='ok' if n else 'no_valid_matches'),torch.eye(3),(mask,mask),torch.eye(3,dtype=torch.bool)


class ObservationInterface(unittest.TestCase):
    def setUp(self):self.cfg=setup();self.data,self.matrix=synthetic(size=64)
    def test_01_off_has_base_keys_no_capture_and_no_diagnostic_execution(self):
        model=LightMatch(self.cfg).eval();before=state_hash(model)
        rng=(random.getstate(),np.random.get_state(),torch.get_rng_state().clone())
        with patch('lightmatch.observation.coarse_ranking_report',side_effect=AssertionError('diagnostic executed')):
            with torch.inference_mode():
                plain=model(**self.data);off=model(**self.data,observation=ObservationRequest(mode='off'))
        self.assertEqual(set(plain),set(off));self.assertNotIn('observation_capture',off)
        for k in ('source_xy','target_xy','confidence','valid','coarse_ids'):same(self,plain[k],off[k])
        self.assertEqual(before,state_hash(model));same(self,rng,(random.getstate(),np.random.get_state(),torch.get_rng_state()))
    def test_02_capture_same_forward_one_backbone_per_side_no_bn_or_rng_change(self):
        model=LightMatch(self.cfg).eval();calls=[]
        hook=model.backbone.register_forward_hook(lambda *args:calls.append(1))
        rng=(random.getstate(),np.random.get_state(),torch.get_rng_state().clone());before=state_hash(model)
        with torch.inference_mode():plain=model(**self.data);capture=model(**self.data,observation=ObservationRequest())
        hook.remove();self.assertEqual(len(calls),4)
        for key in ('source_xy','target_xy','confidence','valid','coarse_ids'):same(self,plain[key],capture[key])
        for v in capture['observation_capture'].values():
            if isinstance(v,torch.Tensor):self.assertFalse(v.requires_grad);self.assertIsNone(v.grad_fn)
        self.assertEqual(before,state_hash(model));same(self,rng,(random.getstate(),np.random.get_state(),torch.get_rng_state()))
    def test_03_cpu_training_loss_gradient_update_optimizer_exact(self):
        from train import optimizer_for
        from lightmatch.losses.supervision import training_loss
        a=LightMatch(self.cfg).train();b=copy.deepcopy(a)
        opta,_=optimizer_for(a,self.cfg);optb,_=optimizer_for(b,self.cfg)
        identity=dict(seed=self.cfg['seed'],pair_id='synthetic/parity',presentation_token=0)
        rng=(random.getstate(),np.random.get_state(),torch.get_rng_state().clone())
        oa=a(**self.data);ob=b(**self.data,observation=ObservationRequest())
        masks=(self.data['image_valid_mask0'],self.data['image_valid_mask1'])
        la,da=training_loss(a,oa,self.matrix,sampling_identity=identity,supervision_support_masks=masks)
        lb,db=training_loss(b,ob,self.matrix,sampling_identity=identity,supervision_support_masks=masks)
        pool=ErrorPool();labels=nominal_labels(ob,self.matrix,masks,self.cfg['supervision'])
        record=build_observation(ob,ObservationRequest(),source_positive=labels['positive'],labels=labels,reference=self.matrix,
            supervision_masks=masks,sample_id='synthetic/parity',error_pool=pool,training_detail=db)
        self.assertEqual(record['mode'],'scalar');self.assertNotIn('per_window',record['local'])
        for part in (record['candidate'],record['local']):self.assertEqual(part['detail']['rows'],[])
        self.assertEqual(record['training_paths']['auxiliary']['path'],'auxiliary')
        same(self,la,lb);same(self,da,db);la.backward();lb.backward()
        for (name,pa),(nameb,pb) in zip(a.named_parameters(),b.named_parameters()):
            self.assertEqual(name,nameb)
            if pa.grad is None:self.assertIsNone(pb.grad)
            else:same(self,pa.grad,pb.grad)
        opta.step();optb.step()
        same(self,a.state_dict(),b.state_dict());same(self,opta.state_dict(),optb.state_dict())
        same(self,rng,(random.getstate(),np.random.get_state(),torch.get_rng_state()))
    def test_04_rank_unique_multi_ties_unknown_unmatchable_and_small_target_set(self):
        left=torch.tensor([[1.,0],[1.,0],[0.,1],[0.,1],[0.,1]])
        right=torch.tensor([[1.,0],[1.,0],[0.,1]])
        cap=dict(coarse_before0=left,coarse_before1=right,coarse_after0=left,coarse_after1=right,
                 source_valid0=torch.ones(5,dtype=torch.bool),source_valid1=torch.ones(3,dtype=torch.bool))
        positive=torch.tensor([[False,True,False],[True,True,False],[False,False,False],[False,False,False],[False,False,False]])
        labels=dict(known_source=torch.tensor([True,True,False,True,True]),covisible=torch.tensor([True,True,True,False,True]))
        report=coarse_ranking_report(cap,positive,labels=labels,detail_limit=1,block_rows=1)
        p=report['before'];self.assertEqual((p['denominator'],p['rank1_numerator'],p['topk_numerator'],p['top_k']),(2,1,2,3))
        self.assertEqual(p['rank_histogram'],{'1':1,'2':1});self.assertTrue(p['detail']['truncated'])
        self.assertEqual((report['unknown_source_count'],report['unmatchable_source_count'],report['visible_without_positive_source_count']),(1,1,1))
        empty=coarse_ranking_report(cap,positive&False,labels=labels)
        self.assertIsNone(empty['before']['rank1_ratio'])
    def test_05_actual_grid_hole_boundary_subpixel_and_outside(self):
        pos=grid((3,3),2,'cpu')[None].repeat(4,1,1);allowed=torch.ones(4,9,dtype=torch.bool)
        truth=torch.tensor([[0.,0],[1.,1],[4.,4],[4.01,4]])
        allowed[0,1]=False;allowed[1,4]=False
        result=actual_sampling_support(pos,allowed,truth)
        self.assertEqual(result['inside_bounds'].tolist(),[True,True,True,False])
        self.assertEqual(result['sampleable'].tolist(),[True,False,True,False])
    def test_06_candidate_dedup_no_candidate_outside_and_invalid_support(self):
        o,m,masks,positive=fixture(source_ids=(0,0,1),centers=((8,8),(8,8),(60,60)))
        r=candidate_report(o,positive,m,masks,detail_limit=1)
        self.assertEqual((r['candidate_count'],r['unique_source_count']),(3,2))
        self.assertEqual((r['effective_coverage_numerator'],r['effective_coverage_denominator']),(1,3))
        self.assertEqual(r['condition_window_inside_count'],2)
        self.assertEqual((r['no_candidate_eligible_source_count'],r['candidate_without_legal_target_source_count']),(1,1))
        masks[1][:,8,8]=False
        invalid=candidate_report(o,positive,m,masks)
        self.assertEqual(invalid['window_inside_but_supervision_invalid_count'],2)
        self.assertEqual(invalid['effective_coverage_numerator'],0)
        o,m,masks,positive=fixture(source_ids=())
        empty=candidate_report(o,positive,m,masks)
        self.assertEqual(empty['effective_coverage_denominator'],3);self.assertIsNone(empty['condition_window_inside_ratio'])
    def test_07_easy_window_counterexample_conditional_improves_coverage_drops(self):
        full,m,masks,pos=fixture(centers=((8,8),(24,8),(60,60)))
        easy,_,_,_=fixture(source_ids=(0,))
        a=candidate_report(full,pos,m,masks);b=candidate_report(easy,pos,m,masks)
        self.assertGreater(b['condition_window_inside_ratio'],a['condition_window_inside_ratio'])
        self.assertLess(b['effective_coverage_ratio'],a['effective_coverage_ratio'])
    def test_08_local_zero_nonfinite_unsupported_and_coordinate_restore(self):
        o,m,masks,pos=fixture();o['fine']['target_input'][0]=torch.tensor([float('nan'),8])
        o['fine']['valid'][0]=False;o['valid'][0]=False
        o['fine']['local_allowed'][1]=False
        o['fine']['target_input'][2]+=torch.tensor([2.,0])
        o['observation_capture']=dict(target_input_to_original=torch.tensor([[2.,0,0],[0,2,0],[0,0,1.]]))
        report=local_report(o,m,masks,pos)
        self.assertEqual(report['nonfinite_prediction_count'],1)
        self.assertEqual(report['failure_counts']['no_valid_support'],1)
        self.assertEqual(report['supervised_error_px']['count'],1)
        self.assertEqual(report['supervised_error_px']['sum'],4.)
        o,m,masks,pos=fixture(source_ids=())
        empty=local_report(o,m,masks,pos)
        self.assertIsNone(empty['supervised_error_px']['median'])
    def test_09_fixed_frozen_list_replay_identity_bounds_empty_and_state(self):
        model=LightMatch(self.cfg).eval()
        with torch.inference_mode():output=model(**self.data)
        windows=FrozenWindows('synthetic/fixed',('w0','w1','w2'),(9,18,27),((8.,8.),(16.,16.),(24.,24.)),((8.,8.),(16.,16.),(24.,24.)))
        before=state_hash(model);cache=model.fine.last_enhanced_shape
        a=fixed_window_diagnostic(model,output['features'],windows,(self.data['image_valid_mask0'],self.data['image_valid_mask1']),detail_limit=2)
        b=fixed_window_diagnostic(model,output['features'],windows,(self.data['image_valid_mask0'],self.data['image_valid_mask1']),detail_limit=2)
        same(self,a,b);self.assertEqual(a['window_manifest_sha256'],windows.identity)
        self.assertEqual(a['detail']['actual_count'],2);self.assertTrue(a['detail']['truncated'])
        self.assertEqual(before,state_hash(model));self.assertEqual(cache,model.fine.last_enhanced_shape)
        empty=FrozenWindows('synthetic/fixed-empty',(),(),(),())
        r=fixed_window_diagnostic(model,output['features'],empty,(self.data['image_valid_mask0'],self.data['image_valid_mask1']))
        self.assertEqual(r['window_count'],0)
    def test_10_pooling_ratios_quantiles_missing_and_standard_json(self):
        a,_,_,_=fixture();b,_,_,_=fixture(source_ids=())
        records=[dict(sample_id='a',output_status='ok',candidate=dict(effective_coverage_numerator=1,effective_coverage_denominator=2,condition_window_inside_count=1,candidate_count=2)),
                 dict(sample_id='b',output_status='all_invalid',candidate=dict(effective_coverage_numerator=0,effective_coverage_denominator=1,condition_window_inside_count=0,candidate_count=1))]
        for r in records:r['local']={}
        pool=ErrorPool();pool.add('a',[1.,9.]);pool.add('b',[2.])
        s=summarize_observations(records,error_pool=pool)
        self.assertEqual(s['candidate_coverage']['ratio'],1/3)
        self.assertEqual(s['native_supervised_errors']['median'],2.)
        self.assertAlmostEqual(s['native_supervised_errors']['p90'],7.6)
        with tempfile.TemporaryDirectory() as temp:
            p=Path(temp)/'rows.jsonl';write_jsonl(p,records);self.assertEqual(len(p.read_text().splitlines()),2)
            with self.assertRaises(ValueError):write_jsonl(p,[dict(bad=float('inf'))])
        with self.assertRaises(ValueError):summarize_observations([records[0],records[0]])
        self.assertEqual(summarize_observations(records)['native_supervised_errors']['status'],'exact_error_pool_not_supplied')
    def test_11_external_labels_change_observation_only_and_details_allowlist(self):
        model=LightMatch(self.cfg).eval();req=ObservationRequest(mode='detail',detail_limit=2,detail_sample_ids=('s',))
        with torch.inference_mode():o=model(**self.data,observation=req)
        before=state_hash(model);xy=o['source_xy'].clone();masks=(self.data['image_valid_mask0'],self.data['image_valid_mask1'])
        labels=nominal_labels(o,self.matrix,masks,self.cfg['supervision'])
        a=build_observation(o,req,source_positive=labels['positive'],labels=labels,reference=self.matrix,supervision_masks=masks,sample_id='s')
        b=build_observation(o,req,source_positive=labels['positive']&False,labels=labels,reference=self.matrix,supervision_masks=masks,sample_id='s')
        self.assertNotEqual(a['coarse_ranking']['before']['denominator'],b['coarse_ranking']['before']['denominator'])
        self.assertEqual(before,state_hash(model));same(self,xy,o['source_xy'])
        with self.assertRaises(ValueError):build_observation(o,req,source_positive=labels['positive'],sample_id='not_allowed')
        with self.assertRaises(TypeError):model(**self.data,reference=self.matrix)
        with self.assertRaises(TypeError):model(**self.data,evaluation_support_mask0=masks[0])
    def test_12_selective_capture_does_not_save_ranking_features(self):
        model=LightMatch(self.cfg).eval();req=ObservationRequest(items=('workload',))
        with torch.no_grad():o=model(**self.data,observation=req)
        self.assertNotIn('coarse_before0',o['observation_capture'])
        r=build_observation(o,req,source_positive=None,sample_id='work')
        self.assertIsNone(r['coarse_ranking']);self.assertEqual(r['workload']['native']['local_window_hw'],[9,9])
    def test_13_geometry_hand_calculation_empty_insufficient_and_invalid_reference(self):
        record=dict(sample_id='hand');p=torch.tensor([[x,y] for y in (20.,80.,160.) for x in (20.,70.,120.,200.)])
        output=dict(source_xy=p,target_xy=p+torch.tensor([2.,3]),confidence=torch.ones(len(p)),valid=torch.ones(len(p),dtype=torch.bool))
        ref=np.array([[1.,0,2],[0,1,3]])
        r=attach_geometry(record,pair_id='hand',predictions=output,reference=ref)
        self.assertTrue(r['geometry']['geometry_solved']);self.assertTrue(r['geometry']['registration_success'])
        self.assertEqual(r['geometry']['NCM'],12);self.assertLess(r['geometry']['rmse_px'],1e-6)
        for count,status in ((0,'empty_matches'),(2,'insufficient_matches')):
            small={k:v[:count] for k,v in output.items()}
            r=attach_geometry(record,pair_id='hand',predictions=small,reference=ref)
            self.assertEqual(r['geometry']['filter_status'],status);self.assertFalse(r['geometry']['geometry_solved'])
        r=attach_geometry(record,pair_id='hand',predictions=output,reference=np.zeros((2,3)))
        self.assertEqual(r['geometry']['metric_status'],'invalid_evaluation_reference_or_input');self.assertIsNone(r['geometry']['registration_success'])

    def test_14_off_path_matches_reviewed_base_code_and_has_zero_new_parameters(self):
        import subprocess,types
        model=LightMatch(self.cfg).eval()
        def base_module(path,name):
            source=subprocess.check_output(['git','show','1a23933712b10269740caf41085140526b216261:'+path],cwd=ROOT,text=True)
            module=types.ModuleType(name);module.__package__=name.rpartition('.')[0]
            exec(compile(source,path,'exec'),module.__dict__)
            return module
        base_matcher=base_module('src/lightmatch/models/matcher.py','lightmatch.models._reviewed_matcher')
        base_context=base_module('src/lightmatch/models/context/simple.py','lightmatch.models.context._reviewed_context')
        base=base_matcher.LightMatch(self.cfg).eval()
        base.context=base_context.CrossContext(self.cfg['backbone']['channels'][-1],**self.cfg['context']).eval()
        base.load_state_dict(model.state_dict())
        self.assertEqual(sum(p.numel() for p in base.parameters()),sum(p.numel() for p in model.parameters()))
        with torch.inference_mode():a=base(**self.data);b=model(**self.data)
        self.assertEqual(set(a),set(b))
        for key in ('source_xy','target_xy','confidence','valid','coarse_ids'):same(self,a[key],b[key])
        same(self,base.state_dict(),model.state_dict())

if __name__=='__main__':unittest.main(verbosity=2)
