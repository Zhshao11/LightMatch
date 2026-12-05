import sys,copy,json,tempfile,random,unittest
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts')]
import numpy as np,torch,cv2
from unittest.mock import patch
from common import setup,synthetic
from train import optimizer_for
from lightmatch.data.inputs import split_support_masks,prediction_inputs,supervision_masks,MASK_POLICY
from lightmatch.data.protocol import module_resource_manifest
from lightmatch.data.osdataset import OSData,online_affine
from lightmatch.geometry import grid
from lightmatch.identity import run_identity,state_hash,save_checkpoint,load_checkpoint,canonical
from lightmatch.losses.sampling import training_auxiliary_ids,spatial_coverage,cell_ids
from lightmatch.losses.supervision import direction_labels,training_loss
from lightmatch.losses.diagnostics import local_window_report
from lightmatch.models.matcher import LightMatch
from lightmatch.training import train_presentations

IDENTITY=dict(seed=20261204,pair_id='synthetic/sample',presentation_token=17)


def assert_nested_equal(test,left,right):
    if isinstance(left,torch.Tensor):test.assertTrue(torch.equal(left,right))
    elif isinstance(left,np.ndarray):np.testing.assert_array_equal(left,right)
    elif isinstance(left,dict):
        test.assertEqual(set(left),set(right))
        for key in left:assert_nested_equal(test,left[key],right[key])
    elif isinstance(left,(list,tuple)):
        test.assertEqual(len(left),len(right))
        for a,b in zip(left,right):assert_nested_equal(test,a,b)
    else:test.assertEqual(left,right)


class SyntheticStream:
    """Four presentations filtered from the same complete 8044-parent schedule.

    Loading consumes all three global RNGs, as well as the stateless affine seed,
    so a checkpoint that omits an RNG or mis-restores the parent cursor will fail.
    """
    presentations=OSData.presentations
    def __init__(self):
        self.parent=[dict(pair_id='synthetic/replay/'+str(i)) for i in range(8044)]
        self.roles={'module_train':[self.parent[i] for i in (1,18,101,900)]}
        self.trace=[]
    def load(self,role,row,*,token):
        marker=(random.random(),float(np.random.rand()))
        image=(torch.rand(64,64)*200+marker[0]*20+marker[1]*10).byte().numpy()
        matrix=online_affine(row['pair_id'],token)
        target=cv2.warpAffine(image,matrix,(64,64),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT,borderValue=0)
        self.trace.append(dict(pair_id=row['pair_id'],token=token,affine=matrix.tolist(),rng_markers=marker,
                               image_digest=canonical(image.tolist())))
        return dict(image0=torch.from_numpy(image.copy())[None,None].float()/255,
                    image1=torch.from_numpy(target)[None,None].float()/255,
                    **split_support_masks(matrix,height=64,width=64),pair_id=row['pair_id'],
                    reference=torch.tensor(np.vstack([matrix,[0,0,1]]),dtype=torch.float32))


class PretrainingReview(unittest.TestCase):
    def setUp(self):self.cfg=setup()
    def test_a_sampler_unique_stratified_legal_reproducible(self):
        xy=grid((32,32),8,'cpu');positive=torch.zeros(1024,8,dtype=torch.bool);positive[:,:3]=True
        labels=dict(positive=positive)
        kwargs=dict(source_xy=xy,input_hw=(256,256),identity=IDENTITY)
        a=training_auxiliary_ids(labels,16,**kwargs);b=training_auxiliary_ids(labels,16,**kwargs)
        self.assertTrue(torch.equal(a,b));self.assertEqual(len(torch.unique(a[:,0])),16)
        self.assertEqual(len(torch.unique(cell_ids(xy[a[:,0]],(256,256)))),16)
        self.assertTrue(positive[a[:,0],a[:,1]].all())
        coverage=spatial_coverage(xy[a[:,0]],(256,256));self.assertEqual(coverage['duplicate_source_ratio'],0);self.assertEqual(coverage['full_image_cell_coverage'],1.)
        changed=training_auxiliary_ids(labels,16,source_xy=xy,input_hw=(256,256),identity={**IDENTITY,'presentation_token':18})
        self.assertFalse(torch.equal(a,changed))
        # Dense-source positive degree must not buy it extra source slots.
        positive[0,:]=True
        c=training_auxiliary_ids(labels,2048,source_xy=xy,input_hw=(256,256),identity=IDENTITY)
        self.assertEqual(len(c),1024);self.assertEqual(int((c[:,0]==0).sum()),1)
    def test_b_sampler_sparse_empty_and_no_global_rng_consumption(self):
        xy=grid((4,4),8,'cpu');positive=torch.zeros(16,4,dtype=torch.bool);positive[[0,15],2]=True
        rng=(random.getstate(),np.random.get_state(),torch.get_rng_state().clone())
        ids=training_auxiliary_ids(dict(positive=positive),16,source_xy=xy,input_hw=(32,32),identity=IDENTITY)
        self.assertEqual(len(ids),2);self.assertEqual(len(torch.unique(ids[:,0])),2)
        assert_nested_equal(self,rng,(random.getstate(),np.random.get_state(),torch.get_rng_state()))
        empty=training_auxiliary_ids(dict(positive=positive&False),16,source_xy=xy,input_hw=(32,32),identity=IDENTITY)
        self.assertEqual(tuple(empty.shape),(0,2))
        with self.assertRaises(ValueError):training_auxiliary_ids(dict(positive=positive),16,source_xy=xy,input_hw=(32,32),identity={})
    def test_c_reference_support_is_not_shared_with_prediction(self):
        a=split_support_masks([[1.,0,0],[0,1,0]],height=64,width=64)
        b=split_support_masks([[1.,0,12],[0,1,4]],height=64,width=64)
        for side in (0,1):self.assertTrue(torch.equal(a[f'image_valid_mask{side}'],b[f'image_valid_mask{side}']))
        self.assertFalse(torch.equal(a['evaluation_support_mask1'],b['evaluation_support_mask1']))
        self.assertNotEqual(b['image_valid_mask1'].data_ptr(),b['supervision_support_mask1'].data_ptr())
        self.assertNotEqual(b['supervision_support_mask1'].data_ptr(),b['evaluation_support_mask1'].data_ptr())
    def test_d_counterfactual_labels_do_not_affect_input_or_prediction(self):
        model=LightMatch(self.cfg).eval();data,matrix=synthetic()
        sample={**data,**split_support_masks(matrix[:2].numpy(),height=64,width=64),'reference':matrix}
        before=prediction_inputs(sample)
        with torch.inference_mode():a=model(**before)
        sample['reference']=torch.tensor([[1.,0,20],[0,1,20],[0,0,1.]])
        for use in ('supervision','evaluation'):
            for side in (0,1):sample[f'{use}_support_mask{side}'].zero_()
        after=prediction_inputs(sample)
        for key in before:self.assertTrue(torch.equal(before[key],after[key]))
        with torch.inference_mode():b=model(**after)
        for key in ('source_xy','target_xy','confidence','valid','coarse_ids'):self.assertTrue(torch.equal(a[key],b[key]))
        with self.assertRaises(TypeError):model(**after,supervision_support_mask1=sample['supervision_support_mask1'])
        with self.assertRaises(TypeError):model(**after,mask1=sample['evaluation_support_mask1'])
    def test_e_path_logs_are_separate_and_do_not_replace_native_ids(self):
        model=LightMatch(self.cfg).eval();data,matrix=synthetic();output=model(**data)
        original_ids=output['coarse_ids'].clone();masks=(data['image_valid_mask0'],data['image_valid_mask1'])
        loss,detail=training_loss(model,output,matrix,sampling_identity=IDENTITY,supervision_support_masks=masks)
        self.assertTrue(torch.equal(output['coarse_ids'],original_ids))
        for path in ('native_path','auxiliary_path'):
            self.assertIn('loss',detail[path]);self.assertIn('effective_supervision_ratio',detail[path]);self.assertIn('spatial',detail[path])
        self.assertEqual(detail['auxiliary_path']['spatial']['duplicate_source_ratio'],0)
        self.assertIn('positive_targets_per_source_histogram',detail['coarse_labels'])
    def test_f_local_uniform_and_two_mode_expectation_can_be_wrong(self):
        positions=grid((9,9),2,'cpu').reshape(1,81,2)+8
        matrix=torch.tensor([[1.,0,-8],[0,1,0],[0,0,1.]])
        mask=torch.ones(1,32,32,dtype=torch.bool)
        for uniform in (True,False):
            p=torch.ones(1,81)/81 if uniform else torch.zeros(1,81)
            if not uniform:p[0,36]=.5;p[0,44]=.5
            fine=dict(source_input=torch.tensor([[16.,16.]]),target_input=(p[...,None]*positions).sum(1),local_positions=positions,local_probability=p,local_allowed=torch.ones(1,81,dtype=torch.bool),local_score=p.max(-1).values,valid=torch.ones(1,dtype=torch.bool))
            result=local_window_report(fine,matrix,(mask,mask),(32,32))
            self.assertAlmostEqual(result['per_window'][0]['nominal_error_px'],8.,places=4)
            self.assertTrue(result['per_window'][0]['output_valid'])
            self.assertEqual(result['near_uniform_count'],int(uniform))
            self.assertEqual(result['separated_two_peak_count'],int(not uniform))
    def test_g_window_outside_is_logged_not_mislabeled_as_rejected(self):
        model=LightMatch(self.cfg).eval();data,matrix=synthetic();f0=model.backbone(data['image0'],data['image_valid_mask0'],'optical');f1=model.backbone(data['image1'],data['image_valid_mask1'],'sar')
        fine=model.fine(f0['fine'],f1['fine'],torch.tensor([[16.,16.]]),torch.tensor([[16.,16.]]),data['image_valid_mask0'],data['image_valid_mask1'])
        matrix[0,2]=24
        report=local_window_report(fine,matrix,(data['image_valid_mask0'],data['image_valid_mask1']),(64,64))
        self.assertEqual(report['targets_outside'],1);self.assertEqual(report['effective_supervised'],0)
        self.assertEqual(report['valid_outputs_with_target_outside'],1)
    def test_h_resource_eight_metadata_identity_only(self):
        resource=module_resource_manifest(ROOT)
        expected=json.loads((ROOT/'protocols/module_v3.json').read_text())['resource_measurement']
        self.assertEqual(resource['pair_ids'],expected['pair_ids']);self.assertEqual(resource['profile_id'],'module_train_partition_quick8_v3')
        self.assertEqual(resource['images_decoded'],0);self.assertFalse(resource['execution_enabled'])
        self.assertEqual((resource['rounds'],resource['warmup'],resource['repeats']),(1,1,3))
    def test_i_save_rejects_partial_accumulation_or_pending_gradients(self):
        model=LightMatch(self.cfg);optimizer,scheduler=optimizer_for(model,self.cfg)
        identity=run_identity(ROOT,self.cfg,model,'synthetic_checkpoint_guard')
        with tempfile.TemporaryDirectory() as temp:
            path=Path(temp)/'state.pt'
            with self.assertRaises(ValueError):save_checkpoint(path,model,optimizer,scheduler,identity,dict(accumulation=1))
            next(model.parameters()).grad=torch.zeros_like(next(model.parameters()))
            with self.assertRaises(ValueError):save_checkpoint(path,model,optimizer,scheduler,identity,dict(accumulation=0))
            optimizer.zero_grad(set_to_none=True)
            with patch('torch.cuda.get_rng_state',side_effect=AssertionError('CPU save touched CUDA RNG')):
                save_checkpoint(path,model,optimizer,scheduler,identity,dict(accumulation=0))
            state=torch.load(path,weights_only=False);state['cursor']['accumulation']=1;torch.save(state,path)
            with self.assertRaises(ValueError):load_checkpoint(path,model,optimizer,scheduler,identity)
    def test_j_full_model_accumulated_resume_is_bitwise_equal(self):
        # EXACTLY four optimizer.step calls in total: uninterrupted two, saved one,
        # restored one. Together with the existing gradient test: five this round.
        self.cfg['optimizer']['effective_batch']=2
        def fresh():
            setup();model=LightMatch(self.cfg);opt,sched=optimizer_for(model,self.cfg)
            return model,opt,sched
        def cursor():return dict(epoch=0,parent_cursor=0,presentations=0,accumulation=0,updates=0)
        baseline,opt0,sched0=fresh();stream0=SyntheticStream();cursor0=cursor()
        records0=train_presentations(baseline,opt0,sched0,stream0,0,cursor0,effective_batch=2,seed=self.cfg['seed'])
        rng0=(random.getstate(),np.random.get_state(),torch.get_rng_state().clone())
        interrupted,opt1,sched1=fresh();stream1=SyntheticStream();cursor1=cursor()
        records1=train_presentations(interrupted,opt1,sched1,stream1,0,cursor1,effective_batch=2,seed=self.cfg['seed'],on_boundary=lambda _:True)
        identity=run_identity(ROOT,self.cfg,interrupted,'synthetic_complete8044_filter_four')
        with tempfile.TemporaryDirectory() as temp:
            path=Path(temp)/'state.pt';save_checkpoint(path,interrupted,opt1,sched1,identity,cursor1)
            resumed,opt2,sched2=fresh()
            expected=run_identity(ROOT,self.cfg,resumed,'synthetic_complete8044_filter_four')
            restored=load_checkpoint(path,resumed,opt2,sched2,expected)
            stream2=SyntheticStream()
            records2=train_presentations(resumed,opt2,sched2,stream2,0,restored,effective_batch=2,seed=self.cfg['seed'])
        assert_nested_equal(self,baseline.state_dict(),resumed.state_dict())
        assert_nested_equal(self,opt0.state_dict(),opt2.state_dict())
        assert_nested_equal(self,sched0.state_dict(),sched2.state_dict())
        assert_nested_equal(self,cursor0,restored)
        assert_nested_equal(self,stream0.trace,stream1.trace+stream2.trace)
        assert_nested_equal(self,records0,records1+records2)
        assert_nested_equal(self,rng0,(random.getstate(),np.random.get_state(),torch.get_rng_state()))
        for stage in (1,2):
            self.assertIs(resumed.backbone.optical[stage].rbr_dense.conv.weight,resumed.backbone.sar[stage].rbr_dense.conv.weight)
        evidence=dict(model_state_sha256=state_hash(resumed),optimizer_equal=True,scheduler_equal=True,
                      model_bitwise_equal=True,cursor_equal=True,global_rng_equal=True,
                      sample_order_affines_images_and_auxiliary_ids_equal=True,sharing_preserved=True,
                      baseline_updates=2,replayed_updates=2,effective_batch=2,
                      presentation_trace=stream0.trace,
                      auxiliary_ids=[r['training_only_ids'] for r in records0])
        (ROOT/'outputs/pretrain_review_v1/resume_equivalence.json').write_text(json.dumps(evidence,indent=2))

if __name__=='__main__':unittest.main(verbosity=2)
