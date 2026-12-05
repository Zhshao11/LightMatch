import sys,json,copy,tempfile,unittest,inspect
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts')]
import numpy as np,torch
from common import setup,synthetic
from lightmatch.models.matcher import LightMatch
from lightmatch.geometry import Frame,transform,grid,supported,sample_map
from lightmatch.losses.supervision import training_loss,direction_labels,fine_loss
from lightmatch.models.coarse.global_match import select_candidates
from lightmatch.models.semantic.contract import SemanticPacket
from lightmatch.identity import load_config,canonical,run_identity,save_checkpoint,load_checkpoint,state_hash
from lightmatch.data.protocol import audit
from lightmatch.data.osdataset import OSData,online_affine
from lightmatch.evaluation import registration_metrics as core
from lightmatch.evaluation.adapter import evaluate
from lightmatch.models.backbone.repvgg import RepVGGBlock

class Foundation(unittest.TestCase):
    def setUp(self):self.cfg=setup();self.model=LightMatch(self.cfg).eval()
    def test_01_roundtrip_state_and_no_teacher(self):
        data,_=synthetic()
        with torch.inference_mode():before=self.model(**data)
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'model.pt';torch.save(self.model.state_dict(),p)
            other=LightMatch(self.cfg).eval();other.load_state_dict(torch.load(p,weights_only=True))
            with torch.inference_mode():after=other(**data)
        torch.testing.assert_close(before['target_xy'],after['target_xy'])
        self.assertFalse(any('teacher' in n or 'semantic' in n for n,_ in self.model.named_parameters()))
    def test_02_unequal_padding_partial_all_invalid(self):
        a=torch.rand(1,1,33,49);b=torch.rand(1,1,48,40)
        m0=torch.ones(1,33,49,dtype=torch.bool);m0[:,:,40:]=False
        m1=torch.ones(1,48,40,dtype=torch.bool);m1[:,10:15,4:9]=False
        with torch.inference_mode():
            o=self.model(a,b,image_valid_mask0=m0,image_valid_mask1=m1)
            empty=self.model(a,b,image_valid_mask0=torch.zeros_like(m0),image_valid_mask1=m1)
        self.assertEqual(empty['status'],'all_invalid');self.assertEqual(len(empty['source_xy']),0)
        self.assertTrue(torch.isfinite(empty['coarse']['confidence']).all())
        for f in o['features']:self.assertTrue(supported(f['mask'],f['coarse_xy'][f['coarse_valid']]).all())
    def test_03_coordinate_chain_resize_crop_pad(self):
        # OpenCV resize convention: x'=(x+.5)*scale-.5; crop then pad.
        resize=torch.tensor([[.5,0,-.25],[0,.75,-.125],[0,0,1.]])
        crop=torch.tensor([[1.,0,-4],[0,1,-3],[0,0,1.]])
        pad=torch.tensor([[1.,0,7],[0,1,9],[0,0,1.]])
        frame=Frame((80,100),pad@crop@resize)
        xy=torch.tensor([[0.,0],[50.25,33.5],[99,79]])
        torch.testing.assert_close(frame.restore(frame.project(xy)),xy)
        h=torch.tensor([[1.,.1,2],[.05,1,-3],[0,0,1.]])
        t=Frame((90,110),torch.tensor([[.8,0,1],[0,.8,3],[0,0,1.]]))
        tin=t.original_to_input@h@torch.linalg.inv(frame.original_to_input)
        recovered=torch.linalg.inv(t.original_to_input)@tin@frame.original_to_input
        torch.testing.assert_close(transform(xy,recovered),transform(xy,h))
        fmap=torch.arange(25).reshape(1,1,5,5).float()
        torch.testing.assert_close(sample_map(fmap,torch.tensor([[4.,6.]]),2).squeeze(),fmap[0,0,3,2])
    def test_04_affine_direction_and_ignore_multilabel(self):
        xy=grid((8,8),8,'cpu');mask=torch.ones(1,64,64,dtype=torch.bool)
        matrix=torch.tensor([[1.,0,4],[0,1,0],[0,0,1.]])
        label=direction_labels(xy,xy,mask,mask,matrix,self.cfg['supervision'])
        self.assertTrue(label['positive'][0,0] and label['positive'][0,1])
        self.assertFalse(label['allowed'][0,8]) # sqrt(4^2+8^2): ignore band
        self.assertTrue(label['source_valid'][0]);self.assertTrue(label['covisible'][0])
        torch.testing.assert_close(label['projected'][0],torch.tensor([4.,0]))
        affine=torch.tensor([[1.,.05,3],[-.02,.98,2],[0,0,1.]])
        mapped=transform(xy,affine);torch.testing.assert_close(transform(mapped,torch.linalg.inv(affine)),xy,atol=1e-5,rtol=1e-5)
    def test_05_sort_budget_ties_dedup_empty_dustbin(self):
        conf=torch.eye(4)*.5;row=torch.cat([conf,torch.zeros(4,1)],1);col=torch.cat([conf,torch.zeros(1,4)],0)
        ids=select_candidates(conf,row,col,torch.ones(4,4,dtype=torch.bool),2,0.)
        self.assertEqual(ids.tolist(),[[0,0],[1,1]])
        tie=torch.ones(4,4)*.5;rr=torch.cat([tie,torch.zeros(4,1)],1);cc=torch.cat([tie,torch.zeros(1,4)],0)
        ids=select_candidates(tie,rr,cc,torch.ones(4,4,dtype=torch.bool),64,0.)
        self.assertEqual(ids.tolist(),[[0,0]])
        row[:,-1]=1.;self.assertEqual(len(select_candidates(conf,row,col,torch.ones(4,4,dtype=torch.bool),4,0)),0)
        self.assertEqual(len(select_candidates(conf,row,col,torch.zeros(4,4,dtype=torch.bool),4,0)),0)
    def test_06_window_border_and_outside_target(self):
        data,m=synthetic();f0=self.model.backbone(data['image0'],data['image_valid_mask0'],'optical');f1=self.model.backbone(data['image1'],data['image_valid_mask1'],'sar')
        fine=self.model.fine(f0['fine'],f1['fine'],torch.tensor([[0.,0.]]),torch.tensor([[0.,0.]]),data['image_valid_mask0'],data['image_valid_mask1'])
        self.assertFalse(fine['local_allowed'].all());self.assertTrue(torch.isfinite(fine['target_input']).all())
        outside=torch.tensor([[1.,0,40],[0,1,0],[0,0,1.]])
        loss,n=fine_loss(fine,outside,data['image_valid_mask0'],data['image_valid_mask1'],self.cfg['supervision'])
        self.assertEqual(n,0);self.assertEqual(float(loss.detach()),0.)
    def test_07_gradients_and_one_update(self):
        self.model.train();data,m=synthetic();before={n:p.detach().clone() for n,p in self.model.named_parameters()}
        out=self.model(**data);loss,detail=training_loss(self.model,out,m,sampling_identity=dict(seed=self.cfg['seed'],pair_id='synthetic_test',presentation_token=0),supervision_support_masks=(data['image_valid_mask0'],data['image_valid_mask1']));loss.backward()
        for branch in ('backbone','context','coarse','fine'):
            grads=[p.grad for n,p in self.model.named_parameters() if n.startswith(branch+'.') and p.grad is not None]
            self.assertTrue(grads and all(torch.isfinite(g).all() for g in grads));self.assertGreater(sum(float(g.norm()) for g in grads),0)
        torch.optim.AdamW(self.model.parameters(),lr=.0003).step()
        for branch in ('backbone','context','coarse','fine'):
            self.assertTrue(any(not torch.equal(before[n],p.detach()) for n,p in self.model.named_parameters() if n.startswith(branch+'.')))
        self.assertGreater(detail['training_only_fine_targets'],0);self.assertEqual(out['candidate_origin'],'inference_only')
    def test_08_inference_has_no_truth_and_is_unchanged_by_labels(self):
        self.assertNotIn('reference',inspect.signature(self.model.forward).parameters)
        data,m=synthetic()
        with self.assertRaises(TypeError):self.model(**data,reference=m)
        with torch.inference_mode():a=self.model(**data);m.add_(100);b=self.model(**data)
        torch.testing.assert_close(a['coarse_ids'],b['coarse_ids']);torch.testing.assert_close(a['target_xy'],b['target_xy'])
    def test_09_only_candidate_windows_enhanced(self):
        data,_=synthetic();seen=[]
        hook=self.model.fine.enhance.register_forward_pre_hook(lambda _,args:seen.append(tuple(args[0].shape)))
        with torch.inference_mode():out=self.model(**data)
        k=len(out['coarse_ids']);self.assertGreater(k,0)
        self.assertEqual(seen,[(k,24,9,9),(k,24,9,9)])
        seen.clear()
        with torch.inference_mode():self.model(**data,diagnostics=True)
        self.assertEqual(seen,[(k,24,9,9),(k,24,9,9)])
        seen.clear();data['image_valid_mask0'].zero_()
        with torch.inference_mode():self.model(**data)
        self.assertEqual(seen,[]);hook.remove()
    def test_10_metrics_adapter_hand_computable(self):
        p=np.array([[x,y] for y in (20.,80.,160.) for x in (20.,70.,120.,200.)]);q=p+[2,3]
        output=dict(source_xy=torch.tensor(p),target_xy=torch.tensor(q),confidence=torch.ones(len(p)),valid=torch.ones(len(p),dtype=torch.bool))
        ref=np.array([[1.,0,2],[0,1,3]])
        a=evaluate(output,'synthetic',ref);b=core.evaluate_pair('synthetic',p,q,np.ones(len(p)),ref)
        self.assertEqual(a,b);self.assertEqual(a['NCM'],12);self.assertEqual(a['Recall'],1);self.assertEqual(a['Precision'],1);self.assertLess(a['rmse_px'],1e-8)
        probes,truth=core.fixed_probes(np.eye(3));e=core.registration_error(np.array([[1.,0,3],[0,1,4]]),probes,truth)
        self.assertEqual(e['rmse_px'],5.);self.assertFalse(e['success_at_5'])
    def test_11_failure_denominator(self):
        empty=core.evaluate_pair('empty',[],[],[],np.eye(3));few=core.evaluate_pair('few',[[1,1],[2,2]],[[1,1],[2,2]],[1,1],np.eye(3));deg=core.evaluate_pair('deg',[[1,1],[2,2],[3,3]],[[1,1],[2,2],[3,3]],[1,1,1],np.eye(3))
        s=core.summarize_accuracy([empty,few,deg],['empty','few','deg'])
        self.assertEqual(s['failed_estimates'],3);self.assertEqual(s['SR_percent'],0);self.assertIsNone(s['RMSE_pixel'])
        self.assertEqual([r['filter_status'] for r in (empty,few,deg)],['empty_matches','insufficient_matches','degenerate_matches'])
        with self.assertRaises(ValueError):core.summarize_accuracy([empty],['empty','few'])
    def test_12_access_guards_without_image_read(self):
        # Construct metadata-only guard object; forbidden access must fail before filesystem I/O.
        ds=object.__new__(OSData);ds.roles=json.loads((ROOT/'protocols/subsets/subset_plan.json').read_text())['roles'];ds.mode='foundation';ds.opened=set();ds.dataset_root=Path('/nonexistent')
        for role in ('module_val','module_test'):
            with self.assertRaises(PermissionError):ds.load(role,ds.roles[role][0])
        ds.opened={r['pair_id'] for r in ds.roles['module_train'][:4]}
        with self.assertRaises(PermissionError):ds.load('module_train',ds.roles['module_train'][4],token=0)
        with self.assertRaises(ValueError):ds.load('module_train',ds.roles['module_train'][0])
    def test_13_protocol_and_checkpoint_identity(self):
        self.assertEqual(audit(ROOT)['images_decoded'],0)
        with tempfile.TemporaryDirectory() as tmp:
            wrong=copy.deepcopy(self.cfg);wrong['protocol_sha256']='bad';path=Path(tmp)/'config.json';path.write_text(json.dumps(wrong))
            with self.assertRaises(ValueError):load_config(path,ROOT)
            opt=torch.optim.AdamW(self.model.parameters());sched=torch.optim.lr_scheduler.LambdaLR(opt,lambda _:1.)
            identity=run_identity(ROOT,self.cfg,self.model,'synthetic');checkpoint=Path(tmp)/'state.pt'
            save_checkpoint(checkpoint,self.model,opt,sched,identity,dict(epoch=0,parent_cursor=42,accumulation=0,presentations=3))
            cursor=load_checkpoint(checkpoint,self.model,opt,sched,identity);self.assertEqual(cursor['parent_cursor'],42)
            wrong=copy.deepcopy(identity);wrong['data_identity']='wrong'
            with self.assertRaises(ValueError):load_checkpoint(checkpoint,self.model,opt,sched,wrong)
    def test_14_shared_parameters_independent_statistics(self):
        a,b=self.model.backbone.optical,self.model.backbone.sar
        self.assertIs(a[1].rbr_dense.conv.weight,b[1].rbr_dense.conv.weight)
        self.assertIsNot(a[0].rbr_dense.conv.weight,b[0].rbr_dense.conv.weight)
        self.assertIsNot(a[1].rbr_dense.bn.running_mean,b[1].rbr_dense.bn.running_mean)
        self.assertIsNot(a[1].rbr_dense.bn.weight,b[1].rbr_dense.bn.weight)
    def test_15_reused_block_fusion_regression(self):
        block=RepVGGBlock(8,8,3,1,1).eval();image=torch.rand(1,8,16,16)
        with torch.inference_mode():expected=block(image)
        block.switch_to_deploy()
        with torch.inference_mode():actual=block(image)
        torch.testing.assert_close(actual,expected,atol=1e-5,rtol=1e-5)
    def test_16_semantic_contract(self):
        mask=torch.ones(4,5,dtype=torch.bool);values=torch.ones(3,4,5)/3
        packet=SemanticPacket(values,'class_distribution',mask,mask,mask.float(),'s','optical','g','p','space');packet.validate()
        with self.assertRaises(ValueError):SemanticPacket(values,'embedding',mask,mask,mask.float(),'s','optical','g','p','').validate()
    def test_17_online_affine_seed_and_parent_positions(self):
        a=online_affine('osdataset/256/train/1',42);b=online_affine('osdataset/256/train/1',42);np.testing.assert_array_equal(a,b)
        self.assertFalse(np.array_equal(a,online_affine('osdataset/256/train/1',43)))
        ds=object.__new__(OSData);ds.parent=[dict(pair_id=str(i)) for i in range(8044)];ds.roles={'module_train':[ds.parent[3],ds.parent[100]]}
        rows=list(ds.presentations(2));self.assertEqual(len(rows),2)
        permutation=torch.randperm(8044,generator=torch.Generator().manual_seed(20261206)).tolist()
        for position,row,token in rows:self.assertEqual(row['pair_id'],str(permutation[position]));self.assertEqual(token,2*8044+position)
    def test_18_all_invalid_supervision_is_finite(self):
        data,m=synthetic();data['image_valid_mask0'].zero_();data['image_valid_mask1'].zero_()
        out=self.model(**data);loss,detail=training_loss(self.model,out,m,sampling_identity=dict(seed=self.cfg['seed'],pair_id='synthetic_test',presentation_token=0),supervision_support_masks=(data['image_valid_mask0'],data['image_valid_mask1']))
        self.assertTrue(torch.isfinite(loss));self.assertEqual(float(loss.detach()),0.)
        self.assertEqual(detail['coarse_rows'],0);self.assertEqual(detail['training_only_fine_targets'],0)

    def test_19_module_summary_and_resource_adapter(self):
        from lightmatch.evaluation.module_summary import summarize_module
        from lightmatch.evaluation.adapter import resource_bundle,forward_fn,prepare_image_pair
        base=dict(NCM=0,initial_correct_unique=0,NOM=0)
        rows=[dict(base,pair_id='a',solved=True,rmse_px=2),dict(base,pair_id='b',solved=True,rmse_px=3),dict(base,pair_id='c',solved=False,rmse_px=None)]
        s=summarize_module(rows,['a','b','c'],dict(a='g1',b='g1',c='g2'))
        self.assertAlmostEqual(s['SR3_percent'],100/3);self.assertAlmostEqual(s['SR_percent'],200/3)
        self.assertEqual(s['RMSE_pixel'],2.5);self.assertEqual(s['bootstrap']['groups'],2)
        with self.assertRaises(ValueError):resource_bundle(self.model,[],{})
        data,_=synthetic()
        pair=core.InferencePair('s',(data['image0'][0,0].numpy()*255).astype(np.uint8),(data['image1'][0,0].numpy()*255).astype(np.uint8),data['image_valid_mask0'][0].numpy(),data['image_valid_mask1'][0].numpy())
        with torch.inference_mode():source,target,score=forward_fn(self.model,prepare_image_pair(pair,'cpu'))
        self.assertEqual(source.shape,target.shape);self.assertEqual(score.shape,(len(source),))

if __name__=='__main__':unittest.main(verbosity=2)
