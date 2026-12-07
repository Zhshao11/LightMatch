import copy,json,math,random,subprocess,sys,types,unittest
from pathlib import Path
from unittest.mock import patch
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts')]
import numpy as np,torch
from common import setup
from lightmatch.models.matcher import LightMatch
from lightmatch.geometry import grid,sample_map
from lightmatch.losses.supervision import coarse_loss,fine_loss,training_loss,reduce_pair_objectives
from lightmatch.batching import pair_outputs
from lightmatch.observation import (ObservationRequest,build_batch_observations,ErrorPool,FrozenWindows,fixed_window_batch_diagnostic,attach_geometry)
from lightmatch.evaluation.adapter import prediction_arrays,batch_prediction_arrays
from lightmatch.training import train_actual_batches

BASE='3d2a44311bffc8cdd505c11e4c0e84cf3504d829'
ATOL=1e-5;RTOL=1e-4


def exact(test,a,b):
    if isinstance(a,torch.Tensor):test.assertTrue(torch.equal(a,b))
    elif isinstance(a,np.ndarray):np.testing.assert_array_equal(a,b)
    elif isinstance(a,dict):
        test.assertEqual(set(a),set(b))
        for k in a:exact(test,a[k],b[k])
    elif isinstance(a,(tuple,list)):
        test.assertEqual(len(a),len(b))
        for x,y in zip(a,b):exact(test,x,y)
    else:test.assertEqual(a,b)


def synthetic_batch(batch=4,size=64,device='cpu',mixed=False):
    left=torch.rand(batch,1,size,size,device=device)
    right=torch.zeros_like(left);right[:,:,:,2:]=left[:,:,:,:-2]
    m0=torch.ones(batch,size,size,dtype=torch.bool,device=device);m1=m0.clone()
    if mixed:
        m0[0]=False;m1[0]=False
        if batch>1:m1[1,:,size//2:]=False
        if batch>2:m0[2,:4]=False;m1[2,12:20,12:20]=False
    inputs=dict(image0=left,image1=right,image_valid_mask0=m0,image_valid_mask1=m1)
    if batch>1:inputs['sample_ids']=[f'synthetic/pair_{i}' for i in range(batch)]
    matrices=torch.tensor([[1.,0,2],[0,1,0],[0,0,1]],device=device).repeat(batch,1,1)
    masks=(m0.clone(),m1.clone());masks[1][:,:,:2]=False
    identities=[dict(seed=20261204,pair_id=f'synthetic/pair_{i}',presentation_token=i) for i in range(batch)]
    return inputs,matrices,masks,identities


def base_module(path,name):
    source=subprocess.check_output(['git','show',BASE+':'+path],cwd=ROOT,text=True)
    module=types.ModuleType(name);module.__package__=name.rpartition('.')[0]
    exec(compile(source,path,'exec'),module.__dict__);return module


class Batch4(unittest.TestCase):
    def setUp(self):self.cfg=setup()
    def test_01_batch1_exact_reviewed_model_loss_gradient_train_and_eval(self):
        old_match=base_module('src/lightmatch/models/matcher.py','lightmatch.models._batch4_baseline')
        old_loss=base_module('src/lightmatch/losses/supervision.py','lightmatch.losses._batch4_baseline')
        for training in (False,True):
            model=LightMatch(self.cfg).train(training);old=old_match.LightMatch(self.cfg).train(training)
            old.load_state_dict(model.state_dict());inputs,matrix,masks,ids=synthetic_batch(1)
            a=model(**inputs);b=old(**inputs)
            self.assertEqual(set(a),set(b))
            for key in ('source_xy','target_xy','confidence','valid','coarse_ids'):exact(self,a[key],b[key])
            la,_=training_loss(model,a,matrix[0],sampling_identity=ids[0],supervision_support_masks=masks)
            lb,_=old_loss.training_loss(old,b,matrix[0],sampling_identity=ids[0],supervision_support_masks=masks)
            exact(self,la,lb);la.backward();lb.backward()
            for (n,p),(nn,q) in zip(model.named_parameters(),old.named_parameters()):
                self.assertEqual(n,nn)
                if p.grad is None:self.assertIsNone(q.grad)
                else:exact(self,p.grad,q.grad)
            exact(self,model.state_dict(),old.state_dict())
    def test_02_eval_B1_B2_B4_equal_independent_pairs_and_budget(self):
        model=LightMatch(self.cfg).eval()
        for batch in (1,2,4):
            inputs,_,_,_=synthetic_batch(batch,mixed=True)
            seen=[];hook=model.backbone.register_forward_pre_hook(lambda _,a:seen.append(int(a[0].shape[0])))
            with torch.no_grad():out=model(**inputs)
            hook.remove();self.assertEqual(seen,[batch,batch])
            for index,pair in enumerate(pair_outputs(out)):
                single={k:v[index:index+1] for k,v in inputs.items() if k!='sample_ids'}
                with torch.no_grad():one=model(**single)
                exact(self,pair['coarse_ids'],one['coarse_ids']);exact(self,pair['valid'],one['valid'])
                self.assertLessEqual(len(pair['coarse_ids']),self.cfg['coarse']['budget'])
                for key in ('source_xy','target_xy','confidence'):
                    torch.testing.assert_close(pair[key],one[key],atol=ATOL,rtol=RTOL)
            if batch>1:
                counts=[len(p['coarse_ids']) for p in out['pair_outputs']]
                self.assertEqual(out['candidate_offsets'].tolist(),[sum(counts[:i]) for i in range(batch+1)])
                for i,pair in enumerate(out['pair_outputs']):
                    start,end=out['candidate_offsets'][i:i+2]
                    self.assertTrue((out['candidate_batch_indices'][start:end]==i).all())
                    self.assertEqual(pair['sample_id'],inputs['sample_ids'][i])
    def test_03_eval_order_permutation_and_single_sample_mutation(self):
        model=LightMatch(self.cfg).eval();inputs,_,_,_=synthetic_batch(4)
        perm=torch.tensor([2,0,3,1]);changed={k:(v[perm] if isinstance(v,torch.Tensor) else [v[i] for i in perm]) for k,v in inputs.items()}
        with torch.no_grad():a=model(**inputs);b=model(**changed)
        for index,old_index in enumerate(perm.tolist()):
            self.assertEqual(b['pair_outputs'][index]['sample_id'],a['pair_outputs'][old_index]['sample_id'])
            for key in ('source_xy','target_xy','confidence','valid','coarse_ids'):exact(self,a['pair_outputs'][old_index][key],b['pair_outputs'][index][key])
        changed={k:v.clone() if isinstance(v,torch.Tensor) else list(v) for k,v in inputs.items()};changed['image0'][1].zero_()
        with torch.no_grad():c=model(**changed)
        for i in (0,2,3):
            for key in ('source_xy','target_xy','confidence','valid','coarse_ids'):exact(self,a['pair_outputs'][i][key],c['pair_outputs'][i][key])
    def test_04_same_local_ids_explicit_batch_gather_never_cross_images(self):
        value=torch.stack([torch.full((2,5,5),float(i+1)) for i in range(4)])
        xy=torch.tensor([[[2.,2.],[0.,0.]],[[2.,2.],[-2.,2.]],[[2.,2.],[4.,4.]],[[2.,2.],[1.,1.]]])
        index=torch.tensor([3,1,0,2])
        out=sample_map(value,xy,batch_indices=index)
        self.assertEqual(out[:,0,0].tolist(),[4.,2.,1.,3.]);self.assertEqual(out[1,1,0],0.)
        for i,b in enumerate(index.tolist()):torch.testing.assert_close(out[i],sample_map(value[b:b+1],xy[i]),atol=0,rtol=0)
        with self.assertRaises(ValueError):sample_map(value,xy)
        with self.assertRaises(ValueError):sample_map(value,xy,batch_indices=torch.tensor([4,1,0,2]))
    def test_05_loss_sum_count_hand_fixtures_padding_and_real_empty_pair_rule(self):
        xy=torch.tensor([[0.,0],[8.,0]]);mask=torch.ones(1,16,16,dtype=torch.bool)
        feature=dict(coarse_xy=xy,mask=mask)
        output=dict(features=(feature,feature),coarse=dict(logits=torch.zeros(2,2,requires_grad=True)))
        mean,labels,count,total=coarse_loss(output,torch.eye(3),self.cfg['supervision'],torch.tensor(0.),(mask,mask),return_sum=True)
        self.assertEqual(count,4);self.assertAlmostEqual(float(total.detach()),4*math.log(2),places=6);self.assertAlmostEqual(float(mean.detach()),math.log(2),places=6)
        invalid=mask.clone();invalid[:,:,1:]=False
        mean,labels,count,total=coarse_loss(output,torch.eye(3),self.cfg['supervision'],torch.tensor(0.),(invalid,invalid),return_sum=True)
        self.assertEqual(count,2);self.assertAlmostEqual(float(mean.detach()),math.log(2),places=6)
        positions=grid((3,3),2,'cpu')[None]+2
        fine=dict(source_input=torch.tensor([[4.,4]]),target_input=torch.tensor([[4.,4]],requires_grad=True),
                  local_positions=positions,local_allowed=torch.ones(1,9,dtype=torch.bool),local_logits=torch.zeros(1,9,requires_grad=True))
        mean,count,total=fine_loss(fine,torch.eye(3),mask,mask,self.cfg['supervision'],return_sum=True)
        self.assertEqual(count,1);self.assertAlmostEqual(float(mean.detach()),math.log(9),places=6);self.assertAlmostEqual(float(total.detach()),math.log(9),places=6)
        padded={k:torch.cat([v,v],0) for k,v in fine.items()};padded['local_allowed'][1]=False
        pmean,pcount,ptotal=fine_loss(padded,torch.eye(3),mask,mask,self.cfg['supervision'],return_sum=True)
        self.assertEqual(pcount,1);exact(self,mean,pmean);exact(self,total,ptotal)
        # Preserve original per-pair mean, even for a real all-empty pair. This is
        # explicitly not pooling sums/counts across pairs or removing real rows.
        value=reduce_pair_objectives([torch.tensor(1.),torch.tensor(3.),torch.tensor(0.)])
        self.assertAlmostEqual(float(value),4/3,places=6)
    def test_06_batch_loss_observation_off_on_grads_and_rng(self):
        model=LightMatch(self.cfg).train();other=copy.deepcopy(model)
        data,matrices,masks,ids=synthetic_batch(4,mixed=True)
        before=(random.getstate(),np.random.get_state(),torch.get_rng_state().clone())
        a=model(**data);b=other(**data,observation=ObservationRequest())
        la,da=training_loss(model,a,matrices,sampling_identity=ids,supervision_support_masks=masks)
        lb,db=training_loss(other,b,matrices,sampling_identity=ids,supervision_support_masks=masks)
        pool=ErrorPool();records=build_batch_observations(b,ObservationRequest(),references=matrices,supervision_masks=masks,
                         supervision_config=self.cfg['supervision'],training_detail=db,error_pool=pool)
        self.assertEqual([r['sample_id'] for r in records],data['sample_ids'])
        exact(self,la,lb);exact(self,da,db);la.backward();lb.backward()
        for (name,p),(n,q) in zip(model.named_parameters(),other.named_parameters()):
            if p.grad is None:self.assertIsNone(q.grad)
            else:exact(self,p.grad,q.grad)
        exact(self,model.state_dict(),other.state_dict());exact(self,before,(random.getstate(),np.random.get_state(),torch.get_rng_state()))
        self.assertEqual(da['real_empty_supervision_pairs'],1)
        self.assertEqual(da['pair_details'][0]['reduction']['fine_count'],0)
        for branch in ('backbone','context','coarse','fine'):
            grads=[p.grad for n,p in model.named_parameters() if n.startswith(branch+'.') and p.grad is not None]
            self.assertTrue(grads and all(torch.isfinite(g).all() for g in grads));self.assertGreater(sum(float(g.norm()) for g in grads),0)
    def test_07_training_BN_actual_B4_stats_once_per_modality(self):
        model=LightMatch(self.cfg).train();loop=copy.deepcopy(model);data,_,_,_=synthetic_batch(4)
        shapes=[];hook=model.backbone.optical[0].rbr_dense.bn.register_forward_pre_hook(lambda _,a:shapes.append(tuple(a[0].shape)))
        with torch.no_grad():
            model(**data)
            for index in range(4):loop(**{k:v[index:index+1] for k,v in data.items() if k!='sample_ids'})
        hook.remove();self.assertEqual(shapes[0][0],4)
        bn=model.backbone.optical[0].rbr_dense.bn;old=loop.backbone.optical[0].rbr_dense.bn
        self.assertEqual(int(bn.num_batches_tracked),1);self.assertEqual(int(old.num_batches_tracked),4)
        self.assertFalse(torch.equal(bn.running_mean,old.running_mean))
        self.assertEqual(type(bn),type(old));self.assertTrue(bn.training)
    def test_08_metadata_guards_and_batch_geometry_split(self):
        model=LightMatch(self.cfg).eval();data,_,_,_=synthetic_batch(2)
        with self.assertRaises(ValueError):model(**{k:v for k,v in data.items() if k!='sample_ids'})
        with self.assertRaises(ValueError):model(**{**data,'sample_ids':['same','same']})
        with torch.no_grad():out=model(**data)
        arrays=batch_prediction_arrays(out);self.assertEqual(set(arrays),set(data['sample_ids']))
        with self.assertRaises(ValueError):prediction_arrays(out)
        record=dict(sample_id='wrong')
        with self.assertRaises(ValueError):attach_geometry(record,pair_id=data['sample_ids'][0],predictions=out['pair_outputs'][0],reference=np.eye(3))
    def test_09_fixed_common_batch_windows_identified_per_sample(self):
        model=LightMatch(self.cfg).eval();data,_,_,_=synthetic_batch(4)
        with torch.no_grad():out=model(**data)
        manifests=[FrozenWindows(s,('local0',),(9,),((8.,8.),),((8.,8.),)) for s in data['sample_ids']]
        result=fixed_window_batch_diagnostic(model,out,manifests,(data['image_valid_mask0'],data['image_valid_mask1']),detail_limit=1)
        self.assertEqual([r['batch_index'] for r in result],[0,1,2,3]);self.assertEqual([r['sample_id'] for r in result],data['sample_ids'])
        self.assertTrue(all(r['path']=='fixed_common_windows' for r in result))
    def test_10_actual_training_loop_uses_one_batch_call_and_drops_tail_before_load(self):
        model=LightMatch(self.cfg);data,matrices,masks,ids=synthetic_batch(4)
        samples=[]
        for i in range(4):samples.append(dict(pair_id=ids[i]['pair_id'],reference=matrices[i],
            **{k:v[i:i+1] for k,v in data.items() if k!='sample_ids'},
            supervision_support_mask0=masks[0][i:i+1],supervision_support_mask1=masks[1][i:i+1]))
        class Dataset:
            def __init__(self):self.loaded=[]
            def presentations(self,epoch,start):
                for i in range(start,5):yield i,dict(pair_id=f'synthetic/pair_{i}'),i
            def load(self,role,row,token):self.loaded.append(row['pair_id']);return samples[token]
        ds=Dataset();cursor=dict(parent_cursor=0,presentations=0,accumulation=0)
        opt=torch.optim.AdamW(model.parameters(),lr=1e-4);shapes=[]
        hook=model.backbone.register_forward_pre_hook(lambda _,a:shapes.append(int(a[0].shape[0])))
        records=train_actual_batches(model,opt,None,ds,0,cursor,actual_batch=4,drop_last=True)
        hook.remove();self.assertEqual(shapes,[4,4]);self.assertEqual(len(ds.loaded),4)
        self.assertEqual(cursor['updates'],1);self.assertEqual(cursor['dropped_presentations'],1);self.assertEqual(len(records),4)
        self.assertEqual(cursor['accumulation'],0)

if __name__=='__main__':unittest.main(verbosity=2)
