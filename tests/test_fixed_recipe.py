import sys,copy,tempfile,random,unittest,math
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts')]
import torch,numpy as np
from common import setup,synthetic
from lightmatch.fixed_recipe import update_lr,capture_rng,restore_rng,frozen_validation,save_run_checkpoint,load_run_checkpoint
from lightmatch.models.matcher import LightMatch
from lightmatch.losses.supervision import training_loss
from lightmatch.identity import state_hash


def equal(test,a,b):
    if isinstance(a,torch.Tensor):test.assertTrue(torch.equal(a,b))
    elif isinstance(a,np.ndarray):np.testing.assert_array_equal(a,b)
    elif isinstance(a,dict):
        test.assertEqual(set(a),set(b))
        for k in a:equal(test,a[k],b[k])
    elif isinstance(a,(tuple,list)):
        test.assertEqual(len(a),len(b))
        for x,y in zip(a,b):equal(test,x,y)
    else:test.assertEqual(a,b)


class FixedRecipe(unittest.TestCase):
    def setUp(self):self.cfg=setup()
    def test_01_lr_endpoints_and_full_budget(self):
        s=375;t=11250
        self.assertEqual(update_lr(0,s),1e-6)
        self.assertEqual(update_lr(s-1,s),1e-4)
        self.assertEqual(update_lr(s,s),1e-4)
        self.assertEqual(update_lr(t-1,s),1e-6)
        values=[update_lr(u,s) for u in range(t)]
        self.assertTrue(all(values[i]<=values[i+1] for i in range(s-1)))
        self.assertTrue(all(values[i]>=values[i+1] for i in range(s,t-1)))
        self.assertTrue(all(1e-6<=value<=1e-4 for value in values))
        with self.assertRaises(ValueError):update_lr(0,1)
        with self.assertRaises(ValueError):update_lr(t,s)
    def test_02_lightweight_loss_preserves_values_gradients_and_counts(self):
        a=LightMatch(self.cfg).train();b=copy.deepcopy(a);data,matrix=synthetic()
        identity=dict(seed=2026,pair_id='synthetic/log-toggle',presentation_token=0)
        masks=(data['image_valid_mask0'],data['image_valid_mask1'])
        oa=a(**data);ob=b(**data)
        la,da=training_loss(a,oa,matrix,sampling_identity=identity,supervision_support_masks=masks,diagnostics=True)
        lb,db=training_loss(b,ob,matrix,sampling_identity=identity,supervision_support_masks=masks,diagnostics=False)
        equal(self,la,lb);la.backward();lb.backward()
        for (n,p),(nn,q) in zip(a.named_parameters(),b.named_parameters()):
            if p.grad is None:self.assertIsNone(q.grad)
            else:equal(self,p.grad,q.grad)
        for key in ('reduction','coarse_rows','native_fine_targets','training_only_fine_targets','training_only_ids'):
            equal(self,da[key],db[key])
        self.assertIsNone(db['coarse_labels']);self.assertNotIn('per_window',db['native_path'])
    def test_03_validation_preserves_modes_parameters_buffers_and_all_CPU_RNG(self):
        model=LightMatch(self.cfg).train();data,_=synthetic();rng=capture_rng('cpu');before=state_hash(model)
        with frozen_validation(model,'cpu'):
            model(**data);torch.rand(4);np.random.rand();random.random()
            self.assertFalse(model.training)
        self.assertTrue(model.training);self.assertEqual(before,state_hash(model));equal(self,rng,capture_rng('cpu'))
    def test_04_checkpoint_resume_keeps_optimizer_LR_cursor_and_RNG_exact(self):
        identity={k:k for k in ('code_commit','source_tree_sha256','config_sha256','protocol_sha256','data_identity','run_plan_sha256')}
        def initial():
            setup();m=torch.nn.Linear(2,2);o=torch.optim.AdamW(m.parameters(),lr=1e-6,weight_decay=1e-4)
            return m,o
        def step(m,o,u):
            x=torch.rand(3,2)+random.random()+np.random.rand()
            loss=m(x).square().mean();loss.backward()
            for group in o.param_groups:group['lr']=update_lr(u,2)
            o.step();o.zero_grad(set_to_none=True)
        a,oa=initial();step(a,oa,0);step(a,oa,1);rng=capture_rng('cpu')
        b,ob=initial();step(b,ob,0)
        with tempfile.TemporaryDirectory() as tmp:
            checkpoint=Path(tmp)/'checkpoint.pt'
            progress=dict(epoch=0,next_batch=1,updates=1,presentations=4,phase='train')
            save_run_checkpoint(checkpoint,b,ob,progress,identity,'cpu')
            c,oc=initial();restored=load_run_checkpoint(checkpoint,c,oc,identity,'cpu')
            self.assertEqual(restored,progress);step(c,oc,restored['updates'])
        equal(self,a.state_dict(),c.state_dict());equal(self,oa.state_dict(),oc.state_dict());equal(self,rng,capture_rng('cpu'))

if __name__=='__main__':unittest.main(verbosity=2)
