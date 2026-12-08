"""Synthetic correctness only; no image files, optimizer, or parameter updates."""
import copy,importlib.util,json,os,sys,unittest
from pathlib import Path
import torch
import torch.nn.functional as F
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts')]
from common import setup,synthetic
from lightmatch.models.matcher import LightMatch
from lightmatch.models.context.proto_trim import SemanticMatchabilityCompressor,SemanticPrototypeRouter,_BidirectionalAxisScan
from lightmatch.models.semantic.distill import DINOv2SubspaceTeacher,SyntheticSemanticTeacher
from lightmatch.models.coarse.global_match import GlobalMatcher
from lightmatch.losses.proto_losses import prototype_regularization_loss,subspace_relational_distillation_loss,matchability_supervision_loss
from lightmatch.losses.supervision import training_loss,direction_labels
from lightmatch.geometry import grid,supported

class ProtoTrimAudit(unittest.TestCase):
 def setUp(self):
  self.cfg=setup('configs/prototrim_v1.json');torch.set_num_threads(1)
 def test_01_assignment_axis_and_weighted_aggregation(self):
  r=SemanticPrototypeRouter(8,4,num_prototypes=4,layers=1).eval()
  x=torch.randn(1,7,8);v=torch.tensor([[True,True,False,True,True,False,True]])
  captured=[]
  h=r.blocks[0]['proto_cross'].register_forward_pre_hook(lambda mod,args:captured.append(args[0].detach().clone()))
  with torch.no_grad():_,_,a=r(x,x,v,v)
  h.remove();assign=a['assign0'];torch.testing.assert_close(assign.sum(1),v.float())
  expected=torch.bmm(assign,r.blocks[0]['tok_v'](x[:,:,:4]))/assign.sum(-1,keepdim=True).clamp_min(1e-6)
  torch.testing.assert_close(captured[0],expected)
  self.assertTrue((assign[:,:,~v[0]]==0).all())
 def test_02_regularization_monopoly_balanced_and_uniform(self):
  K=4;N=8;valid=torch.ones(N,dtype=torch.bool)
  balanced=F.one_hot(torch.arange(N)%K,K).T.float();uniform=torch.full((K,N),1/K)
  monopoly=torch.zeros(K,N);monopoly[0]=1
  vals=[]
  for a in [balanced,uniform,monopoly]:
   vals.append(float(prototype_regularization_loss(dict(prototypes=torch.eye(K),assign0=a,assign1=a,valid0=valid,valid1=valid))))
  self.assertLess(abs(vals[0]),1e-6);self.assertLess(abs(vals[1]),1e-6);self.assertGreater(vals[2],1.)
  print('REGULARIZATION_FIXTURE',vals)
 def test_03_stable_ties_and_centroid_in_hole(self):
  c=SemanticMatchabilityCompressor(8,.25,4)
  for p in c.predictor.parameters():p.data.zero_()
  f=torch.randn(1,8,4,4);xy=grid((4,4),8,'cpu');v=torch.ones(1,16,dtype=torch.bool)
  out=c(f,xy,v);self.assertEqual(out['top_idx'].tolist(),[[0,1,2,3]])
  # Two valid contributors whose average coordinate is invalid.
  m=LightMatch(self.cfg).eval();valid=torch.zeros(16,dtype=torch.bool);valid[[0,1,2,3,12,13,14,15]]=True
  # Separate synthetic raster support hole at the centroid; preserve contributing centers.
  mask=torch.zeros(1,32,32,dtype=torch.bool)
  for x,y in xy[valid].long():mask[0,y,x]=True
  feature=dict(coarse=torch.zeros(1,96,4,4),fine=torch.zeros(1,24,16,16),coarse_xy=xy,coarse_valid=valid,mask=mask)
  for param in m.context.compressor.predictor.parameters():param.data.zero_()
  with torch.no_grad():comp,_=m.context._encode_side(feature)
  self.assertTrue(torch.equal(comp['xy'][0,-1],torch.tensor([12.,24.])))
  self.assertFalse(bool(comp['valid'][0,-1]))
  self.assertTrue(torch.equal(comp['valid'][0],comp['valid'][0]&supported(mask,comp['xy'][0])))
 def test_04_background_reaches_matching_and_fine(self):
  m=LightMatch(self.cfg).eval();data,_=synthetic(size=64)
  with torch.no_grad():o=m(**data)
  aux=o['proto_aux'];f0,f1=o['features'];self.assertEqual(len(f0['coarse_xy']),20)
  # Force a known legal background representative as the sole synthetic matcher candidate.
  i=int(torch.where(aux['valid0']&~aux['anchor_mask0'])[0][0]);j=int(torch.where(aux['valid1']&~aux['anchor_mask1'])[0][0])
  def fake(a,b,v0,v1):
   ids=torch.tensor([[i,j]]);z=a.new_ones((len(a),len(b)))
   return dict(ids=ids,logits=z,confidence=z,valid=v0[:,None]&v1[None,:])
  m.coarse.forward=fake
  with torch.no_grad():p=m(**data)
  torch.testing.assert_close(p['fine']['source_input'][0],p['features'][0]['coarse_xy'][i])
  self.assertEqual(p['diagnostics']['candidate_count'],1)
 def test_05_continuous_coordinates_support_and_gt_labels(self):
  xy=torch.tensor([[8.,8.],[12.5,12.5],[24.,24.]])
  mask=torch.ones(1,32,32,dtype=torch.bool);H=torch.eye(3);H[0,2]=2
  right=xy+torch.tensor([2.,0.]);lab=direction_labels(xy,right,mask,mask,H,self.cfg['supervision'])
  self.assertTrue(lab['positive'].diagonal().all())
  mask[:,12:14,12:14]=False
  lab=direction_labels(xy,right,mask,torch.ones_like(mask),H,self.cfg['supervision'])
  self.assertFalse(bool(lab['source_valid'][1]))
 def test_06_matchability_gradient_after_normalization_and_cancellation_control(self):
  # Pure scalar before cosine normalization is an exact dead-path control.
  x=torch.randn(5,8,dtype=torch.float64);gate=torch.full((5,1),.7,dtype=torch.float64,requires_grad=True)
  weights=torch.randn_like(x)
  (F.normalize(x*gate,dim=-1)*weights).sum().backward()
  self.assertLess(float(gate.grad.abs().max()),1e-12)
  m=LightMatch(self.cfg).eval();data,H=synthetic(size=64);out=m(**data);a=out['proto_aux']
  a['matchability_logits0'].retain_grad();a['matchability_logits1'].retain_grad()
  from lightmatch.losses.supervision import coarse_loss
  loss,_,_=coarse_loss(out,H,self.cfg['supervision'],m.coarse.dustbin,(data['image_valid_mask0'],data['image_valid_mask1']))
  loss.backward();g=m.context.compressor.predictor[0].weight.grad
  self.assertIsNotNone(g);self.assertTrue(torch.isfinite(g).all());self.assertGreater(float(g.abs().sum()),1e-8)
  print('COARSE_ONLY_PREDICTOR_GRAD_L1',float(g.abs().sum()))
  # Isolate the keep scalar route: detach all background features and coordinates.
  m.zero_grad(set_to_none=True)
  f0=m.backbone(data['image0'],data['image_valid_mask0'],'optical')
  f1=m.backbone(data['image1'],data['image_valid_mask1'],'sar')
  c0,_=m.context._encode_side(f0);c1,_=m.context._encode_side(f1)
  c0['matchability'].retain_grad()
  k=c0['keep_count']
  z0=torch.cat([c0['tokens'][:,:k],c0['tokens'][:,k:].detach()],1)
  k1=c1['keep_count'];z1=torch.cat([c1['tokens'][:,:k1],c1['tokens'][:,k1:].detach()],1)
  q0,q1,_=m.context.router(z0,z1,c0['valid'],c1['valid'])
  scores=m.coarse(q0[0],q1[0],c0['valid'][0],c1['valid'][0])['logits']
  objective=F.cross_entropy(scores,torch.arange(len(scores))%scores.shape[1]);objective.backward()
  isolated=c0['matchability'].grad
  self.assertIsNotNone(isolated);self.assertGreater(float(isolated.abs().sum()),1e-8)
  print('KEEP_GATE_ONLY_ROUTE_GRAD_L1',float(isolated.abs().sum()))

 def test_07_missing_teacher_fail_closed_disabled_no_teacher_calls(self):
  m=LightMatch(self.cfg).eval();data,H=synthetic(size=64);o=m(**data);kw=dict(sampling_identity=dict(seed=1,pair_id='s',presentation_token=0),supervision_support_masks=(data['image_valid_mask0'],data['image_valid_mask1']),diagnostics=False)
  with self.assertRaisesRegex(ValueError,'requires an external frozen teacher'):training_loss(m,o,H,**kw)
  m.config=copy.deepcopy(m.config);m.config['supervision']['distill_weight']=0
  loss,d=training_loss(m,o,H,**kw);self.assertEqual(d['distill'],0.);self.assertTrue(torch.isfinite(loss))
 def test_08_all_empty_and_supervision_support(self):
  xy=grid((3,3),8,'cpu');zero=torch.zeros(1,24,24,dtype=torch.bool);one=~zero
  aux=dict(full_xy0=xy,full_xy1=xy,full_valid0=torch.ones(9,dtype=torch.bool),full_valid1=torch.ones(9,dtype=torch.bool),matchability_logits0=torch.zeros(9,requires_grad=True),matchability_logits1=torch.zeros(9,requires_grad=True),edge_var0=torch.zeros(9),edge_var1=torch.zeros(9))
  l=matchability_supervision_loss(aux,torch.eye(3),zero,zero,self.cfg['supervision']);self.assertEqual(float(l.detach()),0.)
  m=LightMatch(self.cfg).eval();data,H=synthetic(size=32);data['image_valid_mask0'].zero_();data['image_valid_mask1'].zero_();out=m(**data)
  loss,_=training_loss(m,out,H,sampling_identity=dict(seed=1,pair_id='s',presentation_token=0),supervision_support_masks=(data['image_valid_mask0'],data['image_valid_mask1']),teacher=SyntheticSemanticTeacher(16),images=(data['image0'],data['image1']),diagnostics=False)
  self.assertTrue(torch.isfinite(loss));loss.backward()
 def test_09_batched_eval_isolation_B1_B2_B4(self):
  m=LightMatch(self.cfg).eval();a=torch.rand(4,1,48,48);b=torch.rand_like(a);mask=torch.ones(4,48,48,dtype=torch.bool)
  with torch.no_grad():
   singles=[m(a[i:i+1],b[i:i+1])for i in range(4)]
   for B in (2,4):
    out=m(a[:B],b[:B],sample_ids=[str(i)for i in range(B)])
    for i,o in enumerate(out['pair_outputs']):
     self.assertTrue(torch.equal(o['coarse_ids'],singles[i]['coarse_ids']))
     torch.testing.assert_close(o['coarse']['logits'],singles[i]['coarse']['logits'],atol=2e-5,rtol=2e-5)
 def test_10_scan_matches_serial_reference(self):
  scan=_BidirectionalAxisScan(4);x=torch.randn(2,17,4,dtype=torch.float64);d=torch.rand_like(x)
  h=torch.zeros_like(x[:,0]);expected=[]
  for i in range(17):h=d[:,i]*h+(1-d[:,i])*x[:,i];expected.append(h)
  torch.testing.assert_close(scan._scan_seq(x,d),torch.stack(expected,1),atol=1e-12,rtol=1e-12)
 def test_11_dino_coordinate_and_default_non_square_strict_load(self):
  x=torch.tensor([[8.,8.],[127.5,127.5]])
  got=DINOv2SubspaceTeacher.patch_coordinates(x,(256,256),(18,18));torch.testing.assert_close(got[0],torch.tensor([.09765625,.09765625]))
  weights=os.environ['PROTOTRIM_DINO_WEIGHTS']
  for hw in [(252,252),(252,280)]:
   t=DINOv2SubspaceTeacher(weights,resize_hw=hw);self.assertTrue(t.load_audit['strict'])
   self.assertEqual(t.load_audit['missing'],[]);self.assertEqual(t.load_audit['unexpected'],[])
   state={k:v.detach().clone()for k,v in t.state_dict().items()};rng=torch.get_rng_state().clone()
   z=t.extract_grid_features(torch.zeros(1,1,64,64),torch.tensor([[8.,8.],[24.,24.]]),(64,64),'sar')
   self.assertEqual(z.shape,(2,384));self.assertTrue(torch.isfinite(z).all());self.assertTrue(torch.equal(rng,torch.get_rng_state()))
   self.assertTrue(all(torch.equal(state[k],v)for k,v in t.state_dict().items()))
 def test_12_distill_bilinear_projection_and_semantic_only_direct_grad(self):
  hw=(3,3);xy=grid(hw,8,'cpu');s0=torch.randn(9,4,requires_grad=True);s1=torch.randn(9,4,requires_grad=True);struct=torch.randn(9,4,requires_grad=True)
  aux=dict(full_xy0=xy,full_xy1=xy,full_valid0=torch.ones(9,dtype=torch.bool),full_valid1=torch.ones(9,dtype=torch.bool),full_sem0=s0,full_sem1=s1,full_struct0=struct,full_struct1=struct,full_hw1=hw)
  H=torch.eye(3);H[0,2]=2.;mask=torch.ones(1,24,24,dtype=torch.bool)
  l=subspace_relational_distillation_loss(aux,H,mask,mask,teacher=SyntheticSemanticTeacher(16),image0=torch.rand(1,1,24,24),image1=torch.rand(1,1,24,24),input_hw0=(24,24),input_hw1=(24,24))
  l.backward();self.assertIsNone(struct.grad);self.assertGreater(float(s0.grad.abs().sum()),0);self.assertGreater(float(s1.grad.abs().sum()),0)
 def test_13_no_scan_exact_configuration_difference(self):
  off=json.loads((ROOT/'configs/prototrim_v1_no_scan.json').read_text());on=copy.deepcopy(off);on['context']['mamba_layers']=1
  self.assertEqual(on,self.cfg);self.assertEqual(off['context']['router_layers'],2)

if __name__=='__main__':unittest.main(verbosity=2)
