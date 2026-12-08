import json
import math
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from lightmatch.experiments.semantic_translation import (
    affine,translation,project,experiment_transform,resize_crop_matrix,restore_labels,
    common_labels,extract_interfaces,freeze_pair,distance_field,query_distance,
    Objective,SolverConfig,assert_fair,perturbations,evaluation_grid,grid_error,
    aggregate_trials,run_pair)
from lightmatch.experiments.semantic_access import make_sample_manifest,Train30Access


def labels():
    a=np.zeros((64,64),np.int64)
    a[10:23,9:27]=1;a[34:51,31:48]=2;a[19:29,43:55]=3
    a[14:18,14:20]=4
    return a


class SemanticTranslation(unittest.TestCase):
    def test_01_nonidentity_truth_target_side_composition_and_inverse(self):
        truth=np.array([[1.1,.13,2],[-.06,.9,5],[0,0,1.]])
        delta=np.array([5.,-2.]);initial=translation(delta)@truth
        points=np.array([[4.,6],[13.,35],[30.,22]])
        np.testing.assert_allclose(project(points,initial),project(points,truth)+delta)
        np.testing.assert_allclose(translation(-delta)@initial,truth,atol=1e-14)
        np.testing.assert_allclose(project(project(points,truth),np.linalg.inv(truth)),points,atol=1e-14)
        self.assertGreater(np.max(np.abs(truth@translation(delta)-initial)),.1)

    def test_02_crop_resize_half_pixel_and_label_restore(self):
        h=np.array([[.9,.05,7],[-.02,1.1,3],[0,0,1.]])
        ao=resize_crop_matrix((128,160),(256,320),(8,11),(2,3))
        ass=resize_crop_matrix((140,180),(210,270),(4,9),(1,2))
        points=np.array([[0.,0.],[50,75],[100,30]])
        t=experiment_transform(h,ao,ass)
        np.testing.assert_allclose(project(project(points,ao),t),project(project(points,h),ass),atol=1e-12)
        np.testing.assert_array_equal(project([[0,0]],resize_crop_matrix((10,10),(20,20))),[[.5,.5]])
        small=np.array([[0,1],[2,3]])
        restored=restore_labels(small,resize_crop_matrix((4,4),(2,2)),(4,4))
        np.testing.assert_array_equal(restored,np.repeat(np.repeat(small,2,axis=0),2,axis=1))

    def test_03_interface_midpoints_ignore_border_and_unordered_pairs(self):
        image=np.array([[0,0,1],[-1,-1,1],[2,2,1]])
        parts=extract_interfaces(image)
        self.assertEqual(set(parts),{(0,1),(1,2)})
        np.testing.assert_array_equal(parts[(0,1)],[[1.5,0.]])
        np.testing.assert_array_equal(parts[(1,2)],[[1.5,2.]])
        self.assertEqual(extract_interfaces(np.ones((8,8),np.int64)),{})
        mapped=common_labels(np.array([[1,2,9]]),{1:0,2:1},valid=np.array([[True,False,True]]))
        np.testing.assert_array_equal(mapped,[[0,-1,-1]])

    def test_04_zero_offset_multiclass_does_not_drift(self):
        pair=freeze_pair(labels(),labels(),sample_id='synthetic/zero')
        for method in ('B','C'):
            objective=Objective(pair,np.eye(3),method);self.assertEqual(objective.evaluate([0,0])[0],0.)
            result=objective.solve()
            self.assertLess(np.linalg.norm(result['correction']),.05)
            self.assertLessEqual(result['nfev'],300)

    def test_05_known_translations_recover_below_half_pixel(self):
        pair=freeze_pair(labels(),labels(),sample_id='synthetic/recover')
        for delta in ([2.,0.],[5.,-2.],[7.0710678118654755,7.0710678118654755],[-10.,0.]):
            for method in ('B','C'):
                result=Objective(pair,translation(delta),method).solve()
                self.assertLess(np.linalg.norm(np.array(result['correction'])+delta),.5,(method,delta,result))
                self.assertTrue(np.all(np.abs(result['correction'])<=20))
                self.assertLessEqual(result['nfev'],300)
        truth=np.array([[0.,-1.,63.],[1.,0.,0.],[0.,0.,1.]])
        rotated=freeze_pair(labels(),np.rot90(labels(),k=-1),sample_id='synthetic/rotated')
        delta=np.array([5.,-2.])
        for method in ('B','C'):
            result=Objective(rotated,translation(delta)@truth,method).solve()
            self.assertLess(np.linalg.norm(np.array(result['correction'])+delta),.5)

    def test_06_class_identity_changes_ambiguous_contour_objective(self):
        a=np.zeros((64,64),np.int64)
        a[22:36,10:20]=1;a[22:36,30:40]=2
        pair=freeze_pair(a,a,sample_id='synthetic/ambiguity',budget=512)
        b=Objective(pair,translation([20.,0]),'B');c=Objective(pair,translation([20.,0]),'C')
        assert_fair(b,c)
        # The first object is shifted exactly onto the same-shaped wrong class.
        query=pair.optical.contours[0]+[20,0]
        db,_=query_distance(b.sar_fields[0],query,pair.sar.hw)
        dc,_=query_distance(c.sar_fields[0],query,pair.sar.hw)
        self.assertEqual(float(db.max()),0.)
        self.assertGreater(float(dc.mean()),5.)
        self.assertGreater(c.evaluate([0,0])[0],b.evaluate([0,0])[0])

    def test_07_single_common_pair_is_exactly_equivalent(self):
        a=np.zeros((64,64),np.int64);a[16:42,18:37]=1
        pair=freeze_pair(a,a,sample_id='synthetic/single')
        self.assertEqual(pair.status,'SINGLE_COMMON_PAIR')
        b=Objective(pair,translation([5,-2]),'B');c=Objective(pair,translation([5,-2]),'C');assert_fair(b,c)
        for u in ([0,0],[-5,2],[7,11]):self.assertEqual(b.evaluate(u),c.evaluate(u))
        rb=b.solve();rc=c.solve()
        for key in ('correction','objective','nfev','success','query_counts','matrix'):self.assertEqual(rb[key],rc[key])

    def test_08_out_of_bounds_nonfinite_missing_never_drop_queries(self):
        pair=freeze_pair(labels(),labels(),sample_id='synthetic/outside')
        for method in ('B','C'):
            objective=Objective(pair,np.eye(3),method)
            clean,_=objective.evaluate([0,0]);outside,counts=objective.evaluate([100,100])
            self.assertGreater(outside,clean+100.)
            self.assertEqual(counts['optical_to_sar']['total'],len(pair.optical.points))
            self.assertEqual(counts['optical_to_sar']['out_of_bounds'],len(pair.optical.points))
        field=distance_field([[1.5,1]],(4,4))
        distance,counts=query_distance(field,[[np.nan,0],[-1,1],[4,1]],(4,4))
        self.assertTrue(np.isfinite(distance).all());self.assertEqual(counts,dict(out_of_bounds=2,nonfinite=1,total=3))
        with self.assertRaises(ValueError):distance_field([], (4,4))
        empty=freeze_pair(np.zeros((4,4),int),np.ones((4,4),int),sample_id='empty')
        self.assertEqual(empty.status,'NO_COMMON_INTERFACE')
        self.assertEqual(run_pair(empty,np.eye(3),sample_id='empty'),[])
        with self.assertRaises(ValueError):Objective(empty,np.eye(3),'C')

    def test_09_B_C_fairness_frozen_sampling_and_full_contours(self):
        a=labels();b=a.copy();b[4:7,40:45]=9
        pair=freeze_pair(a,b,sample_id='synthetic/fair',budget=64)
        self.assertNotIn((0,9),pair.keys)
        self.assertEqual(len(pair.optical.points),64);self.assertEqual(len(pair.sar.points),64)
        self.assertGreater(sum(len(p) for p in pair.sar.contours),64)
        first=Objective(pair,np.eye(3),'B');second=Objective(pair,np.eye(3),'C')
        identity=assert_fair(first,second)
        for u in ([0,0],[10,10],[-20,20]):first.evaluate(u);second.evaluate(u)
        self.assertEqual(assert_fair(first,second),identity)
        repeat=freeze_pair(a,b,sample_id='synthetic/fair',budget=64)
        self.assertEqual(pair.identity,repeat.identity)
        with self.assertRaises(ValueError):pair.optical.points[0]=[0,0]
        wrong=Objective(pair,np.eye(3),'C',SolverConfig(xtol=.02))
        with self.assertRaises(ValueError):assert_fair(first,wrong)

    def test_10_half_pixel_field_exact_contour_and_interpolation_bound(self):
        points=np.array([[3.5,2],[7,5.5],[2,9.5]])
        field=distance_field(points,(12,12))
        sampled,_=query_distance(field,points,(12,12));np.testing.assert_array_equal(sampled,0.)
        query=np.random.default_rng(2026).uniform(0,11,(100,2))
        actual=np.linalg.norm(query[:,None]-points[None],axis=-1).min(1)
        interpolated,_=query_distance(field,query,(12,12))
        self.assertLessEqual(float(np.max(np.abs(actual-interpolated))),math.sqrt(2)/4+1e-12)

    def test_11_fixed25_trials_grid_metric_and_pair_aggregation(self):
        trials=perturbations();self.assertEqual(len(trials),25)
        self.assertEqual(sum(t['magnitude']==0 for t in trials),1)
        truth=np.array([[.95,.04,1],[0,1.,2],[0,0,1]])
        grid=evaluation_grid(truth,(64,64),(64,64))
        self.assertAlmostEqual(grid_error(translation([3,4])@truth,truth,grid),5.)
        fake=[]
        for sample,base in [('a',0.),('b',10.)]:
            for t in trials:
                for method in ('A','B','C'):
                    fake.append(dict(sample_id=sample,method=method,**t,initial_error_px=t['magnitude'],
                        final_error_px=base+{'A':2,'B':1,'C':.5}[method],change='unchanged',common_pair_count=2))
        pair_rows,summary=aggregate_trials(fake,['a','b','unavailable'])
        self.assertEqual(len(pair_rows),24)
        for s in summary:
            self.assertEqual(s['planned_pairs'],3);self.assertEqual(s['evaluable_pairs'],2)
            self.assertEqual(s['mean_error_px']['C'],5.5);self.assertEqual(s['paired_C_minus_B_px'],-.5)
        with self.assertRaises(ValueError):aggregate_trials(fake+[fake[0]],['a','b'])
        with self.assertRaises(ValueError):aggregate_trials(fake,['a'])

    def test_12_real_access_guard_and_synthetic_image_access_log(self):
        from lightmatch.experiments.semantic_access import canonical
        rows=[dict(pair_id=f'train/{i:04}',optical_path=f'{i}.png',sar_path=f'{i}s.png',optical_sha256=str(i),sar_sha256='s'+str(i)) for i in range(1500)]
        plan=dict(roles=dict(module_train=list(reversed(rows)),module_val=[dict(pair_id='val/0',optical_sha256='val',sar_sha256='vals')],module_test=[dict(pair_id='test/0',optical_sha256='test',sar_sha256='tests')]))
        manifest=make_sample_manifest(plan);self.assertEqual(manifest,make_sample_manifest(plan))
        self.assertEqual(len(manifest['samples']),30)
        self.assertEqual([r['pair_id'] for r in manifest['samples']],sorted(r['pair_id'] for r in manifest['samples']))
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);log=root/'access.jsonl'
            # Allowed synthetic fixture is written to a temporary directory only.
            import cv2,hashlib
            sample=manifest['samples'][0];path=root/sample['optical_path']
            cv2.imwrite(str(path),np.zeros((256,256),np.uint8))
            sample['optical_sha256']=hashlib.sha256(path.read_bytes()).hexdigest()
            manifest['samples_canonical_sha256']=canonical(manifest['samples'])
            access=Train30Access(manifest,root,log)
            with patch.object(Path,'read_bytes',side_effect=AssertionError('Forbidden image file access')):
                for pair_id in ('val/0','test/0',next(r['pair_id'] for r in rows if r not in manifest['samples'])):
                    with self.assertRaises(PermissionError):access.read(pair_id,'optical')
            image=access.read(sample['pair_id'],'optical')
            self.assertEqual(image.shape,(256,256));self.assertEqual(access.audit()['read_attempts'],1)
            self.assertTrue(all(json.loads(line)['pair_id'] in {r['pair_id'] for r in manifest['samples']} for line in log.read_text().splitlines()))

    def test_13_full25_perturbations_A_B_C_and_pairwise_outputs(self):
        pair=freeze_pair(labels(),labels(),sample_id='synthetic/full')
        rows=run_pair(pair,np.eye(3),sample_id='synthetic/full')
        self.assertEqual(len(rows),75)
        self.assertEqual(len({(r['trial'],r['method']) for r in rows}),75)
        for row in rows:
            self.assertAlmostEqual(row['initial_error_px'],row['magnitude'])
            if row['method']=='A':self.assertEqual(row['initial_error_px'],row['final_error_px'])
            else:self.assertLessEqual(row['nfev'],300)
        paired,summary=aggregate_trials(rows,['synthetic/full'])
        self.assertEqual(len(paired),12);self.assertEqual(len(summary),4)
        self.assertTrue(all(r['evaluable_pairs']==1 for r in summary))


if __name__=='__main__':
    import math
    unittest.main(verbosity=2)
