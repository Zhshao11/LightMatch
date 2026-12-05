import sys,unittest
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts')]
import numpy as np,torch
from common import setup
from lightmatch.evaluation.adapter import ResourcePair,prepare_image_pair,resource_bundle
from lightmatch.evaluation import registration_metrics as core
from lightmatch.data.inputs import MASK_POLICY
from lightmatch.data.protocol import module_resource_manifest
from lightmatch.models.matcher import LightMatch

class ResourceMasks(unittest.TestCase):
    def test_public_filter_support_is_not_network_input(self):
        image=np.zeros((32,32),np.uint8);valid=np.ones((32,32),bool)
        evaluation=valid.copy();evaluation[:,:8]=False
        pair=ResourcePair('synthetic',image,image,valid,valid,valid,evaluation)
        prepared=prepare_image_pair(pair,'cpu')
        self.assertTrue(prepared['image_valid_mask1'].all())
        self.assertIs(pair.mask1,pair.evaluation_support_mask1)
        _,_,_,indices=core.filter_initial_matches([[4,4],[12,12]],[[4,4],[12,12]],mask0=pair.mask0,mask1=pair.mask1,width=32,height=32)
        self.assertEqual(indices.tolist(),[1])
        other=ResourcePair('synthetic',image,image,valid,valid,valid,np.zeros_like(valid))
        for key,value in prepared.items():self.assertTrue(torch.equal(value,prepare_image_pair(other,'cpu')[key]))
    def test_module_eight_requires_explicit_mask_roles_and_saved_support(self):
        cfg=setup();model=LightMatch(cfg);manifest=module_resource_manifest(ROOT)
        image=np.zeros((256,256),np.uint8);valid=np.ones((256,256),bool)
        samples=[]
        for record in manifest['ordered_instances']:
            masks=core.reference_support(record['instance']['A_forward'])
            samples.append(ResourcePair(record['record']['pair_id'],image,image,valid,valid,*masks))
        metadata=dict(resource_scope=manifest['profile_id'],checkpoint_sha256='synthetic-contract-no-real-images',
                      input_mask_policy=MASK_POLICY,resource_manifest_sha256=manifest['manifest_sha256'])
        bundle=resource_bundle(model,samples,metadata)
        self.assertEqual(len(bundle['samples']),8)
        legacy=[core.InferencePair(p.pair_id,p.image0,p.image1,p.mask0,p.mask1) for p in samples]
        with self.assertRaises(ValueError):resource_bundle(model,legacy,metadata)
        wrong=[ResourcePair(p.pair_id,p.image0,p.image1,p.image_valid_mask0,p.image_valid_mask1,p.evaluation_support_mask0,valid) for p in samples]
        with self.assertRaises(ValueError):resource_bundle(model,wrong,metadata)

if __name__=='__main__':unittest.main(verbosity=2)
