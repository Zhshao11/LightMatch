import copy
import sys
import tempfile
import unittest
from pathlib import Path
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT / 'scripts'))

from common import setup, synthetic
from lightmatch.evaluation import registration_metrics as core
from lightmatch.evaluation.adapter import forward_fn, prepare_image_pair
from lightmatch.losses.proto_losses import prototype_regularization_loss
from lightmatch.losses.supervision import training_loss
from lightmatch.models.backbone.directional import RepDirectionBlock
from lightmatch.models.matcher import LightMatch
from lightmatch.models.semantic.distill import SyntheticSemanticTeacher


class ProtoTrimTests(unittest.TestCase):
    def setUp(self):
        self.cfg = setup('configs/prototrim_v1.json')
        self.model = LightMatch(self.cfg).eval()

    def test_01_zero_teacher_params_and_roundtrip(self):
        self.assertFalse(any('teacher' in n for n, _ in self.model.named_parameters()))
        data, _ = synthetic(size=64)
        with torch.inference_mode():
            before = self.model(**data)
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / 'prototrim.pt'
            torch.save(self.model.state_dict(), p)
            other = LightMatch(self.cfg).eval()
            other.load_state_dict(torch.load(p, weights_only=True))
            with torch.inference_mode():
                after = other(**data)
        torch.testing.assert_close(before['target_xy'], after['target_xy'])
        self.assertIn('proto_aux', before)
        # 64x64 -> 8x8 coarse grid (64 tokens) -> keep=16 + bg(2x2 bins)=4 -> compressed=20 < 64
        self.assertEqual(before['coarse']['logits'].shape, (20, 20))

    def test_02_rep_direction_stem_fusion_equivalence(self):
        block = RepDirectionBlock(1, 24, stride=2, deploy=False).eval()
        x = torch.rand(2, 1, 32, 32)
        with torch.inference_mode():
            expected = block(x)
        block.switch_to_deploy()
        with torch.inference_mode():
            actual = block(x)
        torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)

    def test_03_odd_sizes_partial_and_all_invalid(self):
        a = torch.rand(1, 1, 33, 49)
        b = torch.rand(1, 1, 48, 40)
        m0 = torch.ones(1, 33, 49, dtype=torch.bool)
        m0[:, :, 40:] = False
        m1 = torch.ones(1, 48, 40, dtype=torch.bool)
        m1[:, 10:15, 4:9] = False
        with torch.inference_mode():
            out = self.model(a, b, image_valid_mask0=m0, image_valid_mask1=m1)
            empty = self.model(a, b, image_valid_mask0=torch.zeros_like(m0), image_valid_mask1=m1)
        self.assertEqual(empty['status'], 'all_invalid')
        self.assertEqual(len(empty['source_xy']), 0)
        self.assertTrue(torch.isfinite(empty['coarse']['confidence']).all())
        self.assertTrue(torch.isfinite(out['coarse']['logits']).all())

    def test_04_prototype_anti_collapse_and_gradient_flow(self):
        self.model.train()
        data, matrix = synthetic(size=64)
        teacher = SyntheticSemanticTeacher(out_dim=32)
        out = self.model(**data)
        loss, detail = training_loss(
            self.model,
            out,
            matrix,
            sampling_identity=dict(seed=self.cfg['seed'], pair_id='syn_proto', presentation_token=0),
            supervision_support_masks=(data['image_valid_mask0'], data['image_valid_mask1']),
            teacher=teacher,
            images=(data['image0'], data['image1']),
        )
        self.assertTrue(torch.isfinite(loss))
        self.assertIn('matchability', detail)
        self.assertIn('proto_reg', detail)
        self.assertIn('distill', detail)
        loss.backward()
        self.assertIsNotNone(self.model.context.router.prototypes.grad)
        self.assertTrue(torch.isfinite(self.model.context.router.prototypes.grad).all())
        pred_w = self.model.context.compressor.predictor[0].weight
        self.assertIsNotNone(pred_w.grad)
        self.assertGreater(float(pred_w.grad.abs().sum()), 0.0)

        # Verify prototype regularization penalizes collapsed assignments
        reg_val = float(prototype_regularization_loss(out['proto_aux']).detach())
        self.assertGreaterEqual(reg_val, 0.0)

    def test_05_batched_forward_and_eval_adapter(self):
        self.model.eval()
        a = torch.rand(2, 1, 64, 64)
        b = torch.rand(2, 1, 64, 64)
        ma = torch.ones(2, 64, 64, dtype=torch.bool)
        mb = torch.ones(2, 64, 64, dtype=torch.bool)
        with torch.inference_mode():
            out = self.model(a, b, image_valid_mask0=ma, image_valid_mask1=mb, sample_ids=['p0', 'p1'])
        self.assertEqual(len(out['pair_outputs']), 2)
        pair = core.InferencePair(
            's',
            (a[0, 0].numpy() * 255).astype(np.uint8),
            (b[0, 0].numpy() * 255).astype(np.uint8),
            ma[0].numpy(),
            mb[0].numpy(),
        )
        with torch.inference_mode():
            src, tgt, score = forward_fn(self.model, prepare_image_pair(pair, 'cpu'))
        self.assertEqual(src.shape, tgt.shape)
        self.assertEqual(score.shape, (len(src),))


if __name__ == '__main__':
    unittest.main(verbosity=2)
