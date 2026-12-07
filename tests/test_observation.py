import copy
import json
import random
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

import numpy as np
import torch

from common import setup, synthetic
from lightmatch.losses.supervision import direction_labels
from lightmatch.models.matcher import LightMatch
from lightmatch.observation import (
    ObservationRequest, build_observation, fixed_window_diagnostic,
    summarize_observations, write_jsonl,
)


def _state(model):
    return {key: value.detach().clone() for key, value in model.state_dict().items()}


def _same(test, left, right):
    if isinstance(left, torch.Tensor):
        test.assertTrue(torch.equal(left, right))
    elif isinstance(left, dict):
        test.assertEqual(set(left), set(right))
        for key in left:
            _same(test, left[key], right[key])
    else:
        test.assertEqual(left, right)


class ObservationInterface(unittest.TestCase):
    def setUp(self):
        self.cfg = setup()
        self.data, self.matrix = synthetic(size=64)

    def _positive(self, model, data, matrix):
        model.eval()
        with torch.no_grad():
            f0 = model.backbone(data['image0'], data['image_valid_mask0'], 'optical')
            f1 = model.backbone(data['image1'], data['image_valid_mask1'], 'sar')
        return direction_labels(f0['coarse_xy'], f1['coarse_xy'],
                                data['image_valid_mask0'], data['image_valid_mask1'],
                                matrix, self.cfg['supervision'])['positive']

    def test_off_mode_preserves_outputs_rng_and_state(self):
        model = LightMatch(self.cfg).eval()
        before_state = _state(model)
        torch_state = torch.get_rng_state().clone()
        random_state = random.getstate()
        np_state = np.random.get_state()
        with torch.inference_mode():
            plain = model(**self.data)
            torch.set_rng_state(torch_state)
            observed_off = model(**self.data, observation=ObservationRequest(mode='off'))
        for key in ('source_xy', 'target_xy', 'confidence', 'valid', 'coarse_ids'):
            self.assertTrue(torch.equal(plain[key], observed_off[key]))
        self.assertNotIn('observation_capture', plain)
        self.assertNotIn('observation_capture', observed_off)
        _same(self, before_state, _state(model))
        self.assertTrue(torch.equal(torch_state, torch.get_rng_state()))
        self.assertEqual(random_state, random.getstate())
        np.testing.assert_array_equal(np_state[1], np.random.get_state()[1])

    def test_scalar_capture_is_detached_and_does_not_change_prediction(self):
        model = LightMatch(self.cfg).eval()
        request = ObservationRequest(mode='scalar')
        with torch.inference_mode():
            plain = model(**self.data)
            captured = model(**self.data, observation=request)
        for key in ('source_xy', 'target_xy', 'confidence', 'valid', 'coarse_ids'):
            self.assertTrue(torch.equal(plain[key], captured[key]))
        payload = captured['observation_capture']
        self.assertTrue(payload)
        self.assertTrue(all(not value.requires_grad for value in payload.values() if isinstance(value, torch.Tensor)))
        self.assertTrue(all(value.grad_fn is None for value in payload.values() if isinstance(value, torch.Tensor)))

    def test_ranking_report_handles_multi_positive_and_ties(self):
        from lightmatch.observation import coarse_ranking_report
        capture = dict(
            coarse_before0=torch.tensor([[1., 0.], [0., 1.]]),
            coarse_before1=torch.tensor([[1., 0.], [0., 1.], [1., 1.]]),
            coarse_after0=torch.tensor([[1., 0.], [0., 1.]]),
            coarse_after1=torch.tensor([[1., 0.], [0., 1.], [1., 1.]]),
            source_valid0=torch.ones(2, dtype=torch.bool),
            source_valid1=torch.ones(3, dtype=torch.bool),
            source_xy0=torch.zeros(2, 2), source_xy1=torch.zeros(3, 2),
        )
        positive = torch.tensor([[True, True, False], [False, True, False]])
        report = coarse_ranking_report(capture, positive, top_k=5)
        self.assertEqual(report['before']['denominator'], 2)
        self.assertEqual(report['before']['rank1_numerator'], 2)
        self.assertEqual(report['before']['topk_numerator'], 2)
        self.assertEqual(report['before']['unknown_source_count'], 0)
        self.assertFalse(report['used_for_candidate_selection'])

    def test_training_gradients_match_with_observation_capture(self):
        from train import optimizer_for
        from lightmatch.losses.supervision import training_loss
        model_a = LightMatch(self.cfg).train()
        model_b = LightMatch(self.cfg).train()
        model_b.load_state_dict(model_a.state_dict())
        request = ObservationRequest(mode='detail', detail_limit=3)
        masks = (self.data['image_valid_mask0'], self.data['image_valid_mask1'])
        identity = dict(seed=self.cfg['seed'], pair_id='observation/synthetic', presentation_token=0)
        out_a = model_a(**self.data)
        out_b = model_b(**self.data, observation=request)
        loss_a, _ = training_loss(model_a, out_a, self.matrix, sampling_identity=identity,
                                  supervision_support_masks=masks)
        loss_b, _ = training_loss(model_b, out_b, self.matrix, sampling_identity=identity,
                                  supervision_support_masks=masks)
        loss_a.backward(); loss_b.backward()
        self.assertTrue(torch.equal(loss_a, loss_b))
        for (name_a, p_a), (name_b, p_b) in zip(model_a.named_parameters(), model_b.named_parameters()):
            self.assertEqual(name_a, name_b)
            if p_a.grad is None:
                self.assertIsNone(p_b.grad)
            else:
                self.assertTrue(torch.equal(p_a.grad, p_b.grad), name_a)
        self.assertTrue(all(not value.requires_grad for value in out_b['observation_capture'].values()
                            if isinstance(value, torch.Tensor)))

    def test_candidate_and_local_reports_use_native_only_and_bounded_details(self):
        model = LightMatch(self.cfg).eval()
        request = ObservationRequest(mode='detail', detail_limit=2)
        with torch.inference_mode():
            output = model(**self.data, observation=request)
        positive = self._positive(model, self.data, self.matrix)
        masks = (self.data['image_valid_mask0'], self.data['image_valid_mask1'])
        record = build_observation(output, request, source_positive=positive,
                                   reference=self.matrix, supervision_masks=masks,
                                   sample_id='synthetic/observation', detail_limit=2)
        self.assertEqual(record['candidate']['path'], 'native_inference_candidates')
        self.assertLessEqual(len(record['candidate']['details']), 2)
        self.assertEqual(record['candidate']['candidate_count'], len(output['coarse_ids']))
        self.assertTrue(record['candidate']['detail_truncated'])
        self.assertEqual(record['local']['detail_actual_count'], min(2, record['local']['windows']))
        self.assertIn('supervised_error_px', record['local'])
        self.assertEqual(record['paths']['auxiliary'], 'training_loss_only')

    def test_fixed_windows_reuse_existing_local_path_and_bound_details(self):
        model = LightMatch(self.cfg).eval()
        with torch.inference_mode():
            output = model(**self.data)
        f0, f1 = output['features']
        source = f0['coarse_xy'][:3]
        target = f1['coarse_xy'][:3]
        result = fixed_window_diagnostic(model, (f0, f1), source, target,
                                         (self.data['image_valid_mask0'], self.data['image_valid_mask1']),
                                         detail_limit=2)
        self.assertEqual(result['path'], 'fixed_common_windows')
        self.assertEqual(result['window_count'], 3)
        self.assertEqual(result['detail_actual_count'], 2)
        self.assertTrue(result['detail_truncated'])
        self.assertEqual(len(result['detail']), 2)
        self.assertEqual(tuple(result['source_input'].shape), (3, 2))

    def test_summary_uses_total_numerator_denominator_and_jsonl_is_finite(self):
        records = [
            dict(output_status='ok', candidate=dict(effective_coverage_numerator=1,
                effective_coverage_denominator=2, condition_window_inside_count=1, candidate_count=2),
                local=dict(windows=2, supervised_error_px=dict(values=[1., 3.]))),
            dict(output_status='no_valid_matches', candidate=dict(effective_coverage_numerator=0,
                effective_coverage_denominator=1, condition_window_inside_count=0, candidate_count=1),
                local=dict(windows=1, supervised_error_px=dict(values=[]))),
        ]
        summary = summarize_observations(records)
        self.assertEqual(summary['candidate_coverage'], dict(numerator=1, denominator=3, ratio=1/3))
        self.assertEqual(summary['candidate_condition_window'], dict(numerator=1, denominator=3, ratio=1/3))
        self.assertEqual(summary['native_supervised_errors']['count'], 2)
        with self.subTest('jsonl'):
            import tempfile
            with tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / 'records.jsonl'
                write_jsonl(path, records)
                self.assertEqual(len(path.read_text().splitlines()), 2)
                json.loads(path.read_text().splitlines()[0])


if __name__ == '__main__':
    unittest.main(verbosity=2)
