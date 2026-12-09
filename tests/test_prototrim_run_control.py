"""Synthetic control-plane checks; no datasets, real images, or GPU contexts."""
import copy
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
SPEC = importlib.util.spec_from_file_location("paired_run", ROOT / "scripts/train_prototrim_pair.py")
run = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(run)


class PairedRunControlTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)

    def test_config_and_exact_original_common_state(self):
        configs = run.frozen_configs()
        a = copy.deepcopy(configs["A"])
        a["context"]["mamba_layers"] = 0
        self.assertEqual(a, configs["B"])
        self.assertFalse(configs["A"]["semantic"]["enabled"])
        models, shared, extra = run.build_initial_models(configs)
        self.assertTrue(extra)
        self.assertTrue(all(k.startswith("context.mamba.") for k in extra))
        self.assertEqual(shared, run.cpu_state_hash(models["B"].state_dict()))
        for key, value in models["B"].state_dict().items():
            self.assertTrue(torch.equal(value, models["A"].state_dict()[key]))
        run.check_aliases(models["A"])
        run.check_aliases(models["B"])

    def test_fixed_schedule_and_zero_coverage_guards(self):
        from lightmatch.fixed_recipe import update_lr
        self.assertEqual(update_lr(0, 375), 1e-6)
        self.assertEqual(update_lr(374, 375), 1e-4)
        self.assertEqual(update_lr(375, 375), 1e-4)
        self.assertEqual(update_lr(11249, 375), 1e-6)
        with self.assertRaises(ValueError):
            update_lr(11250, 375)
        run.coverage_guard(dict(coarse_rows=1, native_fine_targets=0, training_only_fine_targets=1))
        for coarse, native, aux in ((0, 1, 1), (1, 0, 0)):
            with self.assertRaises(RuntimeError):
                run.coverage_guard(dict(coarse_rows=coarse, native_fine_targets=native,
                                        training_only_fine_targets=aux))

    def test_atomic_recovery_and_log_reconciliation(self):
        from lightmatch.fixed_recipe import save_run_checkpoint, load_run_checkpoint, capture_rng
        class Shared(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.a = torch.nn.Linear(3, 3)
                self.b = torch.nn.Linear(3, 3)
                self.b.weight = self.a.weight
            def forward(self, x):
                return self.a(x) + self.b(x)
        run.reseed()
        model = Shared()
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
        identity = {k: k for k in ("code_commit", "source_tree_sha256", "config_sha256",
                                  "protocol_sha256", "data_identity", "run_plan_sha256")}
        model(torch.rand(4, 3)).square().mean().backward()
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        record = dict(update=0, loss=1.0)
        progress = dict(updates=1, last_record=record)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            save_run_checkpoint(path / "recovery.pt", model, optimizer, progress, identity, "cpu")
            x = torch.rand(4, 3)
            model(x).square().mean().backward()
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            final = run.cpu_state_hash(model.state_dict())
            restored = Shared()
            other = torch.optim.AdamW(restored.parameters(), lr=1e-4, weight_decay=1e-4)
            state = load_run_checkpoint(path / "recovery.pt", restored, other, identity, "cpu")
            self.assertIs(restored.a.weight, restored.b.weight)
            self.assertEqual(state["updates"], 1)
            x2 = torch.rand(4, 3)
            self.assertTrue(torch.equal(x, x2))
            restored(x2).square().mean().backward()
            other.step()
            self.assertEqual(run.cpu_state_hash(restored.state_dict()), final)
            for p1, p2 in zip(optimizer.state.values(), other.state.values()):
                for name in p1:
                    self.assertTrue(torch.equal(p1[name], p2[name]))
            log = path / "updates.jsonl"
            log.write_text("")
            run.reconcile_log(log, progress)
            self.assertEqual(json.loads(log.read_text()), record)
            log.write_text(json.dumps(record) + '\n{"update":')
            run.reconcile_log(log, progress)
            self.assertEqual(json.loads(log.read_text()), record)
            log.write_text(json.dumps(record) + '\n' + json.dumps(dict(update=0, loss=2)) + '\n')
            with self.assertRaises(RuntimeError):
                run.reconcile_log(log, progress)


if __name__ == "__main__":
    unittest.main(verbosity=2)
