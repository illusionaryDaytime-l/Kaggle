"""Compare the standalone controller with the frozen four-module reference."""
import ast
from contextlib import chdir
from datetime import datetime, timedelta
import json
import os
from pathlib import Path
import re
import shutil
import sys
import tempfile
import time
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.dont_write_bytecode = True
import numpy as np

from experiments.run_v4_ablations_colab import check_action
from experiments.v4_refined_candidates import RefinedPolicy
from policies.energy_balanced_v4 import FlowSlabMpcPolicy


class Reference(RefinedPolicy):
    modules = frozenset({'M4a', 'R1a', 'R2b', 'R5'})


def difference(left, right):
    if isinstance(left, dict):
        assert left.keys() == right.keys(), left.keys() ^ right.keys()
        return max((difference(left[k], right[k]) for k in left), default=0.)
    if left is None or isinstance(left, str):
        assert left == right
        return 0.
    return float(np.max(np.abs(np.asarray(left, dtype=float) - np.asarray(right, dtype=float))))


class FreezeTests(unittest.TestCase):
    def test_standalone(self):
        src = (ROOT/'policies/energy_balanced_v4.py').read_text()
        self.assertTrue(src.startswith((ROOT/'policies/energy_balanced_v3.py').read_text()))
        for node in ast.walk(ast.parse(src)):
            if isinstance(node, ast.Import):
                modules = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom):
                self.assertEqual(node.level, 0)
                modules = [node.module]
            else:
                continue
            self.assertTrue(all(m.split('.')[0] in sys.stdlib_module_names | {'numpy'} for m in modules))
        self.assertEqual(FlowSlabMpcPolicy.modules, Reference.modules)

    def test_paired_episodes(self):
        key = 'building_train_1/fairbanks_1'
        with tempfile.TemporaryDirectory() as tmp:
            kit = Path(tmp)/'starter-kit'
            shutil.copytree(ROOT/'starter-kit', kit, ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
            sys.path.insert(0, str(kit))
            os.environ['NUMBA_CACHE_DIR'] = str(Path(tmp)/'numba')
            try:
                with chdir(kit):
                    from smart_buildings import evaluate as ev
                    folder = kit/'smart_buildings/training_scenarios'/key
                    cfg = folder/'config.gin'
                    for steps in (48, 24):
                        if steps == 24:
                            def workday(m):
                                ts = datetime.fromisoformat(m[1]) + timedelta(days=2)
                                return f"start_timestamp = '{ts:%Y-%m-%d} 05:00'"
                            cfg.write_text(re.sub(r"start_timestamp = '([^']+)'", workday, cfg.read_text(), count=1))
                        env = ev.load_hybrid_environment(cfg)
                        env.metrics_path = None
                        env._occupancy_normalization_constant = 125.
                        meta = ev.create_building_meta_data(env, folder)
                        spec = env.action_spec()
                        frozen, reference = (cls(meta, spec) for cls in (FlowSlabMpcPolicy, Reference))
                        obs, _ = env.reset()
                        latency, action_diff, diag_diff, state_diff = [], [], [], []
                        for i in range(steps):
                            started = time.perf_counter_ns()
                            actual = frozen.get_action(obs)
                            latency.append((time.perf_counter_ns()-started)/1e6)
                            expected = reference.get_action(obs)
                            check_action(actual, spec)
                            action_diff.append(difference(actual, expected))
                            stats = {**reference.experiment_diagnostics(), **reference.activity}
                            stats.setdefault('slab_fit_zone_steps', 0)
                            diag_diff.append(difference(frozen.experiment_diagnostics(), stats))
                            state_diff.append(difference(frozen.history[-1], reference.history[-1]))
                            obs, reward, done, truncated, _ = env.step(ev.validate_action(actual, spec))
                            self.assertTrue(np.isfinite(reward) and not (done or truncated))
                        result = dict(steps=steps, scenario=key, max_action_diff=max(action_diff),
                                      max_diagnostic_diff=max(diag_diff), max_history_diff=max(state_diff),
                                      median_ms=float(np.median(latency)), p95_ms=float(np.percentile(latency, 95)),
                                      date_shift_days=2 if steps==24 else 0)
                        print('FREEZE_TEST '+json.dumps(result), flush=True)
                        self.assertLess(max(*action_diff, *diag_diff, *state_diff), 1e-12)
                        if steps == 48:
                            self.assertLess(result['median_ms'], 5.)
            finally:
                sys.path.remove(str(kit))


if __name__ == '__main__':
    unittest.main()
