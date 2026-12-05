"""Standalone freeze checks against Task 009, using a disposable simulator copy."""
import ast
from contextlib import chdir
import hashlib
import json
import os
from pathlib import Path
import random
import re
import shutil
import sys
import tempfile
import time
import unittest

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.dont_write_bytecode = True
from experiments.run_v4_ablations_colab import check_action
from experiments.test_energy_balanced_v4 import difference
from experiments.v5_v2_candidates import V5_B7_AdvisorPreV2, WEIGHTS
from policies import energy_balanced_v5 as frozen


class FreezeTests(unittest.TestCase):
    def test_source_and_weights(self):
        source = Path(frozen.__file__).read_text()
        v4 = (ROOT / 'policies/energy_balanced_v4.py').read_text()
        self.assertTrue(source.startswith(v4.rsplit('Policy = FlowSlabMpcPolicy', 1)[0]))
        allowed = {'__future__', 'base64', 'collections', 'copy', 'hashlib', 'json', 'math',
                   're', 'typing', 'zlib', 'numpy'}
        for node in ast.walk(ast.parse(source)):
            if isinstance(node, ast.Import):
                self.assertTrue(all(alias.name in allowed for alias in node.names))
            elif isinstance(node, ast.ImportFrom):
                self.assertEqual(node.level, 0)
                self.assertIn(node.module, allowed)
        self.assertIs(frozen.Policy, frozen.NeuralHybridMpcPolicy)
        self.assertEqual(frozen.Policy.name, 'energy_balanced_v5')
        fingerprints = json.loads((ROOT / 'results/v5_v2_ablations/checkpoint.json').read_text())['sha256']
        for filename in ('policies/energy_balanced_v4.py', 'experiments/v5_models.py',
                         'experiments/v5_v2_candidates.py', str(WEIGHTS.relative_to(ROOT))):
            self.assertEqual(hashlib.sha256((ROOT / filename).read_bytes()).hexdigest(), fingerprints[filename])
        self.assertEqual(frozen.EMBEDDED_WEIGHTS_JSON.encode(), WEIGHTS.read_bytes())
        envelope = json.loads(frozen.EMBEDDED_WEIGHTS_JSON)
        frozen.V5NeuralRuntime(envelope)
        with self.assertRaises(ValueError):
            frozen.V5NeuralRuntime(dict(envelope, sha256='0' * 64))
        print('WEIGHTS', frozen.WEIGHTS_SHA256, 'JSON', hashlib.sha256(WEIGHTS.read_bytes()).hexdigest())

    def test_simulator(self):
        with tempfile.TemporaryDirectory() as tmp:
            kit = Path(tmp) / 'starter-kit'
            shutil.copytree(ROOT / 'starter-kit', kit, ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
            os.environ['NUMBA_CACHE_DIR'] = str(Path(tmp) / 'numba')
            sys.path.insert(0, str(kit))
            try:
                with chdir(kit):
                    from smart_buildings import evaluate as ev, run_floor_generator as fg
                    from smart_buildings.smart_control.utils import scenario_generator as sg
                    folder = kit / 'smart_buildings/training_scenarios/building_train_1/fairbanks_1'
                    for steps, hour in ((48, 3), (24, 5)):
                        self.rollout(ev, folder, hour, steps, paired=True)
                    # Same 40-zone topology, warmup and 24-hour latency sample as Task 009.
                    building = Path(tmp) / 'building.yaml'
                    building.write_text(yaml.safe_dump(fg.build_config(900, 'latency_40', 'composite')))
                    case = sg.load_scenario_from_parts(str(building), 'denver_2', tmp)
                    generated = Path(sg.generate_scenario_from_config(case)['output_dir'])
                    self.rollout(ev, generated, 1, 312, paired=False)
            finally:
                sys.path.remove(str(kit))

    def rollout(self, ev, folder, hour, steps, paired):
        config = folder / 'config.gin'
        # Choose a working Tuesday within the weather strip for each generated scenario.
        from datetime import datetime, timedelta
        def tuesday(match):
            start = datetime.fromisoformat(match[1])
            date = start + timedelta(days=(1 - start.weekday()) % 7)
            return f"start_timestamp = '{date:%Y-%m-%d} {hour:02d}:00'"
        config.write_text(re.sub(r"start_timestamp = '([^']+)'", tuesday, config.read_text(), count=1))
        random.seed(0)
        np.random.seed(0)
        env = ev.load_hybrid_environment(config)
        env.metrics_path = None
        env._occupancy_normalization_constant = 125.
        spec = env.action_spec()
        meta = ev.create_building_meta_data(env, folder)
        policy = frozen.Policy(meta, spec)
        reference = V5_B7_AdvisorPreV2(meta, spec) if paired else None
        obs, _ = env.reset()
        latency, advisor_steps, max_diff = [], 0, 0.
        for i in range(steps):
            start = time.perf_counter_ns()
            actual = policy.get_action(obs)
            elapsed = (time.perf_counter_ns() - start) / 1e6
            check_action(actual, spec)
            if paired:
                expected = reference.get_action(obs)
                max_diff = max(max_diff, difference(actual, expected),
                               difference(policy.history[-1], reference.history[-1]),
                               difference(policy.experiment_diagnostics(), reference.experiment_diagnostics()),
                               difference(policy.neural_prefit, reference.neural_prefit))
                meta = policy.step_meta
                advisor_steps += int(2 <= meta['hour'] < 6 and 0 < meta['rem_to_start_h'] <= 4)
            elif i >= 24:
                latency.append(elapsed)
            obs, reward, done, truncated, _ = env.step(ev.validate_action(actual, spec))
            self.assertTrue(np.isfinite(reward) and not (done or truncated))
        if paired:
            print(f'PAIRED steps={steps} advisor_steps={advisor_steps} max_diff={max_diff}', flush=True)
            self.assertGreater(advisor_steps, 0)
            self.assertLess(max_diff, 1e-12)
        else:
            self.assertEqual(policy.n_zones, 40)
            print(f'LATENCY n={len(latency)} median_ms={np.median(latency):.6f} '
                  f'p95_ms={np.percentile(latency, 95):.6f}', flush=True)
            self.assertLess(np.median(latency), 3.)


if __name__ == '__main__':
    unittest.main()
