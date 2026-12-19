"""Unit, compliance, tamper, BLAS-guard, bit-exact parity, and notebook-sync tests for ThermoBalance v15.

Run with:
    python -m unittest experiments.test_energy_balanced_v15
"""
from __future__ import annotations

import ast
import base64
import hashlib
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import unittest
from unittest.mock import patch
import zlib

ROOT = Path(__file__).resolve().parents[1]
KIT = ROOT / "starter-kit"
for p in (str(ROOT), str(KIT)):
    if p not in sys.path:
        sys.path.insert(0, p)

import numpy as np
from policies import energy_balanced_v14 as v14
from policies import energy_balanced_v15 as v15

PAYLOAD_SHA = "b0d14ff2bd1041445c8d28e01dcafac086eddab7c868932a2a78158c184ec97a"


def _action_equal(a: dict, b: dict) -> bool:
    if a.keys() != b.keys():
        return False
    for key in a:
        x, y = np.asarray(a[key]), np.asarray(b[key])
        if x.shape != y.shape or x.dtype != y.dtype or x.tobytes() != y.tobytes():
            return False
    return True


class StandaloneComplianceTests(unittest.TestCase):
    def test_ast_and_stdlib_numpy_only(self):
        src = Path(v15.__file__).read_text(encoding="utf-8")
        tree = ast.parse(src)
        imports = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for a in node.names:
                    imports.add(a.name.split(".")[0])
            elif isinstance(node, ast.ImportFrom) and node.module:
                imports.add(node.module.split(".")[0])
        non_stdlib = sorted(m for m in imports if m not in sys.stdlib_module_names)
        self.assertEqual(non_stdlib, ["numpy"])
        self.assertIs(v15.Policy, v15.ThermoBalanceV15Policy)

    def test_v14_prefix_preserved_verbatim(self):
        v14_src = (ROOT / "policies/energy_balanced_v14.py").read_text(encoding="utf-8")
        v15_src = Path(v15.__file__).read_text(encoding="utf-8")
        v14_prefix = v14_src.rsplit("\nPolicy = ThermoBalanceV14Policy\n", 1)[0]
        self.assertTrue(v15_src.startswith(v14_prefix))

    def test_blas_single_thread_guard(self):
        probe = (
            "import json, os, sys\n"
            "import numpy as np\n"
            "from threadpoolctl import threadpool_info\n"
            "before = [p.get('num_threads') for p in threadpool_info() if p.get('user_api') == 'blas']\n"
            f"sys.path.insert(0, {str(ROOT)!r})\n"
            "from policies import energy_balanced_v15\n"
            "after = [p.get('num_threads') for p in threadpool_info() if p.get('user_api') == 'blas']\n"
            "env_vals = {k: os.environ.get(k) for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS')}\n"
            "print(json.dumps({'before': before, 'after': after, 'env': env_vals}))\n"
        )
        env = dict(
            os.environ,
            OPENBLAS_NUM_THREADS="4",
            OMP_NUM_THREADS="4",
            MKL_NUM_THREADS="4",
            NUMEXPR_NUM_THREADS="4",
            VECLIB_MAXIMUM_THREADS="4",
        )
        proc = subprocess.run([sys.executable, "-c", probe], capture_output=True, text=True, check=True, env=env)
        info = json.loads(proc.stdout.strip().splitlines()[-1])
        self.assertTrue(all(v == "1" for v in info["env"].values()), info)
        if info["after"]:
            self.assertTrue(all(t == 1 for t in info["after"]), info)

    def test_embedded_weights_and_tamper_rejection(self):
        model = json.loads(v15.EMBEDDED_WEIGHTS_JSON)
        runtime = v15.V6NeuralRuntime(model)
        self.assertGreater(len(runtime.w), 0)
        raw = zlib.decompress(base64.b64decode(model["payload"]))
        self.assertEqual(hashlib.sha256(raw).hexdigest(), PAYLOAD_SHA)
        corrupt = raw[:-1] + bytes([raw[-1] ^ 1])
        for patch_d in (
            dict(sha256="0" * 64),
            dict(payload=base64.b64encode(zlib.compress(corrupt)).decode()),
        ):
            with self.assertRaises(ValueError):
                v15.V6NeuralRuntime(dict(model, **patch_d))

    def test_notebook_and_submission_sync(self):
        nb_v15 = ROOT / "thermobalance_v15.ipynb"
        nb_sub = ROOT / "smart-buildings-hot-loop-full-nov14.ipynb"
        self.assertEqual(nb_v15.read_bytes(), nb_sub.read_bytes())
        cells = json.loads(nb_v15.read_text(encoding="utf-8"))["cells"]
        self.assertEqual(len(cells), 4)
        for idx in (1, 2, 3):
            ast.parse("".join(cells[idx]["source"]))
        self.assertEqual("".join(cells[2]["source"]).encode("utf-8"), Path(v15.__file__).read_bytes())
        self.assertIn("SubmissionPolicy(ThermoBalanceV15Policy,", "".join(cells[3]["source"]))


class V15LogicUnitTests(unittest.TestCase):
    def _make_stub(self):
        p = object.__new__(v15.ThermoBalanceV15Policy)
        p.start_hour, p.end_hour = 6, 19
        p.n_zones = 2
        p.num_ahus = 2
        p.groups = [np.array([0]), np.array([1])]
        p.weather_history = [265.0]
        p.comfort_band = (292.15, 295.15)
        p.parameters = dict(standby_minimum=274.0, standby_maximum=330.0)
        p._v9_large_dense = False
        p._v15_ld_starved_latched = False
        p._v15_bldg_deep_latched = False
        p._v15_step_ld_starved = False
        p._v15_step_min72_ok = False
        p._v15_step_trop24_ok = False
        p._v15_off_steps = 0
        p._v15_seen_occ = False
        p._v15_was_deep = False
        p._v15_prev_mode = False
        p._v15_out_hist72 = v15.deque(maxlen=864)
        p._v15_ahu_tier = np.ones(2, dtype=np.int32)
        p._v15_ahu_latched = np.zeros(2, dtype=bool)
        p._v15_ahu_t2_tf = np.full(2, p.V15_T2_TF_CAP_H, dtype=np.float64)
        p._v15_t3_steps = np.full(2, p.V15_T3_INIT_STEPS, dtype=np.int32)
        p._ahu_hp_day_n = np.array([60, 60], dtype=np.int32)
        p._ahu_hp_day_ema = np.array([0.18, 0.05], dtype=np.float64)
        p._v21_dp_n = np.array([60, 60], dtype=np.int32)
        p._v21_dp_ema = np.array([5.5, 2.0], dtype=np.float64)
        p._ahu_latedef_n = np.array([20, 20], dtype=np.int32)
        p._ahu_latedef_ema = np.array([0.00, 0.00], dtype=np.float64)
        p.plan_mode = False
        p.weekend = False
        return p

    def test_holiday288_and_term6(self):
        p = self._make_stub()
        p.step_count = 156
        p._holiday_until = -1
        with patch.object(v15.ThermoBalanceV14Policy, "_calendar_closed", side_effect=lambda obs: (setattr(p, "_holiday_until", p.step_count + 138) or True)):
            res = p._calendar_closed(None)
        self.assertTrue(res)
        self.assertEqual(p._holiday_until, 156 + 288)

        # Term6 suppresses left in (6, 12] when clock aligns with opening
        p.step_count = p.EPISODE_STEPS - 10
        p.step_meta = {"hour": (6.0 - 10.0 / 12.0) % 24.0}
        p._standby_all_off = False
        with patch.object(v15.ThermoBalanceV14Policy, "_band", return_value=(np.array([290.0, 290.0]), np.array([330.0, 330.0]), False)):
            p._band(None, np.array([278.0, 278.0]))
        self.assertTrue(p._standby_all_off)

    def test_per_ahu_latch_and_ld_starved_guard(self):
        p = self._make_stub()
        # Day 1 (<288) always returns Tier 1
        p.step_count = 200
        self.assertEqual(p._v15_get_ahu_tier(0), 1)
        self.assertEqual(p._v15_get_ahu_tier(1), 1)
        # Day 2+ latches per-AHU tiers independently when not deeply starved
        p.step_count = 400
        self.assertEqual(p._v15_get_ahu_tier(0), 2)
        self.assertEqual(p._v15_get_ahu_tier(1), 3)
        self.assertTrue(bool(p._v15_ahu_latched[0] and p._v15_ahu_latched[1]))
        # Deeply-starved building locks Tier 1 building-wide
        p2 = self._make_stub()
        p2.step_count = 400
        p2._ahu_hp_day_ema = np.array([0.35, 0.05], dtype=np.float64)
        self.assertEqual(p2._v15_get_ahu_tier(1), 1)
        self.assertTrue(p2._v15_bldg_deep_latched)
        # Starved large_dense stays Tier 1 building-wide
        p._v9_large_dense = True
        p._v15_ld_starved_latched = True
        self.assertEqual(p._v15_get_ahu_tier(1), 1)

    def test_boiler_stage3_and_last_step_drain(self):
        p = self._make_stub()
        p.plan_mode = True
        p._standby_all_off = False
        p._cur_hour = 18.5
        p.step_meta = {"rem_to_start_h": 11.5}
        p.step_count = 500
        with patch.object(v15.ThermoBalanceV14Policy, "_water_target", return_value=310.0):
            # Mon-Thu cold evening holds 348 K
            self.assertEqual(p._water_target(), 348.0)
            # Friday (rem_to_start_h > 15) preserves drain 310 K
            p.step_meta = {"rem_to_start_h": 59.5}
            self.assertEqual(p._water_target(), 310.0)
            # Final step of episode always returns 310 K
            p.step_meta = {"rem_to_start_h": 11.5}
            p.step_count = p.EPISODE_STEPS - 1
            self.assertEqual(p._water_target(), 310.0)


class ClosedLoopEquivalenceAndSmokeTests(unittest.TestCase):
    def _run_closed_loop(self, sc: str, steps: int = 120):
        from smart_buildings import evaluate as ev

        prev_cwd = os.getcwd()
        os.chdir(KIT)
        try:
            folder = KIT / "smart_buildings/training_scenarios" / ("building_train_" + sc)
            # Run 1
            random.seed(0)
            np.random.seed(0)
            env1 = ev.load_hybrid_environment(folder / "config.gin")
            env1.metrics_path = None
            env1._occupancy_normalization_constant = 125.0
            spec1 = env1.action_spec()
            meta1 = ev.create_building_meta_data(env1, folder)
            pol1 = ev.initialize_policy(v15.Policy, meta1, spec1)
            obs1, _ = env1.reset()
            acts1 = []
            for _ in range(steps):
                a1 = pol1.get_action(obs1)
                for val in a1.values():
                    arr = np.asarray(val)
                    self.assertTrue(np.all(np.isfinite(arr)))
                v1 = ev.validate_action(a1, spec1)
                acts1.append(v1)
                obs1, _, term, trunc, _ = env1.step(v1)
                if term or trunc:
                    break

            # Run 2 (deterministic bit-exact repeatability + inline notebook Cell 2 class equivalence)
            random.seed(0)
            np.random.seed(0)
            env2 = ev.load_hybrid_environment(folder / "config.gin")
            env2.metrics_path = None
            env2._occupancy_normalization_constant = 125.0
            spec2 = env2.action_spec()
            meta2 = ev.create_building_meta_data(env2, folder)
            pol2 = ev.initialize_policy(v15.ThermoBalanceV15Policy, meta2, spec2)
            obs2, _ = env2.reset()
            for idx, a1 in enumerate(acts1):
                a2 = ev.validate_action(pol2.get_action(obs2), spec2)
                self.assertTrue(_action_equal(a1, a2), f"Bit mismatch on {sc} step {idx}")
                obs2, _, term, trunc, _ = env2.step(a2)
                if term or trunc:
                    break
        finally:
            os.chdir(prev_cwd)

    def test_closed_loop_winter_and_85z_smoke(self):
        self._run_closed_loop("8/fairbanks_8", steps=120)
        self._run_closed_loop("2/denver_8", steps=60)


if __name__ == "__main__":
    unittest.main()
