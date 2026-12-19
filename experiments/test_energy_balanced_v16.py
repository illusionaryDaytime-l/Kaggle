"""Pure-Python & pure-NumPy compliance, AST, BLAS, tamper, notebook-sync, and mock tests for ThermoBalance v16.

STRICT ZERO LOCAL SIMULATION: never imports `smart_buildings` or `load_hybrid_environment`.
All closed-loop simulator parity, latency, 30-day multi-suite, and notebook smoke tests run on Colab
via `experiments/run_v16_final_verify_colab.py`.

Run locally with:
    /home/l/miniconda3/envs/smart-buildings/bin/python -m unittest experiments.test_energy_balanced_v16
"""
from __future__ import annotations

import ast
import base64
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import unittest
import zlib

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.v8_colab_utils import mock_verify_policy
from policies import energy_balanced_v15 as v15
from policies import energy_balanced_v16 as v16

PAYLOAD_SHA = "b0d14ff2bd1041445c8d28e01dcafac086eddab7c868932a2a78158c184ec97a"


class StandaloneV16ComplianceTests(unittest.TestCase):
    def test_ast_stdlib_numpy_only_and_aliases(self):
        src = Path(v16.__file__).read_text(encoding="utf-8")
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
        self.assertIs(v16.Policy, v16.ThermoBalanceV16Policy)
        self.assertTrue(v16.ThermoBalanceV16Policy.DISABLE_SHIPPED_WEATHER_MEM)

    def test_v15_prefix_preserved_verbatim(self):
        v15_src = (ROOT / "policies/energy_balanced_v15.py").read_text(encoding="utf-8")
        v16_src = Path(v16.__file__).read_text(encoding="utf-8")
        v15_prefix = v15_src.rsplit("\nPolicy = ThermoBalanceV15Policy", 1)[0]
        self.assertTrue(v16_src.startswith(v15_prefix))

    def test_blas_single_thread_guard(self):
        probe = (
            "import json, os, sys\n"
            "import numpy as np\n"
            "from threadpoolctl import threadpool_info\n"
            f"sys.path.insert(0, {str(ROOT)!r})\n"
            "from policies import energy_balanced_v16\n"
            "after = [p.get('num_threads') for p in threadpool_info() if p.get('user_api') == 'blas']\n"
            "env_vals = {k: os.environ.get(k) for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS')}\n"
            "print(json.dumps({'after': after, 'env': env_vals}))\n"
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
        model = json.loads(v16.EMBEDDED_WEIGHTS_JSON)
        runtime = v16.V6NeuralRuntime(model)
        self.assertGreater(len(runtime.w), 0)
        raw = zlib.decompress(base64.b64decode(model["payload"]))
        self.assertEqual(hashlib.sha256(raw).hexdigest(), PAYLOAD_SHA)
        corrupt = raw[:-1] + bytes([raw[-1] ^ 1])
        for patch_d in (
            dict(sha256="0" * 64),
            dict(payload=base64.b64encode(zlib.compress(corrupt)).decode()),
        ):
            with self.assertRaises(ValueError):
                v16.V6NeuralRuntime(dict(model, **patch_d))

    def test_notebook_and_submission_sync(self):
        nb_v16 = ROOT / "thermobalance_v16.ipynb"
        nb_sub = ROOT / "smart-buildings-hot-loop-full-nov14.ipynb"
        self.assertEqual(nb_v16.read_bytes(), nb_sub.read_bytes())
        cells = json.loads(nb_v16.read_text(encoding="utf-8"))["cells"]
        self.assertEqual(len(cells), 4)
        for idx in (1, 2, 3):
            ast.parse("".join(cells[idx]["source"]))
        self.assertEqual("".join(cells[2]["source"]).encode("utf-8"), Path(v16.__file__).read_bytes())
        self.assertIn("SubmissionPolicy(ThermoBalanceV16Policy,", "".join(cells[3]["source"]))

    def test_pure_numpy_mock_verify(self):
        mock_verify_policy(v16.ThermoBalanceV16Policy)


if __name__ == "__main__":
    unittest.main()
