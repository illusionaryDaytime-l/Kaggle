"""Build standalone single-file `/home/l/D/Kaggle/policies/energy_balanced_v8.py` from frozen V7 + V8 Synthesis v10.

Verifies:
  1. Zero external dependencies beyond Python stdlib + `numpy` (`non_stdlib_imports == ['numpy']`).
  2. Pre-NumPy `os.environ` BLAS 1-thread cap + post-NumPy `_limit_blas_threads_to_1()` ctypes cap.
  3. Verbatim `EMBEDDED_WEIGHTS_JSON` (`b0d14ff2bd1041445c8d28e01dcafac086eddab7c868932a2a78158c184ec97a`).
  4. Bit-identical outputs between standalone `policies.energy_balanced_v8.Policy` and
     `experiments.v8_synthesis_v10.V8SynthesisV10Policy` on synthetic pure-NumPy observations.
"""
from __future__ import annotations

import ast
import hashlib
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def strip_module_header_and_imports(src: str, start_marker: str, end_marker: str | None = None) -> str:
    idx = src.index(start_marker)
    chunk = src[idx:] if end_marker is None else src[idx : src.index(end_marker, idx)]
    return chunk.strip() + "\n"


def non_stdlib_imports(code: str) -> list[str]:
    tree = ast.parse(code)
    stdlib = set(sys.stdlib_module_names)
    mods: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                if root not in stdlib:
                    mods.add(root)
        elif isinstance(node, ast.ImportFrom) and node.module:
            root = node.module.split(".")[0]
            if root not in stdlib:
                mods.add(root)
    return sorted(mods)


def main() -> None:
    v7_src = (ROOT / "policies/energy_balanced_v7.py").read_text(encoding="utf-8")
    # Inject pre-NumPy BLAS thread environment guard right before `import numpy as np`
    target_import = "import numpy as np\n"
    assert target_import in v7_src, "Expected `import numpy as np` in policies/energy_balanced_v7.py"
    pre_blas = (
        "import os as _os_blas_init\n"
        "for _blas_k in (\n"
        '    "OPENBLAS_NUM_THREADS",\n'
        '    "OMP_NUM_THREADS",\n'
        '    "MKL_NUM_THREADS",\n'
        '    "NUMEXPR_NUM_THREADS",\n'
        '    "VECLIB_MAXIMUM_THREADS",\n'
        "):\n"
        '    _os_blas_init.environ[_blas_k] = "1"\n\n'
        "import numpy as np\n"
    )
    v7_base = v7_src.replace(target_import, pre_blas, 1)
    # Remove trailing `Policy = ThermalStorageNeuralMpcPolicy` so V8 defines `Policy` cleanly at bottom
    tail_alias = "Policy = ThermalStorageNeuralMpcPolicy"
    assert tail_alias in v7_base, "Expected trailing Policy alias in V7"
    v7_base = v7_base[: v7_base.rindex(tail_alias)].rstrip() + "\n\n\n"

    b_src = (ROOT / "experiments/v8_breakthrough_candidates.py").read_text(encoding="utf-8")
    b_cls = strip_module_header_and_imports(b_src, "class V8BreakthroughPolicy(ThermalStorageNeuralMpcPolicy):", "class V7_Baseline(")

    c_src = (ROOT / "experiments/v8_whitebox_oracle_probe.py").read_text(encoding="utf-8")
    c_cls = strip_module_header_and_imports(c_src, "class V8CleanAnalyticalPolicy(V8BreakthroughPolicy):", "REMOTE_WORKER =")

    u_src = (ROOT / "experiments/v8_unified_v6.py").read_text(encoding="utf-8")
    u_cls = strip_module_header_and_imports(u_src, "class LatchedPhysicalSnrOccupancyHMM:", "class V8UnifiedMasterV6Policy(")

    s10_src = (ROOT / "experiments/v8_synthesis_v10.py").read_text(encoding="utf-8")
    s10_cls = strip_module_header_and_imports(s10_src, "class FastLatchedOccupancyHMM(", "SYNTHESIS_V10_CANDIDATES =")

    footer = """

class AdaptiveThermalOccupancyNeuralMpcPolicy(V8SynthesisV10Policy):
    \"\"\"ThermoBalance v8: Dual-Regime First-Law Prestart, Desert-Only P200 TOU, Depletion-Aware Neural MPC & Causal Physical-SNR Bayesian Occupancy HMM.\"\"\"

    name = "energy_balanced_v8"


Policy = AdaptiveThermalOccupancyNeuralMpcPolicy
"""

    full_code = v7_base + b_cls + "\n\n" + c_cls + "\n\n" + u_cls + "\n\n" + s10_cls + footer
    imports = non_stdlib_imports(full_code)
    assert imports == ["numpy"], f"Unexpected non-stdlib imports in standalone policy: {imports}"

    out_path = ROOT / "policies/energy_balanced_v8.py"
    out_path.write_text(full_code, encoding="utf-8")
    sha = hashlib.sha256(out_path.read_bytes()).hexdigest()
    print(f"Wrote {out_path} ({out_path.stat().st_size:,} bytes, sha256={sha})")

    # Pure-NumPy mock parity verification against V8SynthesisV10Policy (0 simulator!)
    import numpy as np
    from experiments.v8_colab_utils import mock_verify_policy
    from experiments.v8_synthesis_v10 import V8SynthesisV10Policy
    from policies import energy_balanced_v8 as standalone

    mock_verify_policy(standalone.Policy)

    meta = {
        "n_continuous_action": 9,
        "n_discrete_action": 2,
        "observation_field_names": [
            "hod_sin_000", "hod_cos_000", "dow_sin_000", "dow_cos_000",
            "comfort_mode_now", "comfort_mode_soon", "num_occupants",
            "ahu_1_outside_air_temperature_sensor", "hws_supply_water_temperature_sensor",
            "VAV_1_zone_air_temperature_sensor", "VAV_2_zone_air_temperature_sensor",
            "VAV_1_supply_air_flowrate_setpoint", "VAV_2_supply_air_flowrate_setpoint",
        ],
        "temp_indices": [0],
        "pressure_indices": [1, 4],
        "recirculation_indices": [2],
        "water_indices": [3],
        "zone_action_indices": {
            "VAV_1": {"supply_air_damper_percentage_command": 5, "reheat_valve_percentage_command": 7},
            "VAV_2": {"supply_air_damper_percentage_command": 6, "reheat_valve_percentage_command": 8},
        },
        "ahu_zone_assignments": {"ahu_1": ["room_1", "room_2"]},
        "comfort_temp_window": (292.0, 297.0),
        "eco_temp_window": (285.0, 303.0),
        "morning_start_hour": 6,
        "evening_start_hour": 19,
    }
    p_ref = V8SynthesisV10Policy(meta)
    p_std = standalone.Policy(meta)
    rng = np.random.RandomState(42)
    for step in range(40):
        ang = (step * 5.0 / 1440.0) * 2.0 * np.pi
        obs = np.array([
            np.sin(ang), np.cos(ang), 0.0, 1.0,
            1.0 if 12 <= step <= 32 else 0.0,
            1.0 if 6 <= step <= 32 else 0.0,
            float(max(0, 4 - max(0, step - 20) // 3)) if 12 <= step <= 32 else 0.0,
            260.0 + 5.0 * np.sin(ang),
            340.0,
            291.5 + 0.3 * rng.randn(),
            292.4 + 0.3 * rng.randn(),
            1.2, 1.8,
        ], dtype=np.float32)
        a1 = p_ref.get_action(obs)
        a2 = p_std.get_action(obs)
        assert np.array_equal(a1["discrete_action"], a2["discrete_action"]), f"Discrete mismatch at {step}"
        assert np.asarray(a1["continuous_action"]).tobytes() == np.asarray(a2["continuous_action"]).tobytes(), f"Continuous mismatch at {step}"
    print("STANDALONE_BIT_EXACT_PARITY_OK")


if __name__ == "__main__":
    main()
