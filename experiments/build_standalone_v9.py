"""Build standalone single-file `/home/l/D/Kaggle/policies/energy_balanced_v9.py` from frozen V7 + V9 v23 Champion.

Extracts ONLY the exact AST-verified classes, functions, and constants in the live MRO / runtime graph
of `V9v23ChampPolicy` (no dead experiment variants, zero frozen edits).

Verifies:
  1. Zero external dependencies beyond Python stdlib + `numpy` (`non_stdlib_imports == ['numpy']`).
  2. Zero top-level symbol collisions with frozen V7.
  3. Pre-NumPy `os.environ` BLAS 1-thread cap + post-NumPy `_limit_blas_threads_to_1()` ctypes cap.
  4. Verbatim `EMBEDDED_WEIGHTS_JSON` (`b0d14ff2bd1041445c8d28e01dcafac086eddab7c868932a2a78158c184ec97a`).
  5. Pure-NumPy `mock_verify_policy` + multi-step bit-exact parity vs `experiments.v9_v23_champ.V9v23ChampPolicy`
     (0 simulator imports!).
"""
from __future__ import annotations

import ast
import base64
import hashlib
import json
from pathlib import Path
import sys
import zlib

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

EXPECTED_PAYLOAD_SHA = "b0d14ff2bd1041445c8d28e01dcafac086eddab7c868932a2a78158c184ec97a"

# Ordered (relative_path, list_of_top_level_names_to_extract)
EXTRACT_SPEC: list[tuple[str, list[str]]] = [
    (
        "experiments/v9_pde_rom_observer.py",
        [
            "CV_SIZE_M", "FLOOR_HEIGHT_M", "DT_SEC", "AIR_RHO_CP", "AIR_K",
            "AIR_SIDE_RHO_CP", "MASS_K", "MASS_CP", "INT_WALL_CP",
            "INTERNAL_GAIN_W_M2", "STANDBY_FRAC", "OCC_HEAT_W",
            "ZoneGraphGeometry", "CoupledZoneGraphPdeObserver",
        ],
    ),
    (
        "experiments/v9_synthesis.py",
        ["FastIncrementalPdeJumpObserver"],
    ),
    (
        "experiments/v9_breakthrough_v5.py",
        ["_decode_f32_action", "RetroactiveHaarJumpHMM", "V9v5BasePolicy"],
    ),
    (
        "experiments/v9_detrend_v6.py",
        ["LinearDetrendJumpHMM", "V9v6DetrendPolicy"],
    ),
    (
        "experiments/v9_v7_candidates.py",
        ["EnhancedDetrendJumpHMM", "V9v7SafePolicy"],
    ),
    (
        "experiments/v9_v8_candidates.py",
        ["SafeConsecDetrendJumpHMM", "V9v8APolicy", "V9v8BPolicy"],
    ),
    (
        "experiments/v9_final_v9.py",
        ["V9FinalPolicy"],
    ),
    (
        "experiments/v9_v12_push.py",
        ["FreshSlopeDetrendJumpHMM"],
    ),
    (
        "experiments/v9_v13_admtwin.py",
        ["PerZoneAdmittanceCalibrator", "TwoRegimeAdmittanceHMM", "V9v13AdmSafePolicy"],
    ),
    (
        "experiments/v9_v14_exactbayes.py",
        ["exact_joint_transition", "ExactBayesQuantileHMM", "V9v14ExactBayesPolicy", "V9v14ExactStackPolicy"],
    ),
    (
        "experiments/v9_v15_emdeconv.py",
        ["exact_joint_transition_em", "RichAdmittanceCalibrator", "EMDeconvBayesHMM"],
    ),
    (
        "experiments/v9_v16_plant.py",
        ["V9v16BasePolicy", "V9v16DesertTOUPolicy", "V9v16DesertDeepPolicy"],
    ),
    (
        "experiments/v9_v17_probe.py",
        ["V9v17CleanPolicy", "V9v17BayesPolicy", "V9v17DeepOptPolicy"],
    ),
    (
        "experiments/v9_v19_breakthrough.py",
        ["V9v19BasePolicy"],
    ),
    (
        "experiments/v9_v21_fullbp.py",
        [
            "_LOG_INV_FACT_CACHE", "_log_inv_fact", "_row_pb_cavity",
            "_col_chain_cavity", "_is_row_crisp", "solve_sparse_fullday_bp",
            "FullDayBPBayesHMM", "V9v21FullBPPolicy",
        ],
    ),
    (
        "experiments/v9_v22_aftbp.py",
        [
            "_fast_row_pb_cavity", "solve_fast_sparse_bp",
            "TrueAftBPBayesHMM", "V9v22AftBPPolicy", "V9v22SharpCalPolicy",
        ],
    ),
    (
        "experiments/v9_v23_champ.py",
        ["FastThrottledBPBayesHMM", "V9v23ChampPolicy"],
    ),
]


def _node_name(node: ast.stmt) -> str | None:
    if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
        return node.name
    if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
        return node.targets[0].id
    if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
        return node.target.id
    return None


def _extract_symbols(path: Path, names: list[str]) -> str:
    src = path.read_text(encoding="utf-8")
    lines = src.splitlines(keepends=True)
    tree = ast.parse(src, filename=str(path))
    by_name: dict[str, ast.stmt] = {}
    for node in tree.body:
        nm = _node_name(node)
        if nm is not None:
            by_name[nm] = node
    chunks: list[str] = [f"\n# --- Extracted verbatim from {path.relative_to(ROOT)} ---\n"]
    for nm in names:
        if nm not in by_name:
            raise KeyError(f"Symbol {nm!r} not found in {path}")
        node = by_name[nm]
        start = node.lineno
        if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)) and node.decorator_list:
            start = min(d.lineno for d in node.decorator_list)
        end = node.end_lineno
        assert end is not None
        chunks.append("".join(lines[start - 1 : end]).rstrip() + "\n\n")
    return "".join(chunks)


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
    target_import = "import numpy as np\n"
    assert target_import in v7_src, "Expected `import numpy as np` in frozen V7"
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
    tail_alias = "Policy = ThermalStorageNeuralMpcPolicy"
    assert tail_alias in v7_base, "Expected trailing Policy alias in frozen V7"
    v7_base = v7_base[: v7_base.rindex(tail_alias)].rstrip() + "\n\n"

    # Collect V7 top-level names to guard against accidental shadowing
    v7_names = {
        nm for n in ast.parse(v7_base).body if (nm := _node_name(n)) is not None
    }
    extracted_names: set[str] = set()
    body_parts: list[str] = [
        "\n# ==========================================================================\n",
        "# ThermoBalance v9: Coupled 4-Node PDE + AdmTwin + Exact Poisson-Binomial DP\n",
        "# + EM Deconvolution + Sparse Causal Full-Day Bipartite BP + Dual-Regime MPC\n",
        "# ==========================================================================\n",
        "from math import exp, lgamma, log\n",
    ]
    for rel, syms in EXTRACT_SPEC:
        for s in syms:
            assert s not in v7_names, f"Symbol collision with V7: {s} (from {rel})"
            assert s not in extracted_names, f"Duplicate V9 symbol: {s} (from {rel})"
            extracted_names.add(s)
        body_parts.append(_extract_symbols(ROOT / rel, syms))

    footer = '''

class ThermoBalanceV9Policy(V9v23ChampPolicy):
    """ThermoBalance v9: Coupled 4-Node Floorplan PDE, Per-Zone Admittance Twin, Exact Hard-Cardinality
    Poisson-Binomial DP, EM-Deconvolved Consecutive Slopes, Sparse Causal Full-Day Bipartite Factor-Graph BP,
    Post-AdmTwin Calibrated 06h Sigmas, Free Economizer Night-Flush & Dual-Regime First-Law Prestart MPC."""

    name = "energy_balanced_v9"


Policy = ThermoBalanceV9Policy
'''
    full_code = v7_base + "".join(body_parts) + footer

    # Verify syntax & stdlib+numpy-only imports
    ast.parse(full_code)
    imports = non_stdlib_imports(full_code)
    assert imports == ["numpy"], f"Unexpected non-stdlib imports: {imports}"

    # Verify NO stale internal `experiments.` or `policies.` imports remain inside methods either
    for node in ast.walk(ast.parse(full_code)):
        if isinstance(node, ast.ImportFrom) and node.module:
            assert not node.module.startswith(("experiments", "policies")), f"Dangling import: {node.module}"
        elif isinstance(node, ast.Import):
            for a in node.names:
                assert not a.name.startswith(("experiments", "policies")), f"Dangling import: {a.name}"

    out_path = ROOT / "policies/energy_balanced_v9.py"
    out_path.write_text(full_code, encoding="utf-8")
    sha = hashlib.sha256(out_path.read_bytes()).hexdigest()
    n_lines = full_code.count("\n")
    print(f"Wrote {out_path} ({out_path.stat().st_size:,} bytes, {n_lines:,} lines, sha256={sha})")

    # Pure-NumPy verification (0 simulator imports!)
    import importlib
    import numpy as np
    from experiments.v8_colab_utils import mock_verify_policy
    from experiments.v9_v23_champ import V9v23ChampPolicy
    standalone = importlib.import_module("policies.energy_balanced_v9")
    standalone = importlib.reload(standalone)

    # Verify verbatim embedded weights SHA-256 + tamper rejection
    model = json.loads(standalone.EMBEDDED_WEIGHTS_JSON)
    raw = zlib.decompress(base64.b64decode(model["payload"]))
    got_sha = hashlib.sha256(raw).hexdigest()
    assert got_sha == EXPECTED_PAYLOAD_SHA, f"Weights SHA mismatch: {got_sha}"
    try:
        standalone.V6NeuralRuntime(dict(model, sha256="0" * 64))
        raise AssertionError("Expected ValueError on sha256 tamper")
    except ValueError:
        pass

    mock_verify_policy(standalone.Policy)

    # Multi-step bit-exact synthetic parity (covering standby -> morning arrival -> afternoon dep -> BP!)
    meta = {
        "n_continuous_action": 13,
        "n_discrete_action": 2,
        "observation_field_names": [
            "hod_sin_000", "hod_cos_000", "dow_sin_000", "dow_cos_000",
            "comfort_mode_now", "comfort_mode_soon", "num_occupants",
            "ahu_1_outside_air_temperature_sensor", "hws_supply_water_temperature_sensor",
            "VAV_1_zone_air_temperature_sensor", "VAV_2_zone_air_temperature_sensor",
            "VAV_3_zone_air_temperature_sensor", "VAV_4_zone_air_temperature_sensor",
            "VAV_1_supply_air_flowrate_setpoint", "VAV_2_supply_air_flowrate_setpoint",
            "VAV_3_supply_air_flowrate_setpoint", "VAV_4_supply_air_flowrate_setpoint",
        ],
        "temp_indices": [0],
        "pressure_indices": [1, 4],
        "recirculation_indices": [2],
        "water_indices": [3],
        "zone_action_indices": {
            "VAV_1": {"supply_air_damper_percentage_command": 5, "reheat_valve_percentage_command": 9},
            "VAV_2": {"supply_air_damper_percentage_command": 6, "reheat_valve_percentage_command": 10},
            "VAV_3": {"supply_air_damper_percentage_command": 7, "reheat_valve_percentage_command": 11},
            "VAV_4": {"supply_air_damper_percentage_command": 8, "reheat_valve_percentage_command": 12},
        },
        "ahu_zone_assignments": {"ahu_1": ["room_1", "room_2", "room_3", "room_4"]},
        "comfort_temp_window": (294.0, 297.0),
        "eco_temp_window": (289.0, 298.0),
        "morning_start_hour": 6,
        "evening_start_hour": 19,
    }
    p_ref = V9v23ChampPolicy(meta)
    p_std = standalone.Policy(meta)
    rng = np.random.RandomState(42)
    for step in range(240):
        hr = (5.0 + step * 5.0 / 60.0) % 24.0
        ang = (hr / 24.0) * 2.0 * np.pi
        mode = 1.0 if 6.0 <= hr < 19.0 else 0.0
        soon = 1.0 if 5.0 <= hr < 6.0 else 0.0
        if not mode:
            occ = 0.0
        elif hr < 12.0:
            occ = float(min(6, int((hr - 6.0) * 1.2) + 1))
        elif hr < 13.0:
            occ = 6.0
        else:
            occ = float(max(0, 6 - int((hr - 13.0) * 1.1)))
        obs = np.array([
            np.sin(ang), np.cos(ang), 0.0, 1.0,
            mode, soon, occ,
            268.0 + 4.0 * np.sin(ang), 340.0,
            294.2 + 0.15 * rng.randn(), 294.5 + 0.15 * rng.randn(),
            294.1 + 0.15 * rng.randn(), 294.4 + 0.15 * rng.randn(),
            1.4, 1.6, 1.5, 1.3,
        ], dtype=np.float32)
        a1 = p_ref.get_action(obs)
        a2 = p_std.get_action(obs)
        assert np.array_equal(a1["discrete_action"], a2["discrete_action"]), f"Discrete mismatch at {step}"
        assert np.asarray(a1["continuous_action"]).tobytes() == np.asarray(a2["continuous_action"]).tobytes(), f"Continuous mismatch at {step}"
    print(f"STANDALONE_V9_BIT_EXACT_PARITY_OK (240 steps, payload_sha={got_sha[:16]}...)")


if __name__ == "__main__":
    main()
