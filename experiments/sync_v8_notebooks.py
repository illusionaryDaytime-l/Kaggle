"""Create thermobalance_v8.ipynb and sync smart-buildings-hot-loop-full-nov14.ipynb to frozen V8."""
from __future__ import annotations

import ast
import copy
import datetime as dt
import hashlib
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
POLICY_PATH = ROOT / "policies" / "energy_balanced_v8.py"
V3_NB = ROOT / "thermobalance_v3.ipynb"
V6_NB = ROOT / "thermobalance_v6.ipynb"
V7_NB = ROOT / "thermobalance_v7.ipynb"
V8_NB = ROOT / "thermobalance_v8.ipynb"
SUB_NB = ROOT / "smart-buildings-hot-loop-full-nov14.ipynb"
BACKUP_DIR = ROOT / "notebook_backups"
VERIFY_JSON = ROOT / "results" / "energy_balanced_v8_verification" / "colab_tests.json"
GATE16_JSON = ROOT / "results" / "v8_gate16_v10_14d" / "summary.json"
RECEIPT_PATH = ROOT / "results" / "energy_balanced_v8_verification" / "notebook_sync.json"

EXPECTED_WEIGHTS_PAYLOAD_SHA = "b0d14ff2bd1041445c8d28e01dcafac086eddab7c868932a2a78158c184ec97a"
POLICY_CLASS = "AdaptiveThermalOccupancyNeuralMpcPolicy"

CELL1_CODE = """import os
for _k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"

import sys
from pathlib import Path
candidates = [Path('/kaggle/input/competitions/neurips-2026-smart-buildings'), Path('/kaggle/input/neurips-2026-smart-buildings')]
DATA_ROOT = next((path for path in candidates if (path/'smart_buildings').exists()), None)
if DATA_ROOT is None:
    raise FileNotFoundError('Attach the Smart Buildings competition data')
sys.path.insert(0, str(DATA_ROOT))
sys.path.insert(0, str(DATA_ROOT/'kaggle_evaluation'))
"""

CELL3_CODE = f"""from kaggle_evaluation import smart_buildings_inference_server
class SubmissionPolicy({POLICY_CLASS}, smart_buildings_inference_server.Policy):
    pass
smart_buildings_inference_server.SmartBuildingsInferenceServer(SubmissionPolicy).run(competition_data_folder=str(DATA_ROOT))
"""


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    return sha256_bytes(path.read_bytes())


def to_source_lines(text: str) -> list[str]:
    return text.splitlines(keepends=True)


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


def make_cell0_md(policy_sha: str) -> str:
    verify = json.loads(VERIFY_JSON.read_text(encoding="utf-8"))
    gate = json.loads(GATE16_JSON.read_text(encoding="utf-8"))
    l40 = verify["latency"]["variants"]["energy_balanced_v8"]
    l85 = verify["latency_85"]["variants"]["energy_balanced_v8"]
    v3_85 = verify["latency_85"]["variants"]["V3_Ref"]
    v7_85 = verify["latency_85"]["variants"]["V7_Ref"]
    proj = gate["projection"]
    return f"""# Smart Buildings: ThermoBalance v8 (Dual-Regime First-Law Prestart, Depletion-Aware Neural MPC & Causal Physical-SNR Bayesian Occupancy HMM)

Unified thermal-storage, dual-regime first-law prestart, desert-only `P <= 210 Pa` TOU cooling, sibling-depletion-aware Top-K neural MPC, and causal physical-SNR discrete Bayesian occupancy HMM controller (`{POLICY_CLASS}`, `energy_balanced_v8`).

Key upgrades over ThermoBalance v7 (`0.00948` Kaggle LB):
- **Dual-regime first-law areal-capacitance prestart & free sub-285 K outside-air economizer**: replaces fixed-tick prestart heuristics with online-UA + concrete-slab first-law recovery step budgets (`ARCTIC_FULL_PRESTART_COLD_DELTA_K = 35.5 K`, `B2_DEEP_MIN_COLD_DELTA_K = 33.5 K`) and linear cool-down pull-down, unlocking zero-chiller `< 285 K` mixed-air economizer cooling on warm building cores.
- **Desert-only `P <= 210 Pa` TOU precooling**: restricts morning TOU thermal-mass precooling strictly to genuine high-swing desert heat (`t_peak >= 306.5 K`, `TOU_T_FLOOR = 295.0 K`, `TOU_ETA = 0.92`) at minimum static pressure (`<= 210 Pa`), eliminating morning overcooling of afternoon-vacant zones in humid/tropical climates.
- **Sibling-depletion-aware Top-K direct neural MPC & `p_2nd` outlier-valve pressure shedding**: prices cold-supply thermal stripping on non-reheating sibling zones (`SIBLING_DEPL_ETA = 0.72`), screens `1.02 * p_2nd` second-highest zone pressure tiers and matched `dp <= 10 bar` damper sizing, and re-scores diverse candidates directly through the 3-member DAgger neural dynamics ensemble with zero-overhead prediction caching.
- **Causal relative-SNR discrete Bayesian occupancy HMM**: infers afternoon zone vacancy and empty-AHU coasting strictly from whole-building `occupancy_count` departures and physical thermal-balance SNR (`area <= 240 m^2`, `snr >= 0.32`, `p_vac >= 0.986`, `risk <= 4.8e-5`) with geometric building-regime gating (`mean_area <= 295 m^2`).
- **Midday low-`w_g` hot-water tank charging & weekday/Friday EOD Bellman drain**: shifts boiler tank charging toward midday minimum gas-carbon weight (`12:00-15:55`), drains stored hot-water heat (`0.84` Mon-Thu, `0.75` Friday), and decays EOD comfort shadow price analytically via `1 - 0.75^k_rem`.
- **Fast anti-timeout Kaggle CPU runtime**: pre- and post-NumPy 1-thread BLAS enforcement (`4 -> 1` threads), exact coil-inactive winter/shoulder setpoint deduplication, and cached neural predictions (`{l85['policy_mean_ms']:.3f} ms` mean on 85-zone `building_train_2/denver_8` vs `{v7_85['policy_mean_ms']:.3f} ms` for v7 and `{v3_85['policy_mean_ms']:.3f} ms` for v3; 40-zone `denver_2` P95 `{l40['p95_ms']:.3f} ms < 15.0 ms`).

Only Python standard library + `numpy` (verbatim embedded `v6_weights.json`, payload SHA256 `{EXPECTED_WEIGHTS_PAYLOAD_SHA}`).  
Selected class: `{POLICY_CLASS}`. Policy SHA256: `{policy_sha}`.  
Verified 16-scenario 14-day (`4,032`-step) Train+OOD Gate-16: `{gate['V8_Synthesis_v10']['proxy_16']:.6f}` (`{proj['gate16_rel_pct']:+.2f}%` vs v7 `{gate['V7_Baseline']['proxy_16']:.6f}`, `{proj['win_count']}/{proj['total_scenarios']}` scenario wins; projected 40-ep proxy `{proj['projected_40ep_proxy']:.6f}`, projected Kaggle LB `{proj['projected_kaggle_lb']:.5f}`).
"""


def build_notebook(template_nb: dict, cell0_md: str, policy_text: str) -> dict:
    nb = copy.deepcopy(template_nb)
    assert len(nb["cells"]) == 4, f"Expected 4 cells, got {len(nb['cells'])}"

    nb["cells"][0]["cell_type"] = "markdown"
    nb["cells"][0]["source"] = to_source_lines(cell0_md)

    nb["cells"][1]["cell_type"] = "code"
    nb["cells"][1]["execution_count"] = None
    nb["cells"][1]["outputs"] = []
    nb["cells"][1]["source"] = to_source_lines(CELL1_CODE)

    nb["cells"][2]["cell_type"] = "code"
    nb["cells"][2]["execution_count"] = None
    nb["cells"][2]["outputs"] = []
    nb["cells"][2]["source"] = to_source_lines(policy_text)

    nb["cells"][3]["cell_type"] = "code"
    nb["cells"][3]["execution_count"] = None
    nb["cells"][3]["outputs"] = []
    nb["cells"][3]["source"] = to_source_lines(CELL3_CODE)
    return nb


def verify_notebook(path: Path, expected_policy_bytes: bytes, expected_sha: str) -> dict:
    nb = json.loads(path.read_text(encoding="utf-8"))
    assert len(nb["cells"]) == 4, f"{path}: expected 4 cells"
    c0 = "".join(nb["cells"][0]["source"])
    c1 = "".join(nb["cells"][1]["source"])
    c2 = "".join(nb["cells"][2]["source"])
    c3 = "".join(nb["cells"][3]["source"])

    assert nb["cells"][0]["cell_type"] == "markdown"
    assert POLICY_CLASS in c0
    assert expected_sha in c0

    ast.parse(c1)
    t2 = ast.parse(c2)
    t3 = ast.parse(c3)

    for key in (
        "OPENBLAS_NUM_THREADS",
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
    ):
        assert key in c1, f"{path}: missing {key} in Cell 1"
    assert "numpy" not in c1, f"{path}: Cell 1 must not import numpy"

    c2_bytes = c2.encode("utf-8")
    assert c2_bytes == expected_policy_bytes, f"{path}: Cell 2 byte mismatch vs policies/energy_balanced_v8.py"
    c2_imports = non_stdlib_imports(c2)
    assert c2_imports == ["numpy"], f"{path}: unexpected Cell 2 non-stdlib imports {c2_imports}"
    classes = [n.name for n in t2.body if isinstance(n, ast.ClassDef)]
    assert POLICY_CLASS in classes, f"{path}: {POLICY_CLASS} missing"

    sub_classes = [n for n in t3.body if isinstance(n, ast.ClassDef) and n.name == "SubmissionPolicy"]
    assert len(sub_classes) == 1, f"{path}: SubmissionPolicy missing in Cell 3"
    bases = [ast.unparse(b) for b in sub_classes[0].bases]
    assert bases == [
        POLICY_CLASS,
        "smart_buildings_inference_server.Policy",
    ], f"{path}: unexpected SubmissionPolicy bases {bases}"
    assert "SmartBuildingsInferenceServer(SubmissionPolicy).run(competition_data_folder=str(DATA_ROOT))" in c3

    return {
        "path": str(path.relative_to(ROOT)),
        "notebook_sha256": sha256_file(path),
        "cell2_sha256": sha256_bytes(c2_bytes),
        "cell2_bytes": len(c2_bytes),
        "cell2_byte_identical": True,
        "cell2_non_stdlib_imports": c2_imports,
        "cell1_blas_guard": True,
        "cell3_bases": bases,
        "ast_valid": True,
    }


def main() -> None:
    policy_bytes = POLICY_PATH.read_bytes()
    policy_sha = sha256_bytes(policy_bytes)
    policy_text = policy_bytes.decode("utf-8")

    frozen_before = {
        p.name: sha256_file(p)
        for p in (V3_NB, V6_NB, V7_NB)
        if p.exists()
    }

    BACKUP_DIR.mkdir(parents=True, exist_ok=True)
    stamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    backup_path = BACKUP_DIR / f"smart-buildings-hot-loop-full-nov14.{stamp}.bak.ipynb"
    shutil.copy2(SUB_NB, backup_path)
    backup_sha = sha256_file(backup_path)

    cell0_md = make_cell0_md(policy_sha)
    template_v7 = json.loads(V7_NB.read_text(encoding="utf-8"))
    template_sub = json.loads(SUB_NB.read_text(encoding="utf-8"))

    v8_nb = build_notebook(template_v7, cell0_md, policy_text)
    sub_nb = build_notebook(template_sub, cell0_md, policy_text)

    V8_NB.write_text(json.dumps(v8_nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    SUB_NB.write_text(json.dumps(sub_nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")

    v8_check = verify_notebook(V8_NB, policy_bytes, policy_sha)
    sub_check = verify_notebook(SUB_NB, policy_bytes, policy_sha)

    frozen_after = {
        p.name: sha256_file(p)
        for p in (V3_NB, V6_NB, V7_NB)
        if p.exists()
    }
    assert frozen_before == frozen_after, f"Frozen notebook modified! {frozen_before} != {frozen_after}"

    receipt = {
        "timestamp": dt.datetime.now().isoformat(),
        "policy_path": str(POLICY_PATH.relative_to(ROOT)),
        "policy_class": POLICY_CLASS,
        "policy_sha256": policy_sha,
        "policy_bytes": len(policy_bytes),
        "weights_payload_sha256": EXPECTED_WEIGHTS_PAYLOAD_SHA,
        "backup": {
            "path": str(backup_path.relative_to(ROOT)),
            "sha256": backup_sha,
        },
        "untouched_references": frozen_after,
        "synced_notebooks": [v8_check, sub_check],
    }
    RECEIPT_PATH.parent.mkdir(parents=True, exist_ok=True)
    RECEIPT_PATH.write_text(json.dumps(receipt, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(receipt, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
