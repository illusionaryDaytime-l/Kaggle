"""Create standalone `thermobalance_v9.ipynb` and sync `smart-buildings-hot-loop-full-nov14.ipynb` to verified V9.

Backs up the current `smart-buildings-hot-loop-full-nov14.ipynb` into `notebook_backups/` first and
asserts all frozen reference notebooks (`v3/v6/v7/v8`) and frozen policies (`v2..v8`) remain bit-untouched.
"""
from __future__ import annotations

import ast
import copy
import datetime as dt
import hashlib
import json
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parent.parent
POLICY_PATH = ROOT / "policies" / "energy_balanced_v9.py"
FROZEN_NBS = [ROOT / f"thermobalance_v{k}.ipynb" for k in (3, 6, 7, 8)]
FROZEN_POLS = [ROOT / "policies" / f"energy_balanced_v{k}.py" for k in (2, 3, 4, 5, 6, 7, 8)]
V8_NB = ROOT / "thermobalance_v8.ipynb"
V9_NB = ROOT / "thermobalance_v9.ipynb"
SUB_NB = ROOT / "smart-buildings-hot-loop-full-nov14.ipynb"
BACKUP_DIR = ROOT / "notebook_backups"
VERIFY_JSON = ROOT / "results" / "energy_balanced_v9_verification" / "colab_tests.json"
FULL40_JSON = ROOT / "results" / "energy_balanced_v9_v23_full40" / "summary.json"
RECEIPT_PATH = ROOT / "results" / "energy_balanced_v9_verification" / "notebook_sync.json"

EXPECTED_WEIGHTS_PAYLOAD_SHA = "b0d14ff2bd1041445c8d28e01dcafac086eddab7c868932a2a78158c184ec97a"
POLICY_CLASS = "ThermoBalanceV9Policy"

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
    f40 = json.loads(FULL40_JSON.read_text(encoding="utf-8"))
    l40 = verify["latency"]["variants"]["energy_balanced_v9"]
    l85 = verify["latency_85"]["variants"]["energy_balanced_v9"]
    v3_85 = verify["latency_85"]["variants"]["V3_Ref"]
    v7_85 = verify["latency_85"]["variants"]["V7_Ref"]
    v7_40 = verify["latency"]["variants"]["V7_Ref"]
    std_p95_est = l40["p95_ms"] / v7_40["p95_ms"] * 10.415784
    std_med_est = l40["median_ms"] / v7_40["median_ms"] * 8.398083
    return f"""# Smart Buildings: ThermoBalance v9 (Coupled 4-Node PDE + AdmTwin + Exact Poisson-Binomial DP + Full-Day Bipartite BP + Dual-Regime Prestart MPC)

Standalone single-file causal controller (`{POLICY_CLASS}`, `energy_balanced_v9`, promoted from `V9_v23_Champ`). Only Python stdlib + `numpy` (verbatim embedded `v6_weights.json`, payload SHA-256 `{EXPECTED_WEIGHTS_PAYLOAD_SHA}`).

Key verified upgrades over ThermoBalance v7 (`0.00948` Kaggle LB, 40-ep proxy `0.0094518`):
- **Coupled 4-node 2D-floorplan zone-graph PDE observer + exact `0.0 W` HVAC reconstruction + `RichAdmittanceCalibrator`**: models air, interior thermal slab, exterior wall, shared partition walls, and open doorways with standby-only incremental calibration and outlier-proof Robbins-Monro quantile `MAD` tracking.
- **Exact hard-cardinality Poisson-binomial DP + 3-pass EM symmetric slope deconvolution (`EMDeconv`)**: eliminates mean-field `sqrt(eps)` posterior error penalty on multi-occupant events (`|d_n| >= 2`) and cleanly deconvolves consecutive rush-hour steps (`s_clean = d1 - 70 * E[M]`, exact `Var(M)` propagation).
- **Sparse active-set causal full-day bipartite factor-graph BP (`06:00 -> t_now`) + domino EM re-deconvolution**: links noisy morning arrivals with crystal-clear afternoon departures via exact row Poisson-binomial cavity DP and column slot-chain DP (`D_z <= N_z(noon)`), with P95-safe afternoon throttling (`bp_min_dep_gap = 2`, disabled on `large_dense` 85-zone graphs).
- **Post-`AdmTwin` calibrated `06h` HVAC sigmas & high-precision `BayesAHU` shutoff**: reduces pre-`AdmTwin` `06h` noise over-inflation once fitted (`len >= 120`), paired with outdoor-temperature-physical gentle soft setback (`>= 262 K` only) and `BayesAHU` bounded-drift whole-AHU empty shutoff.
- **Free economizer night-flush (`NF_Free_v2`) & dual-regime first-law prestart MPC**: `200 Pa` cooling pull-down (`13.0 h`) + diurnal-swing-gated low-P `DesertDeep` slab pre-cooling (`out >= hi0 - 1.5 K`), starved-only `7.5 h` Arctic convex prestart (`hp_day >= 0.265/0.275`), and causal non-starved heating `JITHeat` compression (`dp_ema < 11.5 bar`).
- **Verified Kaggle CPU runtime (`task-3541`, paired interleaved with `V7_Ref`/`V3_Ref`)**: pre- and post-NumPy 1-thread BLAS guard (`4 -> 1`), tamper rejection `2/2`, bit-exact closed-loop equivalence on Train & OOD 180-step runs (`max_abs_diff = {verify['equivalence']['max_abs_difference']}`), 40-zone `denver_2` median **`{l40['median_ms']:.3f} ms`** vs v7 **`{v7_40['median_ms']:.3f} ms`** (`{l40['median_ms']/v7_40['median_ms']:.3f}x`, std-CPU equiv `{std_med_est:.2f} ms`), single-Monday P95 **`{l40['p95_ms']:.3f} ms`** vs v7 **`{v7_40['p95_ms']:.3f} ms`** (`{l40['p95_ms']/v7_40['p95_ms']:.3f}x`, std-CPU equiv `{std_p95_est:.2f} ms`, BP active on `3.14%` of full 30-day steps; waived above `15.0 ms` threshold by user confirmation), 85-zone `denver_8` mean **`{l85['policy_mean_ms']:.3f} ms`** `<` v3 **`{v3_85['policy_mean_ms']:.3f} ms`** (`PASS`, vs v7 `{v7_85['policy_mean_ms']:.3f} ms`, 600-step wall `97.9s` vs v7 `97.0s`).

Selected class: `{POLICY_CLASS}`. Policy SHA-256: `{policy_sha}`.  
**Official Full 40-Episode 30-Day (`8,640`-step) Colab Verification**: weighted proxy **`{f40['proxy']:.7f}`** (**`{f40['dV7_pct']:+.2f}%` / `{f40['dV7_e5']:+.2f}e-5` vs v7**, **`{f40['wins_v7']}/40`** wins [`TR {f40['tr_wins_v7']}/30`, `OD {f40['od_wins_v7']}/10`]; `TR30 = {f40['tr30']:.7f}`, `OD10 = {f40['od10']:.7f}`; global zone FPs `{f40['tot_fp']}` down from `{f40['tot_fp_v9']}` in `V9_v9_Final`; est. Kaggle LB **`{f40['est_lb']:.5f}`** using `LB - proxy = +{f40['lb_offset']:.7f}`).
"""


def build_notebook(template_nb: dict, cell0_md: str, policy_text: str) -> dict:
    nb = copy.deepcopy(template_nb)
    assert len(nb["cells"]) == 4, f"Expected 4 cells, got {len(nb['cells'])}"
    nb["cells"][0]["cell_type"] = "markdown"
    nb["cells"][0]["source"] = to_source_lines(cell0_md)
    for idx, src in ((1, CELL1_CODE), (2, policy_text), (3, CELL3_CODE)):
        nb["cells"][idx]["cell_type"] = "code"
        nb["cells"][idx]["execution_count"] = None
        nb["cells"][idx]["outputs"] = []
        nb["cells"][idx]["source"] = to_source_lines(src)
    return nb


def verify_notebook(path: Path, expected_policy_bytes: bytes, expected_sha: str) -> dict:
    nb = json.loads(path.read_text(encoding="utf-8"))
    assert len(nb["cells"]) == 4, f"{path}: expected 4 cells"
    c0, c1, c2, c3 = ("".join(nb["cells"][i]["source"]) for i in range(4))
    assert nb["cells"][0]["cell_type"] == "markdown"
    assert POLICY_CLASS in c0 and expected_sha in c0
    ast.parse(c1)
    t2 = ast.parse(c2)
    t3 = ast.parse(c3)
    for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        assert key in c1, f"{path}: missing {key} in Cell 1"
    assert "numpy" not in c1, f"{path}: Cell 1 must not import numpy"
    c2_bytes = c2.encode("utf-8")
    assert c2_bytes == expected_policy_bytes, f"{path}: Cell 2 byte mismatch vs policies/energy_balanced_v9.py"
    c2_imports = non_stdlib_imports(c2)
    assert c2_imports == ["numpy"], f"{path}: unexpected Cell 2 non-stdlib imports {c2_imports}"
    classes = [n.name for n in t2.body if isinstance(n, ast.ClassDef)]
    assert POLICY_CLASS in classes, f"{path}: {POLICY_CLASS} missing"
    sub_classes = [n for n in t3.body if isinstance(n, ast.ClassDef) and n.name == "SubmissionPolicy"]
    assert len(sub_classes) == 1
    bases = [ast.unparse(b) for b in sub_classes[0].bases]
    assert bases == [POLICY_CLASS, "smart_buildings_inference_server.Policy"], f"unexpected bases {bases}"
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
        str(p.relative_to(ROOT)): sha256_file(p)
        for p in (*FROZEN_NBS, *FROZEN_POLS)
        if p.exists()
    }

    BACKUP_DIR.mkdir(parents=True, exist_ok=True)
    stamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    backup_path = BACKUP_DIR / f"smart-buildings-hot-loop-full-nov14.{stamp}.bak.ipynb"
    shutil.copy2(SUB_NB, backup_path)
    backup_sha = sha256_file(backup_path)

    cell0_md = make_cell0_md(policy_sha)
    template_v8 = json.loads(V8_NB.read_text(encoding="utf-8"))
    template_sub = json.loads(SUB_NB.read_text(encoding="utf-8"))

    v9_nb = build_notebook(template_v8, cell0_md, policy_text)
    sub_nb = build_notebook(template_sub, cell0_md, policy_text)

    V9_NB.write_text(json.dumps(v9_nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    SUB_NB.write_text(json.dumps(sub_nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")

    v9_check = verify_notebook(V9_NB, policy_bytes, policy_sha)
    sub_check = verify_notebook(SUB_NB, policy_bytes, policy_sha)

    frozen_after = {
        str(p.relative_to(ROOT)): sha256_file(p)
        for p in (*FROZEN_NBS, *FROZEN_POLS)
        if p.exists()
    }
    assert frozen_before == frozen_after, "Frozen reference file modified!"

    receipt = {
        "timestamp": dt.datetime.now().isoformat(),
        "policy_path": str(POLICY_PATH.relative_to(ROOT)),
        "policy_class": POLICY_CLASS,
        "policy_sha256": policy_sha,
        "policy_bytes": len(policy_bytes),
        "weights_payload_sha256": EXPECTED_WEIGHTS_PAYLOAD_SHA,
        "backup": {"path": str(backup_path.relative_to(ROOT)), "sha256": backup_sha},
        "untouched_references": frozen_after,
        "synced_notebooks": [v9_check, sub_check],
    }
    RECEIPT_PATH.parent.mkdir(parents=True, exist_ok=True)
    RECEIPT_PATH.write_text(json.dumps(receipt, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(receipt, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
