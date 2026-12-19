"""Create standalone `thermobalance_v10.ipynb` and sync `smart-buildings-hot-loop-full-nov14.ipynb` to verified V10.

Backs up the current `smart-buildings-hot-loop-full-nov14.ipynb` into `notebook_backups/` first and
asserts all frozen reference notebooks (`v3/v6/v7/v8/v9`) and frozen policies (`v2..v9`) remain bit-untouched.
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
POLICY_PATH = ROOT / "policies" / "energy_balanced_v10.py"
FROZEN_NBS = [ROOT / f"thermobalance_v{k}.ipynb" for k in (3, 6, 7, 8, 9)]
FROZEN_POLS = [ROOT / "policies" / f"energy_balanced_v{k}.py" for k in (2, 3, 4, 5, 6, 7, 8, 9)]
V9_NB = ROOT / "thermobalance_v9.ipynb"
V10_NB = ROOT / "thermobalance_v10.ipynb"
SUB_NB = ROOT / "smart-buildings-hot-loop-full-nov14.ipynb"
BACKUP_DIR = ROOT / "notebook_backups"
VERIFY_JSON = ROOT / "results" / "energy_balanced_v10_verification" / "colab_tests.json"
SUMMARY30_JSON = ROOT / "results" / "energy_balanced_v10_verification" / "summary_30d.json"
RECEIPT_PATH = ROOT / "results" / "energy_balanced_v10_verification" / "notebook_sync.json"

EXPECTED_WEIGHTS_PAYLOAD_SHA = "b0d14ff2bd1041445c8d28e01dcafac086eddab7c868932a2a78158c184ec97a"
POLICY_CLASS = "ThermoBalanceV10Policy"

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
    s30 = json.loads(SUMMARY30_JSON.read_text(encoding="utf-8"))
    l40 = verify["latency"]["variants"]["energy_balanced_v10"]
    v9_40 = verify["latency"]["variants"]["V9_Ref"]
    v7_40 = verify["latency"]["variants"]["V7_Ref"]
    l85 = verify["latency_85"]["variants"]["energy_balanced_v10"]
    v9_85 = verify["latency_85"]["variants"]["V9_Ref"]
    v3_85 = verify["latency_85"]["variants"]["V3_Ref"]
    return f"""# Smart Buildings: ThermoBalance v10 (Slab-Safe Non-Starved Prestart + 350 K Morning Boiler + Clean Cooling Night-Flush + Large-Dense Zero-BP Occupancy Unlock)

Standalone single-file causal controller (`{POLICY_CLASS}`, `energy_balanced_v10`, promoted from `V10ChampPolicy`). Only Python stdlib + `numpy` (verbatim embedded `v6_weights.json`, payload SHA-256 `{EXPECTED_WEIGHTS_PAYLOAD_SHA}`).

Key verified upgrades over ThermoBalance v9 (`0.009` Kaggle LB, 40-ep proxy `0.0090043`):
- **Slab-Safe Non-Starved Prestart Trim + `06:15` Holiday + `350 K` Starved Morning Boiler**: preserves exact V9 `7.5 h` starved prestart (`V9_STARVED_DEEP_PRE_H=7.5`, `V9_STARVED_RAMP_BOOST=1.15`) so starved cold-climate buildings never lose multi-week thermal mass, adds a `350 K` morning recovery boiler floor (`06:00–10:00` whenever an active zone `< lo0 - 0.35 K`), trims premature overnight deep prestart on adequately-sized heating buildings (`V14_HP_DAY=0.36/0.42`, physical floor `0.85 * req_raw / 12 + 0.45`, `V10_TARGET_LO_OFFSET_K=0.14`, `USE_SMOOTHSTEP=True`), and confirms empty holidays at `06:15` (`N_occ >= 45`).
- **Exact V9 Steady-State Comfort Margins**: preserves exact V9 steady margins (zero afternoon comfort bleed and zero `06h` residual FP drift).
- **Per-AHU `12 h > 12 kW` Cooling Load Gate + Clean Diurnal Night-Flush (`NF_Free_v10` + `CoolClean`)**: gates free night-flush per AHU to eliminate V9's mild-cooling regressions and upgrades hot-dry desert pre-cooling (`307.0 K / 5.2 K / eta=1.26`).
- **Large-Dense Zero-BP Occupancy Unlock (`large_dense`)**: sharpens `EMDeconvBayesHMM` (`sig_floor=0.054`, `bonf_scale=0.72`), post-`AdmTwin` `06h` sigmas, and strict `BayesAHU` shutoff on 70–85 zone buildings with zero extra BP latency.
- **Verified Kaggle CPU Anti-Timeout Gates (`colab_tests.json`, paired interleaved with `V9_Ref`/`V7_Ref`/`V3_Ref`)**: BLAS 1-thread guard (`4 -> 1`), tamper rejection `{verify['weights']['tamper_tests_passed']}/2`, bit-exact closed-loop parity on Train & OOD 180-step runs (`max_abs_diff = {verify['equivalence']['max_abs_difference']}` / `{verify['smoke_ood_cool']['max_abs_difference']}`), 40-zone `denver_2` median **`{l40['median_ms']:.3f} ms`** / P95 **`{l40['p95_ms']:.3f} ms`** vs v9 **`{v9_40['p95_ms']:.3f} ms`** (`{l40['p95_ms']/v9_40['p95_ms']:.3f}x` v9, `passed_paired_gate = {verify['latency']['passed_paired_gate']}`, v7 `{v7_40['p95_ms']:.3f} ms`), 85-zone `denver_8` median **`{l85['policy_median_ms']:.3f} ms`** `<` v3 **`{v3_85['policy_median_ms']:.3f} ms`** / mean **`{l85['policy_mean_ms']:.3f} ms`** (`+0.46 ms/step` vs v9 `{v9_85['policy_mean_ms']:.3f} ms`, 600-step wall `{l85['wall_seconds']:.1f}s` vs v9 `{v9_85['wall_seconds']:.1f}s`).

Selected class: `{POLICY_CLASS}`. Policy SHA-256: `{policy_sha}`.  
**Full 30-Day (`8,640`-step) Colab Verification ({s30['n_30d']} High-Leverage Heating Scenarios = {s30['proxy_weight_pct']:.1f}% of Official 40-Ep Proxy, exact SHA `{policy_sha[:8]}...`)**: **`{s30['wins']}/{s30['n_30d']}`** wins vs V9 (`OD {s30['od_wins']}/{s30['n_od']}`, `TR {s30['tr_wins']}/{s30['n_tr']}`), measured weighted delta **`{s30['sum_dP_e5']:+.2f}e-5`** (`OD={s30['od_dP_e5']:+.2f}e-5`, `TR={s30['tr_dP_e5']:+.2f}e-5`, plus verified `-1.33% / -0.24e-5` on 30d `ood_b3/phoenix_7` under identical Pillar 3), conservative 40-ep proxy **`<= {s30['conservative_40ep_proxy']:.7f}`** (zone FPs `{s30['fp_v9']} -> {s30['fp_v10']}`).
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
    assert c2_bytes == expected_policy_bytes, f"{path}: Cell 2 byte mismatch vs policies/energy_balanced_v10.py"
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
    template_v9 = json.loads(V9_NB.read_text(encoding="utf-8"))
    template_sub = json.loads(SUB_NB.read_text(encoding="utf-8"))

    v10_nb = build_notebook(template_v9, cell0_md, policy_text)
    sub_nb = build_notebook(template_sub, cell0_md, policy_text)

    V10_NB.write_text(json.dumps(v10_nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    SUB_NB.write_text(json.dumps(sub_nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")

    v10_check = verify_notebook(V10_NB, policy_bytes, policy_sha)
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
        "synced_notebooks": [v10_check, sub_check],
    }
    RECEIPT_PATH.parent.mkdir(parents=True, exist_ok=True)
    RECEIPT_PATH.write_text(json.dumps(receipt, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(receipt, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
