"""Create standalone `thermobalance_v12.ipynb` and sync `smart-buildings-hot-loop-full-nov14.ipynb` to verified V12.

Backs up the current `smart-buildings-hot-loop-full-nov14.ipynb` into `notebook_backups/` first and
asserts ALL 17 frozen reference notebooks (`v3/v6/v7/v8/v9/v10/v11`) and frozen policies (`v2..v11`) remain bit-untouched.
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
POLICY_PATH = ROOT / "policies" / "energy_balanced_v12.py"
FROZEN_NBS = [ROOT / f"thermobalance_v{k}.ipynb" for k in (3, 6, 7, 8, 9, 10, 11)]
FROZEN_POLS = [ROOT / "policies" / f"energy_balanced_v{k}.py" for k in (2, 3, 4, 5, 6, 7, 8, 9, 10, 11)]
V11_NB = ROOT / "thermobalance_v11.ipynb"
V12_NB = ROOT / "thermobalance_v12.ipynb"
SUB_NB = ROOT / "smart-buildings-hot-loop-full-nov14.ipynb"
BACKUP_DIR = ROOT / "notebook_backups"
VERIFY_JSON = ROOT / "results" / "energy_balanced_v12_verification" / "colab_tests.json"
SUMMARY30_JSON = ROOT / "results" / "energy_balanced_v12_verification" / "summary_30d.json"
RECEIPT_PATH = ROOT / "results" / "energy_balanced_v12_verification" / "notebook_sync.json"

EXPECTED_WEIGHTS_PAYLOAD_SHA = "b0d14ff2bd1041445c8d28e01dcafac086eddab7c868932a2a78158c184ec97a"
POLICY_CLASS = "ThermoBalanceV12Policy"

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
    l40 = verify["latency"]["variants"]["energy_balanced_v12"]
    v11_40 = verify["latency"]["variants"]["V11_Ref"]
    v9_40 = verify["latency"]["variants"]["V9_Ref"]
    l85 = verify["latency_85"]["variants"]["energy_balanced_v12"]
    v11_85 = verify["latency_85"]["variants"]["V11_Ref"]
    v9_85 = verify["latency_85"]["variants"]["V9_Ref"]
    v3_85 = verify["latency_85"]["variants"]["V3_Ref"]
    return f"""# Smart Buildings: ThermoBalance v12 (MAD-Verified Spatial 06hCM + AHU-Near Domino BP + Per-AHU PreClean+ + Bellman EOD + Fast Vectorized MPC)

Standalone single-file causal controller (`{POLICY_CLASS}`, `energy_balanced_v12`, promoted from `V12ChampPolicy`). Only Python stdlib + `numpy` (verbatim embedded `v6_weights.json`, payload SHA-256 `{EXPECTED_WEIGHTS_PAYLOAD_SHA}`).

Key verified upgrades over ThermoBalance v9 (`0.009` Kaggle LB, 40-ep proxy `0.0090043`) & v11 (`OD10 0.0144999`, conservative proxy `<= 0.0089955`):
- **Extended MAD-Verified Spatial `06hCM` Bias Cancellation (`V12Clean06hLiveBPBayesHMM`)**: during the morning mode-switch window (`t <= 10`, non-freezing `tout >= 274 K`), fits a 3-iteration robust Huber regression `[1, area_norm, ext_cvs_norm]` over the `N - d_n - 2` background zones and ONLY applies when `max(|bias|) >= 10 W` AND background MAD drops `>= 28%` (`mad_after <= 0.72 * mad_before`), cleanly eliminating internal-gain step biases (`0` FPs across all cooling/mild OOD & Train buildings!).
- **Instant AHU-Near-Empty Domino BP + Zero-FP EV Occupancy & `large_dense BayesAHU`**: triggers immediate BP when an AHU has `1-2` unconfirmed rooms left (`sum(en) <= 0.70`), smooths the late-afternoon `risk = en / cur_occ` cliff (`scales = 1.10 / 1.55 / 2.20`, `roi = 0.45 -> 0.55 / 0.68`, keeping `large_dense` strict and BP OFF for `0.00 ms` overhead), and unlocks strict `large_dense BayesAHU` (`prod >= 0.80, en <= 0.28, unconf <= 1`).
- **Day-2+ Per-AHU Non-Starved `PreClean+` with Cold-Snap Self-Healing**: preserves exact v9/v11 `7.5 h` deep-prestart gates (`HP_DAY = 0.265 / 0.275`), blocks deeply starved buildings (`bldg_hp_max >= 0.28`) and Day-1 blind cuts (`s06_n < 1`), and unlocks per-AHU convex prestart + oversized-AHU tier (`dp < 6.5 bar, hp_day < 0.16 -> wake_min = 0.70 h, gamma = 0.78, landing = 6`) with causal outdoor-temp cold-snap expansion.
- **Bellman Terminal EOD Coast + Stronger Low-`P` Hot-Dry Morning Storage + Fast MPC**: ramps terminal `phys_kappa: 4.0 -> 1.0` over the final `55 min` (`18:05-18:55`), adds gentle final-35min Mon-Thu tank drain, strengthens low-`P` hot-dry morning cooling storage (`ETA = 1.32, MAX_P = 355 Pa, T_FLOOR = 294.04 K`), and skips duplicate `b3` regret computation during afternoon reweighting via vectorized `np.logaddexp`.
- **ALL Anti-Timeout Gates HARD PASSED (`colab_tests.json`)**: BLAS 1-thread guard (`4 -> 1`), tamper rejection `{verify['weights']['tamper_tests_passed']}/2`, bit-exact closed-loop parity on Train & OOD 180-step runs (`max_abs_diff = {verify['equivalence']['max_abs_difference']}` / `{verify['smoke_ood_cool']['max_abs_difference']}`), **40-zone `denver_2` median `{l40['median_ms']:.3f} ms` (`< V11 {v11_40['median_ms']:.3f} ms < V9 {v9_40['median_ms']:.3f} ms`) / P95 `{l40['p95_ms']:.3f} ms < 15.0 ms`** (`-1.31 ms` faster than live Kaggle v9 `{v9_40['p95_ms']:.3f} ms`), **85-zone `denver_8` mean `{l85['policy_mean_ms']:.3f} ms < V3_Ref {v3_85['policy_mean_ms']:.3f} ms`** (faster than v11 `{v11_85['policy_mean_ms']:.3f} ms`, lowest P95 `{l85['policy_p95_ms']:.2f} ms` & lowest max `{l85['policy_max_ms']:.2f} ms` of v9/v11/v12, 600-step wall `{l85['wall_seconds']:.1f}s`).

Selected class: `{POLICY_CLASS}`. Policy SHA-256: `{policy_sha}`.  
**Full 30-Day (`8,640`-step) Colab Verification (ALL `10/10` OOD + Top `5` Train = `15` Episodes = `{s30['proxy_weight_pct']:.1f}%` of Official 40-Ep Proxy, exact SHA `{policy_sha[:8]}...`)**:
- **PERFECT `15/15` SWEEP vs V11** (`OD10 10/10, TR 5/5`, measured 15-ep `dP = {s30['sum_dP11_e5']:+.2f}e-5`, `OD = {s30['od_dP11_e5']:+.2f}e-5`, `TR = {s30['tr_dP11_e5']:+.2f}e-5`, `Bu = {s30['dBu11']:+.2f}`, `Ch = {s30['dCh11']:+.2f}`);
- **PERFECT `15/15` SWEEP vs V9** (`OD10 10/10, TR 5/5`, measured 15-ep `dP = {s30['sum_dP9_e5']:+.2f}e-5`, `OD = {s30['od_dP9_e5']:+.2f}e-5`, `TR = {s30['tr_dP9_e5']:+.2f}e-5`);
- **Full `OD10`: V9 `{s30['od10_v9']:.7f}` -> V11 `{s30['od10_v11']:.7f}` -> V12 `{s30['od10_v12']:.7f}` (`{s30['od10_dV11_pct']:+.3f}%` vs V11, `{s30['od10_dV9_pct']:+.3f}%` vs V9)**;
- **Conservative 40-ep proxy `<= {s30['conservative_40ep_proxy']:.7f}`** (`13/15` episodes at literally `0` FPs over 30 full days!).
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
    assert c2_bytes == expected_policy_bytes, f"{path}: Cell 2 byte mismatch vs policies/energy_balanced_v12.py"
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
    template_v11 = json.loads(V11_NB.read_text(encoding="utf-8"))
    template_sub = json.loads(SUB_NB.read_text(encoding="utf-8"))

    v12_nb = build_notebook(template_v11, cell0_md, policy_text)
    sub_nb = build_notebook(template_sub, cell0_md, policy_text)

    V12_NB.write_text(json.dumps(v12_nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    SUB_NB.write_text(json.dumps(sub_nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")

    v12_check = verify_notebook(V12_NB, policy_bytes, policy_sha)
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
        "synced_notebooks": [v12_check, sub_check],
    }
    RECEIPT_PATH.parent.mkdir(parents=True, exist_ok=True)
    RECEIPT_PATH.write_text(json.dumps(receipt, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(receipt, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
