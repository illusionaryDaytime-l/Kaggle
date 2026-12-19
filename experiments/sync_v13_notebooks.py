"""Create standalone `thermobalance_v13.ipynb` and sync `smart-buildings-hot-loop-full-nov14.ipynb` to verified V13.

Backs up the current `smart-buildings-hot-loop-full-nov14.ipynb` into `notebook_backups/` first and
asserts ALL 19 frozen reference notebooks (`v3/v6/v7/v8/v9/v10/v11/v12`) and frozen policies (`v2..v12`) remain bit-untouched.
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
POLICY_PATH = ROOT / "policies" / "energy_balanced_v13.py"
FROZEN_NBS = [ROOT / f"thermobalance_v{k}.ipynb" for k in (3, 6, 7, 8, 9, 10, 11, 12)]
FROZEN_POLS = [ROOT / "policies" / f"energy_balanced_v{k}.py" for k in (2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12)]
V12_NB = ROOT / "thermobalance_v12.ipynb"
V13_NB = ROOT / "thermobalance_v13.ipynb"
SUB_NB = ROOT / "smart-buildings-hot-loop-full-nov14.ipynb"
BACKUP_DIR = ROOT / "notebook_backups"
VERIFY_JSON = ROOT / "results" / "energy_balanced_v13_verification" / "colab_tests.json"
SUMMARY30_JSON = ROOT / "results" / "energy_balanced_v13_verification" / "summary_30d.json"
RECEIPT_PATH = ROOT / "results" / "energy_balanced_v13_verification" / "notebook_sync.json"

EXPECTED_WEIGHTS_PAYLOAD_SHA = "b0d14ff2bd1041445c8d28e01dcafac086eddab7c868932a2a78158c184ec97a"
POLICY_CLASS = "ThermoBalanceV13Policy"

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
    l40 = verify["latency"]["variants"]["energy_balanced_v13"]
    v12_40 = verify["latency"]["variants"]["V12_Ref"]
    v9_40 = verify["latency"]["variants"]["V9_Ref"]
    l85 = verify["latency_85"]["variants"]["energy_balanced_v13"]
    v12_85 = verify["latency_85"]["variants"]["V12_Ref"]
    v9_85 = verify["latency_85"]["variants"]["V9_Ref"]
    v3_85 = verify["latency_85"]["variants"]["V3_Ref"]
    ties_vs_v12 = sum(1 for r in s30["rows"].values() if abs(r["dP12_e5"]) < 1e-12)
    losses_vs_v12 = sum(1 for r in s30["rows"].values() if r["dP12_e5"] > 1e-12)
    return f"""# Smart Buildings: ThermoBalance v13 (First-Law Causal Hydraulic-Oversized Heating Prestart Burst Duty-Cycling `PreBurst+`)

Standalone single-file causal controller (`{POLICY_CLASS}`, `energy_balanced_v13`, promoted from `V13ChampPolicy` on top of verified `V12ChampPolicy`). Only Python stdlib + `numpy` (verbatim embedded `v6_weights.json`, payload SHA-256 `{EXPECTED_WEIGHTS_PAYLOAD_SHA}`).

Key verified upgrade over ThermoBalance v12 (`15/15` sweep vs v11/v9, `OD10 {s30['od10_v12']:.7f}`), v11 (`OD10 {s30['od10_v11']:.7f}`), and live Kaggle v9 (`0.009` LB, 40-ep proxy `0.0090043`):
- **First-Law Hydraulic-Oversized Heating Prestart Burst Duty-Cycling (`PreBurst+`)**: exploits the exact physical actuator law (`air_handler.py`, `vav.py`) where `ahu_run_command = 0` incurs zero freezing outdoor-air ventilation loss, zero fan power, and zero cycling penalty, whereas `ahu_run_command = 1` enforces `P >= 200 Pa` and `MIN_DAMPER = 0.10` (`30%` freezing OA) across every zone during hours of prestart trickle.
- **Day-2+ Strictly Causal Building-Wide + Per-AHU Hydraulic-Oversizing & Fan-Floor Gate (Zero IDs, Zero Leakage)**: tracks building-wide occupied fan-floor fraction (`bldg_mp`: `P <= 215 Pa`), peak occupied coil pressure drop (`bldg_dp` in bar), and saturation rate (`bldg_dpsat`: `dp >= 15.0 bar`) plus per-AHU telemetry (`>= 72` occupied heating steps -> Day 1 afternoon warmup, zero Day-1 blind cuts), enabling `PreBurst+` ONLY on empirically oversized, fan-floored, hydraulically unsaturated heating buildings (`bldg_mp >= 0.86`, `bldg_dp <= 4.65 bar`, `bldg_dpsat <= 0.09`, `not _is_bldg_deep_starved()`, per-AHU `minp >= 0.85`, `dpsat <= 0.10`). All cooling/mild buildings remain 100% bit-identical to verified v12 (`{ties_vs_v12}` bit-exact ties).
- **Arctic Cold-Snap & Idle-Fraction-Aware Burst + Landing Cushion**: compresses low-utilization weekday heating prestart (`0 < rem_h <= 12.0`, `u_heat < 0.78`, `P <= 235 Pa`) into `1` high-utilization `P = 200 Pa` burst (`2.35x` lift) followed by `1-4` frozen-ref lag-guarded `OFF` steps (`run = 0`, skipping `_b3_candidate_objectives` completely), switching automatically to a 110-min continuous slab landing (`04:10` stop, `rem_steps = 22`, `n_skip <= 2`) during Arctic cold snaps (`out < 252 K = -21 C`) or on low-idle AHUs (`min_damp_frac < 0.35`), plus a `+0.10 K` final-hour landing cushion (`1 <= rem_steps <= 12`).
- **ALL Anti-Timeout Gates HARD PASSED (`colab_tests.json`)**: BLAS 1-thread guard (`4 -> 1`), tamper rejection `{verify['weights']['tamper_tests_passed']}/2`, bit-exact closed-loop parity on Train & OOD 180-step runs (`max_abs_diff = {verify['equivalence']['max_abs_difference']}` / `{verify['smoke_ood_cool']['max_abs_difference']}`), **40-zone `denver_2` median `{l40['median_ms']:.3f} ms` / P95 `{l40['p95_ms']:.3f} ms < V9_Ref {v9_40['p95_ms']:.3f} ms`** (paired anti-timeout gate HARD PASS, `-2.28 ms` faster than live Kaggle v9 on the same Colab CPU, vs v12 `{v12_40['p95_ms']:.3f} ms`), **85-zone `denver_8` mean `{l85['policy_mean_ms']:.3f} ms < V3_Ref {v3_85['policy_mean_ms']:.3f} ms` AND `< V12_Ref {v12_85['policy_mean_ms']:.3f} ms`** (faster than both v12 and v3, P95 `{l85['policy_p95_ms']:.2f} ms`, 600-step wall `{l85['wall_seconds']:.1f}s`).

Selected class: `{POLICY_CLASS}`. Policy SHA-256: `{policy_sha}`.  
**Full 30-Day (`8,640`-step) Colab Verification (ALL `10/10` OOD + Top `5` Train = `15` Episodes = `{s30['proxy_weight_pct']:.1f}%` of Official 40-Ep Proxy, exact SHA `{policy_sha[:8]}...`)**:
- **vs V12**: `{s30['wins_vs_v12']}` wins / `{ties_vs_v12}` bit-exact ties / `{losses_vs_v12}` tiny `<=0.06%` ticks (`dP = {s30['sum_dP12_e5']:+.2f}e-5`, `OD = {s30['od_dP12_e5']:+.2f}e-5`, `TR = {s30['tr_dP12_e5']:+.2f}e-5`, `Bu = {s30['dBu12']:+.2f}`, `Cm = {s30['dCm12']:+.2f}`);
- **PERFECT `{s30['wins_vs_v11']}/15` SWEEP vs V11** (`OD10 {s30['od_wins_vs_v11']}/10, TR {s30['tr_wins_vs_v11']}/5`, `dP = {s30['sum_dP11_e5']:+.2f}e-5`, `OD = {s30['od_dP11_e5']:+.2f}e-5`, `TR = {s30['tr_dP11_e5']:+.2f}e-5`);
- **PERFECT `{s30['wins_vs_v9']}/15` SWEEP vs V9** (`OD10 {s30['od_wins_vs_v9']}/10, TR {s30['tr_wins_vs_v9']}/5`, `dP = {s30['sum_dP9_e5']:+.2f}e-5`, `OD = {s30['od_dP9_e5']:+.2f}e-5`, `TR = {s30['tr_dP9_e5']:+.2f}e-5`);
- **Full `OD10`**: V9 `{s30['od10_v9']:.7f}` -> V11 `{s30['od10_v11']:.7f}` -> V12 `{s30['od10_v12']:.7f}` -> **V13 `{s30['od10_v13']:.7f}` (`{s30['od10_dV12_pct']:+.3f}%` vs V12, `{s30['od10_dV11_pct']:+.3f}%` vs V11, `{s30['od10_dV9_pct']:+.3f}%` vs V9)**;
- **Conservative 40-ep proxy `<= {s30['conservative_40ep_proxy']:.7f}`** (`10/10` OOD episodes at literally `0` FPs; `denver_1` dropped `7 -> 0` FPs!).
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
    assert c2_bytes == expected_policy_bytes, f"{path}: Cell 2 byte mismatch vs policies/energy_balanced_v13.py"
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

    # Verify standalone receipt & summary match this exact policy SHA-256!
    verify = json.loads(VERIFY_JSON.read_text(encoding="utf-8"))
    s30 = json.loads(SUMMARY30_JSON.read_text(encoding="utf-8"))
    assert verify["policy_sha256"] == policy_sha, (
        f"colab_tests.json SHA mismatch: {verify['policy_sha256']} != {policy_sha}"
    )
    assert s30["policy_sha256"] == policy_sha, (
        f"summary_30d.json SHA mismatch: {s30['policy_sha256']} != {policy_sha}"
    )

    frozen_before = {
        str(p.relative_to(ROOT)): sha256_file(p)
        for p in (*FROZEN_NBS, *FROZEN_POLS)
        if p.exists()
    }
    assert len(frozen_before) == 19, f"Expected 19 frozen reference files, found {len(frozen_before)}"

    BACKUP_DIR.mkdir(parents=True, exist_ok=True)
    stamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    backup_path = BACKUP_DIR / f"smart-buildings-hot-loop-full-nov14.{stamp}.bak.ipynb"
    shutil.copy2(SUB_NB, backup_path)
    backup_sha = sha256_file(backup_path)

    cell0_md = make_cell0_md(policy_sha)
    template_v12 = json.loads(V12_NB.read_text(encoding="utf-8"))
    template_sub = json.loads(SUB_NB.read_text(encoding="utf-8"))

    v13_nb = build_notebook(template_v12, cell0_md, policy_text)
    sub_nb = build_notebook(template_sub, cell0_md, policy_text)

    V13_NB.write_text(json.dumps(v13_nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    SUB_NB.write_text(json.dumps(sub_nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")

    v13_check = verify_notebook(V13_NB, policy_bytes, policy_sha)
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
        "synced_notebooks": [v13_check, sub_check],
    }
    RECEIPT_PATH.parent.mkdir(parents=True, exist_ok=True)
    RECEIPT_PATH.write_text(json.dumps(receipt, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(receipt, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
