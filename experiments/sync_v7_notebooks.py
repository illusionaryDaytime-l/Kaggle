"""Create thermobalance_v7.ipynb and sync smart-buildings-hot-loop-full-nov14.ipynb to frozen V7."""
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
POLICY_PATH = ROOT / "policies" / "energy_balanced_v7.py"
V6_NB = ROOT / "thermobalance_v6.ipynb"
V7_NB = ROOT / "thermobalance_v7.ipynb"
SUB_NB = ROOT / "smart-buildings-hot-loop-full-nov14.ipynb"
V3_NB = ROOT / "thermobalance_v3.ipynb"
BACKUP_DIR = ROOT / "notebook_backups"
RECEIPT_PATH = ROOT / "results" / "energy_balanced_v7_verification" / "notebook_sync.json"

EXPECTED_POLICY_SHA = "3b2ac31845823f1981abf96a1f07b45afe19a783c9d5ed779af6f464a6d7aa58"
EXPECTED_WEIGHTS_PAYLOAD_SHA = "b0d14ff2bd1041445c8d28e01dcafac086eddab7c868932a2a78158c184ec97a"

CELL0_MD = """# Smart Buildings: ThermoBalance v7 (Thermal-Storage + All-Day Neural Guard MPC)

Thermal-storage, causal starvation-gated prestart, and all-day neural-ensemble risk-sensitive MPC controller (`ThermalStorageNeuralMpcPolicy`, `energy_balanced_v7`).

Key upgrades over Fast v6:
- **All-day unlocked neural ensemble guard**: unlocks the 3-member DAgger neural guard across the occupied cooling day (`COOL_GUARD_FIRST_HOURS = 13.0`) with a fast `±0.30 K` pre-filter and true comfort-band (`±0.015 K`) tracking, replacing the obsolete ARX gate with a union ARX + neural accuracy gate (`-21.4%` Train-30 and `-21.2%` OOD-10 comfort loss vs Fast v6).
- **24h peak-gated prestart cooling**: defers pre-05:00 prestart cooling to 05:00 in mild tropical climates (`t_peak < 306.5 K`) while preserving 03:00 slab precooling in extreme desert heat (`t_peak >= 306.5 K`).
- **Exact Bellman thermal-mass TOU cooling storage**: exploits the 3.0 K comfort band, 4-hour floor-slab thermal capacitance, weekday TOU tariff jump, diurnal ventilation factor, and peak fan savings with exact gain-canceling value accounting (`TOU_ETA = 1.08`), guarded against simultaneous reheat and winter heating.
- **Per-AHU causal starvation-gated Arctic prestart**: tracks causal morning high-pressure and late-morning deficit per AHU to enable capacity-aware deep-cold prestart (`outside <= 264 K`) strictly on starved/urgent AHUs.
- **Fast Kaggle CPU runtime**: in-process single-thread BLAS guard (`4 -> 1` threads), zero-copy contiguous 3-member BLAS GEMMs, exact standby fast-path, and deduplicated operating points (`4.291 ms` mean on 85-zone `building_train_2/denver_8` vs `4.292 ms` for Fast v6 and `5.575 ms` for v3; 40-zone P95 `11.081 ms`).

Only Python standard library + `numpy` (verbatim embedded `v6_weights.json`, payload SHA256 `b0d14ff2bd1041445c8d28e01dcafac086eddab7c868932a2a78158c184ec97a`).  
Selected class: `ThermalStorageNeuralMpcPolicy`. Policy SHA256: `3b2ac31845823f1981abf96a1f07b45afe19a783c9d5ed779af6f464a6d7aa58`.  
Verified 30-scenario Train score: `0.006609099` (`0.00661`, `-0.233%` vs Fast v6, `30/0/0` vs v3); Frozen OOD-10: `0.015382887` (`-0.232%` vs Fast v6, `10/0/0` vs v3).
"""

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

CELL3_CODE = """from kaggle_evaluation import smart_buildings_inference_server
class SubmissionPolicy(ThermalStorageNeuralMpcPolicy, smart_buildings_inference_server.Policy):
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


def build_notebook(template_nb: dict, policy_text: str) -> dict:
    nb = copy.deepcopy(template_nb)
    assert len(nb["cells"]) == 4, f"Expected 4 cells, got {len(nb['cells'])}"

    nb["cells"][0]["cell_type"] = "markdown"
    nb["cells"][0]["source"] = to_source_lines(CELL0_MD)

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


def verify_notebook(path: Path, expected_policy_bytes: bytes) -> dict:
    nb = json.loads(path.read_text(encoding="utf-8"))
    assert len(nb["cells"]) == 4, f"{path}: expected 4 cells"
    c0 = "".join(nb["cells"][0]["source"])
    c1 = "".join(nb["cells"][1]["source"])
    c2 = "".join(nb["cells"][2]["source"])
    c3 = "".join(nb["cells"][3]["source"])

    assert nb["cells"][0]["cell_type"] == "markdown"
    assert "ThermalStorageNeuralMpcPolicy" in c0
    assert EXPECTED_POLICY_SHA in c0

    # AST verify cells 1, 2, 3
    ast.parse(c1)
    t2 = ast.parse(c2)
    t3 = ast.parse(c3)

    # Cell 1 BLAS guard check
    for key in (
        "OPENBLAS_NUM_THREADS",
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
    ):
        assert key in c1, f"{path}: missing {key} in Cell 1"
    assert "numpy" not in c1, f"{path}: Cell 1 must not import numpy"

    # Cell 2 byte parity and imports
    c2_bytes = c2.encode("utf-8")
    assert c2_bytes == expected_policy_bytes, f"{path}: Cell 2 byte mismatch vs policies/energy_balanced_v7.py"
    c2_imports = non_stdlib_imports(c2)
    assert c2_imports == ["numpy"], f"{path}: unexpected Cell 2 non-stdlib imports {c2_imports}"
    classes = [n.name for n in t2.body if isinstance(n, ast.ClassDef)]
    assert "ThermalStorageNeuralMpcPolicy" in classes, f"{path}: ThermalStorageNeuralMpcPolicy missing"

    # Cell 3 SubmissionPolicy inheritance check
    sub_classes = [n for n in t3.body if isinstance(n, ast.ClassDef) and n.name == "SubmissionPolicy"]
    assert len(sub_classes) == 1, f"{path}: SubmissionPolicy missing in Cell 3"
    bases = [ast.unparse(b) for b in sub_classes[0].bases]
    assert bases == [
        "ThermalStorageNeuralMpcPolicy",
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
    assert policy_sha == EXPECTED_POLICY_SHA, f"Policy SHA mismatch: {policy_sha} != {EXPECTED_POLICY_SHA}"
    policy_text = policy_bytes.decode("utf-8")

    v6_sha_before = sha256_file(V6_NB)
    v3_sha_before = sha256_file(V3_NB) if V3_NB.exists() else None

    # Backup existing submission notebook before overwriting
    BACKUP_DIR.mkdir(parents=True, exist_ok=True)
    stamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    backup_path = BACKUP_DIR / f"smart-buildings-hot-loop-full-nov14.{stamp}.bak.ipynb"
    shutil.copy2(SUB_NB, backup_path)
    backup_sha = sha256_file(backup_path)

    template_v6 = json.loads(V6_NB.read_text(encoding="utf-8"))
    template_sub = json.loads(SUB_NB.read_text(encoding="utf-8"))

    v7_nb = build_notebook(template_v6, policy_text)
    sub_nb = build_notebook(template_sub, policy_text)

    V7_NB.write_text(json.dumps(v7_nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    SUB_NB.write_text(json.dumps(sub_nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")

    v7_check = verify_notebook(V7_NB, policy_bytes)
    sub_check = verify_notebook(SUB_NB, policy_bytes)

    v6_sha_after = sha256_file(V6_NB)
    v3_sha_after = sha256_file(V3_NB) if V3_NB.exists() else None
    assert v6_sha_before == v6_sha_after, "thermobalance_v6.ipynb was modified!"
    assert v3_sha_before == v3_sha_after, "thermobalance_v3.ipynb was modified!"

    receipt = {
        "timestamp": dt.datetime.now().isoformat(),
        "policy_path": str(POLICY_PATH.relative_to(ROOT)),
        "policy_sha256": policy_sha,
        "policy_bytes": len(policy_bytes),
        "weights_payload_sha256": EXPECTED_WEIGHTS_PAYLOAD_SHA,
        "backup": {
            "path": str(backup_path.relative_to(ROOT)),
            "sha256": backup_sha,
        },
        "untouched_references": {
            "thermobalance_v6.ipynb": v6_sha_after,
            "thermobalance_v3.ipynb": v3_sha_after,
        },
        "synced_notebooks": [v7_check, sub_check],
    }
    RECEIPT_PATH.parent.mkdir(parents=True, exist_ok=True)
    RECEIPT_PATH.write_text(json.dumps(receipt, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(receipt, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
