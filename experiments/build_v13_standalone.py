"""Build standalone single-file `/home/l/D/Kaggle/policies/energy_balanced_v13.py` from frozen v12 + V13ChampPolicy.

Guarantees:
  - Frozen `policies/energy_balanced_v2..v12.py` are NEVER modified (SHA-256 verified before & after);
  - Pure `stdlib + numpy` only (AST import audit);
  - Exact pre-NumPy + post-NumPy BLAS 1-thread guard preserved verbatim;
  - Verbatim `v6_weights.json` payload + SHA-256 `b0d14ff2bd1041445c8d28e01dcafac086eddab7c868932a2a78158c184ec97a`;
  - Zero building/scenario/weather/date IDs, zero OOD leakage.
"""
from __future__ import annotations

import ast
import hashlib
from pathlib import Path
import py_compile
import sys

ROOT = Path("/home/l/D/Kaggle")
V12_PATH = ROOT / "policies/energy_balanced_v12.py"
V13_MOD = ROOT / "experiments/v13_champ.py"
V13_OUT = ROOT / "policies/energy_balanced_v13.py"

EXPECTED_V6_SHA = "b0d14ff2bd1041445c8d28e01dcafac086eddab7c868932a2a78158c184ec97a"
ALLOWED_IMPORTS = set(sys.stdlib_module_names) | {"numpy"}


def sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main() -> None:
    frozen = [
        ROOT / f"policies/energy_balanced_v{k}.py"
        for k in range(2, 13)
        if (ROOT / f"policies/energy_balanced_v{k}.py").exists()
    ]
    frozen_before = {p.name: sha256_file(p) for p in frozen}

    v12_src = V12_PATH.read_text()
    marker = "class ThermoBalanceV12Policy(V12ChampPolicy):"
    assert marker in v12_src, "Marker not found in v12!"
    prefix = v12_src.split(marker)[0]

    v13_src = V13_MOD.read_text()
    cls_marker = "class V13ChampPolicy(V12ChampPolicy):"
    end_marker = "V13_CHAMP_VARIANTS:"
    assert cls_marker in v13_src and end_marker in v13_src
    v13_body = v13_src.split(cls_marker, 1)[1].split(end_marker, 1)[0].rstrip()

    out_src = (
        prefix
        + "\n# ==========================================================================\n"
        + "# ThermoBalance v13: First-Law Causal Hydraulic-Oversized Heating Prestart\n"
        + "# Burst Duty-Cycling (PreBurst+) on Empirically Fan-Floored AHUs\n"
        + "# + Idle-Fraction-Aware Landing Stop Time & +0.10 K Landing Cushion\n"
        + "# ==========================================================================\n"
        + cls_marker
        + v13_body
        + "\n\n\nclass ThermoBalanceV13Policy(V13ChampPolicy):\n"
        + '    """Standalone ThermoBalance v13 competition policy (`stdlib + numpy` only, strictly causal)."""\n\n'
        + '    name = "energy_balanced_v13"\n\n\n'
        + "Policy = ThermoBalanceV13Policy\n"
    )
    V13_OUT.write_text(out_src)
    py_compile.compile(str(V13_OUT), doraise=True)

    # 1. Verify ALL frozen v2..v12 files untouched
    for p in frozen:
        assert sha256_file(p) == frozen_before[p.name], f"Frozen file {p.name} modified!"
    # 2. Verify verbatim v6 SHA present
    assert EXPECTED_V6_SHA in out_src, "V6 WEIGHTS_SHA256 missing!"
    # 3. Verify AST imports strictly stdlib + numpy
    tree = ast.parse(out_src)
    found_imports = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                found_imports.add(a.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.module:
            found_imports.add(node.module.split(".")[0])
    extra = found_imports - ALLOWED_IMPORTS
    assert not extra, f"Forbidden imports in standalone v13: {extra}"
    # 4. Verify zero forbidden ID strings in V13 section
    v13_tail = out_src.split(cls_marker, 1)[1].lower()
    for bad in (
        "fairbanks", "phoenix", "singapore", "atlanta", "denver", "minneapolis",
        "ood_b", "building_train", "509", "511", "512", "513", "520",
    ):
        assert bad not in v13_tail, f"Forbidden token {bad!r} in V13 code!"

    # 5. Mock-verify both modular V13ChampPolicy and standalone policies/energy_balanced_v13.py!
    sys.path.insert(0, str(ROOT))
    from experiments.v8_colab_utils import mock_verify_policy
    from experiments.v13_champ import V13ChampPolicy
    from policies.energy_balanced_v13 import Policy as StandalonePolicy, WEIGHTS_SHA256

    assert WEIGHTS_SHA256 == EXPECTED_V6_SHA
    mock_verify_policy(V13ChampPolicy)
    mock_verify_policy(StandalonePolicy)

    print(f"Built {V13_OUT} ({V13_OUT.stat().st_size:,} bytes, SHA256={sha256_file(V13_OUT)})")
    print(f"Imports OK: {sorted(found_imports)}")
    print(f"All {len(frozen)} frozen v2..v12 policies verified bit-untouched.")
    print("Mock verification OK (both V13ChampPolicy & ThermoBalanceV13Policy).")


if __name__ == "__main__":
    main()
