"""Build standalone single-file `/home/l/D/Kaggle/policies/energy_balanced_v10.py` from frozen v9 + V10ChampPolicy.

Guarantees:
  - Frozen `policies/energy_balanced_v9.py` is NEVER modified (SHA-256 verified before & after);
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
V9_PATH = ROOT / "policies/energy_balanced_v9.py"
V10_MOD = ROOT / "experiments/v10_champ.py"
V10_OUT = ROOT / "policies/energy_balanced_v10.py"

EXPECTED_V6_SHA = "b0d14ff2bd1041445c8d28e01dcafac086eddab7c868932a2a78158c184ec97a"
ALLOWED_IMPORTS = set(sys.stdlib_module_names) | {"numpy"}


def sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main() -> None:
    v9_sha_before = sha256_file(V9_PATH)
    v9_src = V9_PATH.read_text()
    marker = "class ThermoBalanceV9Policy(V9v23ChampPolicy):"
    assert marker in v9_src, "Marker not found in v9!"
    prefix = v9_src.split(marker)[0]

    v10_src = V10_MOD.read_text()
    cls_marker = "class V10ChampPolicy(V9v23ChampPolicy):"
    end_marker = "V10_CHAMP_VARIANTS:"
    assert cls_marker in v10_src and end_marker in v10_src
    v10_cls_body = v10_src.split(cls_marker, 1)[1].split(end_marker, 1)[0].rstrip()

    out_src = (
        prefix
        + "\n# ==========================================================================\n"
        + "# ThermoBalance v10: Unified 2-Phase Convex Prestart + 350K Recovery\n"
        + "# + Heating One-Sided Steady Margin + Per-AHU Clean NF_Free / CoolClean\n"
        + "# + Zero-BP Large-Dense Occupancy Unlock\n"
        + "# ==========================================================================\n"
        + cls_marker
        + v10_cls_body
        + "\n\n\nclass ThermoBalanceV10Policy(V10ChampPolicy):\n"
        + '    """Standalone ThermoBalance v10 competition policy (`stdlib + numpy` only, strictly causal)."""\n\n'
        + '    name = "energy_balanced_v10"\n\n\n'
        + "Policy = ThermoBalanceV10Policy\n"
    )
    V10_OUT.write_text(out_src)
    py_compile.compile(str(V10_OUT), doraise=True)

    # 1. Verify frozen v9 untouched
    assert sha256_file(V9_PATH) == v9_sha_before, "Frozen v9 modified!"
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
    assert not extra, f"Forbidden imports in standalone v10: {extra}"
    # 4. Verify zero forbidden ID strings in V10 class section
    v10_tail = out_src.split(cls_marker, 1)[1].lower()
    for bad in ("fairbanks", "phoenix", "singapore", "atlanta", "denver", "minneapolis", "ood_b", "building_train", "509", "511", "512", "513", "520"):
        assert bad not in v10_tail, f"Forbidden token {bad!r} in V10 code!"

    # 5. Mock-verify both experiments/v10_champ.py and standalone policies/energy_balanced_v10.py!
    sys.path.insert(0, str(ROOT))
    from experiments.v8_colab_utils import mock_verify_policy
    from experiments.v10_champ import V10ChampPolicy
    from policies.energy_balanced_v10 import Policy as StandalonePolicy, WEIGHTS_SHA256

    assert WEIGHTS_SHA256 == EXPECTED_V6_SHA
    mock_verify_policy(V10ChampPolicy)
    mock_verify_policy(StandalonePolicy)

    print(f"Built {V10_OUT} ({V10_OUT.stat().st_size:,} bytes, SHA256={sha256_file(V10_OUT)})")
    print(f"Imports OK: {sorted(found_imports)}")
    print(f"Frozen v9 SHA256 verified untouched: {v9_sha_before}")
    print("Mock verification OK (both V10ChampPolicy & ThermoBalanceV10Policy).")


if __name__ == "__main__":
    main()
