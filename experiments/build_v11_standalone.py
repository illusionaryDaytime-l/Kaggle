"""Build standalone single-file `/home/l/D/Kaggle/policies/energy_balanced_v11.py` from frozen v9 + V11ChampPolicy.

Guarantees:
  - Frozen `policies/energy_balanced_v2..v10.py` are NEVER modified (SHA-256 verified before & after);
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
V11_MOD = ROOT / "experiments/v11_champ.py"
V11_OUT = ROOT / "policies/energy_balanced_v11.py"

EXPECTED_V6_SHA = "b0d14ff2bd1041445c8d28e01dcafac086eddab7c868932a2a78158c184ec97a"
ALLOWED_IMPORTS = set(sys.stdlib_module_names) | {"numpy"}


def sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main() -> None:
    frozen = [ROOT / f"policies/energy_balanced_v{k}.py" for k in range(2, 11) if (ROOT / f"policies/energy_balanced_v{k}.py").exists()]
    frozen_before = {p.name: sha256_file(p) for p in frozen}

    v9_src = V9_PATH.read_text()
    marker = "class ThermoBalanceV9Policy(V9v23ChampPolicy):"
    assert marker in v9_src, "Marker not found in v9!"
    prefix = v9_src.split(marker)[0]

    v11_src = V11_MOD.read_text()
    cls_marker = "class LiveThrottledBPBayesHMM(FastThrottledBPBayesHMM):"
    end_marker = "V11_CHAMP_VARIANTS:"
    assert cls_marker in v11_src and end_marker in v11_src
    v11_body = v11_src.split(cls_marker, 1)[1].split(end_marker, 1)[0].rstrip()

    out_src = (
        prefix
        + "\n# ==========================================================================\n"
        + "# ThermoBalance v11: P95-Safe Deduplicated Live-BP + 4-Feature Lagged AdmTwin\n"
        + "# + Zero-FP Faster Large-Dense + Exact Pure-Heating MPC Pruning\n"
        + "# + Zero-Regression Non-Starved PreClean / Friday Drain / Safe Cooling\n"
        + "# ==========================================================================\n"
        + cls_marker
        + v11_body
        + "\n\n\nclass ThermoBalanceV11Policy(V11ChampPolicy):\n"
        + '    """Standalone ThermoBalance v11 competition policy (`stdlib + numpy` only, strictly causal)."""\n\n'
        + '    name = "energy_balanced_v11"\n\n\n'
        + "Policy = ThermoBalanceV11Policy\n"
    )
    V11_OUT.write_text(out_src)
    py_compile.compile(str(V11_OUT), doraise=True)

    # 1. Verify ALL frozen v2..v10 files untouched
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
    assert not extra, f"Forbidden imports in standalone v11: {extra}"
    # 4. Verify zero forbidden ID strings in V11 section
    v11_tail = out_src.split(cls_marker, 1)[1].lower()
    for bad in ("fairbanks", "phoenix", "singapore", "atlanta", "denver", "minneapolis", "ood_b", "building_train", "509", "511", "512", "513", "520"):
        assert bad not in v11_tail, f"Forbidden token {bad!r} in V11 code!"

    # 5. Mock-verify both modular V11ChampPolicy and standalone policies/energy_balanced_v11.py!
    sys.path.insert(0, str(ROOT))
    from experiments.v8_colab_utils import mock_verify_policy
    from experiments.v11_champ import V11ChampPolicy
    from policies.energy_balanced_v11 import Policy as StandalonePolicy, WEIGHTS_SHA256

    assert WEIGHTS_SHA256 == EXPECTED_V6_SHA
    mock_verify_policy(V11ChampPolicy)
    mock_verify_policy(StandalonePolicy)

    print(f"Built {V11_OUT} ({V11_OUT.stat().st_size:,} bytes, SHA256={sha256_file(V11_OUT)})")
    print(f"Imports OK: {sorted(found_imports)}")
    print(f"All {len(frozen)} frozen v2..v10 policies verified bit-untouched.")
    print("Mock verification OK (both V11ChampPolicy & ThermoBalanceV11Policy).")


if __name__ == "__main__":
    main()
