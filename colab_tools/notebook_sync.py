#!/usr/bin/env python3
"""Extract policy code from or inject finalized policy code into the Kaggle submission notebook.

Examples:
  # 1) Extract Cell 2 from smart-buildings-hot-loop-full-nov14.ipynb into a local .py file
  python colab_tools/notebook_sync.py extract \
      --out policies/hot_loop_base.py

  # 2) Inject a validated local policy file back into Cell 2 & Cell 3 (auto-creates backup)
  python colab_tools/notebook_sync.py inject \
      --policy-file policies/my_policy.py \
      --policy-class SaturatedHotLoopPolicy
"""

from __future__ import annotations

import argparse
import ast
from datetime import datetime
import hashlib
import json
from pathlib import Path
import re
import shutil
import sys

WORKSPACE_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_NOTEBOOK = WORKSPACE_ROOT / "smart-buildings-hot-loop-full-nov14.ipynb"
BACKUP_DIR = WORKSPACE_ROOT / "notebook_backups"

# Packages present in starter-kit/pyproject.toml or standard Kaggle Python images.
COMMON_ALLOWED_IMPORTS = {
    "numpy",
    "scipy",
    "pandas",
    "numba",
    "sklearn",
    "torch",
    "gymnasium",
    "gin",
    "cv2",
    "PIL",
    "pytz",
    "holidays",
    "yaml",
    "tqdm",
    "absl",
    "matplotlib",
    "seaborn",
    "plotly",
    "google",
    "smart_buildings",
}


def _to_nb_source_lines(text: str) -> list[str]:
    if not text:
        return []
    lines = text.splitlines(keepends=True)
    return lines


def _validate_policy_source(src: str, class_name: str) -> tuple[str, list[str]]:
    tree = ast.parse(src)
    classes = {
        node.name: node
        for node in tree.body
        if isinstance(node, ast.ClassDef)
    }
    if class_name not in classes:
        available = sorted(classes.keys())
        raise ValueError(
            f"Class {class_name!r} not found at top level. "
            f"Available classes: {available[-10:]}"
        )

    # Check top-level imports for anything unexpected outside stdlib + allowed pkgs
    stdlib = getattr(sys, "stdlib_module_names", set())
    unknown_imports: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                if root not in stdlib and root not in COMMON_ALLOWED_IMPORTS:
                    unknown_imports.add(root)
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            root = node.module.split(".")[0]
            if root not in stdlib and root not in COMMON_ALLOWED_IMPORTS:
                unknown_imports.add(root)

    sha256 = hashlib.sha256(src.encode("utf-8")).hexdigest()
    return sha256, sorted(unknown_imports)


def cmd_extract(args: argparse.Namespace) -> int:
    nb_path: Path = args.notebook.resolve()
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    if len(nb["cells"]) < 4:
        raise ValueError(f"Expected >= 4 cells in {nb_path}, found {len(nb['cells'])}")

    cell2_src = "".join(nb["cells"][2]["source"])
    cell3_src = "".join(nb["cells"][3]["source"])
    match = re.search(r"class\s+SubmissionPolicy\(\s*([A-Za-z_][A-Za-z0-9_]*)\s*,", cell3_src)
    detected_class = match.group(1) if match else "<unknown>"

    out_path: Path = args.out.resolve()
    if out_path.exists() and not args.force:
        raise FileExistsError(f"{out_path} already exists. Pass --force to overwrite.")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(cell2_src, encoding="utf-8")

    sha256 = hashlib.sha256(cell2_src.encode("utf-8")).hexdigest()
    print(f"Extracted Cell 2 ({len(cell2_src.splitlines())} lines) -> {out_path}")
    print(f"Detected submission class in Cell 3: {detected_class}")
    print(f"SHA256: {sha256}")
    return 0


def cmd_inject(args: argparse.Namespace) -> int:
    policy_path: Path = args.policy_file.resolve()
    nb_path: Path = args.notebook.resolve()
    out_nb_path: Path = (args.output or nb_path).resolve()

    src = policy_path.read_text(encoding="utf-8")
    sha256, unknown_imports = _validate_policy_source(src, args.policy_class)

    if unknown_imports:
        print(
            f"WARNING: Non-standard imports detected (make sure Kaggle offline "
            f"image has them): {unknown_imports}"
        )

    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    if len(nb["cells"]) < 4:
        raise ValueError(f"Expected >= 4 cells in {nb_path}, found {len(nb['cells'])}")

    # Backup original notebook if overwriting in-place
    if out_nb_path == nb_path and not args.dry_run:
        BACKUP_DIR.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        backup_path = BACKUP_DIR / f"{nb_path.stem}.{stamp}.bak.ipynb"
        shutil.copy2(nb_path, backup_path)
        print(f"Backed up original notebook -> {backup_path}")

    # Update Cell 2 with validated policy source
    nb["cells"][2]["source"] = _to_nb_source_lines(src)
    nb["cells"][2]["outputs"] = []
    nb["cells"][2]["execution_count"] = None

    # Update Cell 3 to inherit from args.policy_class
    cell3_src = "".join(nb["cells"][3]["source"])
    new_cell3_src, count = re.subn(
        r"(class\s+SubmissionPolicy\(\s*)([A-Za-z_][A-Za-z0-9_]*)(\s*,)",
        rf"\g<1>{args.policy_class}\g<3>",
        cell3_src,
        count=1,
    )
    if count != 1:
        raise ValueError(
            "Could not find `class SubmissionPolicy(<Class>, ...)` pattern in Cell 3."
        )
    nb["cells"][3]["source"] = _to_nb_source_lines(new_cell3_src)
    nb["cells"][3]["outputs"] = []
    nb["cells"][3]["execution_count"] = None

    if args.dry_run:
        print("[DRY RUN] Validation succeeded; notebook was NOT modified.")
        print(f"  Policy file : {policy_path} ({len(src.splitlines())} lines)")
        print(f"  Policy class: {args.policy_class}")
        print(f"  Target nb   : {out_nb_path}")
        print(f"  SHA256      : {sha256}")
        return 0

    out_nb_path.parent.mkdir(parents=True, exist_ok=True)
    out_nb_path.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Updated submission notebook -> {out_nb_path}")
    print(f"  Cell 2: {len(src.splitlines())} lines from {policy_path.name} (SHA256: {sha256[:12]}...)")
    print(f"  Cell 3: SubmissionPolicy inherits from {args.policy_class}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Sync local policy .py with Kaggle submission notebook.")
    sub = parser.add_subparsers(dest="command", required=True)

    p_ext = sub.add_parser("extract", help="Extract Cell 2 from submission notebook into a .py file")
    p_ext.add_argument("--notebook", type=Path, default=DEFAULT_NOTEBOOK)
    p_ext.add_argument("--out", type=Path, required=True)
    p_ext.add_argument("--force", action="store_true")
    p_ext.set_defaults(func=cmd_extract)

    p_inj = sub.add_parser("inject", help="Inject validated local .py policy into Cell 2 & Cell 3")
    p_inj.add_argument("--policy-file", type=Path, required=True)
    p_inj.add_argument("--policy-class", required=True)
    p_inj.add_argument("--notebook", type=Path, default=DEFAULT_NOTEBOOK)
    p_inj.add_argument("--output", type=Path, default=None, help="Write to a new .ipynb instead of overwriting")
    p_inj.add_argument("--dry-run", action="store_true")
    p_inj.set_defaults(func=cmd_inject)

    args = parser.parse_args()
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
