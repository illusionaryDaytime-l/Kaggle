#!/usr/bin/env python3
"""One-command orchestrator: local policy -> Colab parallel eval -> local scoring.

Examples:
  # 1) Fast 1-scenario smoke test (288 steps = 1 day) on Colab high-mem CPU
  python colab_tools/run_colab_eval.py --policy transfer \
      --buildings building_train_1 --weathers fairbanks_1 --steps 288 --exp smoke

  # 2) Full 30-scenario leaderboard eval of a standalone local policy file
  python colab_tools/run_colab_eval.py \
      --policy-file policies/my_policy.py --policy-class SaturatedHotLoopPolicy \
      --exp hotloop_v1

  # 3) Run and automatically stop the Colab VM afterwards to save compute units
  python colab_tools/run_colab_eval.py \
      --policy-file policies/my_policy.py --policy-class SaturatedHotLoopPolicy \
      --exp hotloop_v2 --stop

  # 4) Stop the session manually when finished for the day
  python colab_tools/run_colab_eval.py --stop-only
"""

from __future__ import annotations

import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import tempfile

WORKSPACE_ROOT = Path(__file__).resolve().parents[1]
STARTER_KIT_DIR = WORKSPACE_ROOT / "starter-kit"
REMOTE_EVAL_SCRIPT = Path(__file__).resolve().parent / "remote_eval.py"
LOCAL_RESULTS_ROOT = WORKSPACE_ROOT / "results"
BOOTSTRAP_MARKER = "/content/work/starter-kit/.bootstrapped_v1"

EXCLUDE_DIR_NAMES = {
    ".git",
    "results",
    "__pycache__",
    ".venv",
    "venv",
    ".mypy_cache",
    ".pytest_cache",
    ".ruff_cache",
}


def find_colab_bin() -> str:
    candidate = Path(sys.executable).parent / "colab"
    if candidate.exists():
        return str(candidate)
    found = shutil.which("colab")
    if found:
        return found
    raise FileNotFoundError(
        "Could not locate `colab` CLI. Activate the `smart-buildings` conda env first."
    )


def run_cmd(
    cmd: list[str],
    *,
    input_text: str | None = None,
    capture: bool = False,
    check: bool = True,
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        cmd,
        input=input_text,
        text=True,
        capture_output=capture,
        check=check,
    )


def colab_exec_py(
    colab_bin: str,
    session: str,
    python_code: str,
    *,
    timeout: int = 0,
    capture: bool = False,
) -> subprocess.CompletedProcess[str]:
    cmd = [colab_bin, "exec", "-s", session, "--timeout", str(timeout)]
    return run_cmd(cmd, input_text=python_code, capture=capture, check=True)


def session_exists(colab_bin: str, session: str) -> bool:
    res = run_cmd([colab_bin, "sessions"], capture=True, check=False)
    if res.returncode != 0:
        return False
    marker = f"[{session}]"
    return any(line.strip().startswith(marker) for line in res.stdout.splitlines())


def ensure_session(
    colab_bin: str,
    session: str,
    *,
    gpu: str | None,
    high_mem: bool,
) -> None:
    if session_exists(colab_bin, session):
        print(f"[local] Reusing active Colab session '{session}'.", flush=True)
        return

    cmd = [colab_bin, "new", "-s", session]
    if gpu:
        cmd.extend(["--gpu", gpu])
    if high_mem:
        cmd.append("--high-mem")
    print(f"[local] Provisioning Colab session: {' '.join(cmd)}", flush=True)
    run_cmd(cmd)


def pack_starter_kit(archive_path: Path) -> None:
    def _filter(info: tarfile.TarInfo) -> tarfile.TarInfo | None:
        parts = Path(info.name).parts
        if any(p in EXCLUDE_DIR_NAMES or p.endswith(".egg-info") for p in parts):
            return None
        if info.name.endswith((".pyc", ".pyo", ".DS_Store")):
            return None
        return info

    with tarfile.open(archive_path, "w:gz") as tar:
        tar.add(STARTER_KIT_DIR, arcname="starter-kit", filter=_filter)


def is_bootstrapped(colab_bin: str, session: str) -> bool:
    code = (
        "import os\n"
        f"print('BOOTSTRAPPED=' + ('1' if os.path.exists({BOOTSTRAP_MARKER!r}) else '0'))\n"
    )
    res = colab_exec_py(colab_bin, session, code, timeout=60, capture=True)
    return "BOOTSTRAPPED=1" in res.stdout


def bootstrap_remote(colab_bin: str, session: str) -> None:
    print("[local] Packing starter-kit for first-time Colab bootstrap...", flush=True)
    with tempfile.TemporaryDirectory() as tmpdir:
        archive = Path(tmpdir) / "starter-kit.tar.gz"
        pack_starter_kit(archive)
        size_mb = archive.stat().st_size / (1024 * 1024)
        print(f"[local] Uploading starter-kit.tar.gz ({size_mb:.2f} MB)...", flush=True)
        run_cmd(
            [
                colab_bin,
                "upload",
                "-s",
                session,
                str(archive),
                "/content/starter-kit.tar.gz",
            ]
        )

    print("[local] Extracting and installing starter-kit dependencies on Colab...", flush=True)
    bootstrap_code = f"""
import os, shutil, subprocess, sys, tarfile

work_dir = "/content/work"
os.makedirs(work_dir, exist_ok=True)
sk_dir = os.path.join(work_dir, "starter-kit")
if os.path.exists(sk_dir):
    shutil.rmtree(sk_dir)

with tarfile.open("/content/starter-kit.tar.gz", "r:gz") as tar:
    tar.extractall(work_dir, filter="data")

def run_or_fail(cmd):
    print("[colab] $", " ".join(cmd), flush=True)
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    for line in proc.stdout:
        print(line, end="", flush=True)
    if proc.wait() != 0:
        raise subprocess.CalledProcessError(proc.returncode, cmd)

# Install only the lightweight packages needed by smart_buildings simulator if missing,
# avoiding unnecessary downgrades of Colab's preinstalled scientific stack.
needed_pkgs = [
    ("gin", "gin-config==0.5.0"),
    ("gymnasium", "gymnasium>=1.0.0"),
    ("holidays", "holidays>=0.50"),
    ("numba", "numba"),
    ("cv2", "opencv-python-headless"),
    ("absl", "absl-py"),
    ("pytz", "pytz"),
    ("yaml", "pyyaml"),
    ("imageio", "imageio"),
    ("tqdm", "tqdm"),
    ("seaborn", "seaborn"),
    ("plotly", "plotly"),
]
to_install = []
for mod_name, pip_spec in needed_pkgs:
    try:
        __import__(mod_name)
    except Exception:
        to_install.append(pip_spec)

installer = ["uv", "pip", "install", "--system"] if shutil.which("uv") else [sys.executable, "-m", "pip", "install", "-q"]
if to_install:
    run_or_fail(installer + to_install)

run_or_fail(installer + ["--no-deps", "-e", sk_dir])

# Smoke-import check in a fresh subprocess
run_or_fail([sys.executable, "-c", "import sys; sys.path.insert(0, '/content/work/starter-kit'); import smart_buildings.evaluate; print('[colab] smart_buildings import OK')"])

with open({BOOTSTRAP_MARKER!r}, "w") as f:
    f.write("ok\\n")
print("[colab] Bootstrap complete.", flush=True)
"""
    colab_exec_py(colab_bin, session, bootstrap_code, timeout=0)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Sync local policy, run parallel eval on Colab, pull and score locally."
    )
    parser.add_argument("-s", "--session", default="sb", help="Colab session name (default: sb)")
    parser.add_argument("--gpu", default=None, help="Optional GPU (T4, L4, A100, H100)")
    parser.add_argument(
        "--no-high-mem",
        action="store_true",
        help="Disable --high-mem when creating a new Colab session",
    )
    parser.add_argument("--exp", default=None, help="Experiment name (default: timestamp)")
    parser.add_argument("--policy", default="transfer", help="Built-in starter-kit policy key")
    parser.add_argument("--policy-file", type=Path, default=None, help="Path to standalone local policy .py")
    parser.add_argument("--policy-class", default=None, help="Class name inside --policy-file")
    parser.add_argument("--policy-name", default=None, help="Override folder/policy name in results")
    parser.add_argument("--buildings", nargs="*", default=None)
    parser.add_argument("--weathers", nargs="*", default=None)
    parser.add_argument("--steps", type=int, default=8640, help="Steps per scenario (default: 8640)")
    parser.add_argument("--workers", type=int, default=0, help="Parallel worker count (0 = auto CPUs)")
    parser.add_argument("--full-artifacts", action="store_true", help="Also save CSV timeseries and PNG charts")
    parser.add_argument("--rebootstrap", action="store_true", help="Re-upload starter-kit and reinstall deps")
    parser.add_argument("--stop", action="store_true", help="Stop Colab session after evaluation finishes")
    parser.add_argument("--stop-only", action="store_true", help="Only stop the Colab session and exit")
    parser.add_argument("--status", action="store_true", help="Show active Colab sessions and usage")
    args = parser.parse_args()

    colab_bin = find_colab_bin()

    if args.status:
        run_cmd([colab_bin, "sessions"], check=False)
        run_cmd([colab_bin, "usage"], check=False)
        return 0

    if args.stop_only:
        if session_exists(colab_bin, args.session):
            run_cmd([colab_bin, "stop", "-s", args.session])
        else:
            print(f"[local] Session '{args.session}' is not running.")
        run_cmd([colab_bin, "usage"], check=False)
        return 0

    if args.policy_file is not None:
        if not args.policy_file.exists():
            raise FileNotFoundError(f"Policy file not found: {args.policy_file}")
        if not args.policy_class:
            raise ValueError("--policy-class is required when --policy-file is provided.")

    exp_name = args.exp or f"exp_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    ensure_session(
        colab_bin,
        args.session,
        gpu=args.gpu,
        high_mem=not args.no_high_mem,
    )

    if args.rebootstrap or not is_bootstrapped(colab_bin, args.session):
        bootstrap_remote(colab_bin, args.session)

    # Always sync the latest remote_eval.py and target policy file
    print("[local] Syncing remote_eval.py and policy file to Colab...", flush=True)
    run_cmd(
        [
            colab_bin,
            "upload",
            "-s",
            args.session,
            str(REMOTE_EVAL_SCRIPT),
            "/content/work/remote_eval.py",
        ]
    )

    remote_policy_file: str | None = None
    if args.policy_file is not None:
        remote_policy_file = "/content/work/current_policy.py"
        run_cmd(
            [
                colab_bin,
                "upload",
                "-s",
                args.session,
                str(args.policy_file.resolve()),
                remote_policy_file,
            ]
        )
    elif args.policy == "transfer":
        local_transfer = STARTER_KIT_DIR / "smart_buildings" / "baselines" / "transfer_policy.py"
        run_cmd(
            [
                colab_bin,
                "upload",
                "-s",
                args.session,
                str(local_transfer),
                "/content/work/starter-kit/smart_buildings/baselines/transfer_policy.py",
            ]
        )

    remote_results_dir = f"/content/results/{exp_name}"
    remote_tar = f"/content/results/{exp_name}.tar.gz"
    remote_cmd = [
        "python3",
        "/content/work/remote_eval.py",
        "--starter-kit",
        "/content/work/starter-kit",
        "--results-dir",
        remote_results_dir,
        "--tar-out",
        remote_tar,
        "--steps",
        str(args.steps),
        "--workers",
        str(args.workers),
    ]
    if remote_policy_file:
        remote_cmd.extend(
            ["--policy-file", remote_policy_file, "--policy-class", args.policy_class]
        )
    else:
        remote_cmd.extend(["--policy", args.policy])
    if args.policy_name:
        remote_cmd.extend(["--policy-name", args.policy_name])
    if args.buildings:
        remote_cmd.extend(["--buildings", *args.buildings])
    if args.weathers:
        remote_cmd.extend(["--weathers", *args.weathers])
    if args.full_artifacts:
        remote_cmd.append("--full-artifacts")

    print(f"[local] Launching remote evaluation '{exp_name}' on Colab...", flush=True)
    exec_wrapper = f"""
import os, shutil, subprocess, sys
os.makedirs("/content/results", exist_ok=True)
if os.path.exists({remote_results_dir!r}):
    shutil.rmtree({remote_results_dir!r})
cmd = {remote_cmd!r}
cmd[0] = sys.executable
proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
for line in proc.stdout:
    print(line, end="", flush=True)
rc = proc.wait()
if rc != 0:
    raise SystemExit(rc)
"""
    try:
        colab_exec_py(colab_bin, args.session, exec_wrapper, timeout=0)

        LOCAL_RESULTS_ROOT.mkdir(parents=True, exist_ok=True)
        local_tar = LOCAL_RESULTS_ROOT / f"{exp_name}.tar.gz"
        local_exp_dir = LOCAL_RESULTS_ROOT / exp_name
        if local_exp_dir.exists():
            shutil.rmtree(local_exp_dir)

        print(f"[local] Downloading results to {local_exp_dir}...", flush=True)
        run_cmd(
            [
                colab_bin,
                "download",
                "-s",
                args.session,
                remote_tar,
                str(local_tar),
            ]
        )
        with tarfile.open(local_tar, "r:gz") as tar:
            tar.extractall(LOCAL_RESULTS_ROOT, filter="data")
        local_tar.unlink(missing_ok=True)

        meta_path = local_exp_dir / "meta.json"
        meta = json.loads(meta_path.read_text())
        policy_name = meta["policy_name"]
        num_scenarios = meta["num_scenarios"]

        print("\n" + "=" * 68)
        print(f"LOCAL EVALUATION SUMMARY ({exp_name})")
        print("=" * 68)
        if args.steps == 8640:
            score_cmd = [
                sys.executable,
                str(STARTER_KIT_DIR / "score_leaderboard.py"),
                str(local_exp_dir),
                "--policy",
                policy_name,
            ]
            if not args.buildings and not args.weathers:
                score_cmd.extend(["--expect", "30"])
            run_cmd(score_cmd)
        else:
            print(
                f"Smoke test ({args.steps} steps, {num_scenarios} scenario(s)) — "
                f"mean |per-step reward| = {meta['mean_abs_reward']:.5f}"
            )
            print(
                "(Note: official baseline comparison via score_leaderboard.py "
                "requires --steps 8640.)"
            )
            for rec in meta["scenarios"]:
                print(
                    f"  {rec['scenario']:<30} reward={rec['total_reward']:>10.2f}  "
                    f"score={rec['mean_abs_reward']:.5f}  ({rec['wall_seconds']:.1f}s)"
                )
        print(f"\nResults saved under: {local_exp_dir}")
    finally:
        if args.stop:
            print(f"[local] Stopping Colab session '{args.session}'...", flush=True)
            run_cmd([colab_bin, "stop", "-s", args.session], check=False)
            run_cmd([colab_bin, "usage"], check=False)
        else:
            print(
                f"[local] Tip: session '{args.session}' is still active for fast "
                f"follow-up runs. Stop it when done with:\n"
                f"  python colab_tools/run_colab_eval.py --stop-only",
                flush=True,
            )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
