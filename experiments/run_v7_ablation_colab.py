"""Run Task 014 V7 ablations on Google Colab high-mem CPU VMs (zero local simulations)."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path
from statistics import fmean
import subprocess
import sys
import tempfile
import time
import uuid
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments import diag_v3_worker as diag, v7_candidates as v7
from experiments.run_v5_full_eval_colab import bootstrap
from experiments.run_v4_full_eval_colab import account, cli, read, retry, stop

TRAIN8 = [
    "building_train_1/fairbanks_1",
    "building_train_2/fairbanks_2",
    "building_train_1/phoenix_5",
    "building_train_4/singapore_3",
    "building_train_4/denver_2",
    "building_train_7/atlanta_8",
    "building_train_7/singapore_6",
    "building_train_2/denver_8",
]
OOD4 = [
    "ood_b0/minneapolis_1",
    "ood_b0/phoenix_5",
    "ood_b2/atlanta_4",
    "ood_b4/fairbanks_1",
]
OUT_DIR = ROOT / "results/v7_ablation"
REMOTE = "/content/work/v7_ablation"
BUNDLE_FILES = (
    "policies/energy_balanced_v6.py",
    "policies/energy_balanced_v5.py",
    "policies/energy_balanced_v4.py",
    "policies/energy_balanced_v3.py",
    "experiments/diag_v3_worker.py",
    "experiments/v5_full_worker.py",
    "experiments/v7_candidates.py",
    "experiments/v7_ablation_worker.py",
    "results/v3_diagnostic/ood10_spec.json",
)


def deploy(session, plan):
    retry(lambda: bootstrap(session))
    with tempfile.TemporaryDirectory() as tmp:
        archive = Path(tmp) / "v7.zip"
        with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as bundle:
            for rel in BUNDLE_FILES:
                bundle.write(ROOT / rel, rel)
            bundle.writestr("v7_ablation/plan.json", json.dumps(plan))
        retry(lambda: cli("upload", "-s", session, archive, "/content/v7.zip"))
    setup = """
from pathlib import Path
import zipfile
p = Path('/content/work')
with zipfile.ZipFile('/content/v7.zip') as z:
    z.extractall(p)
spec = p / 'ood10_spec.json'
if not spec.exists():
    spec.symlink_to(p / 'results/v3_diagnostic/ood10_spec.json')
print('READY')
"""
    if "READY" not in retry(lambda: cli("exec", "-s", session, code=setup)):
        raise RuntimeError(f"Deploy failed on {session}")


def fetch(session, name):
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / name
        def retrieve():
            cli("download", "-s", session, f"{REMOTE}/{name}", path)
            return read(path)
        return retry(retrieve)


def run_shard(session, plan, out_dir):
    deploy(session, plan)
    launch = f"""
import subprocess, sys, os, shlex
from pathlib import Path
p = Path('/content/work')
stage = p / 'v7_ablation'
pid = stage / 'ablation.pid'
if not pid.exists():
    cmd = shlex.join([sys.executable, '-Bu', 'experiments/v7_ablation_worker.py', '{REMOTE}/plan.json'])
    command = cmd + '; echo $? > {REMOTE}/ablation.tmp && mv {REMOTE}/ablation.tmp {REMOTE}/ablation.exit'
    with (stage / 'ablation.log').open('w') as log:
        proc = subprocess.Popen(
            ['bash', '-c', command], cwd=p, stdout=log, stderr=subprocess.STDOUT,
            env=dict(os.environ, PYTHONHASHSEED='0', PYTHONDONTWRITEBYTECODE='1'), start_new_session=True,
        )
    pid.write_text(str(proc.pid))
print('LAUNCHED')
"""
    if "LAUNCHED" not in retry(lambda: cli("exec", "-s", session, code=launch)):
        raise RuntimeError(f"Launch failed on {session}")
    pending = {f"{vname}__{skey.replace('/', '__')}.json" for vname, skey in plan["tasks"]}
    got_timing = not plan.get("run_timing_85")
    deadline = time.monotonic() + 3 * 3600
    while time.monotonic() < deadline:
        names = set(retry(lambda: cli("ls", "-s", session, REMOTE)).splitlines())
        if not got_timing and "timing_85.json" in names:
            diag.write_json(out_dir / "timing_85.json", fetch(session, "timing_85.json"))
            got_timing = True
            print(session, "saved timing_85.json", flush=True)
        for fname in sorted(pending & names):
            diag.write_json(out_dir / "episodes" / fname, fetch(session, fname))
            pending.remove(fname)
            print(session, "saved", fname, "remaining", len(pending), flush=True)
        if "ablation.exit" in names:
            if fetch(session, "ablation.exit") != 0:
                log = f"from pathlib import Path; print(Path('{REMOTE}/ablation.log').read_text()[-5500:])"
                raise RuntimeError(f"{session} failed:\n" + retry(lambda: cli("exec", "-s", session, code=log)))
            break
        time.sleep(15)
    names = set(retry(lambda: cli("ls", "-s", session, REMOTE)).splitlines())
    if not got_timing and "timing_85.json" in names:
        diag.write_json(out_dir / "timing_85.json", fetch(session, "timing_85.json"))
    for fname in sorted(pending & names):
        diag.write_json(out_dir / "episodes" / fname, fetch(session, fname))
        pending.remove(fname)
    if pending:
        raise RuntimeError(f"{session} missing {sorted(pending)}")


def summarize(out_dir, panel, variants):
    rows_by_v = {}
    for vname in variants:
        rows = []
        for skey in panel:
            p = out_dir / "episodes" / f"{vname}__{skey.replace('/', '__')}.json"
            if p.exists():
                rows.append(read(p))
        if len(rows) == len(panel):
            rows_by_v[vname] = rows
    if "V6_Base" not in rows_by_v:
        return
    base = {r["scenario"]: r for r in rows_by_v["V6_Base"]}
    base_mean = fmean(r["score"]["total_score"] for r in base.values())
    print("\n=== V7 ABLATION SUMMARY ===")
    print(
        f"{'Variant':22s} {'Total':>10s} {'Δ vs V6':>9s} {'Comfort':>10s} {'Energy':>10s} "
        f"{'Carbon':>10s} {'SimRh':>7s} {'WorstK':>7s} {'W/T/L':>7s} {'ms/step':>8s}"
    )
    for vname in variants:
        if vname not in rows_by_v:
            continue
        rows = rows_by_v[vname]
        tot = fmean(r["score"]["total_score"] for r in rows)
        comf = fmean(r["score"]["comfort_score"] for r in rows)
        ener = fmean(r["score"]["energy_score"] for r in rows)
        carb = fmean(r["score"]["carbon_score"] for r in rows)
        simrh = sum(r["subsystems"]["simultaneous_reheat_kwh"] for r in rows)
        worst = max(r["comfort"]["max_occupied_zone_dev_k"] for r in rows)
        ms = fmean(r["policy_mean_ms"] for r in rows)
        w = t = l = 0
        for r in rows:
            d = r["score"]["total_score"] - base[r["scenario"]]["score"]["total_score"]
            if abs(d) <= 1e-10:
                t += 1
            elif d < 0:
                w += 1
            else:
                l += 1
        pct = 100.0 * (tot / base_mean - 1.0)
        print(
            f"{vname:22s} {tot:10.7f} {pct:+8.3f}% {comf:10.7f} {ener:10.7f} "
            f"{carb:10.7f} {simrh:7.1f} {worst:7.3f} {w}/{t}/{l:>2d} {ms:8.3f}"
        )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--panel", choices=("train8", "ood4"), default="train8")
    parser.add_argument("--variants", nargs="+", default=list(v7.VARIANTS.keys()))
    parser.add_argument("--vms", type=int, default=3)
    parser.add_argument("--steps", type=int, default=4032)
    parser.add_argument("--timing", action="store_true")
    parser.add_argument("--tag", default="stage1")
    args = parser.parse_args()

    panel = TRAIN8 if args.panel == "train8" else OOD4
    out_dir = OUT_DIR / f"{args.tag}_{args.panel}"
    (out_dir / "episodes").mkdir(parents=True, exist_ok=True)

    tasks = []
    for vname in args.variants:
        for skey in panel:
            fname = f"{vname}__{skey.replace('/', '__')}.json"
            if not (out_dir / "episodes" / fname).exists():
                tasks.append([vname, skey])
    if not tasks and (not args.timing or (out_dir / "timing_85.json").exists()):
        summarize(out_dir, panel, args.variants)
        return

    before, started = account(), time.monotonic()
    if "No active sessions found on server." not in before["sessions"]:
        raise RuntimeError("Pre-existing Colab sessions active: " + before["sessions"])

    n_vms = min(args.vms, max(1, len(tasks)))
    shards = [[] for _ in range(n_vms)]
    # Distribute heavy scenarios evenly across VMs
    for idx, task in enumerate(tasks):
        shards[idx % n_vms].append(task)

    prefix = "sb014_" + uuid.uuid4().hex[:6]
    attempted = []

    def run_one(i):
        name = f"{prefix}_{i+1}"
        attempted.append(name)
        print(cli("new", "-s", name, "--high-mem", timeout=180), flush=True)
        plan = dict(
            session=name,
            tasks=shards[i],
            steps=args.steps,
            run_timing_85=bool(args.timing and i == 0),
            timing_variants=args.variants,
        )
        try:
            run_shard(name, plan, out_dir)
        finally:
            stop(name)

    try:
        with ThreadPoolExecutor(max_workers=n_vms) as pool:
            futures = [pool.submit(run_one, i) for i in range(n_vms)]
            for f in as_completed(futures):
                f.result()
    finally:
        for name in attempted:
            try:
                stop(name)
            except Exception as exc:
                print("Shutdown retry", name, exc, flush=True)
        after = account()
        for name in attempted:
            if f"[{name}]" in after["sessions"]:
                stop(name)
                after = account()
        ledger = out_dir / "accounting.json"
        hist = read(ledger) if ledger.exists() else []
        hist.append(dict(before=before, after=after, sessions=attempted, elapsed_seconds=time.monotonic() - started))
        diag.write_json(ledger, hist)
        print(after, flush=True)
        if "No active sessions found on server." not in after["sessions"] or "Active assignments: 0" not in after["usage"]:
            raise RuntimeError("Unable to confirm clean Colab shutdown")

    summarize(out_dir, panel, args.variants)


if __name__ == "__main__":
    main()
