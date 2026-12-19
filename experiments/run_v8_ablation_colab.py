"""Parallel 3-VM Google Colab ablation runner for V8 candidates (ZERO local simulation).

Supports multi-stage screening:
  --stage stage1       : 10 scenarios x 2,016 steps (7 days incl. weekend + Monday recovery)
  --stage train8_ood4  : 12 scenarios (TRAIN8 + OOD4) x 4,032 steps (14 days, paired vs V7 archive)
  --variants V1,V2,... : optional comma-separated override of candidate class names
  --vms 3              : number of parallel Colab high-mem CPU VMs (default 3)

Guaranteed cleanup: stops all created Colab sessions in `finally:` and verifies 0 active sessions.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path
from statistics import fmean
import sys
import tempfile
import time
import uuid
import zipfile

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments import v8_candidates as v8c
from experiments.v8_colab_utils import account, bootstrap_session, cli, read_json, retry, stop_session

STAGE1_PANEL10 = [
    "ood_b0/minneapolis_1",
    "ood_b0/phoenix_5",
    "ood_b1/fairbanks_3",
    "ood_b2/atlanta_4",
    "building_train_2/fairbanks_2",
    "building_train_2/denver_8",
    "building_train_4/denver_2",
    "building_train_1/fairbanks_1",
    "building_train_1/phoenix_5",
    "building_train_4/singapore_3",
]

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

REMOTE_WORKER = r'''
from __future__ import annotations
from concurrent.futures import ProcessPoolExecutor, as_completed
import json, multiprocessing, os, random, sys, time
from pathlib import Path

for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[k] = "1"

WORK = Path("/content/work")
sys.path.insert(0, str(WORK))

import numpy as np
from experiments import diag_v3_worker as diag
from experiments import v8_candidates as v8c

diag.remote_setup()


def run_task(variant: str, scenario: str, steps: int, out_dir_str: str) -> str:
    from smart_buildings import evaluate as ev

    out_dir = Path(out_dir_str)
    fname = f"{variant}__{scenario.replace('/', '__')}.json"
    dest = out_dir / fname
    if dest.exists():
        return fname

    cls = v8c.CANDIDATES[variant]
    folder = diag.pair_directory(scenario) if scenario.startswith("ood_") else (diag.TRAIN / scenario)

    random.seed(0)
    np.random.seed(0)
    env = ev.load_hybrid_environment(folder / "config.gin")
    env.metrics_path = None
    env._occupancy_normalization_constant = 125.0
    spec = env.action_spec()
    meta = ev.create_building_meta_data(env, folder)
    policy = ev.initialize_policy(cls, meta, spec)

    obs, _ = env.reset()
    total_loss = 0.0
    comfort_loss = 0.0
    energy_loss = 0.0
    carbon_loss = 0.0
    occ_ahu_steps = 0
    occ_ahu_on = 0
    step_ms = []

    for _ in range(steps):
        t0 = time.perf_counter()
        raw = policy.get_action(obs)
        step_ms.append((time.perf_counter() - t0) * 1000.0)
        obs, reward, done, truncated, _ = env.step(ev.validate_action(raw, spec))
        _, rr = env.get_reward_info_and_response()
        total_loss += -float(reward)
        comfort_loss += -0.6 * float(rr.normalized_productivity_regret)
        energy_loss += 0.2 * float(rr.normalized_energy_cost)
        carbon_loss += 0.2 * float(rr.normalized_carbon_emission)
        if rr.total_occupancy > 0:
            disc = np.asarray(raw["discrete_action"])[: policy.num_ahus]
            occ_ahu_steps += len(disc)
            occ_ahu_on += int(np.sum(disc == 1))

    arr_ms = np.asarray(step_ms, dtype=float)
    payload = dict(
        variant=variant,
        policy_name=getattr(policy, "name", variant),
        scenario=scenario,
        steps=steps,
        total_score=total_loss / steps,
        comfort_score=comfort_loss / steps,
        energy_score=energy_loss / steps,
        carbon_score=carbon_loss / steps,
        ec_score=(energy_loss + carbon_loss) / steps,
        occ_ahu_on_frac=(occ_ahu_on / max(1, occ_ahu_steps)),
        step_ms_mean=float(np.mean(arr_ms)),
        step_ms_p95=float(np.percentile(arr_ms, 95)),
        diagnostics=policy.experiment_diagnostics(),
    )
    tmp = dest.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, indent=2))
    tmp.replace(dest)
    return fname


def main():
    plan_path = Path(sys.argv[1])
    plan = json.loads(plan_path.read_text())
    out_dir = plan_path.parent / "out"
    out_dir.mkdir(parents=True, exist_ok=True)
    tasks = plan["tasks"]
    steps = int(plan["steps"])

    # Pre-generate OOD scenario folders sequentially to avoid race conditions
    seen_ood = sorted({sc for _, sc in tasks if sc.startswith("ood_")})
    for sc in seen_ood:
        diag.pair_directory(sc)

    workers = min(len(tasks), max(1, (os.cpu_count() or 4)))
    with ProcessPoolExecutor(
        max_workers=workers, mp_context=multiprocessing.get_context("spawn")
    ) as pool:
        futs = {pool.submit(run_task, v, s, steps, str(out_dir)): (v, s) for v, s in tasks}
        for fut in as_completed(futs):
            v, s = futs[fut]
            fname = fut.result()
            d = json.loads((out_dir / fname).read_text())
            print(
                f"DONE {v} {s} score={d['total_score']:.6f} comf={d['comfort_score']:.6f} "
                f"occOn={d['occ_ahu_on_frac']:.3f} ms={d['step_ms_mean']:.2f}",
                flush=True,
            )
    print("SHARD_COMPLETE", flush=True)


if __name__ == "__main__":
    main()
'''


def episode_fname(variant: str, scenario: str) -> str:
    return f"{variant}__{scenario.replace('/', '__')}.json"


def seed_stage1_v7_from_probe(ep_dir: Path) -> None:
    """Populate V7_Baseline 2,016-step reference episodes from probe_results.json (except denver_8 check)."""
    probe_path = ROOT / "results/v8_probe/probe_results.json"
    if not probe_path.exists():
        return
    rows = read_json(probe_path)
    for r in rows:
        sc = r["scenario"]
        if sc == "building_train_2/denver_8":
            # Re-run denver_8 through V7_Baseline to verify bit-exact equivalence with probe!
            continue
        dest = ep_dir / episode_fname("V7_Baseline", sc)
        if not dest.exists():
            st = r["stats"]
            payload = dict(
                variant="V7_Baseline",
                policy_name="v7_baseline_from_probe",
                scenario=sc,
                steps=r["steps"],
                total_score=r["mean_score"],
                comfort_score=r["comfort_score"],
                energy_score=None,
                carbon_score=None,
                ec_score=r["ec_score"],
                occ_ahu_on_frac=st.get("occ_ahu_on", 0.0) / max(1.0, st.get("occ_ahu_steps", 1.0)),
                step_ms_mean=None,
                step_ms_p95=None,
                diagnostics={"source": "v8_probe/probe_results.json"},
            )
            dest.write_text(json.dumps(payload, indent=2))


def run_shard(session: str, tasks: list[tuple[str, str]], steps: int, ep_dir: Path) -> None:
    retry(lambda: bootstrap_session(session))
    remote_stage = "/content/work/v8_ablation"
    with tempfile.TemporaryDirectory() as tmp:
        zpath = Path(tmp) / "v8_bundle.zip"
        with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as zf:
            zf.write(ROOT / "policies/energy_balanced_v7.py", "policies/energy_balanced_v7.py")
            zf.write(ROOT / "experiments/diag_v3_worker.py", "experiments/diag_v3_worker.py")
            zf.write(ROOT / "experiments/v8_candidates.py", "experiments/v8_candidates.py")
            zf.write(ROOT / "results/v3_diagnostic/ood10_spec.json", "results/v3_diagnostic/ood10_spec.json")
            zf.writestr("v8_ablation/worker.py", REMOTE_WORKER)
            zf.writestr("v8_ablation/plan.json", json.dumps({"tasks": tasks, "steps": steps}))
        retry(lambda: cli("upload", "-s", session, zpath, "/content/v8_bundle.zip"))

    launch = f"""
import os, subprocess, sys, zipfile
from pathlib import Path
p = Path('/content/work')
with zipfile.ZipFile('/content/v8_bundle.zip') as z:
    z.extractall(p)
spec = p / 'ood10_spec.json'
if not spec.exists():
    spec.symlink_to(p / 'results/v3_diagnostic/ood10_spec.json')
stage = p / 'v8_ablation'
(stage / 'out').mkdir(parents=True, exist_ok=True)
for old in ('exit.code', 'exit.tmp'):
    if (stage / old).exists():
        (stage / old).unlink()
cmd = f"{{sys.executable}} -Bu {remote_stage}/worker.py {remote_stage}/plan.json; echo $? > {remote_stage}/exit.tmp && mv {remote_stage}/exit.tmp {remote_stage}/exit.code"
with (stage / 'worker.log').open('w') as log:
    proc = subprocess.Popen(['bash', '-c', cmd], cwd=p, stdout=log, stderr=subprocess.STDOUT,
                            env=dict(os.environ, PYTHONHASHSEED='0', PYTHONDONTWRITEBYTECODE='1'),
                            start_new_session=True)
(stage / 'worker.pid').write_text(str(proc.pid))
print('LAUNCHED', proc.pid)
"""
    ack = retry(lambda: cli("exec", "-s", session, "--timeout", "45", code=launch, timeout=70))
    if "LAUNCHED" not in ack:
        raise RuntimeError(f"{session}: failed to launch worker: {ack}")
    print(f"[{session}] {ack.strip()} ({len(tasks)} tasks)", flush=True)

    pending = {episode_fname(v, s) for v, s in tasks}
    deadline = time.monotonic() + 3 * 3600
    while time.monotonic() < deadline:
        out_names = set(retry(lambda: cli("ls", "-s", session, f"{remote_stage}/out")).splitlines())
        ready = sorted(pending & {n for n in out_names if n.endswith(".json")})
        for fname in ready:
            local_dest = ep_dir / fname
            tmp_dest = ep_dir / (fname + ".part")
            retry(lambda f=fname, td=tmp_dest: cli("download", "-s", session, f"{remote_stage}/out/{f}", td))
            data = read_json(tmp_dest)
            tmp_dest.replace(local_dest)
            pending.remove(fname)
            print(
                f"[{session}] saved {fname} score={data['total_score']:.6f} "
                f"occOn={data['occ_ahu_on_frac']:.3f} rem={len(pending)}",
                flush=True,
            )

        stage_names = set(retry(lambda: cli("ls", "-s", session, remote_stage)).splitlines())
        if "exit.code" in stage_names:
            rc = retry(
                lambda: cli(
                    "exec",
                    "-s",
                    session,
                    "--timeout",
                    "25",
                    code=f"from pathlib import Path; print(Path('{remote_stage}/exit.code').read_text().strip())",
                    timeout=50,
                )
            ).strip()
            # Drain any last files written just before exit.code
            out_names = set(retry(lambda: cli("ls", "-s", session, f"{remote_stage}/out")).splitlines())
            for fname in sorted(pending & {n for n in out_names if n.endswith(".json")}):
                local_dest = ep_dir / fname
                tmp_dest = ep_dir / (fname + ".part")
                retry(lambda f=fname, td=tmp_dest: cli("download", "-s", session, f"{remote_stage}/out/{f}", td))
                tmp_dest.replace(local_dest)
                pending.remove(fname)
            if rc != "0" or pending:
                log_tail = retry(
                    lambda: cli(
                        "exec",
                        "-s",
                        session,
                        "--timeout",
                        "30",
                        code=f"from pathlib import Path; print(Path('{remote_stage}/worker.log').read_text()[-4000:])",
                        timeout=55,
                    )
                )
                raise RuntimeError(f"{session}: worker exited rc={rc}, pending={len(pending)}:\n{log_tail}")
            break
        time.sleep(15)
    else:
        raise TimeoutError(f"{session}: timed out waiting for shard")


def summarize(stage_dir: Path, variants: list[str], scenarios: list[str]) -> dict:
    ep_dir = stage_dir / "episodes"
    base_v = variants[0]
    table = {}
    for v in variants:
        scores, train_scores, ood_scores = [], [], []
        per_sc = {}
        occ_ons = []
        ms_list = []
        for sc in scenarios:
            p = ep_dir / episode_fname(v, sc)
            if not p.exists():
                continue
            d = read_json(p)
            val = float(d["total_score"])
            per_sc[sc] = val
            scores.append(val)
            (ood_scores if sc.startswith("ood_") else train_scores).append(val)
            if d.get("occ_ahu_on_frac") is not None:
                occ_ons.append(float(d["occ_ahu_on_frac"]))
            if d.get("step_ms_mean") is not None:
                ms_list.append(float(d["step_ms_mean"]))
        train_mean = fmean(train_scores) if train_scores else 0.0
        ood_mean = fmean(ood_scores) if ood_scores else 0.0
        kaggle_proxy = 0.676 * train_mean + 0.324 * ood_mean if (train_scores and ood_scores) else fmean(scores)
        table[v] = dict(
            n=len(scores),
            mean_all=fmean(scores) if scores else None,
            mean_train=train_mean,
            mean_ood=ood_mean,
            kaggle_proxy=kaggle_proxy,
            occ_on_mean=fmean(occ_ons) if occ_ons else None,
            step_ms_mean=fmean(ms_list) if ms_list else None,
            per_scenario=per_sc,
        )

    base = table.get(base_v, {})
    base_kp = base.get("kaggle_proxy") or 1.0
    base_all = base.get("mean_all") or 1.0
    print("\n================ SUMMARY ================", flush=True)
    for v in variants:
        row = table[v]
        dkp = 100.0 * (row["kaggle_proxy"] - base_kp) / base_kp
        dall = 100.0 * (row["mean_all"] - base_all) / base_all
        print(
            f"{v:28s} | all={row['mean_all']:.6f} ({dall:+.2f}%) | "
            f"train={row['mean_train']:.6f} | ood={row['mean_ood']:.6f} | "
            f"proxy={row['kaggle_proxy']:.6f} ({dkp:+.2f}%) | "
            f"occOn={(row['occ_on_mean'] or 0):.3f} | ms={(row['step_ms_mean'] or 0):.2f}",
            flush=True,
        )
    summary_path = stage_dir / "summary.json"
    summary_path.write_text(json.dumps(table, indent=2))
    return table


def seed_train8_ood4_v7_archive(ep_dir: Path) -> None:
    """Seed 4,032-step V7_Baseline from frozen results/v7_ablation/ V7_S3_Combo_Full archive."""
    for sub in ("stage3_train8", "final_gate_ood4"):
        src_dir = ROOT / "results/v7_ablation" / sub / "episodes"
        if not src_dir.exists():
            continue
        for p in src_dir.glob("V7_S3_Combo_Full__*.json"):
            d = read_json(p)
            sc = d["scenario"]
            dest = ep_dir / episode_fname("V7_Baseline", sc)
            if not dest.exists():
                payload = dict(
                    variant="V7_Baseline",
                    policy_name="V7_S3_Combo_Full_archive",
                    scenario=sc,
                    steps=int(d.get("steps", 4032)),
                    total_score=float(d["total_score"] if "total_score" in d else d["score"]["total_score"]),
                    comfort_score=float(d.get("comfort_score", d.get("score", {}).get("comfort_score", 0.0))),
                    energy_score=d.get("energy_score"),
                    carbon_score=d.get("carbon_score"),
                    ec_score=None,
                    occ_ahu_on_frac=None,
                    step_ms_mean=d.get("step_ms_mean"),
                    step_ms_p95=d.get("step_ms_p95"),
                    diagnostics={"source": str(p.relative_to(ROOT))},
                )
                dest.write_text(json.dumps(payload, indent=2))


def seed_stage2_v7_from_stage1(ep_dir: Path) -> None:
    """Copy verified 2,016-step V7_Baseline episodes from stage1 so 0 baseline runs repeat."""
    s1_dir = ROOT / "results/v8_ablation/stage1/episodes"
    if not s1_dir.exists():
        seed_stage1_v7_from_probe(ep_dir)
        return
    for p in s1_dir.glob("V7_Baseline__*.json"):
        dest = ep_dir / p.name
        if not dest.exists():
            dest.write_text(p.read_text())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="stage3", choices=("stage1", "stage2", "stage3", "train8_ood4"))
    ap.add_argument("--variants", default="")
    ap.add_argument("--vms", type=int, default=3)
    args = ap.parse_args()

    if args.stage in ("stage1", "stage2", "stage3"):
        scenarios = STAGE1_PANEL10
        steps = 2016
        if args.stage == "stage3":
            default_variants = [
                "V7_Baseline",
                "V8_S3_H1_RewardDutyCycle",
                "V8_S3_H2_BidirNeuralMpc",
                "V8_S3_H3_CalibMarginPress",
                "V8_S3_H4_DeFightEODv3",
                "V8_S3_Combo",
            ]
        else:
            default_variants = sorted(v8c.CANDIDATES)
    else:
        scenarios = TRAIN8 + OOD4
        steps = 4032
        default_variants = ["V7_Baseline", "V8_S3_Combo"]

    variants = [x.strip() for x in args.variants.split(",") if x.strip()] if args.variants else default_variants
    for v in variants:
        if v not in v8c.CANDIDATES:
            raise ValueError(f"Unknown candidate {v}; available: {sorted(v8c.CANDIDATES)}")

    stage_dir = ROOT / "results/v8_ablation" / args.stage
    ep_dir = stage_dir / "episodes"
    ep_dir.mkdir(parents=True, exist_ok=True)

    if args.stage == "stage1" and "V7_Baseline" in variants:
        seed_stage1_v7_from_probe(ep_dir)
    elif args.stage in ("stage2", "stage3") and "V7_Baseline" in variants:
        seed_stage2_v7_from_stage1(ep_dir)
    elif args.stage == "train8_ood4" and "V7_Baseline" in variants:
        seed_train8_ood4_v7_archive(ep_dir)

    # Order tasks by scenario first so heavy OOD scenarios interleave evenly across VMs
    all_tasks = [
        (v, sc)
        for sc in scenarios
        for v in variants
        if not (ep_dir / episode_fname(v, sc)).exists()
    ]
    print(f"[{args.stage}] Pending tasks: {len(all_tasks)} (steps={steps})", flush=True)

    if all_tasks:
        before = account()
        print("[before]", before, flush=True)
        run_tag = uuid.uuid4().hex[:5]
        attempted, active = [], []
        t0 = time.monotonic()
        try:
            n_target = min(args.vms, len(all_tasks))
            for i in range(n_target):
                sname = f"sbv8_{run_tag}_{i+1}"
                attempted.append(sname)
                try:
                    print(cli("new", "-s", sname, "--high-mem", timeout=180), flush=True)
                    active.append(sname)
                except RuntimeError as exc:
                    if active and ("quota" in str(exc).lower() or "limit" in str(exc).lower()):
                        print(f"VM cap reached at {len(active)} VMs: {exc}", flush=True)
                        break
                    raise

            shards = [all_tasks[i :: len(active)] for i in range(len(active))]
            errors = []
            with ThreadPoolExecutor(max_workers=len(active)) as pool:
                futs = {
                    pool.submit(run_shard, sname, shard, steps, ep_dir): sname
                    for sname, shard in zip(active, shards)
                    if shard
                }
                for fut in as_completed(futs):
                    sname = futs[fut]
                    try:
                        fut.result()
                    except Exception as exc:  # noqa: BLE001
                        errors.append(f"{sname}: {exc}")
                    finally:
                        try:
                            stop_session(sname)
                        except Exception as stop_exc:  # noqa: BLE001
                            print(f"Stop retry needed for {sname}: {stop_exc}", flush=True)
            if errors:
                raise RuntimeError("Shard errors:\n" + "\n".join(errors))
            print(f"[{args.stage}] Completed {len(all_tasks)} tasks in {time.monotonic()-t0:.1f}s", flush=True)
        finally:
            for sname in attempted:
                try:
                    stop_session(sname)
                except Exception as exc:  # noqa: BLE001
                    print(f"Final cleanup retry {sname}: {exc}", flush=True)
            after = account()
            for sname in attempted:
                if f"[{sname}]" in after["sessions"]:
                    stop_session(sname)
                    after = account()
            print("[after]", after, flush=True)

    summarize(stage_dir, variants, scenarios)


if __name__ == "__main__":
    main()
