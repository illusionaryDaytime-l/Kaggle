"""Parallel 3-VM Google Colab 14-Day (4,032-Step) Breakthrough Ablation & Gate Runner.

Zero local simulation: executes 100% on Google Colab high-mem CPU VMs and stops all VMs in `finally:`.
Records full `score`, `comfort`, `subsystems`, `control`, `time_of_day`, `policy_mean_ms`, and
`policy_diagnostics` matching the frozen 14-day V7 archive schema (`results/v7_ablation/`).

Panels:
  --panel panel8_14d : 8 high-weight Train + OOD scenarios x 4,032 steps (14 days, 2 full weekends + Monday recoveries)
  --panel gate12_14d : All 12 (TRAIN8 + OOD4) scenarios x 4,032 steps (14 days, full paired V7 gate)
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

from experiments import v8_breakthrough_candidates as v8b
from experiments.v8_colab_utils import account, bootstrap_session, cli, mock_verify_policy, read_json, retry, stop_session

PANEL8_14D = [
    "ood_b4/fairbanks_1",
    "ood_b0/minneapolis_1",
    "ood_b0/phoenix_5",
    "building_train_1/fairbanks_1",
    "building_train_2/fairbanks_2",
    "building_train_1/phoenix_5",
    "building_train_4/singapore_3",
    "building_train_4/denver_2",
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
import json, math, multiprocessing, os, random, sys, time
from pathlib import Path

for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[k] = "1"

WORK = Path("/content/work")
sys.path.insert(0, str(WORK))

import numpy as np
from experiments import diag_v3_worker as diag
from experiments import v8_breakthrough_candidates as v8b

diag.remote_setup()


def run_task(variant: str, scenario: str, steps: int, out_dir_str: str) -> str:
    from smart_buildings import evaluate as ev

    out_dir = Path(out_dir_str)
    fname = f"{variant}__{scenario.replace('/', '__')}.json"
    dest = out_dir / fname
    if dest.exists():
        return fname

    cls = v8b.BREAKTHROUGH_CANDIDATES[variant]
    folder = diag.pair_directory(scenario) if scenario.startswith("ood_") else (diag.TRAIN / scenario)

    t_wall0 = time.monotonic()
    random.seed(0)
    np.random.seed(0)
    env = ev.load_hybrid_environment(folder / "config.gin")
    env.metrics_path = None
    env._occupancy_normalization_constant = 125.0
    spec = env.action_spec()
    meta = ev.create_building_meta_data(env, folder)
    policy = ev.initialize_policy(cls, meta, spec)

    obs, _ = env.reset()
    sim, fn = env.building.simulator, env.reward_function
    plant = diag.Plant(sim)
    comfort = diag.Comfort(sim.hvac.schedule.comfort_temp_window)

    total_loss = 0.0
    comfort_loss = 0.0
    energy_loss = 0.0
    carbon_loss = 0.0
    step_ms = []

    for i in range(steps):
        ts = sim.current_timestamp
        local = sim.hvac.schedule._localize_or_convert_timezone(ts)
        minute = local.hour * 60 + local.minute
        before = sim.building.get_zone_average_temps()
        outside = sim._weather_controller.get_current_temp(ts)

        t0 = time.perf_counter()
        raw = policy.get_action(obs)
        step_ms.append((time.perf_counter() - t0) * 1000.0)
        if raw.keys() != spec.keys() or any(not bounds.contains(raw[k]) for k, bounds in spec.items()):
            raise ValueError(f"{scenario} step {i}: action out of bounds")

        plant.start()
        obs, reward, done, truncated, _ = env.step(ev.validate_action(raw, spec))
        info, rr = env.get_reward_info_and_response()
        c = -0.6 * float(rr.normalized_productivity_regret)
        en = 0.2 * float(rr.normalized_energy_cost)
        cb = 0.2 * float(rr.normalized_carbon_emission)
        tot = -float(reward)
        if not all(math.isfinite(x) and x >= -1e-12 for x in (tot, c, en, cb)):
            raise ValueError(f"{scenario} step {i}: non-finite reward")

        n_on = plant.record(fn, info, before, outside, en + cb)
        graded = sim.hvac.schedule._localize_or_convert_timezone(sim.current_timestamp)
        comfort.record(
            local, graded, sim.hvac.is_comfort_mode(sim.current_timestamp),
            info, reward, c, en + cb, n_on, before,
        )
        comfort.daily[local.date()][diag.bucket(minute)].update(energy_loss=en, carbon_loss=cb)

        total_loss += tot
        comfort_loss += c
        energy_loss += en
        carbon_loss += cb

    subsystems, control = plant.result(steps)
    control["ahu_on_frac_all"] = control["on_ahu_steps"] / max(1, steps * len(plant.ahus))
    comfort_res, buckets, _, _, _ = comfort.result(steps)
    arr_ms = np.asarray(step_ms, dtype=float)

    payload = dict(
        variant=variant,
        policy_name=getattr(policy, "name", variant),
        scenario=scenario,
        steps=steps,
        score=dict(
            total_score=total_loss / steps,
            comfort_score=comfort_loss / steps,
            energy_score=energy_loss / steps,
            carbon_score=carbon_loss / steps,
        ),
        comfort=comfort_res,
        subsystems=subsystems,
        control=control,
        time_of_day=buckets,
        policy_mean_ms=float(np.mean(arr_ms)),
        policy_p95_ms=float(np.percentile(arr_ms, 95)),
        wall_seconds=time.monotonic() - t_wall0,
        policy_diagnostics=policy.experiment_diagnostics(),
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
            sc_tot = d["score"]["total_score"]
            sc_comf = d["score"]["comfort_score"]
            min_p = d["control"]["ahu_min_pressure_frac"] or 0.0
            on_all = d["control"]["ahu_on_frac_all"] or 0.0
            print(
                f"DONE {v} {s} score={sc_tot:.6f} comf={sc_comf:.6f} "
                f"minP={min_p:.3f} onAll={on_all:.3f} ms={d['policy_mean_ms']:.2f}",
                flush=True,
            )
    print("SHARD_COMPLETE", flush=True)


if __name__ == "__main__":
    main()
'''


def episode_fname(variant: str, scenario: str) -> str:
    return f"{variant}__{scenario.replace('/', '__')}.json"


def seed_v7_from_14d_archive(ep_dir: Path, scenarios: list[str], parity_scenario: str = "building_train_4/denver_2") -> None:
    """Copy verified 4,032-step V7 episodes from archive, leaving 1 scenario to run live for parity verification."""
    sc_set = set(scenarios)
    for sub in ("stage3_train8", "final_gate_ood4"):
        src_dir = ROOT / "results/v7_ablation" / sub / "episodes"
        if not src_dir.exists():
            continue
        for p in src_dir.glob("V7_S3_Combo_Full__*.json"):
            d = read_json(p)
            sc = d["scenario"]
            if sc not in sc_set or sc == parity_scenario:
                continue
            dest = ep_dir / episode_fname("V7_Baseline", sc)
            if not dest.exists():
                d_copy = dict(d)
                d_copy["variant"] = "V7_Baseline"
                d_copy["archive_source"] = str(p.relative_to(ROOT))
                dest.write_text(json.dumps(d_copy, indent=2))


def verify_v7_parity(ep_dir: Path, parity_scenario: str = "building_train_4/denver_2") -> None:
    live_p = ep_dir / episode_fname("V7_Baseline", parity_scenario)
    arch_p = ROOT / "results/v7_ablation/stage3_train8/episodes" / f"V7_S3_Combo_Full__{parity_scenario.replace('/', '__')}.json"
    if live_p.exists() and arch_p.exists():
        s_live = float(read_json(live_p)["score"]["total_score"])
        s_arch = float(read_json(arch_p)["score"]["total_score"])
        diff = abs(s_live - s_arch)
        print(f"[parity] V7_Baseline {parity_scenario}: live={s_live:.9f} archive={s_arch:.9f} diff={diff:.3e}", flush=True)
        if diff > 1e-7:
            raise RuntimeError(f"V7_Baseline parity mismatch on {parity_scenario}: diff={diff}")


def run_shard(session: str, tasks: list[tuple[str, str]], steps: int, ep_dir: Path) -> None:
    retry(lambda: bootstrap_session(session, timeout=160))
    remote_stage = "/content/work/v8_bt"
    with tempfile.TemporaryDirectory() as tmp:
        zpath = Path(tmp) / "v8_bt_bundle.zip"
        with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as zf:
            zf.write(ROOT / "policies/energy_balanced_v7.py", "policies/energy_balanced_v7.py")
            zf.write(ROOT / "experiments/diag_v3_worker.py", "experiments/diag_v3_worker.py")
            zf.write(ROOT / "experiments/v8_breakthrough_candidates.py", "experiments/v8_breakthrough_candidates.py")
            zf.write(ROOT / "results/v3_diagnostic/ood10_spec.json", "results/v3_diagnostic/ood10_spec.json")
            zf.writestr("v8_bt/worker.py", REMOTE_WORKER)
            zf.writestr("v8_bt/plan.json", json.dumps({"tasks": tasks, "steps": steps}))
        retry(lambda: cli("upload", "-s", session, zpath, "/content/v8_bt_bundle.zip"))

    launch = f"""
import os, subprocess, sys, zipfile
from pathlib import Path
p = Path('/content/work')
with zipfile.ZipFile('/content/v8_bt_bundle.zip') as z:
    z.extractall(p)
spec = p / 'ood10_spec.json'
if not spec.exists():
    spec.symlink_to(p / 'results/v3_diagnostic/ood10_spec.json')
stage = p / 'v8_bt'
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
                f"[{session}] saved {fname} score={data['score']['total_score']:.6f} "
                f"comf={data['score']['comfort_score']:.6f} rem={len(pending)}",
                flush=True,
            )

        stage_names = set(retry(lambda: cli("ls", "-s", session, remote_stage)).splitlines())
        if "exit.code" in stage_names:
            rc = retry(
                lambda: cli(
                    "exec", "-s", session, "--timeout", "25",
                    code=f"from pathlib import Path; print(Path('{remote_stage}/exit.code').read_text().strip())",
                    timeout=50,
                )
            ).strip()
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
                        "exec", "-s", session, "--timeout", "30",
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
        comfs, fans, chils, gases, unoccs, ms_list = [], [], [], [], [], []
        per_sc = {}
        for sc in scenarios:
            p = ep_dir / episode_fname(v, sc)
            if not p.exists():
                continue
            d = read_json(p)
            st = int(d["steps"])
            val = float(d["score"]["total_score"])
            per_sc[sc] = val
            scores.append(val)
            (ood_scores if sc.startswith("ood_") else train_scores).append(val)
            comfs.append(float(d["score"]["comfort_score"]))
            sub = d.get("subsystems", {})
            fans.append(float(sub.get("blower_reward_loss", 0.0)))
            chils.append(float(sub.get("chiller_reward_loss", 0.0)))
            gases.append(float(sub.get("burner_reward_loss", 0.0)))
            tod = d.get("time_of_day", {})
            u_loss = sum(float(tod.get(k, {}).get("total_loss", 0.0)) for k in (
                "weekend_or_holiday", "night_idle", "early_prestart", "prestart_ramp", "step_0555", "18:55"
            )) / max(1, st)
            unoccs.append(u_loss)
            if d.get("policy_mean_ms") is not None:
                ms_list.append(float(d["policy_mean_ms"]))

        train_mean = fmean(train_scores) if train_scores else 0.0
        ood_mean = fmean(ood_scores) if ood_scores else 0.0
        kp = 0.676 * train_mean + 0.324 * ood_mean if (train_scores and ood_scores) else (fmean(scores) if scores else 0.0)
        table[v] = dict(
            n=len(scores),
            mean_all=fmean(scores) if scores else 0.0,
            mean_train=train_mean,
            mean_ood=ood_mean,
            kaggle_proxy=kp,
            mean_comfort=fmean(comfs) if comfs else 0.0,
            mean_fan=fmean(fans) if fans else 0.0,
            mean_chiller=fmean(chils) if chils else 0.0,
            mean_gas=fmean(gases) if gases else 0.0,
            mean_unocc=fmean(unoccs) if unoccs else 0.0,
            step_ms_mean=fmean(ms_list) if ms_list else None,
            per_scenario=per_sc,
        )

    base = table.get(base_v, {})
    base_kp = base.get("kaggle_proxy") or 1.0
    base_tr = base.get("mean_train") or 1.0
    base_od = base.get("mean_ood") or 1.0
    print("\n================ 14-DAY (4,032-STEP) SUMMARY ================", flush=True)
    for v in variants:
        row = table[v]
        dkp = 100.0 * (row["kaggle_proxy"] - base_kp) / base_kp
        dtr = 100.0 * (row["mean_train"] - base_tr) / base_tr
        dod = 100.0 * (row["mean_ood"] - base_od) / base_od
        wins = sum(1 for sc in scenarios if sc in row["per_scenario"] and sc in base["per_scenario"]
                   and row["per_scenario"][sc] < base["per_scenario"][sc] - 1e-10)
        losses = sum(1 for sc in scenarios if sc in row["per_scenario"] and sc in base["per_scenario"]
                     and row["per_scenario"][sc] > base["per_scenario"][sc] + 1e-10)
        print(
            f"{v:30s} | proxy={row['kaggle_proxy']:.6f} ({dkp:+.2f}%) | "
            f"train={row['mean_train']:.6f} ({dtr:+.2f}%) | ood={row['mean_ood']:.6f} ({dod:+.2f}%) | "
            f"comf={row['mean_comfort']:.5f} unocc={row['mean_unocc']:.5f} | "
            f"W/L={wins}/{losses} | ms={(row['step_ms_mean'] or 0):.2f}",
            flush=True,
        )
    print("\n--- Per-Scenario % Change vs V7_Baseline ---", flush=True)
    for sc in scenarios:
        bval = base["per_scenario"].get(sc)
        if not bval:
            continue
        parts = [f"{sc:32s} V7={bval:.6f}"]
        for v in variants[1:]:
            val = table[v]["per_scenario"].get(sc)
            if val is not None:
                parts.append(f"{v.replace('V8_', '')}={100.0*(val-bval)/bval:+.2f}%")
        print("  " + " | ".join(parts), flush=True)

    (stage_dir / "summary.json").write_text(json.dumps(table, indent=2))
    return table


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--panel", default="panel8_14d", choices=("panel8_14d", "gate12_14d"))
    ap.add_argument("--variants", default="")
    ap.add_argument("--vms", type=int, default=3)
    args = ap.parse_args()

    scenarios = PANEL8_14D if args.panel == "panel8_14d" else (TRAIN8 + OOD4)
    steps = 4032
    default_variants = [
        "V7_Baseline",
        "V8_B1_CoolJIT_NoTOU",
        "V8_B2_HeatJIT_DeepCold",
        "V8_B34_DirectNeuralMPC_Press",
        "V8_B5_ExactEOD_TankDrain",
        "V8_Full_Combo",
    ]
    variants = [x.strip() for x in args.variants.split(",") if x.strip()] if args.variants else default_variants
    for v in variants:
        if v not in v8b.BREAKTHROUGH_CANDIDATES:
            raise ValueError(f"Unknown variant {v}")
        mock_verify_policy(v8b.BREAKTHROUGH_CANDIDATES[v])
    print(f"[local-mock] Verified {len(variants)} policy classes across 24 synthetic steps (0 simulator).", flush=True)

    stage_dir = ROOT / "results/v8_breakthrough" / args.panel
    ep_dir = stage_dir / "episodes"
    ep_dir.mkdir(parents=True, exist_ok=True)

    if "V7_Baseline" in variants:
        seed_v7_from_14d_archive(ep_dir, scenarios)

    # Interleave heavy scenarios first across VMs for balanced completion
    all_tasks = [
        (v, sc)
        for sc in scenarios
        for v in variants
        if not (ep_dir / episode_fname(v, sc)).exists()
    ]
    print(f"[{args.panel}] Pending tasks: {len(all_tasks)} (steps={steps})", flush=True)

    if all_tasks:
        before = account()
        print("[before]", before, flush=True)
        run_tag = uuid.uuid4().hex[:5]
        attempted, active = [], []
        t0 = time.monotonic()
        try:
            n_target = min(args.vms, len(all_tasks))
            for i in range(n_target):
                sname = f"sbv8bt_{run_tag}_{i+1}"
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
            print(f"[{args.panel}] Completed {len(all_tasks)} tasks in {time.monotonic()-t0:.1f}s", flush=True)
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

    if "V7_Baseline" in variants:
        verify_v7_parity(ep_dir)
    summarize(stage_dir, variants, scenarios)


if __name__ == "__main__":
    main()
