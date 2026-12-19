"""16-Scenario 14-Day (4,032-Step) Representative Train + OOD Colab Gate for `V8_Master_v7`.

Executes 100% on 3 parallel Google Colab `--high-mem` VMs (`20` tasks = `6-7` tasks/VM = 1 single wave,
zero local simulation) and stops all Colab sessions cleanly in `finally:`.

Covers 9 Train + 7 OOD scenarios (`4,032` steps = 14 full days each), including ALL 10 of the Top-10
cost-contributing scenarios in the 40-episode benchmark (>76% of total Kaggle proxy weight!):
  - Train-9:
      `building_train_1/fairbanks_1`, `building_train_8/fairbanks_8`, `building_train_1/phoenix_5`,
      `building_train_2/fairbanks_2`, `building_train_4/singapore_3`, `building_train_7/atlanta_8`,
      `building_train_7/singapore_6`, `building_train_4/denver_2`, `building_train_2/denver_8`
  - OOD-7:
      `ood_b4/fairbanks_1`, `ood_b0/minneapolis_1`, `ood_b0/phoenix_5`, `ood_b3/minneapolis_2`,
      `ood_b4/singapore_5`, `ood_b2/denver_1`, `ood_b2/atlanta_4`
"""
from __future__ import annotations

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

GATE16_STEPS = 4032  # 14.0 full days (covers 2 full weeks + 2 weekends + holiday/deep-freeze Week 2!)

GATE16_SCENARIOS = [
    # OOD-7 (Top OOD scenarios covering 88% of OOD-10 total weight)
    "ood_b4/fairbanks_1",
    "ood_b0/minneapolis_1",
    "ood_b0/phoenix_5",
    "ood_b3/minneapolis_2",
    "ood_b4/singapore_5",
    "ood_b2/denver_1",
    "ood_b2/atlanta_4",
    # Train-9 (Across all 6 training buildings and all 5 climates)
    "building_train_1/fairbanks_1",
    "building_train_8/fairbanks_8",
    "building_train_1/phoenix_5",
    "building_train_2/fairbanks_2",
    "building_train_4/singapore_3",
    "building_train_7/atlanta_8",
    "building_train_7/singapore_6",
    "building_train_4/denver_2",
    "building_train_2/denver_8",
]


REMOTE_WORKER = r'''
from __future__ import annotations
from concurrent.futures import ProcessPoolExecutor, as_completed
import json, math, multiprocessing, os, random, sys, time
from pathlib import Path
import numpy as np
import pandas as pd

for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[k] = "1"

WORK = Path("/content/work")
sys.path.insert(0, str(WORK))

STAGE = WORK / "v8_gate16_14d"
OUT_DIR = STAGE / "out"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def get_true_zone_occ(sim, policy) -> np.ndarray:
    ts = sim.current_timestamp
    t_end = ts + pd.Timedelta(sim._time_step_sec, unit="s")
    out = np.zeros(policy.n_zones, dtype=np.float32)
    if sim._occupancy is None:
        return out
    for i, zid in enumerate(policy.zone_ids):
        rname = sim.hvac.get_zones_for_vav(zid)[0]
        out[i] = float(sim._occupancy.average_zone_occupancy(rname, ts, t_end))
    return out


def eval_one(variant: str, scenario: str, steps: int) -> str:
    for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
        os.environ[k] = "1"
    from experiments import diag_v3_worker as diag
    from experiments import v8_master_v7 as v8m7
    from policies.energy_balanced_v7 import ThermalStorageNeuralMpcPolicy
    diag.remote_setup()
    from smart_buildings import evaluate as ev

    fname = f"{variant}__{scenario.replace('/', '__')}.json"
    dest = OUT_DIR / fname
    if dest.exists():
        return fname

    folder = (diag.OOD / scenario) if scenario.startswith("ood_") else (diag.TRAIN / scenario)
    random.seed(0)
    np.random.seed(0)
    env = ev.load_hybrid_environment(folder / "config.gin")
    env.metrics_path = None
    env._occupancy_normalization_constant = 125.0
    spec = env.action_spec()
    meta = ev.create_building_meta_data(env, folder)

    cls = ThermalStorageNeuralMpcPolicy if variant == "V7_Baseline" else v8m7.V8MasterV7Policy
    policy = ev.initialize_policy(cls, meta, spec)

    obs, _ = env.reset()
    sim, fn = env.building.simulator, env.reward_function
    plant = diag.Plant(sim)
    comfort = diag.Comfort(sim.hvac.schedule.comfort_temp_window)

    total_loss = comfort_loss = energy_loss = carbon_loss = 0.0
    step_ms = []

    aft_corr_sum = 0.0
    aft_corr_n = 0
    zone_vac_true = 0
    zone_vac_total = 0
    ahu_emp_true = 0
    ahu_emp_total = 0

    is_v8 = variant == "V8_Master_v7"

    for _ in range(steps):
        ts = sim.current_timestamp
        local = sim.hvac.schedule._localize_or_convert_timezone(ts)
        minute = local.hour * 60 + local.minute
        before = sim.building.get_zone_average_temps()
        outside = sim._weather_controller.get_current_temp(ts)

        true_occ = get_true_zone_occ(sim, policy) if (is_v8 and 790 <= minute < 1135) else None

        t0 = time.perf_counter()
        raw = policy.get_action(obs)
        step_ms.append((time.perf_counter() - t0) * 1000.0)

        if is_v8 and true_occ is not None:
            t_sum = float(np.sum(true_occ))
            w_sl = policy.occ_hmm.w_slots
            max_occ = w_sl * policy.n_zones
            if 1.0 <= t_sum <= max_occ - 1.0:
                est_n = policy.occ_hmm.exp_n
                if np.std(true_occ) > 1e-6 and np.std(est_n) > 1e-6:
                    aft_corr_sum += float(np.corrcoef(true_occ, est_n)[0, 1])
                    aft_corr_n += 1
                guarded_z = policy._base_band_low < float(policy.comfort_band[0]) - 0.4
                if np.any(guarded_z):
                    zone_vac_total += int(np.sum(guarded_z))
                    zone_vac_true += int(np.sum(true_occ[guarded_z] <= 0.0))
                for ahu_i, grp in enumerate(policy.groups):
                    if grp.size and policy._active_ahu_coast[ahu_i]:
                        ahu_emp_total += 1
                        if float(np.sum(true_occ[grp])) <= 0.0:
                            ahu_emp_true += 1

        plant.start()
        obs, reward, done, truncated, _ = env.step(ev.validate_action(raw, spec))
        info, rr = env.get_reward_info_and_response()
        c = -0.6 * float(rr.normalized_productivity_regret)
        en = 0.2 * float(rr.normalized_energy_cost)
        cb = 0.2 * float(rr.normalized_carbon_emission)
        tot = -float(reward)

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
    pdiag = policy.experiment_diagnostics()
    if is_v8:
        pdiag["live_aft_occ_corr"] = aft_corr_sum / max(1, aft_corr_n)
        pdiag["live_zone_vac_prec"] = zone_vac_true / max(1, zone_vac_total)
        pdiag["live_zone_vac_preds"] = zone_vac_total
        pdiag["live_ahu_empty_prec"] = ahu_emp_true / max(1, ahu_emp_total)
        pdiag["live_ahu_empty_preds"] = ahu_emp_total

    res_payload = dict(
        variant=variant,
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
        policy_diagnostics=pdiag,
    )
    tmp = dest.with_suffix(".tmp")
    tmp.write_text(json.dumps(res_payload, indent=2))
    tmp.replace(dest)
    return fname


def main():
    from experiments import diag_v3_worker as diag
    diag.remote_setup()
    plan = json.loads(Path(sys.argv[1]).read_text())
    tasks = plan["eval_tasks"]
    steps = int(plan["eval_steps"])
    for sc in sorted({sc for _, sc in tasks if sc.startswith("ood_")}):
        diag.pair_directory(sc)

    workers = min(len(tasks), max(1, os.cpu_count() or 4))
    with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        futs = {pool.submit(eval_one, v, sc, steps): (v, sc) for v, sc in tasks}
        for fut in as_completed(futs):
            v, sc = futs[fut]
            fname = fut.result()
            d = json.loads((OUT_DIR / fname).read_text())
            print(f"EVAL_DONE {v} {sc} tot={d['score']['total_score']:.6f} ms={d['policy_mean_ms']:.1f}", flush=True)
    print("SHARD_DONE", flush=True)


if __name__ == "__main__":
    main()
'''


def episode_fname(variant: str, scenario: str) -> str:
    return f"{variant}__{scenario.replace('/', '__')}.json"


def launch_bg_job(session: str, plan_dict: dict, tag: str, remote_stage: str) -> None:
    from experiments.v8_colab_utils import cli, retry
    plan_json = json.dumps(plan_dict)
    code = f"""
import os, subprocess, sys
from pathlib import Path
stage = Path('{remote_stage}')
stage.mkdir(parents=True, exist_ok=True)
plan_p = stage / 'plan_{tag}.json'
plan_p.write_text({plan_json!r})
for old in ('exit_{tag}.code', 'exit_{tag}.tmp'):
    if (stage / old).exists():
        (stage / old).unlink()
cmd = f"{{sys.executable}} -Bu {remote_stage}/worker.py {{plan_p}}; echo $? > {remote_stage}/exit_{tag}.tmp && mv {remote_stage}/exit_{tag}.tmp {remote_stage}/exit_{tag}.code"
with (stage / 'log_{tag}.txt').open('w') as log:
    proc = subprocess.Popen(['bash', '-c', cmd], cwd='/content/work', stdout=log, stderr=subprocess.STDOUT,
                            env=dict(os.environ, PYTHONHASHSEED='0', PYTHONDONTWRITEBYTECODE='1'),
                            start_new_session=True)
print('LAUNCHED', proc.pid)
"""
    ack = retry(lambda: cli("exec", "-s", session, "--timeout", "45", code=code, timeout=70))
    if "LAUNCHED" not in ack:
        raise RuntimeError(f"{session} ({tag}): launch failed: {ack}")
    print(f"[{session}] {tag}: {ack.strip()}", flush=True)


def wait_bg_job(session: str, tag: str, remote_stage: str, timeout_s: int = 4500) -> str:
    from experiments.v8_colab_utils import cli, retry
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        names = set(retry(lambda: cli("ls", "-s", session, remote_stage)).splitlines())
        if f"exit_{tag}.code" in names:
            rc = retry(
                lambda: cli(
                    "exec", "-s", session, "--timeout", "25",
                    code=f"from pathlib import Path; print(Path('{remote_stage}/exit_{tag}.code').read_text().strip())",
                    timeout=50,
                )
            ).strip()
            log_txt = retry(
                lambda: cli(
                    "exec", "-s", session, "--timeout", "30",
                    code=f"from pathlib import Path; print(Path('{remote_stage}/log_{tag}.txt').read_text()[-4500:])",
                    timeout=55,
                )
            )
            if rc != "0":
                raise RuntimeError(f"{session} ({tag}) failed rc={rc}:\n{log_txt}")
            return log_txt
        time.sleep(10)
    raise TimeoutError(f"{session} ({tag}) timed out")


def bootstrap_and_stage_vm(session: str, zpath: Path) -> None:
    from experiments.v8_colab_utils import bootstrap_session, cli, retry
    retry(lambda: bootstrap_session(session, timeout=180))
    retry(lambda: cli("upload", "-s", session, zpath, "/content/v8_gate16_bundle.zip"))
    setup = """
import zipfile
from pathlib import Path
p = Path('/content/work')
with zipfile.ZipFile('/content/v8_gate16_bundle.zip') as z:
    z.extractall(p)
spec = p / 'ood10_spec.json'
if not spec.exists():
    spec.symlink_to(p / 'results/v3_diagnostic/ood10_spec.json')
print('STAGED_OK')
"""
    ack = retry(lambda: cli("exec", "-s", session, "--timeout", "40", code=setup, timeout=65))
    if "STAGED_OK" not in ack:
        raise RuntimeError(f"{session}: stage failed: {ack}")


def main():
    from experiments.v8_colab_utils import account, cli, mock_verify_policy, read_json, retry, stop_session
    from experiments.v8_master_v7 import V8MasterV7Policy

    mock_verify_policy(V8MasterV7Policy)
    print("[local-mock] Verified V8MasterV7Policy (0 simulator).", flush=True)

    stage_dir = ROOT / "results/v8_gate16_14d"
    ep_dir = stage_dir / "episodes"
    ep_dir.mkdir(parents=True, exist_ok=True)

    # Reuse 12 bit-exact cached 4,032-step V7_S3_Combo_Full episodes
    for cache_dir in (
        ROOT / "results/v7_ablation/stage3_train8/episodes",
        ROOT / "results/v7_ablation/final_gate_ood4/episodes",
    ):
        for sc in GATE16_SCENARIOS:
            src = cache_dir / f"V7_S3_Combo_Full__{sc.replace('/', '__')}.json"
            dst = ep_dir / episode_fname("V7_Baseline", sc)
            if src.exists() and not dst.exists():
                d = read_json(src)
                if int(d.get("steps", 0)) == GATE16_STEPS:
                    d["variant"] = "V7_Baseline"
                    dst.write_text(json.dumps(d, indent=2))

    eval_tasks = []
    for sc in GATE16_SCENARIOS:
        for v in ("V7_Baseline", "V8_Master_v7"):
            if not (ep_dir / episode_fname(v, sc)).exists():
                eval_tasks.append((v, sc))

    print(f"[plan] Pending 14-day (4,032-step) gate tasks: {len(eval_tasks)}", flush=True)

    if eval_tasks:
        before = account()
        print("[before]", before, flush=True)
        run_tag = uuid.uuid4().hex[:5]
        attempted, active = [], []
        remote_stage = "/content/work/v8_gate16_14d"
        t0 = time.monotonic()

        try:
            n_vms = min(3, max(1, (len(eval_tasks) + 6) // 7))
            for i in range(n_vms):
                sname = f"sbv8g16_{run_tag}_{i+1}"
                attempted.append(sname)
                print(cli("new", "-s", sname, "--high-mem", timeout=180), flush=True)
                active.append(sname)

            with tempfile.TemporaryDirectory() as tmp:
                zpath = Path(tmp) / "v8_gate16_bundle.zip"
                with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as zf:
                    zf.write(ROOT / "policies/energy_balanced_v7.py", "policies/energy_balanced_v7.py")
                    zf.write(ROOT / "experiments/diag_v3_worker.py", "experiments/diag_v3_worker.py")
                    zf.write(ROOT / "experiments/v8_breakthrough_candidates.py", "experiments/v8_breakthrough_candidates.py")
                    zf.write(ROOT / "experiments/v8_whitebox_oracle_probe.py", "experiments/v8_whitebox_oracle_probe.py")
                    zf.write(ROOT / "experiments/v8_unified_v6.py", "experiments/v8_unified_v6.py")
                    zf.write(ROOT / "experiments/v8_master_v7.py", "experiments/v8_master_v7.py")
                    zf.write(ROOT / "results/v3_diagnostic/ood10_spec.json", "results/v3_diagnostic/ood10_spec.json")
                    zf.writestr("v8_gate16_14d/worker.py", REMOTE_WORKER)

                with ThreadPoolExecutor(max_workers=len(active)) as pool:
                    futs = [pool.submit(bootstrap_and_stage_vm, s, zpath) for s in active]
                    for fut in as_completed(futs):
                        fut.result()
            print(f"[stage-init] {len(active)} Colab VMs bootstrapped & staged in {time.monotonic()-t0:.1f}s", flush=True)

            t_run = time.monotonic()
            shards = [eval_tasks[i :: len(active)] for i in range(len(active))]

            def _run_shard(sname: str, shard: list[tuple[str, str]]):
                if not shard:
                    return
                launch_bg_job(sname, {"eval_tasks": shard, "eval_steps": GATE16_STEPS}, "eval", remote_stage)
                pending = {episode_fname(v, sc) for v, sc in shard}
                deadline = time.monotonic() + 4500
                while time.monotonic() < deadline:
                    out_names = set(retry(lambda: cli("ls", "-s", sname, f"{remote_stage}/out")).splitlines())
                    for fname in sorted(pending & {n for n in out_names if n.endswith(".json")}):
                        loc = ep_dir / fname
                        tmp_p = ep_dir / (fname + ".part")
                        retry(lambda f=fname, tp=tmp_p: cli("download", "-s", sname, f"{remote_stage}/out/{f}", tp))
                        d = read_json(tmp_p)
                        tmp_p.replace(loc)
                        pending.remove(fname)
                        pdiag = d.get("policy_diagnostics", {})
                        extra = ""
                        if d["variant"] == "V8_Master_v7":
                            extra = (
                                f" corr={pdiag.get('live_aft_occ_corr', 0.0):.3f}"
                                f" zPrec={pdiag.get('live_zone_vac_prec', 0.0):.3f}({pdiag.get('live_zone_vac_preds', 0)})"
                                f" aPrec={pdiag.get('live_ahu_empty_prec', 0.0):.3f}({pdiag.get('live_ahu_empty_preds', 0)})"
                            )
                        print(
                            f"[{sname}] saved {fname} tot={d['score']['total_score']:.6f} "
                            f"comf={d['score']['comfort_score']:.6f} ms={d.get('policy_mean_ms', 0.0):.1f}{extra} rem={len(pending)}",
                            flush=True,
                        )
                    st_names = set(retry(lambda: cli("ls", "-s", sname, remote_stage)).splitlines())
                    if "exit_eval.code" in st_names:
                        wait_bg_job(sname, "eval", remote_stage, timeout_s=60)
                        out_names = set(retry(lambda: cli("ls", "-s", sname, f"{remote_stage}/out")).splitlines())
                        for fname in sorted(pending & {n for n in out_names if n.endswith(".json")}):
                            loc = ep_dir / fname
                            tmp_p = ep_dir / (fname + ".part")
                            retry(lambda f=fname, tp=tmp_p: cli("download", "-s", sname, f"{remote_stage}/out/{f}", tp))
                            tmp_p.replace(loc)
                            pending.remove(fname)
                        if pending:
                            raise RuntimeError(f"{sname}: still pending after exit_eval: {pending}")
                        break
                    time.sleep(12)

            with ThreadPoolExecutor(max_workers=len(active)) as pool:
                futs = [pool.submit(_run_shard, s, sh) for s, sh in zip(active, shards)]
                for fut in as_completed(futs):
                    fut.result()
            print(f"[done] Completed {len(eval_tasks)} 14-day tasks in {time.monotonic()-t_run:.1f}s", flush=True)

        finally:
            for sname in attempted:
                try:
                    stop_session(sname)
                except Exception:
                    pass
            after = account()
            print("[after]", after, flush=True)

    # Summarize 16-scenario 14-day gate + exact 30-day importance-weighted 40-episode Kaggle LB projection!
    table = {}
    for v in ("V7_Baseline", "V8_Master_v7"):
        tr, od, cf, ms_l = [], [], [], []
        per_sc = {}
        for sc in GATE16_SCENARIOS:
            d = read_json(ep_dir / episode_fname(v, sc))
            s_obj = d["score"]
            val = float(s_obj["total_score"] if isinstance(s_obj, dict) else s_obj)
            c_val = float(s_obj["comfort_score"] if isinstance(s_obj, dict) else d.get("comfort_loss", 0.0))
            per_sc[sc] = val
            (od if sc.startswith("ood_") else tr).append(val)
            cf.append(c_val)
            if "policy_mean_ms" in d and isinstance(d["policy_mean_ms"], (int, float)):
                ms_l.append(float(d["policy_mean_ms"]))
        kp = 0.676 * fmean(tr) + 0.324 * fmean(od)
        table[v] = dict(
            proxy_16=kp,
            train_9=fmean(tr),
            ood_7=fmean(od),
            comf=fmean(cf),
            mean_ms=fmean(ms_l) if ms_l else 0.0,
            per_scenario=per_sc,
        )

    b_kp = table["V7_Baseline"]["proxy_16"]
    v8_kp = table["V8_Master_v7"]["proxy_16"]
    rel_pct = 100.0 * (v8_kp - b_kp) / b_kp
    tr_rel = 100.0 * (table["V8_Master_v7"]["train_9"] - table["V7_Baseline"]["train_9"]) / table["V7_Baseline"]["train_9"]
    od_rel = 100.0 * (table["V8_Master_v7"]["ood_7"] - table["V7_Baseline"]["ood_7"]) / table["V7_Baseline"]["ood_7"]
    # Project 30-day full 40-episode proxy using exact split weights (V7 Train-30=0.0066091, OOD-10=0.0153829 => 0.0094518)
    proj_tr30 = 0.0066091 * (1.0 + tr_rel / 100.0)
    proj_od10 = 0.0153829 * (1.0 + od_rel / 100.0)
    proj_40 = 0.676 * proj_tr30 + 0.324 * proj_od10
    proj_lb = 0.00948 * (proj_40 / 0.0094518)

    print("\n================ 16-SCENARIO 14-DAY (4,032-STEP) COLAB GATE SUMMARY ================", flush=True)
    for v in ("V7_Baseline", "V8_Master_v7"):
        r = table[v]
        d_str = f"({100*(r['proxy_16']-b_kp)/b_kp:+.2f}%)" if v != "V7_Baseline" else "(+0.00%)"
        print(
            f"{v:18s} | gate16_proxy={r['proxy_16']:.6f} {d_str} | "
            f"train9={r['train_9']:.6f} | ood7={r['ood_7']:.6f} | comf={r['comf']:.5f} | ms={r['mean_ms']:.1f}",
            flush=True,
        )
    print(
        f"\nProjected Full 40-Ep Proxy: {proj_40:.6f} ({100*(proj_40/0.0094518 - 1):+.2f}% vs V7 0.009452) "
        f"=> Projected Kaggle LB: {proj_lb:.5f}",
        flush=True,
    )
    wins = 0
    print("\nPer-scenario 14-day breakdown:", flush=True)
    for sc in GATE16_SCENARIOS:
        bv = table["V7_Baseline"]["per_scenario"][sc]
        nv = table["V8_Master_v7"]["per_scenario"][sc]
        dp = 100.0 * (nv - bv) / bv
        if nv < bv:
            wins += 1
        print(f"  {sc:30s} | V7={bv:.6f} -> V8={nv:.6f} ({dp:+.2f}%)", flush=True)
    print(f"Win rate: {wins}/{len(GATE16_SCENARIOS)} scenarios improved!", flush=True)

    table["projection"] = dict(
        gate16_rel_pct=rel_pct,
        train9_rel_pct=tr_rel,
        ood7_rel_pct=od_rel,
        projected_40ep_proxy=proj_40,
        projected_kaggle_lb=proj_lb,
        win_count=wins,
        total_scenarios=len(GATE16_SCENARIOS),
    )
    (stage_dir / "summary.json").write_text(json.dumps(table, indent=2))


if __name__ == "__main__":
    main()
