"""16-Scenario 14-Day (4,032-Step) Representative Train + OOD Colab Gate-16 for ThermoBalance V9.

Reuses ALL 16 cached 14-day `V7_Baseline` AND `V8_Synthesis_v10` episodes from
`results/v8_gate16_v10_14d/episodes/`. Runs ONLY 16 tasks across 3 Colab `--high-mem` VMs
(5-6 tasks/VM, zero local simulation) and stops all sessions cleanly in `finally:`.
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

from experiments.run_v8_gate16_v10_14day_colab import GATE16_SCENARIOS, GATE16_STEPS

VARIANT = sys.argv[1] if len(sys.argv) > 1 else "V9_v4"

# Order heaviest (85-zone train_2 + big OOD giants) first so striping across 3 VMs balances runtime!
ORDERED_SCENARIOS = [
    "building_train_2/fairbanks_2",
    "building_train_2/denver_8",
    "ood_b4/fairbanks_1",
    "ood_b0/minneapolis_1",
    "ood_b0/phoenix_5",
    "ood_b4/singapore_5",
    "building_train_1/fairbanks_1",
    "building_train_1/phoenix_5",
    "ood_b3/minneapolis_2",
    "building_train_4/singapore_3",
    "building_train_4/denver_2",
    "ood_b2/denver_1",
    "ood_b2/atlanta_4",
    "building_train_8/fairbanks_8",
    "building_train_7/atlanta_8",
    "building_train_7/singapore_6",
]

REMOTE_WORKER = r'''
from __future__ import annotations
from concurrent.futures import ProcessPoolExecutor, as_completed
import json, multiprocessing, os, random, sys, time
from pathlib import Path
import numpy as np
import pandas as pd

for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[k] = "1"

WORK = Path("/content/work")
sys.path.insert(0, str(WORK))
STAGE = WORK / "v9_gate16_14d"
OUT_DIR = STAGE / "out"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def get_true_zone_occ(sim, policy) -> np.ndarray:
    ts = sim.current_timestamp
    t_end = ts + pd.Timedelta(sim._time_step_sec, unit="s")
    out = np.zeros(policy.n_zones, dtype=np.float64)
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
    from experiments.v9_synthesis import V9_VARIANTS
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

    policy = ev.initialize_policy(V9_VARIANTS[variant], meta, spec)

    obs, _ = env.reset()
    sim, fn = env.building.simulator, env.reward_function
    plant = diag.Plant(sim)
    comfort = diag.Comfort(sim.hvac.schedule.comfort_temp_window)

    total_loss = comfort_loss = energy_loss = carbon_loss = 0.0
    step_ms = []
    z_tp = z_pred = z_true_emp = a_tp = a_pred = 0
    corr_list = []

    for _ in range(steps):
        ts = sim.current_timestamp
        local = sim.hvac.schedule._localize_or_convert_timezone(ts)
        minute = local.hour * 60 + local.minute
        before = sim.building.get_zone_average_temps()
        outside = sim._weather_controller.get_current_temp(ts)

        true_occ = get_true_zone_occ(sim, policy) if (785 <= minute < 1135) else None

        t0 = time.perf_counter()
        raw = policy.get_action(obs)
        step_ms.append((time.perf_counter() - t0) * 1000.0)

        if true_occ is not None:
            tsum = float(np.sum(true_occ))
            mocc = policy.v9_hmm.w_slots * policy.n_zones
            if 1.0 <= tsum <= mocc - 1.0:
                en_est = policy._v9_exp_n_now
                if np.std(true_occ) > 1e-6 and np.std(en_est) > 1e-6:
                    corr_list.append(float(np.corrcoef(true_occ, en_est)[0, 1]))
                emp = true_occ <= 0.0
                z_true_emp += int(np.sum(emp))
                lm = policy._v9_latched_mask
                if np.any(lm):
                    z_pred += int(np.sum(lm))
                    z_tp += int(np.sum(emp & lm))
                for ai, grp in enumerate(policy.groups):
                    if policy._v9_ahu_off[ai]:
                        a_pred += 1
                        if bool(np.all(emp[grp])):
                            a_tp += 1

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
        total_loss += tot; comfort_loss += c; energy_loss += en; carbon_loss += cb

    subsystems, control = plant.result(steps)
    control["ahu_on_frac_all"] = control["on_ahu_steps"] / max(1, steps * len(plant.ahus))
    comfort_res, buckets, _, _, _ = comfort.result(steps)
    arr_ms = np.asarray(step_ms, dtype=float)
    v9d = policy.v9_diagnostics()
    v9d.update(
        aft_corr=float(np.mean(corr_list)) if corr_list else 0.0,
        z_prec=z_tp / max(1, z_pred),
        z_rec=z_tp / max(1, z_true_emp),
        z_pred=z_pred,
        a_prec=a_tp / max(1, a_pred),
        a_pred=a_pred,
    )

    payload = dict(
        variant=variant, scenario=scenario, steps=steps,
        score=dict(
            total_score=total_loss / steps, comfort_score=comfort_loss / steps,
            energy_score=energy_loss / steps, carbon_score=carbon_loss / steps,
        ),
        comfort=comfort_res, subsystems=subsystems, control=control, time_of_day=buckets,
        policy_mean_ms=float(np.mean(arr_ms)), policy_p95_ms=float(np.percentile(arr_ms, 95)),
        policy_max_ms=float(np.max(arr_ms)), v9_diag=v9d,
    )
    tmp = dest.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, indent=2))
    tmp.replace(dest)
    return fname


def main():
    from experiments import diag_v3_worker as diag
    diag.remote_setup()
    plan = json.loads(Path(sys.argv[1]).read_text())
    tasks = plan["tasks"]
    steps = int(plan["steps"])
    for sc in sorted({sc for _, sc in tasks if sc.startswith("ood_")}):
        diag.pair_directory(sc)
    workers = min(len(tasks), max(1, min(4, os.cpu_count() or 4)))
    with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        futs = {pool.submit(eval_one, v, sc, steps): (v, sc) for v, sc in tasks}
        for fut in as_completed(futs):
            fname = fut.result()
            d = json.loads((OUT_DIR / fname).read_text())
            print(f"DONE {d['variant']} {d['scenario']} tot={d['score']['total_score']:.6f} cm={d['score']['comfort_score']:.5f} ms={d['policy_mean_ms']:.1f}", flush=True)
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
(stage / 'out').mkdir(parents=True, exist_ok=True)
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
        raise RuntimeError(f"{session}: launch failed: {ack}")
    print(f"[{session}] {tag}: {ack.strip()}", flush=True)


def wait_bg_job(session: str, tag: str, remote_stage: str, timeout_s: int = 4500) -> str:
    from experiments.v8_colab_utils import cli, retry
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        names = set(retry(lambda: cli("ls", "-s", session, remote_stage)).splitlines())
        if f"exit_{tag}.code" in names:
            rc = retry(lambda: cli("exec", "-s", session, "--timeout", "25",
                                   code=f"from pathlib import Path; print(Path('{remote_stage}/exit_{tag}.code').read_text().strip())",
                                   timeout=50)).strip()
            log_txt = retry(lambda: cli("exec", "-s", session, "--timeout", "30",
                                        code=f"from pathlib import Path; print(Path('{remote_stage}/log_{tag}.txt').read_text()[-4500:])",
                                        timeout=55))
            if rc != "0":
                raise RuntimeError(f"{session} ({tag}) failed rc={rc}:\n{log_txt}")
            return log_txt
        time.sleep(10)
    raise TimeoutError(f"{session} ({tag}) timed out")


def bootstrap_and_stage_vm(session: str, zpath: Path) -> None:
    from experiments.v8_colab_utils import bootstrap_session, cli, retry
    retry(lambda: bootstrap_session(session, timeout=180))
    retry(lambda: cli("upload", "-s", session, zpath, "/content/v9_g16_bundle.zip"))
    setup = """
import zipfile
from pathlib import Path
p = Path('/content/work')
with zipfile.ZipFile('/content/v9_g16_bundle.zip') as z:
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
    from experiments.v9_synthesis import V9_VARIANTS

    mock_verify_policy(V9_VARIANTS[VARIANT])
    compile(REMOTE_WORKER, "worker.py", "exec")
    assert set(ORDERED_SCENARIOS) == set(GATE16_SCENARIOS)
    print(f"[local-mock] Verified {VARIANT} (0 simulator).", flush=True)

    stage_dir = ROOT / f"results/v9_gate16_{VARIANT.lower()}_14d"
    ep_dir = stage_dir / "episodes"
    ep_dir.mkdir(parents=True, exist_ok=True)

    prev = ROOT / "results/v8_gate16_v10_14d/episodes"
    for sc in GATE16_SCENARIOS:
        for base_v in ("V7_Baseline", "V8_Synthesis_v10"):
            src = prev / episode_fname(base_v, sc)
            dst = ep_dir / episode_fname(base_v, sc)
            if src.exists() and not dst.exists():
                dst.write_text(src.read_text())

    tasks = [(VARIANT, sc) for sc in ORDERED_SCENARIOS if not (ep_dir / episode_fname(VARIANT, sc)).exists()]
    print(f"[plan] Pending 14-day ({GATE16_STEPS}-step) Gate-16 tasks for {VARIANT}: {len(tasks)}", flush=True)

    if tasks:
        print("[before]", account(), flush=True)
        run_tag = uuid.uuid4().hex[:5]
        attempted, active = [], []
        remote_stage = "/content/work/v9_gate16_14d"
        t0 = time.monotonic()
        try:
            n_vms = min(3, max(1, (len(tasks) + 3) // 4))
            for i in range(n_vms):
                sname = f"sbv9g_{run_tag}_{i+1}"
                attempted.append(sname)
                print(cli("new", "-s", sname, "--high-mem", timeout=180), flush=True)
                active.append(sname)

            with tempfile.TemporaryDirectory() as tmp:
                zpath = Path(tmp) / "v9_g16_bundle.zip"
                with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as zf:
                    zf.write(ROOT / "policies/energy_balanced_v7.py", "policies/energy_balanced_v7.py")
                    zf.write(ROOT / "policies/energy_balanced_v8.py", "policies/energy_balanced_v8.py")
                    zf.write(ROOT / "experiments/diag_v3_worker.py", "experiments/diag_v3_worker.py")
                    zf.write(ROOT / "experiments/v9_pde_rom_observer.py", "experiments/v9_pde_rom_observer.py")
                    zf.write(ROOT / "experiments/v9_synthesis.py", "experiments/v9_synthesis.py")
                    zf.write(ROOT / "results/v3_diagnostic/ood10_spec.json", "results/v3_diagnostic/ood10_spec.json")
                    zf.writestr("v9_gate16_14d/worker.py", REMOTE_WORKER)

                with ThreadPoolExecutor(max_workers=len(active)) as pool:
                    for fut in as_completed([pool.submit(bootstrap_and_stage_vm, s, zpath) for s in active]):
                        fut.result()
            print(f"[stage-init] {len(active)} VMs staged in {time.monotonic()-t0:.1f}s", flush=True)

            t_run = time.monotonic()
            shards = [tasks[i :: len(active)] for i in range(len(active))]

            def _run_shard(sname: str, shard):
                if not shard:
                    return
                launch_bg_job(sname, {"tasks": shard, "steps": GATE16_STEPS}, "g16", remote_stage)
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
                        v7d = read_json(ep_dir / episode_fname("V7_Baseline", d["scenario"]))
                        b7 = float(v7d["score"]["total_score"])
                        n9 = float(d["score"]["total_score"])
                        vd = d["v9_diag"]
                        print(
                            f"[{sname}] {d['scenario']:29s} V7={b7:.5f}->{VARIANT}={n9:.5f} ({100*(n9/b7-1):+6.2f}%) "
                            f"cm={d['score']['comfort_score']:.5f} r={vd['aft_corr']:.3f} "
                            f"zP={vd['z_prec']:.3f}(rec={vd['z_rec']:.2f},n={vd['z_pred']}) "
                            f"aP={vd['a_prec']:.2f}({vd['a_pred']}) nf={vd['nf_night']}/{vd['nf_morn']} "
                            f"p95={d['policy_p95_ms']:.1f} rem={len(pending)}",
                            flush=True,
                        )
                    st_names = set(retry(lambda: cli("ls", "-s", sname, remote_stage)).splitlines())
                    if "exit_g16.code" in st_names:
                        wait_bg_job(sname, "g16", remote_stage, timeout_s=60)
                        out_names = set(retry(lambda: cli("ls", "-s", sname, f"{remote_stage}/out")).splitlines())
                        for fname in sorted(pending & {n for n in out_names if n.endswith(".json")}):
                            loc = ep_dir / fname
                            tmp_p = ep_dir / (fname + ".part")
                            retry(lambda f=fname, tp=tmp_p: cli("download", "-s", sname, f"{remote_stage}/out/{f}", tp))
                            tmp_p.replace(loc)
                            pending.remove(fname)
                        if pending:
                            raise RuntimeError(f"{sname}: missing after exit: {pending}")
                        break
                    time.sleep(10)

            with ThreadPoolExecutor(max_workers=len(active)) as pool:
                for fut in as_completed([pool.submit(_run_shard, s, sh) for s, sh in zip(active, shards)]):
                    fut.result()
            print(f"[done] Completed {len(tasks)} 14-day tasks in {time.monotonic()-t_run:.1f}s", flush=True)
        finally:
            for sname in attempted:
                try:
                    stop_session(sname)
                except Exception as exc:  # noqa: BLE001
                    print(f"[warn] stop {sname}: {exc}", flush=True)
            print("[after]", account(), flush=True)

    table = {}
    for v in ("V7_Baseline", "V8_Synthesis_v10", VARIANT):
        tr, od, cf, ec_tr, ec_od, ms_l, p95_l = [], [], [], [], [], [], []
        per_sc = {}
        for sc in GATE16_SCENARIOS:
            d = read_json(ep_dir / episode_fname(v, sc))
            s = d["score"]
            val = float(s["total_score"])
            cv = float(s["comfort_score"])
            ecv = float(s["energy_score"] + s["carbon_score"])
            per_sc[sc] = dict(tot=val, cm=cv, ec=ecv, v9=d.get("v9_diag", {}))
            if sc.startswith("ood_"):
                od.append(val); ec_od.append(ecv)
            else:
                tr.append(val); ec_tr.append(ecv)
            cf.append(cv)
            if isinstance(d.get("policy_mean_ms"), (int, float)):
                ms_l.append(float(d["policy_mean_ms"]))
            if isinstance(d.get("policy_p95_ms"), (int, float)):
                p95_l.append(float(d["policy_p95_ms"]))
        table[v] = dict(
            proxy_16=0.676 * fmean(tr) + 0.324 * fmean(od),
            ec_16=0.676 * fmean(ec_tr) + 0.324 * fmean(ec_od),
            train_9=fmean(tr), ood_7=fmean(od), comf=fmean(cf),
            mean_ms=fmean(ms_l) if ms_l else 0.0,
            p95_ms=fmean(p95_l) if p95_l else 0.0,
            per_scenario=per_sc,
        )

    b = table["V7_Baseline"]
    nv = table[VARIANT]
    tr_rel = 100.0 * (nv["train_9"] / b["train_9"] - 1.0)
    od_rel = 100.0 * (nv["ood_7"] / b["ood_7"] - 1.0)
    proj_40 = 0.676 * (0.0066091 * (1.0 + tr_rel / 100.0)) + 0.324 * (0.0153829 * (1.0 + od_rel / 100.0))
    proj_lb = 0.00948 * (proj_40 / 0.0094518)

    print(f"\n================ 16-SCENARIO 14-DAY GATE-16 SUMMARY ({VARIANT}) ================", flush=True)
    for v in ("V7_Baseline", "V8_Synthesis_v10", VARIANT):
        r = table[v]
        dp = 100.0 * (r["proxy_16"] / b["proxy_16"] - 1.0)
        dec = 100.0 * (r["ec_16"] / b["ec_16"] - 1.0)
        print(
            f"{v:18s} | proxy16={r['proxy_16']:.6f} ({dp:+6.2f}%) | ec=({dec:+6.2f}%) | "
            f"tr9={r['train_9']:.6f} ({100*(r['train_9']/b['train_9']-1):+5.2f}%) | "
            f"od7={r['ood_7']:.6f} ({100*(r['ood_7']/b['ood_7']-1):+5.2f}%) | "
            f"cm={r['comf']:.5f} | ms={r['mean_ms']:.1f}(p95={r['p95_ms']:.1f})",
            flush=True,
        )
    print(f"\nProjected 40-Ep Proxy: {proj_40:.6f} ({100*(proj_40/0.0094518-1):+.2f}% vs V7 0.009452) => Projected Kaggle LB: {proj_lb:.5f}", flush=True)

    wins_v7 = wins_v8 = 0
    print("\nPer-scenario 14-day breakdown:", flush=True)
    for sc in GATE16_SCENARIOS:
        b7 = b["per_scenario"][sc]["tot"]
        b8 = table["V8_Synthesis_v10"]["per_scenario"][sc]["tot"]
        n9 = nv["per_scenario"][sc]["tot"]
        cm9 = nv["per_scenario"][sc]["cm"]
        cm7 = b["per_scenario"][sc]["cm"]
        vd = nv["per_scenario"][sc]["v9"]
        wins_v7 += int(n9 < b7)
        wins_v8 += int(n9 < b8)
        print(
            f"  {sc:29s} | V7={b7:.5f} V8={b8:.5f} {VARIANT}={n9:.5f} ({100*(n9/b7-1):+6.2f}% vs V7) "
            f"cm:{cm7:.4f}->{cm9:.4f} r={vd.get('aft_corr',0):.3f} zP={vd.get('z_prec',0):.3f}({vd.get('z_rec',0):.2f}) "
            f"aP={vd.get('a_prec',0):.2f}({vd.get('a_pred',0)}) nf={vd.get('nf_night',0)}/{vd.get('nf_morn',0)}",
            flush=True,
        )
    print(f"Wins vs V7: {wins_v7}/16 | Wins vs V8: {wins_v8}/16", flush=True)

    table["projection"] = dict(
        gate16_rel_pct=100.0 * (nv["proxy_16"] / b["proxy_16"] - 1.0),
        ec16_rel_pct=100.0 * (nv["ec_16"] / b["ec_16"] - 1.0),
        train9_rel_pct=tr_rel, ood7_rel_pct=od_rel,
        projected_40ep_proxy=proj_40, projected_kaggle_lb=proj_lb,
        wins_v7=wins_v7, wins_v8=wins_v8,
    )
    (stage_dir / "summary.json").write_text(json.dumps(table, indent=2))
    print(f"Saved {stage_dir / 'summary.json'}", flush=True)


if __name__ == "__main__":
    main()
