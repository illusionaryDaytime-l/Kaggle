"""Phase-1 V9 (v2) Physics Ceiling & Lever Probe on Google Colab (0 local simulation).

Runs 8 fast high-weight scenarios (53.8% of total 40-ep Kaggle weighted proxy, across all 5 climates,
Train + OOD, including 93%-vent `ood_b1/fairbanks_3`) x 8 variants for 7 full days (2,016 steps)
across 3 parallel Colab `--high-mem` VMs (`workers = 6`).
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

PROBE_STEPS = 2016  # 7 full days (Sun + Mon holiday/recovery + Tue-Fri + Sat)

PROBE_SCENARIOS = [
    ("ood_b4/fairbanks_1",           0.324 / 10),   # 13.8% proxy, Arctic giant, minP=0.55, Mon hol!
    ("ood_b0/minneapolis_1",         0.324 / 10),   # 10.4% proxy, cold giant, minP=0.52, Mon recov!
    ("building_train_1/fairbanks_1", 0.676 / 30),   # 10.0% proxy, Arctic giant, minP=0.81, Mon hol!
    ("ood_b0/phoenix_5",             0.324 / 10),   #  7.4% proxy, desert cooling, minP=0.39
    ("ood_b4/singapore_5",           0.324 / 10),   #  3.9% proxy, humid cooling, minP=0.95
    ("ood_b2/denver_1",              0.324 / 10),   #  3.6% proxy, mild winter, 64% vent, Mon hol!
    ("ood_b2/atlanta_4",             0.324 / 10),   #  2.9% proxy, warm cooling + cool night, Mon hol!
    ("ood_b1/fairbanks_3",           0.324 / 10),   #  1.8% proxy, 93% vent sanity check!
]

VARIANTS = [
    "V7_Ref",
    "P1_OptPulse_1x",
    "P2_OptPulse_Multi",
    "P3_Kappa1",
    "P4_Pulse_Kappa1",
    "P5_NightFlush_Soon",
    "P6_Oracle_Occ_Hol",
    "P7_Oracle_All",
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

STAGE = WORK / "v9_physics_ceiling_v2"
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
    from experiments.v9_probe_policies import PROBE_VARIANTS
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

    cls = PROBE_VARIANTS[variant]
    policy = ev.initialize_policy(cls, meta, spec)
    is_oracle = bool(getattr(policy, "USE_ORACLE_OCC", False) or getattr(policy, "USE_ORACLE_HOLIDAY", False))

    obs, _ = env.reset()
    sim, fn = env.building.simulator, env.reward_function
    plant = diag.Plant(sim)
    comfort = diag.Comfort(sim.hvac.schedule.comfort_temp_window)

    total_loss = comfort_loss = energy_loss = carbon_loss = 0.0
    step_ms = []
    holiday_cache: dict = {}

    for _ in range(steps):
        ts = sim.current_timestamp
        local = sim.hvac.schedule._localize_or_convert_timezone(ts)
        minute = local.hour * 60 + local.minute
        before = sim.building.get_zone_average_temps()
        outside = sim._weather_controller.get_current_temp(ts)

        if is_oracle:
            occ_next = get_true_zone_occ(sim, policy)
            day_key = local.date()
            if day_key not in holiday_cache:
                noon_local = local.replace(hour=12, minute=0, second=0, microsecond=0)
                holiday_cache[day_key] = not bool(sim.hvac.is_comfort_mode(noon_local))
            policy.set_oracle_step(occ_next=occ_next, is_holiday=holiday_cache[day_key])

        t0 = time.perf_counter()
        raw = policy.get_action(obs)
        step_ms.append((time.perf_counter() - t0) * 1000.0)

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
    _, buckets, _, _, _ = comfort.result(steps)
    arr_ms = np.asarray(step_ms, dtype=float)
    probe_diag = policy.probe_diagnostics() if hasattr(policy, "probe_diagnostics") else {}

    payload = dict(
        variant=variant,
        scenario=scenario,
        steps=steps,
        score=dict(
            total_score=total_loss / steps,
            comfort_score=comfort_loss / steps,
            energy_score=energy_loss / steps,
            carbon_score=carbon_loss / steps,
        ),
        subsystems=subsystems,
        control=control,
        time_of_day=buckets,
        probe_diagnostics=probe_diag,
        policy_mean_ms=float(np.mean(arr_ms)),
        policy_p95_ms=float(np.percentile(arr_ms, 95)),
    )
    tmp = dest.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, indent=2))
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

    workers = min(len(tasks), max(1, min(6, os.cpu_count() or 4)))
    print(f"Starting {len(tasks)} tasks ({steps} steps) with workers={workers}", flush=True)
    with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        futs = {pool.submit(eval_one, v, sc, steps): (v, sc) for v, sc in tasks}
        for fut in as_completed(futs):
            v, sc = futs[fut]
            fname = fut.result()
            d = json.loads((OUT_DIR / fname).read_text())
            print(
                f"DONE {v} {sc} tot={d['score']['total_score']:.6f} "
                f"cm={d['score']['comfort_score']:.5f} "
                f"on={d['control']['ahu_on_frac_occupied']:.3f} ms={d['policy_mean_ms']:.1f}",
                flush=True,
            )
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


def wait_bg_job(session: str, tag: str, remote_stage: str, timeout_s: int = 3600) -> str:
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
    retry(lambda: cli("upload", "-s", session, zpath, "/content/v9_probe_v2.zip"))
    setup = """
import zipfile
from pathlib import Path
p = Path('/content/work')
with zipfile.ZipFile('/content/v9_probe_v2.zip') as z:
    z.extractall(p)
spec = p / 'ood10_spec.json'
if not spec.exists():
    spec.symlink_to(p / 'results/v3_diagnostic/ood10_spec.json')
print('STAGED_OK')
"""
    ack = retry(lambda: cli("exec", "-s", session, "--timeout", "40", code=setup, timeout=65))
    if "STAGED_OK" not in ack:
        raise RuntimeError(f"{session}: stage failed: {ack}")


def assert_hooks_active() -> None:
    """Assert P3_Kappa1._candidate_objectives actually executes (0 simulator)."""
    import math as _m
    import numpy as _np
    from experiments.v9_probe_policies import P3_Kappa1
    meta = {
        "n_continuous_action": 9, "n_discrete_action": 2,
        "observation_field_names": [
            "hod_sin_000", "hod_cos_000", "dow_sin_000", "dow_cos_000",
            "comfort_mode_now", "comfort_mode_soon", "num_occupants",
            "ahu_1_outside_air_temperature_sensor", "hws_supply_water_temperature_sensor",
            "VAV_1_zone_air_temperature_sensor", "VAV_2_zone_air_temperature_sensor",
            "VAV_1_supply_air_flowrate_setpoint", "VAV_2_supply_air_flowrate_setpoint",
        ],
        "temp_indices": [0], "pressure_indices": [1, 4], "recirculation_indices": [2], "water_indices": [3],
        "zone_action_indices": {
            "VAV_1": {"supply_air_damper_percentage_command": 5, "reheat_valve_percentage_command": 7},
            "VAV_2": {"supply_air_damper_percentage_command": 6, "reheat_valve_percentage_command": 8},
        },
        "ahu_zone_assignments": {"ahu_1": ["room_1", "room_2"]},
        "comfort_temp_window": (294.0, 297.0), "eco_temp_window": (289.0, 298.0),
        "morning_start_hour": 6, "evening_start_hour": 19,
    }
    p3 = P3_Kappa1(meta)
    obs = _np.array([_m.sin(12*_m.pi/12), _m.cos(12*_m.pi/12), 0.0, 1.0, 1.0, 1.0, 4.0, 260.0, 345.0, 293.0, 295.0, 2.0, 2.0], dtype=_np.float32)
    p3.get_action(obs)
    assert p3._diag_kappa_obj_calls > 0, "P3_Kappa1._candidate_objectives was NOT called!"


def main():
    from experiments.v8_colab_utils import account, cli, mock_verify_policy, read_json, retry, stop_session
    from experiments.v9_probe_policies import PROBE_VARIANTS

    for _, vcls in PROBE_VARIANTS.items():
        mock_verify_policy(vcls)
    assert_hooks_active()
    print(f"[local-mock] Verified all {len(PROBE_VARIANTS)} variants + hook assertion PASSED (0 simulator).", flush=True)

    stage_dir = ROOT / "results/v9_physics_ceiling_v2"
    ep_dir = stage_dir / "episodes"
    ep_dir.mkdir(parents=True, exist_ok=True)

    eval_tasks = []
    for sc, _ in PROBE_SCENARIOS:
        for v in VARIANTS:
            if not (ep_dir / episode_fname(v, sc)).exists():
                eval_tasks.append((v, sc))

    print(f"[plan] Pending 7-day ({PROBE_STEPS}-step) probe tasks: {len(eval_tasks)} / {len(PROBE_SCENARIOS)*len(VARIANTS)}", flush=True)

    if eval_tasks:
        print("[before]", account(), flush=True)
        run_tag = uuid.uuid4().hex[:5]
        attempted, active = [], []
        remote_stage = "/content/work/v9_physics_ceiling_v2"
        t0 = time.monotonic()

        try:
            n_vms = min(3, max(1, (len(eval_tasks) + 7) // 8))
            for i in range(n_vms):
                sname = f"sbv9v2_{run_tag}_{i+1}"
                attempted.append(sname)
                print(cli("new", "-s", sname, "--high-mem", timeout=180), flush=True)
                active.append(sname)

            with tempfile.TemporaryDirectory() as tmp:
                zpath = Path(tmp) / "v9_probe_v2.zip"
                with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as zf:
                    zf.write(ROOT / "policies/energy_balanced_v7.py", "policies/energy_balanced_v7.py")
                    zf.write(ROOT / "experiments/diag_v3_worker.py", "experiments/diag_v3_worker.py")
                    zf.write(ROOT / "experiments/v9_probe_policies.py", "experiments/v9_probe_policies.py")
                    zf.write(ROOT / "results/v3_diagnostic/ood10_spec.json", "results/v3_diagnostic/ood10_spec.json")
                    zf.writestr("v9_physics_ceiling_v2/worker.py", REMOTE_WORKER)

                with ThreadPoolExecutor(max_workers=len(active)) as pool:
                    futs = [pool.submit(bootstrap_and_stage_vm, s, zpath) for s in active]
                    for fut in as_completed(futs):
                        fut.result()
            print(f"[stage-init] {len(active)} VMs staged in {time.monotonic()-t0:.1f}s", flush=True)

            t_run = time.monotonic()
            shards = [eval_tasks[i :: len(active)] for i in range(len(active))]

            def _run_shard(sname: str, shard: list[tuple[str, str]]):
                if not shard:
                    return
                launch_bg_job(sname, {"eval_tasks": shard, "eval_steps": PROBE_STEPS}, "probe", remote_stage)
                pending = {episode_fname(v, sc) for v, sc in shard}
                deadline = time.monotonic() + 3600
                while time.monotonic() < deadline:
                    out_names = set(retry(lambda: cli("ls", "-s", sname, f"{remote_stage}/out")).splitlines())
                    for fname in sorted(pending & {n for n in out_names if n.endswith(".json")}):
                        loc = ep_dir / fname
                        tmp_p = ep_dir / (fname + ".part")
                        retry(lambda f=fname, tp=tmp_p: cli("download", "-s", sname, f"{remote_stage}/out/{f}", tp))
                        d = read_json(tmp_p)
                        tmp_p.replace(loc)
                        pending.remove(fname)
                        pd_d = d.get("probe_diagnostics", {})
                        print(
                            f"[{sname}] {d['variant']:18s} {d['scenario']:28s} "
                            f"tot={d['score']['total_score']:.6f} cm={d['score']['comfort_score']:.5f} "
                            f"on={d['control']['ahu_on_frac_occupied']:.3f} "
                            f"pOff={pd_d.get('pulse_off',0):4d} pH={pd_d.get('pulse_on_heat',0):4d} "
                            f"pC={pd_d.get('pulse_on_cool',0):4d} sac={pd_d.get('kappa_off_sac',0):3d} "
                            f"nf={pd_d.get('night_flush',0):3d} rem={len(pending)}",
                            flush=True,
                        )
                    st_names = set(retry(lambda: cli("ls", "-s", sname, remote_stage)).splitlines())
                    if "exit_probe.code" in st_names:
                        wait_bg_job(sname, "probe", remote_stage, timeout_s=60)
                        out_names = set(retry(lambda: cli("ls", "-s", sname, f"{remote_stage}/out")).splitlines())
                        for fname in sorted(pending & {n for n in out_names if n.endswith(".json")}):
                            loc = ep_dir / fname
                            tmp_p = ep_dir / (fname + ".part")
                            retry(lambda f=fname, tp=tmp_p: cli("download", "-s", sname, f"{remote_stage}/out/{f}", tp))
                            tmp_p.replace(loc)
                            pending.remove(fname)
                        if pending:
                            raise RuntimeError(f"{sname}: missing outputs after exit: {pending}")
                        break
                    time.sleep(8)

            with ThreadPoolExecutor(max_workers=len(active)) as pool:
                futs = [pool.submit(_run_shard, s, sh) for s, sh in zip(active, shards)]
                for fut in as_completed(futs):
                    fut.result()
            print(f"[done] Completed {len(eval_tasks)} tasks in {time.monotonic()-t_run:.1f}s", flush=True)

        finally:
            for sname in attempted:
                try:
                    stop_session(sname)
                except Exception as exc:  # noqa: BLE001
                    print(f"[warn] stop {sname}: {exc}", flush=True)
            print("[after]", account(), flush=True)

    weights = {sc: w for sc, w in PROBE_SCENARIOS}
    w_sum = sum(weights.values())
    summary = {}
    for v in VARIANTS:
        wt_tot = wt_cm = wt_en = wt_cb = 0.0
        gas_sum = chill_sum = fan_sum = vh_sum = vc_sum = 0.0
        on_list, ms_list = [], []
        per_sc = {}
        for sc, w in PROBE_SCENARIOS:
            d = read_json(ep_dir / episode_fname(v, sc))
            sc_obj = d["score"]
            sub = d["subsystems"]
            ctl = d["control"]
            wt_tot += (w / w_sum) * sc_obj["total_score"]
            wt_cm += (w / w_sum) * sc_obj["comfort_score"]
            wt_en += (w / w_sum) * sc_obj["energy_score"]
            wt_cb += (w / w_sum) * sc_obj["carbon_score"]
            gas_sum += sub["burner_gas_kwh"]
            chill_sum += sub["chiller_elec_kwh"]
            fan_sum += sub["blower_elec_kwh"]
            vh_sum += sub["ventilation_heat_loss_kwh"]
            vc_sum += sub["ventilation_cool_load_kwh"]
            on_list.append(ctl["ahu_on_frac_occupied"])
            ms_list.append(d["policy_mean_ms"])
            per_sc[sc] = dict(
                tot=sc_obj["total_score"],
                cm=sc_obj["comfort_score"],
                ec=sc_obj["energy_score"] + sc_obj["carbon_score"],
                gas=sub["burner_gas_kwh"],
                vh=sub["ventilation_heat_loss_kwh"],
                ch=sub["chiller_elec_kwh"],
                vc=sub["ventilation_cool_load_kwh"],
                fan=sub["blower_elec_kwh"],
                on_occ=ctl["ahu_on_frac_occupied"],
                min_p=ctl["ahu_min_pressure_frac"],
                wk=d["time_of_day"].get("weekend_or_holiday", {}).get("total_loss", 0.0),
                probe=d.get("probe_diagnostics", {}),
            )
        summary[v] = dict(
            wt_tot=wt_tot, wt_cm=wt_cm, wt_en=wt_en, wt_cb=wt_cb,
            gas_kwh=gas_sum, vent_h_kwh=vh_sum, chill_kwh=chill_sum, vent_c_kwh=vc_sum,
            fan_kwh=fan_sum, mean_on_occ=fmean(on_list), mean_ms=fmean(ms_list),
            per_scenario=per_sc,
        )

    b = summary["V7_Ref"]["wt_tot"]
    print("\n================ PHASE-1 V9 (v2) PHYSICS CEILING (8 SCENARIOS x 7 DAYS) ================", flush=True)
    for v in VARIANTS:
        r = summary[v]
        dp = 100.0 * (r["wt_tot"] - b) / b
        print(
            f"{v:20s} | wt={r['wt_tot']:.6f} ({dp:+6.2f}%) | cm={r['wt_cm']:.5f} | "
            f"ec={r['wt_en']+r['wt_cb']:.6f} | on={r['mean_on_occ']:.3f} | "
            f"gas={r['gas_kwh']:7.0f} vh={r['vent_h_kwh']:7.0f} ch={r['chill_kwh']:6.0f} fan={r['fan_kwh']:5.0f} | "
            f"ms={r['mean_ms']:.1f}",
            flush=True,
        )

    print("\nPer-scenario % delta vs V7_Ref:", flush=True)
    hdr = f"{'scenario':29s} | {'V7':8s} | " + " | ".join(f"{v[:9]:>9s}" for v in VARIANTS[1:])
    print(hdr, flush=True)
    for sc, _ in PROBE_SCENARIOS:
        bv = summary["V7_Ref"]["per_scenario"][sc]["tot"]
        cols = [f"{100*(summary[v]['per_scenario'][sc]['tot']-bv)/bv:+8.2f}%" for v in VARIANTS[1:]]
        print(f"{sc:29s} | {bv:.6f} | " + " | ".join(cols), flush=True)

    print("\nPer-scenario occupied AHU ON fraction:", flush=True)
    print(hdr.replace("V7      ", "V7_on   "), flush=True)
    for sc, _ in PROBE_SCENARIOS:
        bv = summary["V7_Ref"]["per_scenario"][sc]["on_occ"]
        cols = [f"{summary[v]['per_scenario'][sc]['on_occ']:9.3f}" for v in VARIANTS[1:]]
        print(f"{sc:29s} | {bv:8.3f} | " + " | ".join(cols), flush=True)

    (stage_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"\nSaved summary to {stage_dir / 'summary.json'}", flush=True)


if __name__ == "__main__":
    main()
