"""10-Scenario Deep White-Box Trajectory & Plant X-Ray of `F4_nm` on Google Colab.

Runs strictly on Google Colab (2 `--high-mem` VMs x 5 workers = 10 concurrent tasks, ~12-15 min).
ZERO local simulation. Captures exact hourly, day-type, bang-bang prestart, sibling cold-OA steal,
unoccupied hot-OA injection, night-flush vs occupied-economizer, and worst-zone 06:00 telemetry.

Usage:
  /home/l/miniconda3/envs/smart-buildings/bin/python -u experiments/run_v16_deep_xray_colab.py \
      2>&1 | tee results/v16_deep_xray_run.log
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path
import sys
import tempfile
import time
import uuid
import zipfile

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.run_v9_ablation_colab import launch_bg_job
from experiments.run_v16_screen_colab import _safe_wait_bg_job
from experiments.v12_colab_helper import build_starter_kit_tar, robust_stage_vm

DEEP_XRAY_SCENARIOS: list[str] = [
    "eval_b4/fairbanks_1",
    "eval_b1/minneapolis_1",
    "eval_b0/fairbanks_3",
    "eval_b0/denver_1",
    "eval_b4/phoenix_5",
    "eval_b1/singapore_2",
    "eval_b4/denver_6",
    "eval_b3/atlanta_7",
    "eval_b1/atlanta_4",
    "eval_b5/minneapolis_7",
]

REMOTE_XRAY_WORKER = r'''
from __future__ import annotations
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
import importlib, json, math, multiprocessing, os, random, sys, time
from pathlib import Path
import numpy as np

for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[k] = "1"

WORK = Path("/content/work")
sys.path.insert(0, str(WORK))
STAGE = WORK / "v16_deep_xray"
OUT_DIR = STAGE / "out"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def run_one(scenario: str, steps: int) -> str:
    for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
        os.environ[k] = "1"
    from experiments import diag_v3_worker as diag
    from experiments import v16_benchmark_spec as bspec
    diag.remote_setup()
    from smart_buildings import evaluate as ev

    fname = f"F4_nm__{scenario.replace('/', '__')}.json"
    dest = OUT_DIR / fname
    if dest.exists():
        return fname

    folder = bspec.pair_directory_any(scenario)
    random.seed(0)
    np.random.seed(0)
    env = ev.load_hybrid_environment(folder / "config.gin")
    env.metrics_path = None
    env._occupancy_normalization_constant = 125.0
    spec = env.action_spec()
    meta = ev.create_building_meta_data(env, folder)

    mod = importlib.import_module("experiments.v16_phase4_breakthrough")
    pol_cls = getattr(mod, "V16F4CoolTouFlushNoMemPolicy")
    policy = ev.initialize_policy(pol_cls, meta, spec)

    obs, _ = env.reset()
    sim, fn = env.building.simulator, env.reward_function
    plant = diag.Plant(sim)

    # Hourly accumulators (24 bins)
    h_tot = np.zeros(24, dtype=np.float64)
    h_gas = np.zeros(24, dtype=np.float64)
    h_ch = np.zeros(24, dtype=np.float64)
    h_fan = np.zeros(24, dtype=np.float64)
    h_pm = np.zeros(24, dtype=np.float64)
    h_cm = np.zeros(24, dtype=np.float64)
    h_n = np.zeros(24, dtype=np.float64)
    h_ahu_tot = np.zeros(24, dtype=np.float64)
    h_ahu_on = np.zeros(24, dtype=np.float64)
    h_p210 = np.zeros(24, dtype=np.float64)
    h_p_sum = np.zeros(24, dtype=np.float64)
    h_rec_sum = np.zeros(24, dtype=np.float64)
    h_tin_sum = np.zeros(24, dtype=np.float64)
    h_tmin_sum = np.zeros(24, dtype=np.float64)
    h_tout_sum = np.zeros(24, dtype=np.float64)
    h_tw_sum = np.zeros(24, dtype=np.float64)
    h_dp_sum = np.zeros(24, dtype=np.float64)
    h_dp_on = np.zeros(24, dtype=np.float64)
    h_dp_sat19 = np.zeros(24, dtype=np.float64)

    # Per-calendar-day accumulators
    day_order: list[str] = []
    days: dict[str, dict] = {}
    zone_t06_occ: list[list[float]] = [[] for _ in range(policy.n_zones)]
    zone_room_names = [sim.hvac.get_zones_for_vav(zid)[0] for zid in policy.zone_ids]
    zone_max_flow = [float(sim.hvac.vavs[zid].max_air_flow_rate) for zid in policy.zone_ids]

    # Mechanism counters
    deep_pre_on_steps_22_02 = 0
    deep_pre_bounced_off_steps_22_02 = 0
    night_had_deep_pre = False
    prestart_sibling_oa_steal_kwh = 0.0
    unocc_hot_oa_inj_kwh = 0.0
    missed_occ_econ_ahu_steps = 0
    nf_bins = {
        k: [0, 0.0, 0.0, 0.0]  # [ahu_steps, fan_kwh, free_cool_kwh, dt_sum_k]
        for k in ("eve_19_24", "night_00_0245", "night_0245_0545", "occ_06_12", "occ_12_18")
    }

    total_loss = comfort_loss = energy_loss = carbon_loss = 0.0
    kw_h_per_w = float(sim.time_step_sec) / 3_600_000.0
    sqrt_200_2000 = math.sqrt(200.0 / 2000.0)

    for _ in range(steps):
        ts = sim.current_timestamp
        local = sim.hvac.schedule._localize_or_convert_timezone(ts)
        hr = int(local.hour)
        minute = hr * 60 + int(local.minute)
        dkey = local.strftime("%Y-%m-%d")
        if dkey not in days:
            day_order.append(dkey)
            days[dkey] = dict(
                weekday=int(local.weekday()),
                occ_sum=0.0,
                tot=0.0,
                cm=0.0,
                pre_00_06=0.0,
                night_19_24=0.0,
                t06_vec=None,
            )

        if minute == 1260:  # 21:00 reset night tracker
            night_had_deep_pre = False

        before = sim.building.get_zone_average_temps()
        t_vec = np.array([float(before[r]) for r in zone_room_names], dtype=np.float64)
        outside = float(sim._weather_controller.get_current_temp(ts))

        raw = policy.get_action(obs)
        val_act = ev.validate_action(raw, spec)

        # Deep prestart bang-bang tracker (22:00-01:55)
        if hr >= 22 or hr < 2:
            base_lo = getattr(policy, "_base_band_low", None)
            any_pre = bool(base_lo is not None and np.any(np.asarray(base_lo) > 210.0))
            if any_pre:
                deep_pre_on_steps_22_02 += 1
                night_had_deep_pre = True
            elif night_had_deep_pre and float(np.min(t_vec)) < 289.0:
                deep_pre_bounced_off_steps_22_02 += 1

        prev_gas = float(plant.sums["burner_reward_loss"])
        prev_ch = float(plant.sums["chiller_reward_loss"])
        prev_fan = float(plant.sums["blower_reward_loss"])
        prev_pm = float(plant.sums["pump_reward_loss"])

        plant.start()
        obs, reward, done, truncated, _ = env.step(val_act)
        info, rr = env.get_reward_info_and_response()
        c = -0.6 * float(rr.normalized_productivity_regret)
        en = 0.2 * float(rr.normalized_energy_cost)
        cb = 0.2 * float(rr.normalized_carbon_emission)
        tot = -float(reward)
        plant.record(fn, info, before, outside, en + cb)

        d_gas = float(plant.sums["burner_reward_loss"]) - prev_gas
        d_ch = float(plant.sums["chiller_reward_loss"]) - prev_ch
        d_fan = float(plant.sums["blower_reward_loss"]) - prev_fan
        d_pm = float(plant.sums["pump_reward_loss"]) - prev_pm

        total_loss += tot
        comfort_loss += c
        energy_loss += en
        carbon_loss += cb

        h_tot[hr] += tot
        h_gas[hr] += d_gas
        h_ch[hr] += d_ch
        h_fan[hr] += d_fan
        h_pm[hr] += d_pm
        h_cm[hr] += c
        h_n[hr] += 1.0
        h_tin_sum[hr] += float(np.mean(t_vec))
        h_tmin_sum[hr] += float(np.min(t_vec))
        h_tout_sum[hr] += outside

        hws = sim.hvac.hot_water_system
        h_tw_sum[hr] += float(hws.supply_water_temperature_sensor)
        if int(hws.run_command) == 1:
            dp_b = float(hws.differential_pressure_setpoint)
            h_dp_on[hr] += 1.0
            h_dp_sum[hr] += dp_b
            if dp_b >= 19.5:
                h_dp_sat19[hr] += 1.0

        day_rec = days[dkey]
        step_occ = float(sum(z.average_occupancy for z in info.zone_reward_infos.values()))
        day_rec["occ_sum"] += step_occ
        day_rec["tot"] += tot
        day_rec["cm"] += c
        if 0 <= minute < 360:
            day_rec["pre_00_06"] += tot
        elif 1140 <= minute < 1440:
            day_rec["night_19_24"] += tot
        if minute == 360 and day_rec["t06_vec"] is None:
            day_rec["t06_vec"] = t_vec.copy()

        # Per-AHU white-box inspection
        is_occ_mode = bool(policy.plan_mode)
        for ahu in sim.hvac.air_handler.ahus:
            h_ahu_tot[hr] += 1.0
            if int(ahu.run_command) != 1:
                continue
            h_ahu_on[hr] += 1.0
            p_pa = float(ahu.supply_air_static_pressure_sensor)
            rec = float(ahu.recirculation)
            h_p_sum[hr] += p_pa
            h_rec_sum[hr] += rec
            if p_pa > 210.0:
                h_p210[hr] += 1.0

            grp = plant.groups[ahu.device_id()]
            flows = [float(v.flow_rate_demand) for _, v, _, _ in grp]
            f_sum = sum(flows)
            if f_sum > 1e-9:
                t_ret = sum(fl * float(before[rn]) for fl, (_, _, rn, _) in zip(flows, grp)) / f_sum
            else:
                t_ret = float(np.mean([float(before[rn]) for _, _, rn, _ in grp]))
            t_sa = float(ahu.get_supply_air_temp(t_ret, outside))
            ch_w = abs(float(ahu.compute_cooling_electrical_energy_rate(t_ret, outside)))
            fan_w = float(ahu.compute_intake_fan_energy_rate() + ahu.compute_exhaust_fan_energy_rate())
            ahu_rh_w = sum(float(plant.coils[k]) for k, _, _, _ in grp)

            if not is_occ_mode:
                if p_pa > 210.0 and outside < t_ret - 3.5:
                    for fl, (vk, v, rn, _) in zip(flows, grp):
                        if float(plant.coils[vk]) <= 10.0:
                            f_min200 = float(v.max_air_flow_rate) * sqrt_200_2000 * float(v.min_damper_setting)
                            f_exc = max(0.0, fl - f_min200)
                            if f_exc > 0.0:
                                tz = min(float(before[rn]), 294.0)
                                prestart_sibling_oa_steal_kwh += f_exc * 1207.2 * max(tz - t_sa, 0.0) * kw_h_per_w
                if outside > t_ret + 0.5:
                    unocc_hot_oa_inj_kwh += float(ahu.ambient_flow_rate) * 1207.2 * (outside - t_ret) * kw_h_per_w

            # Night-flush / free-economizer breakdown
            if rec <= 0.55 and ch_w <= 10.0 and ahu_rh_w <= 10.0 and outside < t_ret:
                if 1140 <= minute < 1440:
                    nbk = "eve_19_24"
                elif 0 <= minute < 165:
                    nbk = "night_00_0245"
                elif 165 <= minute < 345:
                    nbk = "night_0245_0545"
                elif 360 <= minute < 720:
                    nbk = "occ_06_12"
                elif 720 <= minute < 1080:
                    nbk = "occ_12_18"
                else:
                    nbk = None
                if nbk is not None:
                    b = nf_bins[nbk]
                    b[0] += 1
                    b[1] += fan_w * kw_h_per_w
                    b[2] += float(ahu.ambient_flow_rate) * 1207.2 * max(t_ret - outside, 0.0) * kw_h_per_w
                    b[3] += (t_ret - outside)

            # Missed occupied economizer opportunities (06:00-16:30)
            if (
                is_occ_mode
                and 360 <= minute < 990
                and rec >= 0.65
                and ahu_rh_w <= 10.0
                and 284.0 <= outside <= t_ret - 1.5
                and t_ret >= 295.0
            ):
                missed_occ_econ_ahu_steps += 1

    # Classify days post-hoc cleanly
    day_types: dict[str, dict] = defaultdict(lambda: dict(
        n_days=0, tot_e5=0.0, cm_e5=0.0, pre_00_06_e5=0.0, night_19_24_e5=0.0,
        t06_min=[], t06_p10=[], t06_mean=[],
    ))
    prev_was_holiday = False
    for idx_d, dkey in enumerate(day_order):
        rec = days[dkey]
        wd = rec["weekday"]
        has_occ = rec["occ_sum"] > 0.5
        if idx_d == 0:
            dt = "day0"
        elif wd >= 5:
            dt = "weekend"
        elif not has_occ:
            dt = "holiday"
        elif wd == 0:
            dt = "monday_soak"
        elif prev_was_holiday:
            dt = "post_holiday_soak"
        else:
            dt = "normal_tue_fri"

        prev_was_holiday = (wd < 5) and (not has_occ)

        acc = day_types[dt]
        acc["n_days"] += 1
        acc["tot_e5"] += rec["tot"] / steps * 1e5
        acc["cm_e5"] += rec["cm"] / steps * 1e5
        acc["pre_00_06_e5"] += rec["pre_00_06"] / steps * 1e5
        acc["night_19_24_e5"] += rec["night_19_24"] / steps * 1e5
        if rec["t06_vec"] is not None:
            tv = rec["t06_vec"]
            acc["t06_min"].append(float(np.min(tv)))
            acc["t06_p10"].append(float(np.percentile(tv, 10)))
            acc["t06_mean"].append(float(np.mean(tv)))
            if has_occ and wd < 5:
                for zi in range(policy.n_zones):
                    zone_t06_occ[zi].append(float(tv[zi]))

    day_types_out = {}
    for dt, acc in day_types.items():
        day_types_out[dt] = dict(
            n_days=acc["n_days"],
            tot_e5=round(acc["tot_e5"], 2),
            cm_e5=round(acc["cm_e5"], 2),
            pre_00_06_e5=round(acc["pre_00_06_e5"], 2),
            night_19_24_e5=round(acc["night_19_24_e5"], 2),
            t06_min_k=round(float(np.mean(acc["t06_min"])), 2) if acc["t06_min"] else None,
            t06_p10_k=round(float(np.mean(acc["t06_p10"])), 2) if acc["t06_p10"] else None,
            t06_mean_k=round(float(np.mean(acc["t06_mean"])), 2) if acc["t06_mean"] else None,
        )

    worst_zones = []
    for zi in range(policy.n_zones):
        vals = zone_t06_occ[zi]
        if vals:
            worst_zones.append(dict(
                zone_id=policy.zone_ids[zi],
                area_m2=round(float(policy.zone_area[zi]), 1),
                max_flow=round(zone_max_flow[zi], 3),
                mean_t06_k=round(float(np.mean(vals)), 2),
                min_t06_k=round(float(np.min(vals)), 2),
            ))
    worst_zones.sort(key=lambda r: r["mean_t06_k"])

    hourly_out = {}
    for hr in range(24):
        nh = max(1.0, h_n[hr])
        at = max(1.0, h_ahu_tot[hr])
        ao = max(1.0, h_ahu_on[hr])
        do = max(1.0, h_dp_on[hr])
        hourly_out[str(hr)] = [
            round(h_tot[hr] / steps * 1e5, 2),
            round(h_gas[hr] / steps * 1e5, 2),
            round(h_ch[hr] / steps * 1e5, 2),
            round(h_fan[hr] / steps * 1e5, 2),
            round(h_pm[hr] / steps * 1e5, 2),
            round(h_cm[hr] / steps * 1e5, 2),
            round(h_ahu_on[hr] / at, 3),
            round(h_p210[hr] / ao, 3) if h_ahu_on[hr] > 0 else 0.0,
            round(h_p_sum[hr] / ao, 1) if h_ahu_on[hr] > 0 else 0.0,
            round(h_rec_sum[hr] / ao, 3) if h_ahu_on[hr] > 0 else 0.0,
            round(h_tin_sum[hr] / nh, 2),
            round(h_tmin_sum[hr] / nh, 2),
            round(h_tout_sum[hr] / nh, 2),
            round(h_tw_sum[hr] / nh, 1),
            round(h_dp_sum[hr] / do, 2) if h_dp_on[hr] > 0 else 0.0,
            round(h_dp_sat19[hr] / do, 3) if h_dp_on[hr] > 0 else 0.0,
        ]

    nf_out = {
        k: [
            int(v[0]),
            round(v[1], 2),
            round(v[2], 2),
            round(v[3] / max(1, v[0]), 2),
        ]
        for k, v in nf_bins.items()
    }

    subsystems, control = plant.result(steps)
    payload = dict(
        variant="F4_nm",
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
        v9_diag=policy.v9_diagnostics(),
        hourly_cols=[
            "tot_e5", "gas_e5", "ch_e5", "fan_e5", "pm_e5", "cm_e5",
            "ahu_on_frac", "p_gt_210_frac", "mean_p_pa", "mean_recirc",
            "mean_t_in_k", "min_t_in_k", "mean_t_out_k", "mean_water_k",
            "mean_dp_bar", "dp_sat19_frac",
        ],
        hourly_e5=hourly_out,
        day_types=day_types_out,
        mechanisms=dict(
            deep_pre_on_steps_22_02=int(deep_pre_on_steps_22_02),
            deep_pre_bounced_off_steps_22_02=int(deep_pre_bounced_off_steps_22_02),
            prestart_sibling_oa_steal_kwh=round(prestart_sibling_oa_steal_kwh, 1),
            unocc_hot_oa_inj_kwh=round(unocc_hot_oa_inj_kwh, 1),
            missed_occ_econ_ahu_steps=int(missed_occ_econ_ahu_steps),
            nf_breakdown=nf_out,
            worst_5_zones_0600=worst_zones[:5],
        ),
    )
    tmp = dest.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, indent=2))
    tmp.replace(dest)
    return fname


def main():
    from experiments import diag_v3_worker as diag
    from experiments import v16_benchmark_spec as bspec
    diag.remote_setup()
    plan = json.loads(Path(sys.argv[1]).read_text())
    scenarios = plan["scenarios"]
    steps = int(plan["steps"])
    for sc in scenarios:
        bspec.pair_directory_any(sc)
    max_w = int(plan.get("max_workers", 5))
    workers = min(len(scenarios), max(1, min(max_w, os.cpu_count() or 5)))
    with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        futs = {pool.submit(run_one, sc, steps): sc for sc in scenarios}
        errs = []
        for fut in as_completed(futs):
            sc_k = futs[fut]
            try:
                fname = fut.result()
            except Exception as exc:  # noqa: BLE001
                import traceback
                print(f"ERR  {sc_k:28s}: {exc}\n{traceback.format_exc()}", flush=True)
                errs.append((sc_k, str(exc)))
                continue
            d = json.loads((OUT_DIR / fname).read_text())
            m = d["mechanisms"]
            print(
                f"XRAY {sc_k:24s} tot={d['score']['total_score']*1e5:7.2f}e-5 "
                f"cm={d['score']['comfort_score']*1e5:6.2f} "
                f"bb={m['deep_pre_on_steps_22_02']}/{m['deep_pre_bounced_off_steps_22_02']} "
                f"preOA={m['prestart_sibling_oa_steal_kwh']:6.0f}kWh "
                f"hotOA={m['unocc_hot_oa_inj_kwh']:6.0f}kWh "
                f"missEc={m['missed_occ_econ_ahu_steps']}",
                flush=True,
            )
    if errs:
        raise RuntimeError(f"{len(errs)} tasks failed: {errs[:3]}")
    print("XRAY_SHARD_DONE", flush=True)


if __name__ == "__main__":
    main()
'''


def _bundle_zip(zpath: Path, worker_src: str) -> None:
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as zf:
        for p in ("policies/__init__.py", "policies/energy_balanced_v15.py"):
            fp = ROOT / p
            if fp.exists():
                zf.write(fp, p)
        for p in sorted((ROOT / "experiments").glob("v16_*.py")):
            zf.write(p, f"experiments/{p.name}")
        for name in ("__init__.py", "diag_v3_worker.py"):
            fp = ROOT / "experiments" / name
            if fp.exists():
                zf.write(fp, f"experiments/{name}")
        for rel, arc in (
            ("results/v3_diagnostic/ood10_spec.json", "results/v3_diagnostic/ood10_spec.json"),
            ("results/v3_diagnostic/ood10_spec.json", "ood10_spec.json"),
            ("results/v16_diagnostic/eval18_spec.json", "eval18_spec.json"),
            ("results/v16_diagnostic/eval18_spec.json", "results/v16_diagnostic/eval18_spec.json"),
        ):
            ep = ROOT / rel
            if ep.exists():
                zf.write(ep, arc)
        zf.writestr("v16_deep_xray/worker.py", worker_src)


def _summarize(out_dir: Path, ep_dir: Path, scenarios: list[str], steps: int) -> None:
    summary = {"variant": "F4_nm", "steps": steps, "scenarios": {}}
    print(f"\n=== Deep White-Box Trajectory X-Ray ({len(scenarios)} scenarios, {steps} steps) ===", flush=True)
    for sc in scenarios:
        fp = ep_dir / f"F4_nm__{sc.replace('/', '__')}.json"
        if not fp.exists():
            continue
        d = json.loads(fp.read_text())
        m = d["mechanisms"]
        summary["scenarios"][sc] = dict(
            tot_e5=round(d["score"]["total_score"] * 1e5, 2),
            cm_e5=round(d["score"]["comfort_score"] * 1e5, 2),
            gas_e5=round(d["subsystems"]["burner_reward_loss"] * 1e5, 2),
            ch_e5=round(d["subsystems"]["chiller_reward_loss"] * 1e5, 2),
            fan_e5=round(d["subsystems"]["blower_reward_loss"] * 1e5, 2),
            pm_e5=round(d["subsystems"]["pump_reward_loss"] * 1e5, 2),
            day_types=d["day_types"],
            mechanisms=m,
            hourly_e5=d["hourly_e5"],
        )
        nf = m["nf_breakdown"]
        print(
            f"  {sc:24s} | tot={d['score']['total_score']*1e5:7.2f} cm={d['score']['comfort_score']*1e5:6.2f} "
            f"| bb_22_02={m['deep_pre_on_steps_22_02']}/{m['deep_pre_bounced_off_steps_22_02']} "
            f"preOA={m['prestart_sibling_oa_steal_kwh']:7.1f}kWh hotOA={m['unocc_hot_oa_inj_kwh']:7.1f}kWh "
            f"missEc={m['missed_occ_econ_ahu_steps']:4d} | nf_eve={nf['eve_19_24'][0]}/{nf['eve_19_24'][1]:.0f}kWh "
            f"nf_n1={nf['night_00_0245'][0]}/{nf['night_00_0245'][1]:.0f}kWh "
            f"nf_n2={nf['night_0245_0545'][0]}/{nf['night_0245_0545'][1]:.0f}kWh "
            f"occ_ec={nf['occ_06_12'][0]}+{nf['occ_12_18'][0]}",
            flush=True,
        )
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"Saved -> {out_dir / 'summary.json'}", flush=True)


def main() -> None:
    from experiments.v8_colab_utils import account, cli, retry, stop_session

    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=5184)
    ap.add_argument("--vms", type=int, default=2)
    ap.add_argument("--max-workers", type=int, default=5)
    ap.add_argument("--scenarios", default="")
    args = ap.parse_args()

    compile(REMOTE_XRAY_WORKER, "v16_deep_xray_worker.py", "exec")
    out_dir = ROOT / "results/v16_deep_xray"
    ep_dir = out_dir / "episodes"
    out_dir.mkdir(parents=True, exist_ok=True)
    ep_dir.mkdir(parents=True, exist_ok=True)

    scenarios = [s.strip() for s in args.scenarios.split(",") if s.strip()] if args.scenarios.strip() else list(DEEP_XRAY_SCENARIOS)
    pending = [sc for sc in scenarios if not (ep_dir / f"F4_nm__{sc.replace('/', '__')}.json").exists()]
    print(f"[xray] steps={args.steps} pending={len(pending)}/{len(scenarios)}", flush=True)
    if not pending:
        _summarize(out_dir, ep_dir, scenarios, args.steps)
        return

    print("[before]", retry(account, attempts=8, delay=4.0), flush=True)
    run_tag = uuid.uuid4().hex[:5]
    remote_stage = "/content/work/v16_deep_xray"
    attempted, active = [], []
    t0 = time.monotonic()

    try:
        n_vms = min(max(1, args.vms), max(1, (len(pending) + 4) // 5))
        for i in range(n_vms):
            sname = f"sbv16x_{run_tag}_{i+1}"
            attempted.append(sname)
            print(retry(lambda sn=sname: cli("new", "-s", sn, "--high-mem", timeout=180), attempts=6, delay=6.0), flush=True)
            active.append(sname)
        time.sleep(8.0)

        with tempfile.TemporaryDirectory() as tmp:
            sk_tar = build_starter_kit_tar(Path(tmp) / "starter-kit.tar.gz")
            zpath = Path(tmp) / "v16_deep_xray_bundle.zip"
            _bundle_zip(zpath, REMOTE_XRAY_WORKER)
            print(f"[bundle] sk={sk_tar.stat().st_size/1024:.1f}KB code={zpath.stat().st_size/1024:.1f}KB", flush=True)

            with ThreadPoolExecutor(max_workers=len(active)) as pool:
                futs = [pool.submit(robust_stage_vm, sn, sk_tar, zpath, "/content/v16_deep_xray_bundle.zip") for sn in active]
                for f in as_completed(futs):
                    f.result()

            shards: list[list[str]] = [[] for _ in active]
            for idx, sc in enumerate(pending):
                shards[idx % len(active)].append(sc)

            for sn, shard in zip(active, shards):
                if shard:
                    print(f"[{sn}] launching {len(shard)} xray scenarios (steps={args.steps}, max_workers={args.max_workers})", flush=True)
                    launch_bg_job(sn, {"scenarios": shard, "steps": args.steps, "max_workers": args.max_workers}, "run", remote_stage)

            def _wait_and_fetch(sn: str, shard: list[str]) -> None:
                if not shard:
                    return
                log_txt = _safe_wait_bg_job(sn, "run", remote_stage, timeout_s=3600)
                print(f"[{sn}] completed {len(shard)} xray scenarios. Tail:\n{log_txt[-1200:]}", flush=True)
                zip_cmd = (
                    "import zipfile; from pathlib import Path; "
                    "out = Path('/content/work/v16_deep_xray/out'); "
                    "z = Path('/content/work/v16_deep_xray/out.zip'); "
                    "zf = zipfile.ZipFile(z, 'w', zipfile.ZIP_DEFLATED); "
                    "[zf.write(p, p.name) for p in sorted(out.glob('*.json'))]; "
                    "zf.close(); print('ZIP_OK', len(list(out.glob('*.json'))))"
                )
                retry(lambda: cli("exec", "-s", sn, "--timeout", "60", code=zip_cmd, timeout=90), attempts=8, delay=3.0)
                local_zip = Path(tmp) / f"xray_{sn}.zip"
                retry(lambda: cli("download", "-s", sn, "/content/work/v16_deep_xray/out.zip", local_zip, timeout=180), attempts=8, delay=3.0)
                with zipfile.ZipFile(local_zip) as zf:
                    zf.extractall(ep_dir)

            with ThreadPoolExecutor(max_workers=len(active)) as pool:
                futs = [pool.submit(_wait_and_fetch, sn, sh) for sn, sh in zip(active, shards)]
                for f in as_completed(futs):
                    f.result()

        print(f"\n[done] Deep X-Ray finished in {(time.monotonic()-t0)/60.0:.1f} min", flush=True)
        _summarize(out_dir, ep_dir, scenarios, args.steps)
    finally:
        for sn in attempted:
            try:
                retry(lambda s=sn: stop_session(s), attempts=8, delay=5.0)
                print(f"[cleanup] stopped {sn}", flush=True)
            except Exception as exc:  # noqa: BLE001
                print(f"[cleanup] warn stopping {sn}: {exc}", flush=True)
        try:
            print("[after]", retry(account, attempts=6, delay=4.0), flush=True)
        except Exception as exc:  # noqa: BLE001
            print(f"[after] warn: {exc}", flush=True)


if __name__ == "__main__":
    main()
