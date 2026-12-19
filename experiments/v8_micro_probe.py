"""Fast Colab microscopic physics probe on V7 (zero local simulation).

Runs 8 diverse scenarios (Train + OOD) for 2,016 steps (7 full days including
weekend + Monday recovery) in parallel on 1 Colab high-mem CPU VM, recording
exact microscopic waste mechanisms in V7, then shuts down the VM cleanly.
"""
from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
import time
import uuid
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from experiments.v8_colab_utils import account, bootstrap_session, cli, retry, stop_session

PANEL = [
    "building_train_1/fairbanks_1",
    "building_train_2/fairbanks_2",
    "building_train_2/denver_8",
    "building_train_1/phoenix_5",
    "building_train_4/singapore_3",
    "ood_b0/minneapolis_1",
    "ood_b0/phoenix_5",
    "ood_b1/fairbanks_3",
]

REMOTE_WORKER_CODE = r'''
from __future__ import annotations
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
import json, math, multiprocessing, os, random, sys, time
from pathlib import Path

for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[k] = "1"

ROOT = Path("/content/work")
sys.path.insert(0, str(ROOT))
import numpy as np
from experiments import diag_v3_worker as diag
from policies.energy_balanced_v7 import ThermalStorageNeuralMpcPolicy

diag.remote_setup()

def probe_one(key: str, steps: int = 2016) -> dict:
    from smart_buildings import evaluate as ev
    if key.startswith("ood_"):
        folder = diag.pair_directory(key)
    else:
        folder = diag.TRAIN / key

    random.seed(0)
    np.random.seed(0)
    env = ev.load_hybrid_environment(folder / "config.gin")
    env.metrics_path = None
    env._occupancy_normalization_constant = 125.0
    spec = env.action_spec()
    meta = ev.create_building_meta_data(env, folder)
    policy = ev.initialize_policy(ThermalStorageNeuralMpcPolicy, meta, spec)
    obs, _ = env.reset()
    sim = env.building.simulator
    hvac = sim.hvac
    ahus = hvac.air_handler.ahus

    st = defaultdict(float)
    sat_cool_morn = []
    sat_cool_aft = []
    p_active_list = []

    # Pre-build VAV lookup per zone index
    zone_vavs = []
    for zi in range(policy.n_zones):
        vid = policy.zone_ids[zi]
        vav = hvac.vavs.get(vid) or hvac.vavs.get(vid.replace("VAV_", "room_"))
        if vav is None:
            num = vid.split("_")[-1]
            for kv, vobj in hvac.vavs.items():
                if kv.split("_")[-1] == num:
                    vav = vobj
                    break
        zone_vavs.append(vav)

    for step_idx in range(steps):
        ts = sim.current_timestamp
        local = hvac.schedule._localize_or_convert_timezone(ts)
        hour = local.hour + local.minute / 60.0
        dow = local.weekday()
        before = sim.building.get_zone_average_temps()
        t_arr_before = np.array([before[f"room_{z.split('_')[-1]}"] for z in policy.zone_ids])
        outside = sim._weather_controller.get_current_temp(ts)

        raw = policy.get_action(obs)
        obs, reward, done, truncated, _ = env.step(ev.validate_action(raw, spec))
        info, rr = env.get_reward_info_and_response()
        c_loss = -0.6 * rr.normalized_productivity_regret
        e_loss = 0.2 * rr.normalized_energy_cost
        cb_loss = 0.2 * rr.normalized_carbon_emission
        ec_loss = e_loss + cb_loss

        st["total_loss"] += -float(reward)
        st["comfort_loss"] += c_loss
        st["ec_loss"] += ec_loss

        occ_now = rr.total_occupancy > 0
        is_wkd = dow < 5

        if not is_wkd:
            st["loss_weekend"] += -float(reward)
        elif not occ_now:
            if hour < 2.0 or hour >= 19.0:
                st["loss_night_idle"] += -float(reward)
            elif hour < 5.0:
                st["loss_prestart_02_05"] += -float(reward)
            else:
                st["loss_prestart_05_06"] += -float(reward)
        else:
            if hour < 7.0:
                st["loss_occ_06_07"] += -float(reward)
                st["comf_occ_06_07"] += c_loss
            elif hour < 12.0:
                st["loss_occ_07_12"] += -float(reward)
                st["comf_occ_07_12"] += c_loss
            elif hour < 17.5:
                st["loss_occ_12_1730"] += -float(reward)
                st["comf_occ_12_1730"] += c_loss
            else:
                st["loss_occ_1730_19"] += -float(reward)
                st["comf_occ_1730_19"] += c_loss

        if is_wkd and not occ_now and 2.0 <= hour < 6.0:
            st["prestart_steps"] += 1
            st["prestart_ec_loss"] += ec_loss
            for ai, ahu in enumerate(ahus):
                grp = policy.groups[ai]
                tz = t_arr_before[grp]
                if int(raw["discrete_action"][ai]) == 1:
                    st["prestart_ahu_on"] += 1
                    if np.all((tz >= 293.8) & (tz <= 297.2)):
                        st["prestart_ahu_on_already_inband"] += 1
                    if hour >= 5.0 and np.all((tz >= 292.5) & (tz <= 298.0)):
                        st["prestart_05_mild_ahu_on"] += 1

        if occ_now:
            st["occ_steps"] += 1
            if hour >= 17.5:
                st["late_eod_ec_loss"] += ec_loss
                st["late_eod_comf_loss"] += c_loss

            t_water = float(hvac.hot_water_system.supply_water_temperature_sensor)
            if "min_occ_twater" not in st or t_water < st["min_occ_twater"]:
                st["min_occ_twater"] = t_water
            for ai, ahu in enumerate(ahus):
                grp = policy.groups[ai]
                tz = t_arr_before[grp]
                st["occ_ahu_steps"] += 1
                run_on = int(raw["discrete_action"][ai]) == 1
                if not run_on:
                    continue
                st["occ_ahu_on"] += 1
                p_pa = float(ahu.supply_air_static_pressure_setpoint)
                rec = float(ahu.recirculation)
                sp_k = float(ahu.supply_air_temperature_setpoint)
                p_active_list.append(p_pa)

                damps = np.array([float(zone_vavs[zi].damper_setting) for zi in grp])
                flows = np.array([float(zone_vavs[zi].flow_rate_demand) for zi in grp])
                g_arr = flows * 1207.2
                g_sum = float(np.sum(g_arr))
                t_ret = float(np.sum(g_arr * tz) / max(g_sum, 1e-9))
                t_mix = rec * t_ret + (1.0 - rec) * outside
                t_sa_true = min(t_mix, sp_k)
                q_rhs = np.array([float(zone_vavs[zi].compute_reheat_energy_rate(t_sa_true, t_water)) for zi in grp])
                q_rh_sum = float(np.sum(q_rhs))
                chiller_th = g_sum * max(t_mix - t_sa_true, 0.0)

                min_damp_all = bool(np.max(damps) <= 0.115 and p_pa <= 205.0)
                if min_damp_all:
                    st["occ_ahu_all_mindamp"] += 1

                if q_rh_sum > 50.0 and chiller_th <= 10.0:
                    st["heat_ahu_steps"] += 1
                    q_vent = (1.0 - rec) * g_sum * max(t_ret - outside, 0.0)
                    q_net = q_rh_sum - q_vent
                    max_q_net_at_cur_flow = float(np.sum(g_arr * np.maximum(308.15 - tz, 0.0)))
                    util = max(0.0, q_net) / max(max_q_net_at_cur_flow, 1.0)
                    st["heat_util_sum"] += util
                    st["heat_qvent_total_kwh"] += q_vent * (300.0 / 3.6e6)
                    st["heat_qrh_total_kwh"] += q_rh_sum * (300.0 / 3.6e6)
                    if min_damp_all:
                        st["heat_mindamp_steps"] += 1
                        st["heat_mindamp_util_sum"] += util
                        st["heat_mindamp_qvent_kwh"] += q_vent * (300.0 / 3.6e6)
                        st["heat_mindamp_qrh_kwh"] += q_rh_sum * (300.0 / 3.6e6)
                    if p_pa <= 205.0 and util <= 0.45:
                        st["heat_lowutil_steps"] += 1
                        st["heat_lowutil_qvent_kwh"] += q_vent * (300.0 / 3.6e6)
                        st["heat_lowutil_qrh_kwh"] += q_rh_sum * (300.0 / 3.6e6)
                    if rec < 0.69:
                        st["heat_with_econ_open_steps"] += 1
                        st["heat_with_econ_qrh_kwh"] += q_rh_sum * (300.0 / 3.6e6)
                    if np.max(tz) >= 296.3 and np.min(tz) <= 294.3:
                        st["heat_mixed_core_perim_steps"] += 1

                if chiller_th > 50.0:
                    st["cool_ahu_steps"] += 1
                    if q_rh_sum > 50.0:
                        st["simult_cool_reheat_steps"] += 1
                        st["simult_reheat_kwh"] += q_rh_sum * (300.0 / 3.6e6)
                    if hour < 12.0:
                        sat_cool_morn.append(sp_k)
                    else:
                        sat_cool_aft.append(sp_k)
                        if sp_k > 286.0 and np.max(damps) > 0.12:
                            st["cool_aft_raised_sat_mixed_damp"] += 1
                            q_cool_zones = np.maximum(g_arr * (tz - t_sa_true), 0.0)
                            g_at_285 = np.maximum(
                                q_cool_zones / np.maximum(tz - 285.0, 1.0),
                                0.10 * policy.step_meta["max_flow"][grp] * math.sqrt(200.0 / 2000.0) * 1207.2,
                            )
                            dg = max(0.0, g_sum - float(np.sum(g_at_285)))
                            st["cool_aft_excess_vent_th_kwh"] += 0.30 * dg * max(outside - t_ret, 0.0) * (300.0 / 3.6e6)
                    if p_pa > 250.0:
                        st["cool_high_p_steps"] += 1

    return dict(
        scenario=key,
        steps=steps,
        mean_score=st["total_loss"] / steps,
        comfort_score=st["comfort_loss"] / steps,
        ec_score=st["ec_loss"] / steps,
        stats=dict(st),
        sat_cool_morn_mean=float(np.mean(sat_cool_morn)) if sat_cool_morn else None,
        sat_cool_aft_mean=float(np.mean(sat_cool_aft)) if sat_cool_aft else None,
        p_p50=float(np.median(p_active_list)) if p_active_list else 0.0,
        p_p90=float(np.percentile(p_active_list, 90)) if p_active_list else 0.0,
        zone_area_min_max=[float(np.min(policy.zone_area)), float(np.max(policy.zone_area))],
    )

if __name__ == "__main__":
    # Pre-generate any OOD scenarios sequentially first to avoid lock contention across processes
    panel = json.loads(Path("/content/work/v8_probe/panel.json").read_text())
    for k in panel:
        if k.startswith("ood_"):
            diag.pair_directory(k)
    out = []
    with ProcessPoolExecutor(max_workers=min(len(panel), os.cpu_count() or 4),
                             mp_context=multiprocessing.get_context("spawn")) as pool:
        futs = {pool.submit(probe_one, k, 2016): k for k in panel}
        for fut in as_completed(futs):
            res = fut.result()
            out.append(res)
            print("DONE", res["scenario"], f"score={res['mean_score']:.6f}", flush=True)
    out.sort(key=lambda r: r["scenario"])
    Path("/content/work/v8_probe/probe_results.json").write_text(json.dumps(out, indent=2))
    print("ALL_PROBE_DONE", flush=True)
'''


def main():
    before = account()
    print("[before]", before, flush=True)
    session = "sbv8p_" + uuid.uuid4().hex[:6]
    out_dir = ROOT / "results/v8_probe"
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()
    try:
        print(cli("new", "-s", session, "--high-mem", timeout=180), flush=True)
        retry(lambda: bootstrap_session(session))
        with tempfile.TemporaryDirectory() as tmp:
            zpath = Path(tmp) / "probe.zip"
            with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as zf:
                zf.write(ROOT / "policies/energy_balanced_v7.py", "policies/energy_balanced_v7.py")
                zf.write(ROOT / "experiments/diag_v3_worker.py", "experiments/diag_v3_worker.py")
                zf.write(ROOT / "results/v3_diagnostic/ood10_spec.json", "results/v3_diagnostic/ood10_spec.json")
                zf.writestr("v8_probe/worker.py", REMOTE_WORKER_CODE)
                zf.writestr("v8_probe/panel.json", json.dumps(PANEL))
            retry(lambda: cli("upload", "-s", session, zpath, "/content/probe.zip"))

        launch_code = """
import os, subprocess, sys, zipfile
from pathlib import Path
p = Path('/content/work')
with zipfile.ZipFile('/content/probe.zip') as z:
    z.extractall(p)
spec = p / 'ood10_spec.json'
if not spec.exists():
    spec.symlink_to(p / 'results/v3_diagnostic/ood10_spec.json')
stage = p / 'v8_probe'
cmd = f"{sys.executable} -Bu /content/work/v8_probe/worker.py; echo $? > /content/work/v8_probe/exit.tmp && mv /content/work/v8_probe/exit.tmp /content/work/v8_probe/exit.code"
with (stage / 'worker.log').open('w') as log:
    proc = subprocess.Popen(['bash', '-c', cmd], cwd=p, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
(stage / 'worker.pid').write_text(str(proc.pid))
print('LAUNCHED', proc.pid)
"""
        print(retry(lambda: cli("exec", "-s", session, "--timeout", "40", code=launch_code, timeout=65)), flush=True)
        deadline = time.monotonic() + 1800
        seen_lines = 0
        while time.monotonic() < deadline:
            names = set(retry(lambda: cli("ls", "-s", session, "/content/work/v8_probe")).splitlines())
            log_txt = retry(lambda: cli("exec", "-s", session, "--timeout", "30",
                                        code="from pathlib import Path; p=Path('/content/work/v8_probe/worker.log'); print(p.read_text() if p.exists() else '')",
                                        timeout=55))
            lines = [ln for ln in log_txt.splitlines() if ln.strip()]
            if len(lines) > seen_lines:
                for ln in lines[seen_lines:]:
                    print("[remote]", ln, flush=True)
                seen_lines = len(lines)
            if "exit.code" in names:
                rc_txt = retry(lambda: cli("exec", "-s", session, "--timeout", "20",
                                           code="from pathlib import Path; print(Path('/content/work/v8_probe/exit.code').read_text().strip())",
                                           timeout=45))
                if rc_txt.strip() != "0":
                    raise RuntimeError(f"Remote probe failed with rc={rc_txt}:\n{log_txt}")
                break
            time.sleep(10)
        else:
            raise TimeoutError("Probe timed out after 1800s")
        local_json = out_dir / "probe_results.json"
        retry(lambda: cli("download", "-s", session, "/content/work/v8_probe/probe_results.json", local_json))
        print(f"Saved probe results to {local_json} in {time.monotonic()-t0:.1f}s", flush=True)
    finally:
        try:
            stop_session(session)
        except Exception as e:  # noqa: BLE001
            print("Stop retry:", e, flush=True)
        after = account()
        print("[after]", after, flush=True)


if __name__ == "__main__":
    main()
