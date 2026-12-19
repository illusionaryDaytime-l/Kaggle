"""Colab Live-Simulator 3-Step Shooting Headroom & PDE-Dynamics Calibration Audit.

100% Colab execution / 0% local simulation. Always stops all Colab VMs in `finally:`.
Measures on 4 stratified disjoint `Train-30` scenarios (1,440 steps = 5 days):
  1. Exact PDE-vs-Surrogate 1-step error audit (`bias`, `MAE`, `RMSE`, `P90`, `std/pred_sigma`
     calibration ratio) separately for `run==0` (`off_prediction`) and `run==1` (`neural_prefit`).
  2. True live-simulator 3-step receding-horizon shooting oracle (`copy.deepcopy(env)`) comparing
     5 macro-templates (`T0` baseline `G1_nm`, `T1` `[ON, OFF, OFF]`, `T2` `[ON, ON, OFF]`,
     `T3` `[L1_pulse, OFF, OFF]`, `T4` `[low_P_shave x3]`) to measure exact real-simulator `e-5`
     headroom with zero surrogate bias.

Usage:
  /home/l/miniconda3/envs/smart-buildings/bin/python -u experiments/run_v16_sim_headroom_colab.py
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

from experiments.run_v9_ablation_colab import launch_bg_job
from experiments.run_v16_screen_colab import _bundle_zip, _safe_wait_bg_job
from experiments.v12_colab_helper import build_starter_kit_tar, robust_stage_vm

DEFAULT_SCENARIOS = [
    "building_train_1/fairbanks_1",
    "building_train_4/denver_2",
    "building_train_1/phoenix_5",
    "building_train_8/singapore_7",
]

REMOTE_HEADROOM_WORKER = r'''
from __future__ import annotations
from concurrent.futures import ProcessPoolExecutor, as_completed
import copy, json, math, multiprocessing, os, random, sys, time
from pathlib import Path
import numpy as np

for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[k] = "1"

WORK = Path("/content/work")
sys.path.insert(0, str(WORK))
STAGE = WORK / "v16_headroom"
OUT_DIR = STAGE / "out"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def _deepcopy_env(env_base):
    memo = {}
    sim = env_base.building.simulator
    slv = getattr(sim, "_solver", None)
    if slv is not None:
        fac = getattr(slv, "_factorization", None)
        if fac is not None:
            memo[id(fac)] = fac
    wc = getattr(sim, "_weather_controller", None)
    if wc is not None:
        memo[id(wc)] = wc
    return copy.deepcopy(env_base, memo)


def _zone_temps_ordered(sim, policy) -> np.ndarray:
    tmap = sim.building.get_zone_average_temps()
    out = np.empty(policy.n_zones, dtype=np.float64)
    for i, zid in enumerate(policy.zone_ids):
        rname = sim.hvac.get_zones_for_vav(zid)[0]
        out[i] = float(tmap[rname])
    return out


def _encode_ahu_off(raw_act: dict, policy, off_mask: np.ndarray) -> dict:
    """Turn selected AHUs (`off_mask[ai] == True`) OFF in a validated/raw action dict."""
    act = {
        "discrete_action": np.asarray(raw_act["discrete_action"], dtype=np.int64).copy(),
        "continuous_action": np.asarray(raw_act["continuous_action"], dtype=np.float32).copy(),
    }
    for ai in range(policy.num_ahus):
        if off_mask[ai] and ai < act["discrete_action"].size:
            act["discrete_action"][ai] = 0
    return act


def _encode_low_power_shave(raw_act: dict, policy, temps: np.ndarray) -> dict:
    """Force P -> 200 Pa (normalized -1.0) and shave reheat / nudge SAT warmer when inside [294.08, 296.92]."""
    act = {
        "discrete_action": np.asarray(raw_act["discrete_action"], dtype=np.int64).copy(),
        "continuous_action": np.asarray(raw_act["continuous_action"], dtype=np.float32).copy(),
    }
    c = act["continuous_action"]
    for ai, grp in enumerate(policy.groups):
        if not grp.size or ai >= act["discrete_action"].size or act["discrete_action"][ai] == 0:
            continue
        act_z = ~policy._v9_latched_mask[grp]
        if not np.any(act_z):
            continue
        ta = temps[grp[act_z]]
        if bool(np.all((ta >= 294.08) & (ta <= 296.92))):
            # Lower AHU static pressure index to 200 Pa (-1.0 normalized)
            if ai < len(policy.pressure_indices):
                c[policy.pressure_indices[ai]] = -1.0
            # Slightly raise cooling SAT (+0.75 K over 20 K span -> +0.075 norm) if cooling
            if ai < len(policy.temp_indices):
                t_idx = policy.temp_indices[ai]
                if c[t_idx] < 0.85:
                    c[t_idx] = min(1.0, float(c[t_idx]) + 0.075)
            # Gently shave reheat valve command by 10% in native [0,1] -> (-1..+1)
            for z in grp[act_z]:
                rh_i = int(policy.valve_indices[int(z)])
                if c[rh_i] > -0.98:
                    native = 0.5 * (float(c[rh_i]) + 1.0)
                    c[rh_i] = float(2.0 * (0.90 * native) - 1.0)
    return act


def _run_one_scenario(scenario: str, steps: int) -> str:
    for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
        os.environ[k] = "1"
    from experiments import diag_v3_worker as diag
    from experiments import v16_benchmark_spec as bspec
    diag.remote_setup()
    from smart_buildings import evaluate as ev
    from experiments.v16_phase4b_methods import V16G1OptimalEconFlushNoMemPolicy
    from experiments.v16_phase6b_headroom import V16L1DeadbandHysteresisDutyNoMemPolicy

    fname = f"headroom__{scenario.replace('/', '__')}.json"
    dest = OUT_DIR / fname

    folder = bspec.pair_directory_any(scenario)

    # ------------------------------------------------------------------
    # Part 1: G1_nm Baseline + PDE-vs-Surrogate Error Audit
    # ------------------------------------------------------------------
    random.seed(0); np.random.seed(0)
    env = ev.load_hybrid_environment(folder / "config.gin")
    env.metrics_path = None
    env._occupancy_normalization_constant = 125.0
    spec = env.action_spec()
    meta = ev.create_building_meta_data(env, folder)
    pol = ev.initialize_policy(V16G1OptimalEconFlushNoMemPolicy, meta, spec)

    obs, _ = env.reset()
    sim, fn = env.building.simulator, env.reward_function
    plant = diag.Plant(sim)

    tot_b = cm_b = en_b = cb_b = 0.0
    ahu_on_b = 0.0; occ_steps_b = 0
    off_errs, off_sigs = [], []
    on_errs, on_sigs = [], []
    off_all_drifts_true, off_all_drifts_pred = [], []

    for _ in range(steps):
        ts = sim.current_timestamp
        local = sim.hvac.schedule._localize_or_convert_timezone(ts)
        minute = local.hour * 60 + local.minute
        is_occ_wk = (360 <= minute < 1135) and (local.weekday() < 5)
        before_map = sim.building.get_zone_average_temps()
        t_before = _zone_temps_ordered(sim, pol)
        outside = float(sim._weather_controller.get_current_temp(ts))

        raw = pol.get_action(obs)
        val_act = ev.validate_action(raw, spec)

        # Capture surrogate predictions before stepping
        has_offp = (not pol._standby_all_off) and (getattr(pol, "off_prediction", None) is not None)
        off_p0 = pol.off_prediction[:, 0].copy() if has_offp else None
        off_s0 = np.clip(0.015 + 0.5 * pol.prefit_err + 1.5 * pol.off_std, 0.015, 0.25) if has_offp else None
        on_s0 = np.clip(0.015 + 0.5 * pol.prefit_err + 1.5 * pol.prefit_std, 0.015, 0.25)
        # Approximate linear ON prediction from policy.history[-1]
        last_h = pol.history[-1] if pol.history else None
        da = np.asarray(val_act["discrete_action"], dtype=int)

        plant.start()
        obs, reward, done, truncated, _ = env.step(val_act)
        info, rr = env.get_reward_info_and_response()
        c = -0.6 * float(rr.normalized_productivity_regret)
        en = 0.2 * float(rr.normalized_energy_cost)
        cb = 0.2 * float(rr.normalized_carbon_emission)
        tot = -float(reward)
        plant.record(fn, info, before_map, outside, en + cb)
        tot_b += tot; cm_b += c; en_b += en; cb_b += cb

        t_after = _zone_temps_ordered(sim, pol)
        if is_occ_wk:
            ahu_on_b += float(np.mean(da[: pol.num_ahus]))
            occ_steps_b += 1
            if pol.step_count >= 24 and has_offp and last_h is not None:
                z_run = da[pol.zone_ahu]
                # Compare OFF zones vs neural off_prediction
                m_off = (z_run == 0) & (~pol._v9_latched_mask)
                if np.any(m_off):
                    err_o = t_after[m_off] - (t_before[m_off] + off_p0[m_off])
                    off_errs.extend(err_o.tolist())
                    off_sigs.extend(off_s0[m_off].tolist())
                    off_all_drifts_true.extend((t_after[m_off] - t_before[m_off]).tolist())
                    off_all_drifts_pred.extend(off_p0[m_off].tolist())
                # Compare ON zones vs analytical linear prediction (and next-step neural_prefit)
                m_on = (z_run == 1) & (~pol._v9_latched_mask)
                if np.any(m_on):
                    g_a = last_h["conductance"][m_on]
                    sa_a = last_h["supply"][m_on]
                    q_a = last_h["reheat"][m_on]
                    gn = np.maximum(pol.theta[m_on, 5], 1e-6) * 0.001
                    pred_on = (t_before[m_on] + off_p0[m_on] + gn * (g_a * sa_a + q_a)) / (1.0 + gn * g_a)
                    err_n = t_after[m_on] - pred_on
                    on_errs.extend(err_n.tolist())
                    on_sigs.extend(on_s0[m_on].tolist())

    sub_b, _ = plant.result(steps)

    def _err_stats(errs: list[float], sigs: list[float]) -> dict:
        if not errs:
            return dict(n=0)
        e = np.asarray(errs, dtype=np.float64)
        s = np.asarray(sigs, dtype=np.float64)
        ae = np.abs(e)
        return dict(
            n=int(e.size),
            bias=round(float(np.mean(e)), 5),
            mae=round(float(np.mean(ae)), 5),
            rmse=round(float(np.sqrt(np.mean(e * e))), 5),
            p90_abs=round(float(np.quantile(ae, 0.90)), 5),
            mean_pred_sig=round(float(np.mean(s)), 5),
            std_over_pred_sig=round(float(np.std(e) / max(float(np.mean(s)), 1e-9)), 3),
        )

    # ------------------------------------------------------------------
    # Part 2: Live-Simulator 3-Step Shooting Oracle (`copy.deepcopy(env)`)
    # ------------------------------------------------------------------
    random.seed(0); np.random.seed(0)
    env_o = ev.load_hybrid_environment(folder / "config.gin")
    env_o.metrics_path = None
    env_o._occupancy_normalization_constant = 125.0
    spec_o = env_o.action_spec()
    meta_o = ev.create_building_meta_data(env_o, folder)
    pol_o = ev.initialize_policy(V16G1OptimalEconFlushNoMemPolicy, meta_o, spec_o)
    pol_l1 = ev.initialize_policy(V16L1DeadbandHysteresisDutyNoMemPolicy, meta_o, spec_o)

    obs_o, _ = env_o.reset()
    sim_o, fn_o = env_o.building.simulator, env_o.reward_function
    plant_o = diag.Plant(sim_o)

    # Probe deepcopy speed once to pick stride (3 for fast buildings, 6 for giant buildings)
    t_dc0 = time.perf_counter()
    _ = _deepcopy_env(env_o)
    dc_ms = (time.perf_counter() - t_dc0) * 1000.0
    stride = 3 if dc_ms < 45.0 else 6

    tot_o = cm_o = en_o = cb_o = 0.0
    ahu_on_o = 0.0; occ_steps_o = 0
    tpl_wins = {"T0": 0, "T1": 0, "T2": 0, "T3": 0, "T4": 0, "T5": 0}
    shoot_evals = 0
    step_i = 0

    def _step_real(cur_obs, raw_action):
        nonlocal tot_o, cm_o, en_o, cb_o, ahu_on_o, occ_steps_o
        ts_c = sim_o.current_timestamp
        loc_c = sim_o.hvac.schedule._localize_or_convert_timezone(ts_c)
        min_c = loc_c.hour * 60 + loc_c.minute
        bmap = sim_o.building.get_zone_average_temps()
        out_c = float(sim_o._weather_controller.get_current_temp(ts_c))
        plant_o.start()
        va = ev.validate_action(raw_action, spec_o)
        nobs, rew, _, _, _ = env_o.step(va)
        inf, rr_c = env_o.get_reward_info_and_response()
        c_c = -0.6 * float(rr_c.normalized_productivity_regret)
        e_c = 0.2 * float(rr_c.normalized_energy_cost)
        cb_c = 0.2 * float(rr_c.normalized_carbon_emission)
        t_c = -float(rew)
        plant_o.record(fn_o, inf, bmap, out_c, e_c + cb_c)
        tot_o += t_c; cm_o += c_c; en_o += e_c; cb_o += cb_c
        if 360 <= min_c < 1135 and loc_c.weekday() < 5:
            ahu_on_o += float(np.mean(np.asarray(va["discrete_action"], dtype=float)[: pol_o.num_ahus]))
            occ_steps_o += 1
        return nobs

    def _eval_template(env_base, pol_base, obs_base, tpl_name: str, off_mask: np.ndarray, l1_act0: dict | None):
        ec = _deepcopy_env(env_base)
        pc = copy.deepcopy(pol_base)
        if tpl_name == "T5":
            pc.V9_TIGHT_STEADY_MARGIN = True
        oc = obs_base.copy()
        sc = ec.building.simulator
        loss_sum = 0.0
        acts = []
        for k in range(3):
            t_cur = _zone_temps_ordered(sc, pc)
            if k == 0 and tpl_name == "T3" and l1_act0 is not None:
                _ = pc.get_action(oc)
                ra = l1_act0
            else:
                ra = pc.get_action(oc)
            if tpl_name == "T1" and k >= 1:
                ra = _encode_ahu_off(ra, pc, off_mask)
            elif tpl_name == "T2" and k == 2:
                ra = _encode_ahu_off(ra, pc, off_mask)
            elif tpl_name == "T3" and k >= 1:
                ra = _encode_ahu_off(ra, pc, off_mask)
            elif tpl_name == "T4":
                ra = _encode_low_power_shave(ra, pc, t_cur)
            va = ev.validate_action(ra, spec_o)
            acts.append(ra)
            oc, rw, _, _, _ = ec.step(va)
            loss_sum += -float(rw)
        t_end = _zone_temps_ordered(sc, pc)
        act_z = ~pc._v9_latched_mask
        max_out = float(np.max(np.maximum(np.maximum(294.0 - t_end[act_z], t_end[act_z] - 297.0), 0.0))) if np.any(act_z) else 0.0
        return loss_sum, max_out, acts

    while step_i < steps:
        ts_c = sim_o.current_timestamp
        loc_c = sim_o.hvac.schedule._localize_or_convert_timezone(ts_c)
        min_c = loc_c.hour * 60 + loc_c.minute
        can_shoot = (
            (step_i % stride == 0)
            and (step_i + 3 <= steps)
            and (390 <= min_c < 1110)
            and (loc_c.weekday() < 5)
            and (pol_o.step_count >= 24)
            and (not pol_o._standby_all_off)
        )
        if not can_shoot:
            raw_o = pol_o.get_action(obs_o)
            _ = pol_l1.get_action(obs_o)
            obs_o = _step_real(obs_o, raw_o)
            step_i += 1
            continue

        # Identify AHUs currently inside [294.05, 296.95] eligible for OFF-coast templates
        t_now = _zone_temps_ordered(sim_o, pol_o)
        off_mask = np.zeros(pol_o.num_ahus, dtype=bool)
        for ai, grp in enumerate(pol_o.groups):
            if not grp.size or pol_o._v9_ahu_off[ai]:
                continue
            az = ~pol_o._v9_latched_mask[grp]
            if np.any(az) and bool(np.all((t_now[grp[az]] >= 294.05) & (t_now[grp[az]] <= 296.95))):
                off_mask[ai] = True

        # Generate L1 step-0 pulse candidate from shadow L1 policy
        l1_shadow = copy.deepcopy(pol_l1)
        l1_act0 = l1_shadow.get_action(obs_o)

        l0, m0, acts0 = _eval_template(env_o, pol_o, obs_o, "T0", off_mask, None)
        best_name, best_loss, best_acts = "T0", l0, acts0
        cand_list = ["T4", "T5"]
        if np.any(off_mask):
            cand_list = ["T1", "T2", "T3", "T4", "T5"]
        for tname in cand_list:
            lt, mt, at = _eval_template(env_o, pol_o, obs_o, tname, off_mask, l1_act0)
            # Terminal comfort guard: do not exit [293.98, 297.02] more than T0
            if mt <= max(0.02, m0 + 0.005) and lt < best_loss - 1e-7:
                best_name, best_loss, best_acts = tname, lt, at

        tpl_wins[best_name] += 1
        shoot_evals += 1
        for k in range(3):
            _ = pol_o.get_action(obs_o)
            _ = pol_l1.get_action(obs_o)
            obs_o = _step_real(obs_o, best_acts[k])
            step_i += 1

    sub_o, _ = plant_o.result(steps)
    base_tot = tot_b / steps
    orac_tot = tot_o / steps

    payload = dict(
        scenario=scenario,
        steps=steps,
        deepcopy_ms=round(dc_ms, 1),
        stride=stride,
        shoot_evals=shoot_evals,
        tpl_wins=tpl_wins,
        baseline=dict(
            total_score=base_tot,
            comfort_score=cm_b / steps,
            gas=sub_b["burner_reward_loss"],
            chiller=sub_b["chiller_reward_loss"],
            fan=sub_b["blower_reward_loss"],
            pump=sub_b["pump_reward_loss"],
            ahu_on_occ_frac=round(ahu_on_b / max(1, occ_steps_b), 4),
        ),
        oracle=dict(
            total_score=orac_tot,
            comfort_score=cm_o / steps,
            gas=sub_o["burner_reward_loss"],
            chiller=sub_o["chiller_reward_loss"],
            fan=sub_o["blower_reward_loss"],
            pump=sub_o["pump_reward_loss"],
            ahu_on_occ_frac=round(ahu_on_o / max(1, occ_steps_o), 4),
        ),
        delta_e5=dict(
            total=round((orac_tot - base_tot) * 1e5, 2),
            rel_pct=round((orac_tot - base_tot) / max(base_tot, 1e-12) * 100.0, 3),
            gas=round((sub_o["burner_reward_loss"] - sub_b["burner_reward_loss"]) * 1e5, 2),
            chiller=round((sub_o["chiller_reward_loss"] - sub_b["chiller_reward_loss"]) * 1e5, 2),
            fan=round((sub_o["blower_reward_loss"] - sub_b["blower_reward_loss"]) * 1e5, 2),
            comfort=round(((cm_o - cm_b) / steps) * 1e5, 2),
        ),
        pde_audit=dict(
            off_step=_err_stats(off_errs, off_sigs),
            on_step=_err_stats(on_errs, on_sigs),
            off_drift_mean_true=round(float(np.mean(off_all_drifts_true)), 5) if off_all_drifts_true else None,
            off_drift_mean_pred=round(float(np.mean(off_all_drifts_pred)), 5) if off_all_drifts_pred else None,
        ),
    )
    dest.write_text(json.dumps(payload, indent=2) + "\n")
    print(
        f"[DONE] {scenario:28s} | base={base_tot:.6f} orac={orac_tot:.6f} "
        f"({payload['delta_e5']['total']:+.2f}e-5, {payload['delta_e5']['rel_pct']:+.2f}%) "
        f"| on={payload['baseline']['ahu_on_occ_frac']:.3f}->{payload['oracle']['ahu_on_occ_frac']:.3f} "
        f"| wins={tpl_wins}",
        flush=True,
    )
    return fname


def main():
    cfg_path = Path(sys.argv[1]) if len(sys.argv) > 1 else (STAGE / "plan_run.json")
    cfg = json.loads(cfg_path.read_text())
    scenarios = cfg["scenarios"]
    steps = int(cfg["steps"])
    max_workers = int(cfg.get("max_workers", 4))
    ctx = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(max_workers=min(max_workers, len(scenarios)), mp_context=ctx) as ex:
        futs = {ex.submit(_run_one_scenario, sc, steps): sc for sc in scenarios}
        for f in as_completed(futs):
            f.result()
    print("ALL_HEADROOM_DONE", flush=True)


if __name__ == "__main__":
    main()
'''


def main() -> None:
    from experiments.v8_colab_utils import account, cli, retry, stop_session

    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=1440)
    ap.add_argument("--vms", type=int, default=2)
    ap.add_argument("--scenarios", default=",".join(DEFAULT_SCENARIOS))
    args = ap.parse_args()

    scenarios = [s.strip() for s in args.scenarios.split(",") if s.strip()]
    compile(REMOTE_HEADROOM_WORKER, "v16_headroom_worker.py", "exec")

    out_dir = ROOT / "results/v16_sim_headroom"
    out_dir.mkdir(parents=True, exist_ok=True)

    print("[before]", retry(account, attempts=8, delay=4.0), flush=True)
    run_tag = uuid.uuid4().hex[:5]
    remote_stage = "/content/work/v16_headroom"
    attempted, active = [], []
    t0 = time.monotonic()

    try:
        n_vms = min(max(1, args.vms), len(scenarios))
        for i in range(n_vms):
            sname = f"sbv16h_{run_tag}_{i+1}"
            attempted.append(sname)
            print(retry(lambda sn=sname: cli("new", "-s", sn, "--high-mem", timeout=180), attempts=6, delay=6.0), flush=True)
            active.append(sname)
        time.sleep(8.0)

        with tempfile.TemporaryDirectory() as tmp:
            sk_tar = build_starter_kit_tar(Path(tmp) / "starter-kit.tar.gz")
            zpath = Path(tmp) / "v16_headroom_bundle.zip"
            # Reuse _bundle_zip layout but write worker under v16_headroom/worker.py
            _bundle_zip(zpath, REMOTE_HEADROOM_WORKER)
            with zipfile.ZipFile(zpath, "a", zipfile.ZIP_DEFLATED) as zf:
                zf.writestr("v16_headroom/worker.py", REMOTE_HEADROOM_WORKER)

            with ThreadPoolExecutor(max_workers=len(active)) as pool:
                futs = [pool.submit(robust_stage_vm, sn, sk_tar, zpath, "/content/v16_headroom_bundle.zip") for sn in active]
                for f in as_completed(futs):
                    f.result()

            shards: list[list[str]] = [[] for _ in active]
            for idx, sc in enumerate(scenarios):
                shards[idx % len(active)].append(sc)

            for sn, sh in zip(active, shards):
                if sh:
                    print(f"[{sn}] launching headroom audit on {sh} (steps={args.steps})", flush=True)
                    launch_bg_job(sn, {"scenarios": sh, "steps": args.steps, "max_workers": len(sh)}, "run", remote_stage)

            def _wait_fetch(sn: str, sh: list[str]) -> None:
                if not sh:
                    return
                log_txt = _safe_wait_bg_job(sn, "run", remote_stage, timeout_s=3600)
                print(f"[{sn}] completed. Tail:\n{log_txt[-1500:]}", flush=True)
                zip_cmd = (
                    "import zipfile; from pathlib import Path; "
                    "out = Path('/content/work/v16_headroom/out'); "
                    "z = Path('/content/work/v16_headroom/out.zip'); "
                    "zf = zipfile.ZipFile(z, 'w', zipfile.ZIP_DEFLATED); "
                    "[zf.write(p, p.name) for p in sorted(out.glob('*.json'))]; "
                    "zf.close(); print('ZIP_OK', len(list(out.glob('*.json'))))"
                )
                retry(lambda: cli("exec", "-s", sn, "--timeout", "60", code=zip_cmd, timeout=90), attempts=8, delay=3.0)
                local_zip = Path(tmp) / f"headroom_{sn}.zip"
                retry(lambda: cli("download", "-s", sn, "/content/work/v16_headroom/out.zip", local_zip, timeout=180), attempts=8, delay=3.0)
                with zipfile.ZipFile(local_zip) as zf:
                    zf.extractall(out_dir)

            with ThreadPoolExecutor(max_workers=len(active)) as pool:
                futs = [pool.submit(_wait_fetch, sn, sh) for sn, sh in zip(active, shards)]
                for f in as_completed(futs):
                    f.result()

        rows = {}
        for sc in scenarios:
            p = out_dir / f"headroom__{sc.replace('/', '__')}.json"
            if p.exists():
                rows[sc] = json.loads(p.read_text())

        mean_base = fmean(r["baseline"]["total_score"] for r in rows.values())
        mean_orac = fmean(r["oracle"]["total_score"] for r in rows.values())
        summary = dict(
            steps=args.steps,
            scenarios=scenarios,
            mean_baseline=mean_base,
            mean_oracle=mean_orac,
            mean_delta_e5=round((mean_orac - mean_base) * 1e5, 2),
            mean_rel_pct=round((mean_orac - mean_base) / max(mean_base, 1e-12) * 100.0, 3),
            per_scenario=rows,
        )
        (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        print(
            f"\n=== Live-Simulator Headroom Audit ({args.steps} steps, {len(rows)} scs, {(time.monotonic()-t0)/60.0:.1f} min) ===\n"
            f"Mean G1_nm={mean_base:.6f} -> 3-step Shooting Oracle={mean_orac:.6f} "
            f"({summary['mean_delta_e5']:+.2f}e-5, {summary['mean_rel_pct']:+.2f}%)",
            flush=True,
        )
        for sc, r in rows.items():
            print(
                f"  {sc:28s}: {r['delta_e5']['total']:+7.2f}e-5 ({r['delta_e5']['rel_pct']:+5.2f}%) "
                f"dGas={r['delta_e5']['gas']:+.2f} dCh={r['delta_e5']['chiller']:+.2f} "
                f"dFan={r['delta_e5']['fan']:+.2f} dCm={r['delta_e5']['comfort']:+.2f} "
                f"| on={r['baseline']['ahu_on_occ_frac']:.3f}->{r['oracle']['ahu_on_occ_frac']:.3f} "
                f"| wins={r['tpl_wins']} | audit_on={r['pde_audit']['on_step']} audit_off={r['pde_audit']['off_step']}",
                flush=True,
            )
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
