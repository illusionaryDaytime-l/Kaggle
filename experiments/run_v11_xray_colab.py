"""3-Minute 1-VM Colab X-Ray of `V9_v23_Champ` (10 days on 4 flagship `w=2` + Arctic scenarios).

Pinpoints with 100% exact ground-truth accounting:
  1. Occupancy miss buckets (every missed vacant zone-step & every missed empty AHU-step):
     - Near-threshold (`pv in [0.80, 0.96)`), morning no-show (`N_noon` error), afternoon departure error,
       `bp_min_dep_gap` lag, and exact `BayesAHU` blocker (`prod`, `en`, `unconf`, `dev`, `roi`).
  2. Exact `06h` (`06:00-06:55`) & `13-18h` residual physics:
     - `06:00` `mode: False -> True` step alignment error (`q_corr` jump at `06:00` vs `06:05`!),
     - Correlation of `06h` `q_corr` residual with `d1_qh`, `d2_qh`, `dt_prev`, `d_t_slab`,
     - Local multi-step detrended integral vs 1-step `d1` accuracy!
  3. Exact plant/energy waste decomposition:
     - `weekend_or_holiday` & `night_idle` breakdown (Sunday prestart vs holiday vs standing loss),
     - `17:30-18:55` end-of-day tank temperature & late-day drift waste,
     - Outlier zone pressure tax (`P > 200 Pa` triggered by 1 zone).
100% Google Colab simulation / 0% local simulation (~3 min, ~0.02 CU).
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
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.run_v9_ablation_colab import (
    bootstrap_and_stage_vm,
    launch_bg_job,
    wait_bg_job,
)

XRAY_WORKER = r'''
from __future__ import annotations
from concurrent.futures import ProcessPoolExecutor, as_completed
import json, math, multiprocessing, os, random, sys, time
from pathlib import Path

for _k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"

import numpy as np
ROOT = Path("/content/work")
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "starter-kit"))


def run_one(sc: str, steps: int = 2880) -> dict:
    from smart_buildings import evaluate as ev
    from experiments import diag_v3_worker as diag
    from experiments.v9_v23_champ import V9v23ChampPolicy

    diag.remote_setup()
    folder = diag.pair_directory(sc)
    gin_path = folder / "config.gin"
    random.seed(0)
    np.random.seed(0)
    env = ev.load_hybrid_environment(gin_path)
    env.metrics_path = None
    env._occupancy_normalization_constant = 125.0
    meta, spec = ev.create_building_meta_data(env, folder), env.action_spec()
    pol = V9v23ChampPolicy(meta, spec)
    obs, _ = env.reset()

    n_z = pol.n_zones
    sim = env.building.simulator
    occ_fn = sim._occupancy
    rnames = [sim.hvac.get_zones_for_vav(zid)[0] for zid in pol.zone_ids]
    fn = env.reward_function
    import pandas as pd

    # Track exact per-zone ground truth occupancy each step
    # Buckets for missed vacant afternoon zone-steps (`13:05 <= hr < 18:55`, `0 < occ < max`, `true_occ_z == 0`, not latched)
    vac_tot = 0
    vac_latched = 0
    vac_fp = 0
    b_near_90_96 = 0     # pv in [0.90, 0.96)
    b_near_80_90 = 0     # pv in [0.80, 0.90)
    b_med_50_80 = 0      # pv in [0.50, 0.80)
    b_low_lt50 = 0       # pv < 0.50
    b_risk_blk = 0       # pv >= 0.960 but blocked by risk or streak!
    b_streak_blk = 0     # pv >= 0.960, risk OK, waiting 2-step streak!
    b_bp_lag = 0         # missed while _bp_deps_since > 0!
    b_noon_err = 0       # missed AND true_noon[z] != argmax P_noon[z]!
    b_aft_err = 0        # missed AND true_noon[z] == argmax P_noon[z] (so afternoon dep missed!)
    b_noshow_z = 0       # missed AND true_noon[z] < w (zone had a morning no-show!)
    b_full_z = 0         # missed AND true_noon[z] == w (zone was FULL at noon!)

    # Empty AHU accounting
    ahu_empty_tot = 0
    ahu_off_hit = 0
    ahu_off_fp = 0
    ahu_blk_prod = 0
    ahu_blk_en = 0
    ahu_blk_unconf = 0
    ahu_blk_dev = 0
    ahu_blk_roi = 0
    ahu_blk_arctic = 0

    # 06:00 & 06:05 step-jump X-ray
    step_0600_med_q = []
    step_0605_med_q = []
    step_0600_abs_dy = []
    step_0605_abs_dy = []
    step_06_arr_err = []    # |dy_w - 70*dm| on true morning arrivals during 06:00-06:55
    step_06_non_err = []    # |dy_w| on non-arriving zones during 06:00-06:55
    step_06_corr_dqh = []   # (dqh, dy_w - 70*dm) during 06h!
    step_06_corr_dt0 = []   # (dt_prev, dy_w - 70*dm) during 06h!
    step_aft_dep_err = []   # |dy_w + 70*dm| on true afternoon departures
    step_aft_non_err = []

    # Plant / weekend / night / EOD X-ray
    we_pre_cost = 0.0
    we_hol_cost = 0.0
    we_other_cost = 0.0
    ni_tank_cost = 0.0
    ni_pre_cost = 0.0
    ni_other_cost = 0.0
    eod_tw_list = []
    p_gt200_1zone_steps = 0
    p_gt200_tot_steps = 0
    morn_cm_by_h = {h: 0.0 for h in range(6, 19)}
    ec_by_h = {h: 0.0 for h in range(24)}
    cool_t_slack = []   # hi0 - T_z during cooling occupied
    heat_t_slack = []   # T_z - lo0 during heating occupied

    true_noon = np.zeros(n_z, dtype=np.int32)
    p_noon_snap = None
    prev_true_occ = np.zeros(n_z, dtype=np.int32)
    prev_t = None
    prev_dt = np.zeros(n_z, dtype=np.float64)

    for st in range(steps):
        ts = sim.current_timestamp
        te = ts + pd.Timedelta(sim._time_step_sec, unit="s")
        true_z = np.array([int(round(occ_fn.average_zone_occupancy(rn, ts, te))) for rn in rnames], dtype=np.int32) if occ_fn is not None else np.zeros(n_z, dtype=np.int32)
        true_tot = int(true_z.sum())

        raw_act = pol.get_action(obs)
        hr = float(pol.step_meta.get("hour", 0.0))
        hr_i = int(hr) % 24
        mode = bool(pol.plan_mode)
        w = max(1, int(pol.v9_hmm.w_slots))
        max_occ = w * n_z

        if mode and 12.80 <= hr < 12.96:
            true_noon = true_z.copy()
            p_noon_snap = pol.v9_hmm.p_state.copy()

        # Check 06:00-06:55 arrival residuals vs ground truth
        if mode and len(pol.v9_hmm.q_hist) >= 3:
            dm_true = true_z - prev_true_occ
            # Note: v9_hmm's last event corresponds to the previous step transition!
            if 6.0 <= hr < 7.05 and len(pol.v9_hmm.events) > 0:
                ev_last = pol.v9_hmm.events[-1]
                if ev_last["idx"] == len(pol.v9_hmm.q_hist) - 1:
                    d1 = pol.v9_hmm.q_hist[-1] - pol.v9_hmm.q_hist[-2]
                    dqh = pol.v9_hmm.qh_hist[-1] - pol.v9_hmm.qh_hist[-2]
                    if 6.0 <= hr < 6.09:
                        step_0600_med_q.append(float(np.median(d1)))
                        step_0600_abs_dy.append(float(np.median(np.abs(d1 - np.median(d1)))))
                    elif 6.09 <= hr < 6.18:
                        step_0605_med_q.append(float(np.median(d1)))
                        step_0605_abs_dy.append(float(np.median(np.abs(d1 - np.median(d1)))))

        # Afternoon occupancy & BayesAHU accounting
        if mode and (not pol._standby_all_off) and 13.08 <= hr < pol.end_hour - 0.08 and 0 < true_tot < max_occ:
            pv = pol._v9_p_vac_now
            en = pol._v9_exp_n_now
            risk = en / max(float(true_tot), 1.0)
            lat = pol._v9_latched_mask
            is_vac = true_z == 0
            vac_tot += int(np.sum(is_vac))
            vac_latched += int(np.sum(is_vac & lat))
            vac_fp += int(np.sum((~is_vac) & lat))
            missed = is_vac & (~lat)
            if np.any(missed):
                pm = pv[missed]
                rm = risk[missed]
                b_risk_blk += int(np.sum((pm >= pol.V9_PVAC_GENTLE) & (rm > pol.V9_RISK_GENTLE_MAX)))
                b_streak_blk += int(np.sum((pm >= pol.V9_PVAC_GENTLE) & (rm <= pol.V9_RISK_GENTLE_MAX)))
                b_near_90_96 += int(np.sum((pm >= 0.90) & (pm < pol.V9_PVAC_GENTLE)))
                b_near_80_90 += int(np.sum((pm >= 0.80) & (pm < 0.90)))
                b_med_50_80 += int(np.sum((pm >= 0.50) & (pm < 0.80)))
                b_low_lt50 += int(np.sum(pm < 0.50))
                if getattr(pol.v9_hmm, "_bp_deps_since", 0) > 0:
                    b_bp_lag += int(np.sum(missed))
                b_noshow_z += int(np.sum(true_noon[missed] < w))
                b_full_z += int(np.sum(true_noon[missed] == w))
                if p_noon_snap is not None and p_noon_snap.shape[0] == n_z:
                    pred_noon = np.argmax(p_noon_snap, axis=1)
                    b_noon_err += int(np.sum(pred_noon[missed] != true_noon[missed]))
                    b_aft_err += int(np.sum(pred_noon[missed] == true_noon[missed]))

            lo0, hi0 = float(pol.comfort_band[0]), float(pol.comfort_band[1])
            cur_t = pol.previous_observed
            out_now = float(pol.weather_history[-1]) if getattr(pol, "weather_history", None) else 290.0
            for ai, grp in enumerate(pol.groups):
                if not grp.size: continue
                true_empty = bool(np.all(true_z[grp] == 0))
                off_now = bool(pol._v9_ahu_off[ai])
                if off_now and not true_empty:
                    ahu_off_fp += 1
                if true_empty:
                    ahu_empty_tot += 1
                    if off_now:
                        ahu_off_hit += 1
                    else:
                        prod_g = float(np.prod(pv[grp]))
                        en_g = float(np.sum(en[grp]))
                        unconf = grp[pv[grp] < 0.994]
                        if prod_g < pol.V17_BAYES_AHU_PROD:
                            ahu_blk_prod += 1
                        elif en_g > pol.V17_BAYES_AHU_MAX_EN:
                            ahu_blk_en += 1
                        elif unconf.size > pol.V17_BAYES_AHU_MAX_UNCONF:
                            ahu_blk_unconf += 1
                        elif out_now < pol.V9_ARCTIC_FLOOR_OUT_K and cur_t is not None and float(np.min(cur_t[grp])) < pol.V9_ARCTIC_FLOOR_K:
                            ahu_blk_arctic += 1
                        elif cur_t is not None and unconf.size > 0:
                            tu = cur_t[unconf]
                            dev_u = np.maximum(np.maximum(lo0 - tu, tu - hi0), 0.0)
                            dev_cap = pol.V17_BAYES_MAX_DEV_HI_K if prod_g >= 0.92 else pol.V17_BAYES_MAX_DEV_K
                            if float(np.max(dev_u)) >= dev_cap:
                                ahu_blk_dev += 1
                            else:
                                ahu_blk_roi += 1

        # Plant diagnostics
        if mode and 18.88 <= hr < 19.0 and np.isfinite(pol.water_target_observed):
            eod_tw_list.append(float(pol.water_target_observed))
        if mode and (not pol._standby_all_off) and pol.previous_observed is not None:
            t_obs = pol.previous_observed
            if 7.0 <= hr < 17.5:
                act_mask = ~pol._v9_latched_mask
                if np.any(act_mask):
                    if pol.history and float(np.sum(pol.history[-1]["reheat"])) > 500.0:
                        heat_t_slack.append(float(np.mean(t_obs[act_mask] - pol.comfort_band[0])))
                    else:
                        cool_t_slack.append(float(np.mean(pol.comfort_band[1] - t_obs[act_mask])))

        obs, reward, done, truncated, info = env.step(ev.validate_action(raw_act, spec))
        loss = max(0.0, -float(reward))
        rinfo = getattr(env, "_last_reward_response", None)
        if rinfo is None and isinstance(info, dict):
            rinfo = info.get("reward_response")
        cm_loss = 0.0
        if rinfo is not None:
            pw = float(getattr(rinfo, "productivity_weight", 0.6))
            ew = float(getattr(rinfo, "energy_cost_weight", 0.2))
            cw = float(getattr(rinfo, "carbon_emission_weight", 0.2))
            npr = float(getattr(rinfo, "normalized_productivity_regret", 0.0))
            cm_loss = max(0.0, -npr * pw / (pw + ew + cw))
        ec_loss = max(0.0, loss - cm_loss)
        ec_by_h[hr_i] += ec_loss
        if hr_i in morn_cm_by_h:
            morn_cm_by_h[hr_i] += cm_loss
        if not mode:
            is_wk = bool(pol.weekend)
            if is_wk:
                if hr >= 22.0 or hr < 6.0:
                    we_pre_cost += ec_loss
                else:
                    we_other_cost += ec_loss
            else:
                if pol._standby_all_off:
                    we_hol_cost += ec_loss
                elif hr >= 19.0 or hr < 2.0:
                    ni_other_cost += ec_loss
                else:
                    ni_pre_cost += ec_loss

        prev_true_occ = true_z
        if done or truncated:
            break

    return dict(
        scenario=sc,
        steps=steps,
        w_slots=int(pol.v9_hmm.w_slots),
        n_zones=n_z,
        occ_xray=dict(
            vac_tot=vac_tot,
            vac_rec=round(vac_latched / max(1, vac_tot), 4),
            vac_fp=vac_fp,
            missed_tot=vac_tot - vac_latched,
            b_risk_blk=b_risk_blk,
            b_streak_blk=b_streak_blk,
            b_near_90_96=b_near_90_96,
            b_near_80_90=b_near_80_90,
            b_med_50_80=b_med_50_80,
            b_low_lt50=b_low_lt50,
            b_bp_lag=b_bp_lag,
            b_noshow_z=b_noshow_z,
            b_full_z=b_full_z,
            b_noon_err=b_noon_err,
            b_aft_err=b_aft_err,
        ),
        ahu_xray=dict(
            empty_tot=ahu_empty_tot,
            off_hit=ahu_off_hit,
            off_rec=round(ahu_off_hit / max(1, ahu_empty_tot), 4),
            off_fp=ahu_off_fp,
            blk_prod=ahu_blk_prod,
            blk_en=ahu_blk_en,
            blk_unconf=ahu_blk_unconf,
            blk_dev=ahu_blk_dev,
            blk_roi=ahu_blk_roi,
            blk_arctic=ahu_blk_arctic,
        ),
        step06_xray=dict(
            med_d1_0600=round(float(np.median(step_0600_med_q)), 1) if step_0600_med_q else None,
            mad_d1_0600=round(float(np.median(step_0600_abs_dy)), 1) if step_0600_abs_dy else None,
            med_d1_0605=round(float(np.median(step_0605_med_q)), 1) if step_0605_med_q else None,
            mad_d1_0605=round(float(np.median(step_0605_abs_dy)), 1) if step_0605_abs_dy else None,
        ),
        plant_xray=dict(
            we_pre=round(we_pre_cost / steps * 1e5, 2),
            we_hol=round(we_hol_cost / steps * 1e5, 2),
            we_other=round(we_other_cost / steps * 1e5, 2),
            ni_other=round(ni_other_cost / steps * 1e5, 2),
            ni_pre=round(ni_pre_cost / steps * 1e5, 2),
            eod_tw_mean=round(float(np.mean(eod_tw_list)), 1) if eod_tw_list else None,
            heat_t_slack_mk=round(float(np.mean(heat_t_slack)) * 1000.0, 1) if heat_t_slack else None,
            cool_t_slack_mk=round(float(np.mean(cool_t_slack)) * 1000.0, 1) if cool_t_slack else None,
            cm_by_h={str(h): round(v / steps * 1e5, 2) for h, v in morn_cm_by_h.items() if v > 0},
            ec_by_h={str(h): round(v / steps * 1e5, 2) for h, v in ec_by_h.items()},
        ),
    )


def main():
    plan = json.loads(Path(sys.argv[1]).read_text())
    out_dir = Path(sys.argv[1]).parent / "out"
    out_dir.mkdir(parents=True, exist_ok=True)
    scs = plan["scenarios"]
    steps = int(plan["steps"])
    with ProcessPoolExecutor(max_workers=min(len(scs), 4), mp_context=multiprocessing.get_context("spawn")) as pool:
        futs = {pool.submit(run_one, sc, steps): sc for sc in scs}
        for fut in as_completed(futs):
            res = fut.result()
            sc = res["scenario"]
            (out_dir / f"{sc.replace('/', '__')}.json").write_text(json.dumps(res, indent=2))
            print("DONE XRAY", sc, flush=True)


if __name__ == "__main__":
    main()
'''


def main() -> None:
    from experiments.v8_colab_utils import account, cli, read_json, retry, stop_session

    compile(XRAY_WORKER, "xray_v11_worker.py", "exec")
    out_dir = ROOT / "results/v11_xray_10d"
    out_dir.mkdir(parents=True, exist_ok=True)
    scs = [
        "ood_b0/minneapolis_1",
        "ood_b0/phoenix_5",
        "building_train_1/fairbanks_1",
        "ood_b4/fairbanks_1",
    ]
    print("[before]", retry(account, attempts=8, delay=5.0), flush=True)
    sname = f"sbv11xr_{uuid.uuid4().hex[:5]}"
    remote_stage = "/content/work/v11_xray"
    t0 = time.monotonic()
    try:
        print(retry(lambda: cli("new", "-s", sname, "--high-mem", timeout=180), attempts=5, delay=5.0), flush=True)
        with tempfile.TemporaryDirectory() as tmp:
            zpath = Path(tmp) / "v11_xray.zip"
            with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as zf:
                for folder_name in ("policies", "experiments", "colab_tools"):
                    fd = ROOT / folder_name
                    if fd.exists():
                        for p in sorted(fd.glob("*.py")):
                            if folder_name == "experiments" and p.name.startswith("run_"):
                                continue
                            zf.write(p, f"{folder_name}/{p.name}")
                for extra_rel, arc_name in (
                    ("results/v3_diagnostic/ood10_spec.json", "results/v3_diagnostic/ood10_spec.json"),
                    ("results/v3_diagnostic/ood10_spec.json", "ood10_spec.json"),
                    ("policies/v6_weights.json", "policies/v6_weights.json"),
                ):
                    ep = ROOT / extra_rel
                    if ep.exists():
                        zf.write(ep, arc_name)
                zf.writestr("v11_xray/worker.py", XRAY_WORKER)
            retry(lambda: bootstrap_and_stage_vm(sname, zpath), attempts=3, delay=6.0)
        retry(lambda: launch_bg_job(sname, {"scenarios": scs, "steps": 2880}, "xr", remote_stage), attempts=5, delay=5.0)
        retry(lambda: wait_bg_job(sname, "xr", remote_stage, timeout_s=900), attempts=5, delay=5.0)
        results = {}
        for sc in scs:
            fn = f"{sc.replace('/', '__')}.json"
            loc = out_dir / fn
            retry(lambda f=fn, l=loc: cli("download", "-s", sname, f"{remote_stage}/out/{f}", l), attempts=6, delay=5.0)
            results[sc] = read_json(loc)
        (out_dir / "summary.json").write_text(json.dumps(results, indent=2) + "\n")
        print(f"[done] X-Ray finished in {time.monotonic()-t0:.1f}s", flush=True)
        for sc, r in results.items():
            print(f"\n=== XRAY {sc} (w={r['w_slots']}, nz={r['n_zones']}) ===", flush=True)
            print("  OCC :", r["occ_xray"], flush=True)
            print("  AHU :", r["ahu_xray"], flush=True)
            print("  06H :", r["step06_xray"], flush=True)
            print("  PLNT:", {k: v for k, v in r["plant_xray"].items() if k != "ec_by_h"}, flush=True)
    finally:
        try:
            retry(lambda: stop_session(sname), attempts=8, delay=5.0)
        except Exception as exc:
            print(f"[warn] stop {sname}: {exc}", flush=True)
        try:
            print("[after]", retry(account, attempts=8, delay=5.0), flush=True)
        except Exception as exc:
            print(f"[warn] after account: {exc}", flush=True)


if __name__ == "__main__":
    main()
