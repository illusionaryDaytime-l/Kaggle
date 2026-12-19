"""3-min 1-VM Full Plant-Physics Opportunity Audit (`v9_plant_audit`, ~0.01-0.02 CU).

Measures EVERY untapped macro-lever on the top 6 heaviest episodes (55.5% of 40-ep proxy)
under `V9_v14_ExactSafe`:
  1. Morning comfort regret (`12.78e-5` total!): how much happens when AHU `f_sum > 20.0 m3/s` (knapsack!),
     `p >= 1950 Pa`, `dp >= 19.5 bar`, `water < 348 K`, or unsaturated; plus `dev` buckets `(0-2, 2-5, 5-8, >8K)`
     and zone `area` / `gain` ratio (small vs giant room starvation!).
  2. Heating excess `MIN_DAMPER=0.1` OA ventilation loss on satisfied/empty zones during prestart, morning, afternoon.
  3. Heating `T_disch` headroom (`308.15 - T_disch`) & `recirc < 0.70` waste & `boiler` standby/tank drain loss.
  4. Cooling `T_out` diurnal swing (`peak - night_min`), `P_ahu` distribution during prestart/morning/afternoon,
     and `v7_tou_storage_steps` / pre-cooling `T_room` vs `294.0-297.0 K` band!
  5. Weekend/night freeze-protection vs deep-prestart (`22:30-02:00`) gas split.
"""
from __future__ import annotations

from pathlib import Path
import sys
import tempfile
import time
import uuid
import zipfile

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.run_v9_ablation_colab import bootstrap_and_stage_vm

SCRIPT = r'''
import multiprocessing, os, random, sys, time
from concurrent.futures import ProcessPoolExecutor
import numpy as np

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
sys.path.insert(0, "/content/work")
sys.path.insert(0, "/content/work/starter-kit")

from experiments import diag_v3_worker as diag
diag.remote_setup()

def audit_one(sc: str):
    import pandas as pd
    from smart_buildings import evaluate as eval_mod
    from experiments.v9_v14_exactbayes import V9v14ExactBayesPolicy

    folder = (diag.OOD / sc) if sc.startswith("ood_") else (diag.TRAIN / sc)
    random.seed(0); np.random.seed(0)
    env = eval_mod.load_hybrid_environment(folder / "config.gin")
    env.metrics_path = None
    env._occupancy_normalization_constant = 125.0
    spec = env.action_spec()
    meta = eval_mod.create_building_meta_data(env, folder)
    pol = eval_mod.initialize_policy(V9v14ExactBayesPolicy, meta, spec)
    obs, _ = env.reset()
    sim = env.building.simulator

    steps = 1440  # 5 full days (fast ~3.5 min/wave!)
    nz = pol.n_zones
    na = pol.num_ahus
    lo0, hi0 = float(pol.comfort_band[0]), float(pol.comfort_band[1])
    areas = pol.zone_area.copy()

    cm_tot = 0.0
    cm_by_cause = dict(flow20=0.0, p2000=0.0, dp20=0.0, unsat=0.0, lat_fp=0.0)
    cm_by_dev = dict(d0_2=0.0, d2_5=0.0, d5_8=0.0, d8p=0.0)
    cm_by_area = dict(small=0.0, med=0.0, large=0.0)
    sat_steps = dict(pre_f20=0, pre_p2k=0, occ_f20=0, occ_p2k=0, occ_dp20=0, occ_ahu=0)
    # Potential knapsack saving proxy on occ_f20 steps: sum of gain dispersion among cold zones
    knap_ratios = []
    # Heating excess damper & ventilation
    tot_reheat_w = 0.0
    oa_min_damp_sat_w = 0.0  # OA loss from satisfied zones sitting at damper==0.1 while another zone heats!
    oa_min_damp_pre_w = 0.0  # same during prestart!
    oa_empty_unlat_w = 0.0   # same on unlatched truly empty afternoon zones!
    low_tdisch_w = 0.0       # reheat on zones with T_disch < 306 K and damper > 0.12
    water_when_p2k = []
    # Prestart / night / weekend gas
    gas_bk = dict(wk_sb=0.0, wk_pre=0.0, ni_sb=0.0, ni_pre=0.0, pre_00_02=0.0, pre_02_06=0.0, occ_06_12=0.0, occ_12_19=0.0)
    # Cooling stats
    touts = []
    p_cool_pre, p_cool_morn, p_cool_aft = [], [], []
    ch_bk = dict(pre=0.0, morn=0.0, aft=0.0)
    bl_bk = dict(pre=0.0, morn=0.0, aft=0.0, nf=0.0)
    t_cool_morn = []
    recirc_heat_sub = 0
    recirc_cool_hot_sub = 0
    # Hot water tank drain / end-of-day
    water_1855 = []
    # Outlier pressure saving proxy: steps where P > 350 and 2nd-highest zone needs <= 220 Pa
    p_out_steps = 0
    # Unsat afternoon damper excess
    a_med = float(np.median(areas))
    a_q75 = float(np.quantile(areas, 0.75))

    for st in range(steps):
        ts = sim.current_timestamp
        local = sim.hvac.schedule._localize_or_convert_timezone(ts)
        hr = local.hour + local.minute / 60.0
        wd = local.weekday() < 5
        mode = sim.hvac.is_comfort_mode(ts)
        tout = float(sim._weather_controller.get_current_temp(ts))
        touts.append(tout)

        raw = pol.get_action(obs)
        ap = pol._v9_ap_q[-1] if pol._v9_ap_q else None

        obs, reward, _, _, _ = env.step(eval_mod.validate_action(raw, spec))
        info, rr = env.get_reward_info_and_response()
        c_loss = -0.6 * float(rr.normalized_productivity_regret)
        ec_loss = 0.2 * float(rr.normalized_energy_cost) + 0.2 * float(rr.normalized_carbon_emission)
        cm_tot += c_loss

        # Exact per-AHU & boiler energy from reward_info
        gas_w = float(sum(b.natural_gas_heating_energy_rate for b in info.boiler_reward_infos.values())) if hasattr(info, "boiler_reward_infos") else 0.0
        # Check chiller/blower
        ch_w = bl_w = 0.0
        for ai_info in info.air_handler_reward_infos.values():
            bl_w += float(ai_info.blower_electrical_energy_rate)
            ch_w += abs(float(ai_info.air_conditioning_electrical_energy_rate))

        if not wd:
            if hr >= 22.0 and local.weekday() == 6:
                gas_bk["wk_pre"] += gas_w
            else:
                gas_bk["wk_sb"] += gas_w
        elif mode:
            if hr < 12.0:
                gas_bk["occ_06_12"] += gas_w; ch_bk["morn"] += ch_w; bl_bk["morn"] += bl_w
            else:
                gas_bk["occ_12_19"] += gas_w; ch_bk["aft"] += ch_w; bl_bk["aft"] += bl_w
        else:
            if hr >= 19.0:
                if hr >= 22.0: gas_bk["ni_pre"] += gas_w
                else: gas_bk["ni_sb"] += gas_w
                if ch_w < 10 and bl_w > 10: bl_bk["nf"] += bl_w
            elif hr < 2.0:
                gas_bk["pre_00_02"] += gas_w
                if ch_w < 10 and bl_w > 10: bl_bk["nf"] += bl_w
                else: ch_bk["pre"] += ch_w; bl_bk["pre"] += bl_w
            else:
                gas_bk["pre_02_06"] += gas_w
                if ch_w < 10 and bl_w > 10: bl_bk["nf"] += bl_w
                else: ch_bk["pre"] += ch_w; bl_bk["pre"] += bl_w

        if ap is None:
            continue
        t_cur = np.zeros(nz)
        occ_cur = np.zeros(nz)
        for i, zid in enumerate(pol.zone_ids):
            rn = sim.hvac.get_zones_for_vav(zid)[0]
            zi = info.zone_reward_infos[rn]
            t_cur[i] = float(zi.zone_air_temperature)
            occ_cur[i] = float(zi.average_occupancy)
        if local.hour == 18 and local.minute == 55 and wd:
            water_1855.append(float(ap["water_k"]))

        # Reconstruct AHU flow & saturation
        run = ap["run"]; p_ahu = ap["p_ahu"]; damp = ap["damp"]; mf = ap["max_flow"]; rec = ap["rec"]
        pw = float(ap["p_water"]); prun = int(ap["pump_run"]); wk = float(ap["water_k"])
        ahu_f20 = np.zeros(na, dtype=bool)
        ahu_p2k = np.zeros(na, dtype=bool)
        for ai, grp in enumerate(pol.groups):
            if not grp.size or run[ai] <= 0:
                continue
            dg = np.where(damp[grp] > 0, np.maximum(damp[grp], 0.1), 0.0)
            pr = np.sqrt(max(0.0, float(p_ahu[ai])) / 1000.0)
            fu = dg * mf[grp] * pr
            fs = float(fu.sum())
            is_f20 = fs > 20.05
            is_p2k = float(p_ahu[ai]) >= 1920.0
            ahu_f20[ai] = is_f20; ahu_p2k[ai] = is_p2k
            if mode:
                sat_steps["occ_ahu"] += 1
                if is_f20: sat_steps["occ_f20"] += 1
                if is_p2k: sat_steps["occ_p2k"] += 1; water_when_p2k.append(wk)
                if prun > 0 and pw >= 19.2: sat_steps["occ_dp20"] += 1
                if is_f20:
                    cold = (t_cur[grp] < lo0 - 0.2) & (dg > 0.2)
                    if cold.sum() >= 2:
                        ar_c = areas[grp][cold]
                        knap_ratios.append(float(ar_c.max() / max(ar_c.min(), 1.0)))
                if tout < lo0 - 2.0 and rec[ai] < 0.69: recirc_heat_sub += 1
                if tout > hi0 + 1.0 and rec[ai] < 0.69: recirc_cool_hot_sub += 1
                if float(p_ahu[ai]) > 350.0 and grp.size >= 2:
                    d_sorted = np.sort(dg)
                    if d_sorted[-2] * np.sqrt(float(p_ahu[ai])/220.0) <= 1.0:
                        p_out_steps += 1
            else:
                if is_f20: sat_steps["pre_f20"] += 1
                if is_p2k: sat_steps["pre_p2k"] += 1
            if ch_w > 500:
                if not mode: p_cool_pre.append(float(p_ahu[ai]))
                elif hr < 12.0: p_cool_morn.append(float(p_ahu[ai])); t_cool_morn.append(float(np.mean(t_cur[grp])))
                else: p_cool_aft.append(float(p_ahu[ai]))

            # Heating OA ventilation loss breakdown
            if tout < lo0 - 2.0 and fs > 1e-6:
                sc_f = min(1.0, 20.0 / fs)
                fe = fu * sc_f
                t_ret = float(np.dot(fu, t_cur[grp]) / fs)
                oa_per_m3s = (1.0 - float(rec[ai])) * 1207.2 * max(0.0, t_ret - tout)
                at_min = dg <= 0.105
                if not mode:
                    oa_min_damp_pre_w += float(fe[at_min].sum()) * oa_per_m3s
                else:
                    sat_z = at_min & (t_cur[grp] >= lo0 - 0.1)
                    oa_min_damp_sat_w += float(fe[sat_z].sum()) * oa_per_m3s
                    if hr >= 13.0:
                        emp_ul = (occ_cur[grp] <= 0.0) & (~pol._v9_latched_mask[grp])
                        oa_empty_unlat_w += float(fe[emp_ul].sum()) * oa_per_m3s

        if c_loss > 1e-9 and occ_cur.sum() > 0:
            tot_o = float(occ_cur.sum())
            dev = np.maximum(np.maximum(lo0 - t_cur, t_cur - hi0), 0.0)
            sf = np.where(dev <= 5.0, dev / 5.0, 1.0 + ((dev - 5.0) / 5.0) ** 2)
            zc = 0.6 * (occ_cur / tot_o) * sf
            for i in np.flatnonzero(zc > 1e-9):
                ai = int(pol.zone_ahu[i])
                v = float(zc[i])
                if pol._v9_latched_mask[i]: cm_by_cause["lat_fp"] += v
                elif ahu_f20[ai]: cm_by_cause["flow20"] += v
                elif ahu_p2k[ai]: cm_by_cause["p2000"] += v
                elif prun > 0 and pw >= 19.2: cm_by_cause["dp20"] += v
                else: cm_by_cause["unsat"] += v
                di = float(dev[i])
                if di <= 2.0: cm_by_dev["d0_2"] += v
                elif di <= 5.0: cm_by_dev["d2_5"] += v
                elif di <= 8.0: cm_by_dev["d5_8"] += v
                else: cm_by_dev["d8p"] += v
                if areas[i] <= a_med: cm_by_area["small"] += v
                elif areas[i] <= a_q75: cm_by_area["med"] += v
                else: cm_by_area["large"] += v

    def pct(d):
        s = max(1e-12, sum(d.values()))
        return {k: f"{v/s*100:.0f}%" for k, v in d.items() if v/s >= 0.01}

    g_tot = max(1.0, sum(gas_bk.values()))
    c_tot = max(1.0, sum(ch_bk.values()))
    lines = [f"\n=== {sc} (nz={nz}, na={na}, area=[{areas.min():.0f},{np.median(areas):.0f},{areas.max():.0f}]m2, tout=[{min(touts):.1f},{max(touts):.1f}]K) ==="]
    lines.append(f"  CM={cm_tot/steps*1e5:5.2f}e-5 | cause={pct(cm_by_cause)} | dev={pct(cm_by_dev)} | area={pct(cm_by_area)}")
    lines.append(f"  SAT: pre(f20={sat_steps['pre_f20']},p2k={sat_steps['pre_p2k']}) occ(f20={sat_steps['occ_f20']},p2k={sat_steps['occ_p2k']},dp20={sat_steps['occ_dp20']}/{sat_steps['occ_ahu']}) | p_out={p_out_steps} | knap_area_ratio={np.median(knap_ratios) if knap_ratios else 0:.1f}x (n={len(knap_ratios)})")
    if g_tot > 1e5:
        lines.append(f"  GAS split: {pct(gas_bk)} | OA_minD_sat={oa_min_damp_sat_w/g_tot*100:.1f}% OA_minD_pre={oa_min_damp_pre_w/g_tot*100:.1f}% OA_aft_unlat={oa_empty_unlat_w/g_tot*100:.1f}% | w1855={np.mean(water_1855) if water_1855 else 0:.1f}K | w@p2k={np.mean(water_when_p2k) if water_when_p2k else 0:.1f}K | rec<0.7={recirc_heat_sub}")
    if c_tot > 1e5:
        lines.append(f"  COOL split: ch={pct(ch_bk)} bl={pct(bl_bk)} | P_mean: pre={np.mean(p_cool_pre) if p_cool_pre else 0:.0f} morn={np.mean(p_cool_morn) if p_cool_morn else 0:.0f} aft={np.mean(p_cool_aft) if p_cool_aft else 0:.0f} Pa | T_morn={np.mean(t_cool_morn) if t_cool_morn else 0:.2f}K (hi={hi0:.1f}K) | rec<0.7={recirc_cool_hot_sub}")
    return "\n".join(lines)

if __name__ == "__main__":
    scs = [
        "ood_b4/fairbanks_1",
        "ood_b0/minneapolis_1",
        "building_train_1/fairbanks_1",
        "ood_b0/phoenix_5",
        "ood_b3/minneapolis_2",
        "ood_b4/singapore_5",
    ]
    for s in scs:
        if s.startswith("ood_"): diag.pair_directory(s)
    t0 = time.monotonic()
    from concurrent.futures import as_completed
    with ProcessPoolExecutor(max_workers=4, mp_context=multiprocessing.get_context("spawn")) as ex:
        futs = {ex.submit(audit_one, s): s for s in scs}
        for fut in as_completed(futs):
            print(fut.result(), flush=True)
    print(f"\n[audit-done] {time.monotonic()-t0:.1f}s", flush=True)
'''

def main():
    from experiments.v8_colab_utils import account, cli, stop_session
    compile(SCRIPT, "plant_audit.py", "exec")
    print("[before]", account(), flush=True)
    sname = f"sbpa_{uuid.uuid4().hex[:5]}"
    t0 = time.monotonic()
    try:
        print(cli("new", "-s", sname, "--high-mem", timeout=180), flush=True)
        with tempfile.TemporaryDirectory() as tmp:
            zpath = Path(tmp) / "pa.zip"
            with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as zf:
                for rel in [
                    "policies/energy_balanced_v7.py",
                    "policies/energy_balanced_v8.py",
                    "experiments/diag_v3_worker.py",
                    "experiments/v9_pde_rom_observer.py",
                    "experiments/v9_synthesis.py",
                    "experiments/v9_breakthrough_v5.py",
                    "experiments/v9_detrend_v6.py",
                    "experiments/v9_v7_candidates.py",
                    "experiments/v9_v8_candidates.py",
                    "experiments/v9_final_v9.py",
                    "experiments/v9_v12_push.py",
                    "experiments/v9_v13_admtwin.py",
                    "experiments/v9_v14_exactbayes.py",
                    "results/v3_diagnostic/ood10_spec.json",
                ]:
                    zf.write(ROOT / rel, rel)
                zf.writestr("plant_audit.py", SCRIPT)
            bootstrap_and_stage_vm(sname, zpath)
            launcher = Path(tmp) / "run_pa.py"
            launcher.write_text(
                "import subprocess, sys\n"
                "p = subprocess.Popen(['/usr/bin/python3', '-u', '/content/work/plant_audit.py'], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)\n"
                "for line in p.stdout:\n"
                "    print(line, end='', flush=True)\n"
                "rc = p.wait()\n"
                "if rc != 0: raise SystemExit(rc)\n"
            )
            print(f"[staged] {time.monotonic()-t0:.1f}s", flush=True)
            print(cli("exec", "-s", sname, "--timeout", "900", "-f", str(launcher), timeout=1000), flush=True)
    finally:
        try:
            stop_session(sname)
        except Exception as e:
            print(f"[warn] stop: {e}", flush=True)
        print("[after]", account(), flush=True)

if __name__ == "__main__":
    main()
