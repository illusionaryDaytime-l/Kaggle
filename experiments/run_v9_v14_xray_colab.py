"""Ultra-fast 1-VM 4-Day X-Ray (`v9_v14_xray`, ~3-4 min, ~0.01-0.02 CU) of WHY `c13=0.35-0.56` & remaining missed empty zones in `V9_v14_ExactSafe`!

Breaks down every single missed afternoon empty zone-step into:
  (A) Morning complete no-show (`occ_1300 == 0`)
  (B) Partial no-show (`0 < occ_1300 < w_slots`, departed to 0, HMM still thinks k>=1)
  (C) Afternoon departure missed (`occ_1300 == w_slots` or right prior, dep failed to latch)
  (D) Near-threshold (`pv in [0.90, 0.992)` or blocked by streak/risk gate)
PLUS:
  - Morning arrival `+70 W` error rate by hour (`06..12`) & exact `06:00` transition step bias
  - Steady-state `q_corr` ABSOLUTE LEVEL signal (`mean(q_corr[11:30..12:55])` vs `true_occ_1300`!)
    including cross-day residual subtraction (comparing Day d's midday `q_corr` to prior days' empty/full!).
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

XRAY_SCRIPT = r'''
import os, sys, time
from concurrent.futures import ProcessPoolExecutor
import numpy as np

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
sys.path.insert(0, "/content/work")
sys.path.insert(0, "/content/work/starter-kit")

from experiments import diag_v3_worker as diag
diag.remote_setup()

def analyze_one(sc: str):
    import random
    import pandas as pd
    from smart_buildings import evaluate as eval_mod
    from experiments.v9_v14_exactbayes import V9v14ExactBayesPolicy

    folder = (diag.OOD / sc) if sc.startswith("ood_") else (diag.TRAIN / sc)
    random.seed(0)
    np.random.seed(0)
    env = eval_mod.load_hybrid_environment(folder / "config.gin")
    env.metrics_path = None
    env._occupancy_normalization_constant = 125.0
    spec = env.action_spec()
    meta = eval_mod.create_building_meta_data(env, folder)
    pol = eval_mod.initialize_policy(V9v14ExactBayesPolicy, meta, spec)
    obs, _ = env.reset()
    sim = env.building.simulator

    def get_true_occ():
        ts = sim.current_timestamp
        t_end = ts + pd.Timedelta(sim._time_step_sec, unit="s")
        out = np.zeros(pol.n_zones, dtype=np.float64)
        if sim._occupancy is None:
            return out
        for i, zid in enumerate(pol.zone_ids):
            rname = sim.hvac.get_zones_for_vav(zid)[0]
            out[i] = float(sim._occupancy.average_zone_occupancy(rname, ts, t_end))
        return out

    steps = 1152  # 4 full days (Days 0,1,2,3)
    prev_occ_z = None
    occ_1300 = None
    day_arr_stats = {h: [0, 0, 0, []] for h in range(6, 13)}  # n_true, n_err15, n_dqh300, dy_errs
    step0600_errs = []
    dep_stats = [0, 0, []]  # n_true, n_err15, missed_examples
    miss_cat = dict(A_noshow=0, B_partial=0, C_aft_dep=0, D_near90=0, D_risk_or_streak=0, tot_emp=0, tot_tp=0, tot_fp=0)
    ahu_miss_by_k = {1: 0, 2: 0, 3: 0, 4: 0}
    ahu_miss_noshow = 0
    ahu_miss_tot = 0

    mid_q, mid_occ, mid_tout = [], [], []
    cur_mid_q, cur_mid_o, cur_mid_to = [], [], []
    prev_day = -1
    occ_q = []
    c13_days = []
    rec_days = {}
    align_ok = align_tot = 0

    for st in range(steps):
        ts = sim.current_timestamp
        local = sim.hvac.schedule._localize_or_convert_timezone(ts)
        hr = local.hour
        minute = hr * 60 + local.minute
        day = st // 288
        if day != prev_day:
            if cur_mid_q and prev_day >= 1:
                mid_q.append(np.mean(cur_mid_q, axis=0))
                mid_occ.append(np.mean(cur_mid_o, axis=0))
                mid_tout.append(float(np.mean(cur_mid_to)))
            cur_mid_q, cur_mid_o, cur_mid_to = [], [], []
            prev_day = day

        mode_now = sim.hvac.is_comfort_mode(ts)
        to_z = get_true_occ()
        occ_q.append((minute, mode_now, to_z.copy()))
        if len(occ_q) > 5:
            occ_q.pop(0)

        n_ev_before = len(pol.v9_hmm.events)
        raw = pol.get_action(obs)
        # Note: get_true_occ queries [ts_st, ts_{st+1}); env.step(st) simulates [ts_st, ts_{st+1}) -> obs[st+1]!
        # At st, _v9_step_observer updates on t0=obs[st-1], t1=obs[st], matching occ[st-2] = occ_q[-3] vs occ_q[-4]!
        if day >= 1 and len(pol.v9_hmm.events) > n_ev_before and len(occ_q) >= 4:
            ev_last = pol.v9_hmm.events[-1]
            # Auto-pick exact offset (-2 or -3) matching ev_last['occ'] and ev_last['d_n']
            matched = None
            for off in (2, 3, 4):
                if len(occ_q) >= off + 1:
                    _, _, oa = occ_q[-off]
                    _, _, ob = occ_q[-off - 1]
                    if int(round(oa.sum())) == ev_last["occ"] and int(round(oa.sum() - ob.sum())) == ev_last["d_n"]:
                        matched = (occ_q[-off], occ_q[-off - 1])
                        break
            align_tot += 1
            if matched is not None:
                align_ok += 1
                (m2, md2, o2), (m3, md3, o3) = matched
                dz = np.round(o2 - o3).astype(int)
                dn = int(dz.sum())
                diag_ev = getattr(pol.v9_hmm, "last_event_diag", None)
                if diag_ev is not None:
                    dy_w = diag_ev["dy_w"]; dqh = diag_ev["dqh"]; sig_w = diag_ev["sig_w"]
                    if dn > 0:
                        h2 = m2 // 60
                        if (not md3) or int(round(o3.sum())) == 0:
                            unm = dz == 0
                            if np.any(unm):
                                step0600_errs.append((day, m2, float(np.median(np.abs(dy_w[unm]))*1.4826), float(np.max(np.abs(dy_w[unm]))), float(np.median(np.abs(dqh)))))
                        if 6 <= h2 <= 12:
                            for z in np.flatnonzero(dz > 0):
                                err = abs(float(dy_w[z]) - 70.0 * int(dz[z]))
                                day_arr_stats[h2][0] += 1
                                if err <= 15.0: day_arr_stats[h2][1] += 1
                                if abs(float(dqh[z])) > 300.0: day_arr_stats[h2][2] += 1
                                day_arr_stats[h2][3].append(err)
                    elif dn < 0:
                        for z in np.flatnonzero(dz < 0):
                            err = abs(float(dy_w[z]) - 70.0 * int(dz[z]))
                            dep_stats[0] += 1
                            if err <= 15.0: dep_stats[1] += 1
                            if (err > 15.0 or (pol.v9_hmm.p_vac[z] < 0.992 and o2[z] == 0)) and len(dep_stats[2]) < 10:
                                dep_stats[2].append(f"d{day} {m2//60:02d}:{m2%60:02d} dn={dn} z={z} dy={dy_w[z]:.1f} sg={sig_w[z]:.1f} dqh={dqh[z]:.0f} pv={pol.v9_hmm.p_vac[z]:.4f}")

        if pol.v13_adm.fitted and len(occ_q) >= 3:
            m2, md2, o2 = occ_q[-3]
            if md2 and 690 <= m2 <= 775 and len(pol.v9_hmm.q_hist) >= 1:
                cur_mid_q.append(pol.v9_hmm.q_hist[-1].copy())
                cur_mid_o.append(o2.copy())
                cur_mid_to.append(float(sim._weather_controller.get_current_temp(ts)))

        if minute == 785:
            occ_1300 = np.round(to_z).astype(int)
            if np.std(to_z) > 1e-6 and np.std(pol._v9_exp_n_now) > 1e-6:
                c13_days.append((day, int(to_z.sum()), int((to_z==0).sum()), int((to_z==1).sum()), float(np.corrcoef(to_z, pol._v9_exp_n_now)[0,1])))

        if day >= 1 and 785 <= minute < 1135 and mode_now and to_z.sum() > 0:
            emp = to_z <= 0.0
            lm = pol._v9_latched_mask
            pv = pol._v9_p_vac_now
            miss_cat["tot_emp"] += int(emp.sum())
            miss_cat["tot_tp"] += int((emp & lm).sum())
            miss_cat["tot_fp"] += int((~emp & lm).sum())
            rd = rec_days.setdefault(day, [0, 0])
            rd[0] += int((emp & lm).sum()); rd[1] += int(emp.sum())
            for z in np.flatnonzero(emp & ~lm):
                if pv[z] >= 0.992:
                    miss_cat["D_risk_or_streak"] += 1
                elif pv[z] >= 0.90:
                    miss_cat["D_near90"] += 1
                elif occ_1300 is not None and occ_1300[z] == 0:
                    miss_cat["A_noshow"] += 1
                elif occ_1300 is not None and occ_1300[z] < pol.v9_hmm.w_slots:
                    miss_cat["B_partial"] += 1
                else:
                    miss_cat["C_aft_dep"] += 1
            for ai, grp in enumerate(pol.groups):
                if grp.size and bool(np.all(emp[grp])) and not pol._v9_ahu_off[ai]:
                    ahu_miss_tot += 1
                    un = grp[~lm[grp]]
                    ku = min(4, max(1, len(un)))
                    ahu_miss_by_k[ku] += 1
                    if occ_1300 is not None and any(occ_1300[z] < pol.v9_hmm.w_slots for z in un):
                        ahu_miss_noshow += 1

        obs, _, _, _, _ = env.step(eval_mod.validate_action(raw, spec))

    if cur_mid_q and prev_day >= 1:
        mid_q.append(np.mean(cur_mid_q, axis=0)); mid_occ.append(np.mean(cur_mid_o, axis=0))
        mid_tout.append(float(np.mean(cur_mid_to)))

    lines = [f"\n================ {sc} (nz={pol.n_zones}, w={pol.v9_hmm.w_slots}, n_ahu={len(pol.groups)}, adm_refits={pol.v13_adm.n_refits}, align={align_ok}/{align_tot}) ================"]
    lines.append(f"  c13 by day (day, sum, n0, n1, corr): {[(d,s,n0,n1,round(c,3)) for d,s,n0,n1,c in c13_days]}")
    lines.append(f"  rec by day (d1..d3): " + ", ".join(f"d{d}={v[0]/max(1,v[1]):.3f}({v[0]}/{v[1]})" for d,v in sorted(rec_days.items())))
    lines.append(f"  06:00 step (day, min, unm_madW, unm_maxW, med_dqh): {[(d,m,round(a,1),round(b,1),round(c,0)) for d,m,a,b,c in step0600_errs]}")
    arr_str = []
    for h in range(6, 13):
        nt, n15, ndq, errs = day_arr_stats[h]
        p50 = float(np.median(errs)) if errs else 0.0
        arr_str.append(f"{h:02d}h:{n15}/{nt}({n15/max(1,nt)*100:.0f}%,dq>300:{ndq},e50={p50:.1f}W)")
    lines.append("  MORNING +70W: " + " | ".join(arr_str))
    lines.append(f"  AFT -70W <=15W: {dep_stats[1]}/{dep_stats[0]} ({dep_stats[1]/max(1,dep_stats[0])*100:.1f}%)")
    for ex in dep_stats[2][:6]:
        lines.append("    ex: " + ex)
    tm = max(1, miss_cat["tot_emp"] - miss_cat["tot_tp"])
    lines.append(
        f"  MISSED EMPTY ({tm}/{miss_cat['tot_emp']}, rec={miss_cat['tot_tp']/max(1,miss_cat['tot_emp']):.3f}, fp={miss_cat['tot_fp']}): "
        f"A_noshow={miss_cat['A_noshow']}({miss_cat['A_noshow']/tm*100:.0f}%) "
        f"B_partial={miss_cat['B_partial']}({miss_cat['B_partial']/tm*100:.0f}%) "
        f"C_aft_dep={miss_cat['C_aft_dep']}({miss_cat['C_aft_dep']/tm*100:.0f}%) "
        f"D_near90={miss_cat['D_near90']}({miss_cat['D_near90']/tm*100:.0f}%) "
        f"D_risk/strk={miss_cat['D_risk_or_streak']}({miss_cat['D_risk_or_streak']/tm*100:.0f}%)"
    )
    lines.append(f"  MISSED AHUs ({ahu_miss_tot}): by_k_unlatched={ahu_miss_by_k} | blocked_by_noshow/partial={ahu_miss_noshow}({ahu_miss_noshow/max(1,ahu_miss_tot)*100:.0f}%)")
    if len(mid_q) >= 2:
        # Cross-day diff: (mid_q[d] - mid_q[d-1]) vs 70*(mid_occ[d] - mid_occ[d-1])!
        for d in range(1, len(mid_q)):
            dq = mid_q[d] - mid_q[d-1]
            do = mid_occ[d] - mid_occ[d-1]
            dt_o = mid_tout[d] - mid_tout[d-1]
            # Remove simple exterior proportional shift
            ext = pol.v9_geom.ext_cvs
            if np.sum(ext*ext) > 0:
                slope = float(np.dot(dq, ext) / np.dot(ext, ext))
                dq_c = dq - slope * ext
            else:
                dq_c = dq
            dq_c -= np.median(dq_c)
            err_lvl = dq_c - 70.0 * do
            mad_lvl = float(np.median(np.abs(err_lvl)) * 1.4826)
            cc = float(np.corrcoef(dq_c, do)[0,1]) if np.std(do) > 1e-6 else 0.0
            lines.append(f"  CROSS-DAY MIDDAY d{d+1}-d{d} (dTout={dt_o:+.1f}K): corr(dQ, dOcc)={cc:.3f} | MAD(dQ-70*dOcc)={mad_lvl:.1f}W")
    return "\n".join(lines)

if __name__ == "__main__":
    import multiprocessing
    scs = [
        "ood_b0/minneapolis_1",
        "ood_b4/fairbanks_1",
        "building_train_1/fairbanks_1",
        "ood_b0/phoenix_5",
    ]
    for _sc in scs:
        if _sc.startswith("ood_"):
            diag.pair_directory(_sc)
    t0 = time.monotonic()
    with ProcessPoolExecutor(max_workers=4, mp_context=multiprocessing.get_context("spawn")) as ex:
        for out in ex.map(analyze_one, scs):
            print(out, flush=True)
    print(f"\n[xray-done] elapsed={time.monotonic()-t0:.1f}s", flush=True)
'''


def main():
    from experiments.v8_colab_utils import account, cli, stop_session
    print("[before]", account(), flush=True)
    sname = f"sbx14_{uuid.uuid4().hex[:5]}"
    t0 = time.monotonic()
    try:
        print(cli("new", "-s", sname, "--high-mem", timeout=180), flush=True)
        with tempfile.TemporaryDirectory() as tmp:
            zpath = Path(tmp) / "x14.zip"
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
                zf.writestr("xray14.py", XRAY_SCRIPT)
            bootstrap_and_stage_vm(sname, zpath)
            launcher = Path(tmp) / "launch_x14.py"
            launcher.write_text(
                "import subprocess, sys\n"
                "p = subprocess.run(['/usr/bin/python3', '-u', '/content/work/xray14.py'], capture_output=True, text=True)\n"
                "print(p.stdout, flush=True)\n"
                "if p.stderr:\n"
                "    print(p.stderr, file=sys.stderr, flush=True)\n"
                "if p.returncode != 0:\n"
                "    raise SystemExit(p.returncode)\n"
            )
            print(f"[staged] {time.monotonic()-t0:.1f}s", flush=True)
            print(cli("exec", "-s", sname, "--timeout", "600", "-f", str(launcher), timeout=660), flush=True)
    finally:
        try:
            stop_session(sname)
        except Exception as e:
            print(f"[warn] stop: {e}", flush=True)
        print("[after]", account(), flush=True)


if __name__ == "__main__":
    main()
