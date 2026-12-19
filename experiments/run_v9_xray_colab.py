"""Ultra-fast 1-VM (~5 min, ~0.05 CU) X-Ray Forensic of `V9_v9_Final` Missed Recall & FPs.

Answers with 100% precision why `V9_v9_Final` gets `z_rec = 0.63-0.77` & `aPred = 28%` of OracleOcc
despite `sig_sym_w = 0.14-0.30 W` (`233-500 sigma`!), AND where `Cool200` / `V9` excess energy sits.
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
import json, math, os, random, sys, time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import numpy as np
import pandas as pd

for _k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[_k] = "1"

ROOT = Path("/content/work")
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "starter-kit"))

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

def _run_one(item):
    for _k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
        os.environ[_k] = "1"
    from experiments import diag_v3_worker as diag
    from experiments.v9_final_v9 import V9FinalPolicy
    from experiments.v9_v12_push import V9v12Cool200Policy
    diag.remote_setup()
    from smart_buildings import evaluate as eval_mod

    tag, sc, steps = item
    folder = (diag.OOD / sc) if sc.startswith("ood_") else (diag.TRAIN / sc)
    random.seed(0); np.random.seed(0)
    env = eval_mod.load_hybrid_environment(folder / "config.gin")
    env.metrics_path = None
    env._occupancy_normalization_constant = 125.0
    spec = env.action_spec()
    meta = eval_mod.create_building_meta_data(env, folder)
    cls = V9v12Cool200Policy if tag == "Cool200" else V9FinalPolicy
    pol = eval_mod.initialize_policy(cls, meta, spec)
    obs, _ = env.reset()
    sim = env.building.simulator

    n_z = pol.n_zones
    eu, ev = pol.v9_geom.edge_u, pol.v9_geom.edge_v
    dc = pol.v9_geom.edge_door_cvs
    # Build per-zone door-neighbor lookup
    door_nbrs = [[] for _ in range(n_z)]
    for u, v, d in zip(eu, ev, dc):
        if d > 0:
            door_nbrs[int(u)].append((int(v), float(d)))
            door_nbrs[int(v)].append((int(u), float(d)))

    prev_true_occ = None
    emp_age = np.zeros(n_z, dtype=int)
    prev_ev_len = 0

    # Counters for missed truly empty zone-steps (13:05 - 18:55)
    tot_emp = 0
    hit_emp = 0
    miss_age12 = 0
    miss_age34 = 0
    miss_pv_hi_risk = 0      # pv >= 0.992 but blocked by risk/streak/card
    miss_pv_95_992 = 0
    miss_pv_80_95 = 0
    miss_pv_50_80 = 0
    miss_pv_lt50 = 0
    miss_pv_lt05 = 0
    miss_first_dep = 0       # w=2: exp_n ~ 1.0 (missed 1 of 2 departures!)
    miss_both_dep = 0        # w=2: exp_n ~ 2.0 (missed both!)

    # Missed whole-AHU shutoffs
    ahu_true_emp = 0
    ahu_hit = 0
    ahu_miss_by_k = {1: 0, 2: 0, 3: 0, 4: 0}

    # True departure event X-ray (aligned with HMM event `ap_q[-2]`: 1 step lag!)
    dep_queue = []  # store (minute, d_true_vec, t_vec, latched_vec)
    ev_tot = ev_clean_hit = 0
    ev_miss_by_cause = dict(dn_ge2=0, hour_bd=0, high_qh=0, high_qn=0, door_dt=0, pre_lt2=0, err_gt20w=0, sig_too_big=0)
    ev_err_by_qh = {k: [] for k in ("0_300", "300_1k", "1k_3k", "3k+")}
    ev_sig_by_qh = {k: [] for k in ("0_300", "300_1k", "1k_3k", "3k+")}
    ev_err_by_door_dt = {k: [] for k in ("0", "0_5", "5_20", "20+")}
    q_err_by_hour_bd = {"bd": [], "non_bd": []}
    # Bridge check: on missed departures, is `q[t+2] - q[t-1] - 3*c_pre` close to -70 W?!
    pending_bridges = []
    bridge_hits = bridge_tot = 0

    # FP X-ray
    fp_tot = 0
    fp_samples = []

    # Thermal margin check (`06:30-18:30` on truly occupied zones)
    occ_margin_heat = []
    occ_margin_cool = []

    for st in range(steps):
        ts = sim.current_timestamp
        local = sim.hvac.schedule._localize_or_convert_timezone(ts)
        minute = local.hour * 60 + local.minute
        true_occ = get_true_zone_occ(sim, pol) if (360 <= minute < 1140) else None
        if true_occ is not None:
            _zt = sim.building.get_zone_average_temps()
            cur_t = np.array([float(_zt[sim.hvac.get_zones_for_vav(zid)[0]]) for zid in pol.zone_ids], dtype=np.float64)
        else:
            cur_t = None
        raw = pol.get_action(obs)

        if true_occ is not None:
            emp = true_occ <= 0.0
            emp_age = np.where(emp, emp_age + 1, 0)
            if 785 <= minute < 1135:
                tsum = float(np.sum(true_occ))
                w_sl = max(1, pol.v9_hmm.w_slots)
                if 0.0 < tsum < w_sl * n_z:
                    pv = pol._v9_p_vac_now
                    en = pol._v9_exp_n_now
                    lm = pol._v9_latched_mask
                    tot_emp += int(np.sum(emp))
                    hit_emp += int(np.sum(emp & lm))
                    miss = emp & (~lm)
                    for z in np.flatnonzero(miss):
                        ag = int(emp_age[z])
                        if ag <= 2: miss_age12 += 1
                        elif ag <= 4: miss_age34 += 1
                        pz = float(pv[z])
                        if pz >= 0.992: miss_pv_hi_risk += 1
                        elif pz >= 0.95: miss_pv_95_992 += 1
                        elif pz >= 0.80: miss_pv_80_95 += 1
                        elif pz >= 0.50: miss_pv_50_80 += 1
                        else:
                            miss_pv_lt50 += 1
                            if pz < 0.05: miss_pv_lt05 += 1
                        if w_sl >= 2:
                            if 0.6 <= en[z] <= 1.4: miss_first_dep += 1
                            elif en[z] > 1.4: miss_both_dep += 1
                    # FPs
                    fps = (~emp) & lm
                    if np.any(fps):
                        fp_tot += int(np.sum(fps))
                        if len(fp_samples) < 12:
                            for z in np.flatnonzero(fps):
                                ddt = max((d * abs(float(cur_t[z] - cur_t[nb])) for nb, d in door_nbrs[z]), default=0.0) if cur_t is not None else 0.0
                                has_l_nb = any(bool(lm[nb]) for nb, _ in door_nbrs[z])
                                diag = pol.v9_hmm.last_event_diag or {}
                                dy = float(diag["dy_w"][z]) if "dy_w" in diag else 0.0
                                dqh = float(diag["dqh"][z]) if "dqh" in diag else 0.0
                                fp_samples.append(dict(
                                    day=st//288, hr=round(minute/60,2), z=int(z),
                                    occ_tot=int(tsum), true_z=int(true_occ[z]),
                                    pv=round(float(pv[z]),5), door_dt=round(ddt,1),
                                    l_nb=has_l_nb, dy=round(dy,1), dqh=round(dqh,0),
                                ))
                    # Whole-AHU shutoffs
                    for ai, grp in enumerate(pol.groups):
                        if grp.size and bool(np.all(emp[grp])):
                            ahu_true_emp += 1
                            if pol._v9_ahu_off[ai]:
                                ahu_hit += 1
                            else:
                                nm = int(np.sum(~lm[grp]))
                                ahu_miss_by_k[min(4, max(1, nm))] += 1

            # Track true departure vector (to align with 1-step-delayed HMM event)
            if prev_true_occ is not None and 780 <= minute < 1135:
                dt_vec = true_occ - prev_true_occ
                dep_queue.append((minute, dt_vec.copy(), cur_t.copy() if cur_t is not None else None, pol._v9_latched_mask.copy()))
                if len(dep_queue) > 4:
                    dep_queue.pop(0)
            prev_true_occ = true_occ.copy()

            # Check if HMM just processed a new departure event!
            evs = pol.v9_hmm.events
            if len(evs) > prev_ev_len and 785 <= minute < 1135:
                ev_o = evs[-1]
                if ev_o["d_n"] < 0 and len(dep_queue) >= 2:
                    # Match exact d_n in dep_queue
                    matched = None
                    for mq in reversed(dep_queue):
                        if int(round(float(np.sum(mq[1])))) == int(ev_o["d_n"]):
                            matched = mq
                            break
                    diag = pol.v9_hmm.last_event_diag
                    if matched is not None and diag and "dy_w" in diag:
                        m_min, dt_v, mt, mlm = matched
                        dn_abs = abs(int(ev_o["d_n"]))
                        is_bd = (m_min % 60) in (0, 5)
                        dy_w = diag["dy_w"]; sig_w = diag["sig_w"]
                        dqh = np.abs(diag["dqh"]); dqn = np.abs(diag["dqn"])
                        pk = int(ev_o["pre_kind"])
                        # Record quiet-zone errors too
                        q_unm = (dt_v == 0) & (~mlm)
                        if np.any(q_unm):
                            arr = np.abs(dy_w[q_unm])
                            q_err_by_hour_bd["bd" if is_bd else "non_bd"].append(float(np.percentile(arr, 90)))
                            for z in np.flatnonzero(q_unm):
                                qv = float(dqh[z])
                                bk = "0_300" if qv < 300 else ("300_1k" if qv < 1000 else ("1k_3k" if qv < 3000 else "3k+"))
                                if len(ev_err_by_qh[bk]) < 2000:
                                    ev_err_by_qh[bk].append(float(abs(dy_w[z])))
                                    ev_sig_by_qh[bk].append(float(sig_w[z]))
                                ddt = max((d * abs(float(mt[z] - mt[nb])) for nb, d in door_nbrs[z]), default=0.0) if mt is not None else 0.0
                                dbk = "0" if ddt < 0.2 else ("0_5" if ddt < 5.0 else ("5_20" if ddt < 20.0 else "20+"))
                                if len(ev_err_by_door_dt[dbk]) < 2000:
                                    ev_err_by_door_dt[dbk].append(float(abs(dy_w[z])))

                        # Check true departed zones
                        ks = np.arange(pol.v9_hmm.w_slots + 1, dtype=float)
                        en_bef = ev_o["p_before"] @ ks
                        en_aft = pol.v9_hmm.exp_n
                        for z in np.flatnonzero(dt_v < -0.5):
                            ev_tot += 1
                            m_true = int(round(-dt_v[z]))
                            dm_hat = float(en_bef[z] - en_aft[z])
                            if dm_hat >= m_true - 0.15:
                                ev_clean_hit += 1
                            else:
                                err_w = abs(float(dy_w[z]) + 70.0 * m_true)
                                sw = float(sig_w[z])
                                ddt = max((d * abs(float(mt[z] - mt[nb])) for nb, d in door_nbrs[z]), default=0.0) if mt is not None else 0.0
                                if dn_abs >= 2: ev_miss_by_cause["dn_ge2"] += 1
                                if is_bd: ev_miss_by_cause["hour_bd"] += 1
                                if float(dqh[z]) >= 800: ev_miss_by_cause["high_qh"] += 1
                                if float(dqn[z]) >= 80: ev_miss_by_cause["high_qn"] += 1
                                if ddt >= 5.0: ev_miss_by_cause["door_dt"] += 1
                                if pk < 2: ev_miss_by_cause["pre_lt2"] += 1
                                if err_w > 20.0: ev_miss_by_cause["err_gt20w"] += 1
                                if err_w <= 15.0 and sw >= 18.0: ev_miss_by_cause["sig_too_big"] += 1
                                if ev_o["idx"] >= 2 and ev_o["c_pre"] is not None:
                                    pending_bridges.append((ev_o["idx"], int(z), m_true, float(ev_o["c_pre"][z])))
            prev_ev_len = len(evs)

            # Evaluate 2-step bridges on missed departures once q_hist reaches idx+2
            qh_len = len(pol.v9_hmm.q_hist)
            keep_b = []
            for idx_e, z_e, mt_e, cp_e in pending_bridges:
                if qh_len > idx_e + 2:
                    q_br = float(pol.v9_hmm.q_hist[idx_e + 2][z_e] - pol.v9_hmm.q_hist[idx_e - 1][z_e]) - 3.0 * cp_e
                    bridge_tot += 1
                    if abs(q_br + 70.0 * mt_e) < 18.0:
                        bridge_hits += 1
                elif qh_len >= idx_e:
                    keep_b.append((idx_e, z_e, mt_e, cp_e))
            pending_bridges = keep_b

            # Thermal comfort band margin during steady occupied hours (07:00-17:00)
            if cur_t is not None and 420 <= minute < 1020:
                occ_z = true_occ > 0
                if np.any(occ_z):
                    to = cur_t[occ_z]
                    lo0, hi0 = pol.comfort_band
                    if float(np.mean(to)) < 0.5*(lo0+hi0):
                        occ_margin_heat.append(float(np.median(to - lo0)))
                    else:
                        occ_margin_cool.append(float(np.median(hi0 - to)))
        else:
            prev_true_occ = None
            emp_age.fill(0)
            dep_queue.clear()
            prev_ev_len = 0
            pending_bridges.clear()

        obs, _, _, _, _ = env.step(eval_mod.validate_action(raw, spec))

    def _p(arr):
        if not arr: return (0, 0.0, 0.0, 0.0)
        a = np.asarray(arr)
        return (len(a), round(float(np.median(a)), 2), round(float(np.percentile(a, 90)), 2), round(float(np.percentile(a, 99)), 2))

    return dict(
        tag=tag, scenario=sc, steps=steps, w_slots=pol.v9_hmm.w_slots, n_zones=n_z,
        tot_emp=tot_emp, hit_emp=hit_emp, z_rec=round(hit_emp/max(1,tot_emp), 4),
        miss_breakdown=dict(
            age12=miss_age12, age34=miss_age34,
            pv_hi_risk=miss_pv_hi_risk, pv_95_992=miss_pv_95_992,
            pv_80_95=miss_pv_80_95, pv_50_80=miss_pv_50_80,
            pv_lt50=miss_pv_lt50, pv_lt05=miss_pv_lt05,
            w2_missed_1=miss_first_dep, w2_missed_2=miss_both_dep,
        ),
        ahu=dict(true_emp=ahu_true_emp, hit=ahu_hit, miss_by_k=ahu_miss_by_k),
        dep_events=dict(
            tot=ev_tot, hit=ev_clean_hit, hit_rate=round(ev_clean_hit/max(1,ev_tot), 4),
            miss_causes=ev_miss_by_cause,
            bridge_tot=bridge_tot, bridge_hits=bridge_hits,
        ),
        quiet_err_by_qh={k: _p(v) for k, v in ev_err_by_qh.items()},
        assumed_sig_by_qh={k: _p(v) for k, v in ev_sig_by_qh.items()},
        quiet_err_by_door_dt={k: _p(v) for k, v in ev_err_by_door_dt.items()},
        hour_bd_p90={k: _p(v) for k, v in q_err_by_hour_bd.items()},
        fp_tot=fp_tot, fp_samples=fp_samples,
        margin_heat_k=round(float(np.median(occ_margin_heat)), 3) if occ_margin_heat else None,
        margin_cool_k=round(float(np.median(occ_margin_cool)), 3) if occ_margin_cool else None,
    )

def main():
    import multiprocessing
    stage = Path("/content/work/v9_xray")
    cfg = json.loads(Path(sys.argv[1]).read_text())
    out_dir = stage / "out"; out_dir.mkdir(parents=True, exist_ok=True)
    # Run diag.remote_setup & generate OOD directories once in main process before spawning workers!
    from experiments import diag_v3_worker as diag
    diag.remote_setup()
    for sc in sorted({sc for _, sc, _ in cfg["tasks"] if sc.startswith("ood_")}):
        diag.pair_directory(sc)
    with ProcessPoolExecutor(max_workers=4, mp_context=multiprocessing.get_context("spawn")) as ex:
        futs = [ex.submit(_run_one, it) for it in cfg["tasks"]]
        for fut in as_completed(futs):
            r = fut.result()
            fn = f"{r['tag']}__{r['scenario'].replace('/', '__')}.json"
            (out_dir / fn).write_text(json.dumps(r, indent=2))
            print(f"[done] {fn} zR={r['z_rec']} fp={r['fp_tot']} ev_hit={r['dep_events']['hit_rate']}", flush=True)

if __name__ == "__main__":
    main()
'''

def main():
    from experiments.v8_colab_utils import account, cli, read_json, retry, stop_session
    compile(XRAY_WORKER, "xray_worker.py", "exec")
    tasks = [
        ("V9", "ood_b0/minneapolis_1", 4032),
        ("V9", "ood_b4/fairbanks_1", 4032),
        ("V9", "building_train_1/fairbanks_1", 4032),
        ("Cool200", "ood_b0/phoenix_5", 8640),  # full 30d to catch exact fp=69 event!
    ]
    stage_dir = ROOT / "results/v9_xray"
    stage_dir.mkdir(parents=True, exist_ok=True)
    sname = f"sbxray_{uuid.uuid4().hex[:5]}"
    remote_stage = "/content/work/v9_xray"
    print("[before]", account(), flush=True)
    try:
        print(cli("new", "-s", sname, "--high-mem", timeout=180), flush=True)
        with tempfile.TemporaryDirectory() as tmp:
            zp = Path(tmp) / "xray.zip"
            with zipfile.ZipFile(zp, "w", zipfile.ZIP_DEFLATED) as zf:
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
                    "results/v3_diagnostic/ood10_spec.json",
                ]:
                    zf.write(ROOT / rel, rel)
                zf.writestr("v9_xray/worker.py", XRAY_WORKER)
            bootstrap_and_stage_vm(sname, zp)
        t0 = time.monotonic()
        launch_bg_job(sname, {"tasks": tasks}, "xr", remote_stage)
        wait_bg_job(sname, "xr", remote_stage, timeout_s=1800)
        for fn in sorted(cli("ls", "-s", sname, f"{remote_stage}/out").splitlines()):
            if fn.endswith(".json"):
                retry(lambda f=fn: cli("download", "-s", sname, f"{remote_stage}/out/{f}", stage_dir / f))
        print(f"[done] Downloaded X-ray results in {time.monotonic()-t0:.1f}s", flush=True)
    finally:
        try:
            stop_session(sname)
        except Exception as exc:
            print(f"[warn] stop: {exc}", flush=True)
        print("[after]", account(), flush=True)

    for p in sorted(stage_dir.glob("*.json")):
        r = read_json(p)
        print(f"\n================ {r['tag']} :: {r['scenario']} (w={r['w_slots']}, nz={r['n_zones']}, zR={r['z_rec']}, fp={r['fp_tot']}) ================")
        print(f"  emp: {r['hit_emp']}/{r['tot_emp']} | miss_bd={r['miss_breakdown']}")
        print(f"  ahu: {r['ahu']}")
        print(f"  dep_events: {r['dep_events']}")
        print(f"  quiet_err_by_qh (n,med,p90,p99 W): {r['quiet_err_by_qh']}")
        print(f"  assumed_sig_by_qh (W):             {r['assumed_sig_by_qh']}")
        print(f"  quiet_err_by_door_dt (W):          {r['quiet_err_by_door_dt']}")
        print(f"  hour_bd_p90 (W):                   {r['hour_bd_p90']}")
        print(f"  margins (K): heat={r['margin_heat_k']} cool={r['margin_cool_k']}")
        if r["fp_samples"]:
            print(f"  fp_samples[:5]: {r['fp_samples'][:5]}")

if __name__ == "__main__":
    main()
