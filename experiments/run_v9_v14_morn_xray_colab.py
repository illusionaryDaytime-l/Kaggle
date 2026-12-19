"""3-min 1-VM Diagnostic (`v9_v14_morn_xray`, ~0.01 CU): WHY does `06h` (all 4 eps) and
`minneapolis_1 08-12h` have `e50 = 13-49 W` on true `+70 W` arrivals when `AFT -70 W` is `98.5%` (`e50 = 1.3 W`)?!

Checks simultaneously on Day 2 (`steps 288..863`):
  1. Exact `_reconstruct_exact_hvac` error vs simulator's true per-zone `qh` (`q_hvac_true`)!
  2. Exact `pre_kind` (`0/1/2`) & `d1_w` vs `d2_w` vs `dy_sym` error at `06h` & `10h`!
  3. Causal multi-lag ARX admittance regression (`[dt0, dt1, dt2, t1-294, door_dT, wall_dT, d_qh0, d_qh1, mode_step]`)
     fitted strictly on `d_n == 0` -> measures exact out-of-sample `06h` & `07-12h` `+70 W` error collapse!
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

def run_one(sc: str):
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

    def get_true_occ():
        ts = sim.current_timestamp
        t_end = ts + pd.Timedelta(sim._time_step_sec, unit="s")
        out = np.zeros(pol.n_zones, dtype=np.float64)
        for i, zid in enumerate(pol.zone_ids):
            rname = sim.hvac.get_zones_for_vav(zid)[0]
            out[i] = float(sim._occupancy.average_zone_occupancy(rname, ts, t_end))
        return out

    # Record per-step arrays for offline causal ARX test (steps 0..1151 = 4 days)
    steps = 1152
    nz = pol.n_zones
    eu, ev = pol.v9_geom.edge_u, pol.v9_geom.edge_v
    dc, wc = pol.v9_geom.edge_door_cvs, pol.v9_geom.edge_wall_cvs

    recs = []  # aligned on observer step (t0 -> t1)
    occ_q = []
    qh_true_q = []
    samples_06 = []
    samples_10 = []
    pk_errs = {0: [], 1: [], 2: []}
    sym_errs_06 = []
    lin_errs_06 = []

    for st in range(steps):
        ts = sim.current_timestamp
        local = sim.hvac.schedule._localize_or_convert_timezone(ts)
        minute = local.hour * 60 + local.minute
        day = st // 288
        mode_now = sim.hvac.is_comfort_mode(ts)
        to_z = get_true_occ()
        occ_q.append((day, minute, mode_now, to_z.copy()))
        if len(occ_q) > 6: occ_q.pop(0)

        t0_prev = pol.previous_observed.copy() if pol.previous_observed is not None else None
        n_ev_b = len(pol.v9_hmm.events)
        raw = pol.get_action(obs)
        t1_now = pol.previous_observed.copy() if pol.previous_observed is not None else None

        # Check observer output for this step
        if pol.v9_pde.last_q_raw is not None and t0_prev is not None and t1_now is not None and len(occ_q) >= 3:
            # Find matching occ entry for `pol._v9_last_obs_occ` (BEFORE update it was `_v9_prev_obs_occ`)
            occ_step_val = pol._v9_prev_obs_occ
            # Match qh_true
            qht = qh_true_q[-2] if len(qh_true_q) >= 2 else np.zeros(nz)
            qht_m1 = qh_true_q[-1] if len(qh_true_q) >= 1 else np.zeros(nz)
            qhe = pol.v9_pde.last_qh.copy()
            d_occ, m_occ, md_occ, o_cur = occ_q[-3]
            _, _, md_prv, o_prv = occ_q[-4] if len(occ_q) >= 4 else (0, 0, False, np.zeros(nz))
            # Check sum match
            if int(round(o_cur.sum())) == occ_step_val or (not md_occ and occ_step_val == 0):
                dt = t1_now - t0_prev
                du = t1_now[eu] - t1_now[ev] if eu.size else np.zeros(0)
                door_d = (np.bincount(eu, weights=dc*du, minlength=nz) - np.bincount(ev, weights=dc*du, minlength=nz)) if eu.size else np.zeros(nz)
                wall_d = (np.bincount(eu, weights=wc*du, minlength=nz) - np.bincount(ev, weights=wc*du, minlength=nz)) if eu.size else np.zeros(nz)
                # Also test qh using `ap_next["water_k"]` and `ap_next["out_ahu"]` (1-step fresher sensor!)
                w_diff = abs(float(pol._v9_ap_q[-1]["water_k"]) - float(pol._v9_ap_q[-2]["water_k"])) if len(pol._v9_ap_q) >= 2 else 0.0
                recs.append((
                    d_occ, m_occ, int(md_occ),
                    o_cur.copy(), o_prv.copy(),
                    pol.v9_pde.last_q_raw.copy(),
                    qhe, qht.copy(),
                    dt.copy(), (t1_now - 294.0).copy(),
                    door_d, wall_d,
                    float(sim._weather_controller.get_current_temp(ts)),
                    pol.v9_pde.n_fits_done,
                    qht_m1.copy(), w_diff,
                ))

        if day >= 2 and len(pol.v9_hmm.events) > n_ev_b and len(occ_q) >= 4:
            ev_l = pol.v9_hmm.events[-1]
            for off in (2, 3, 4):
                if len(occ_q) >= off + 1:
                    da, ma, mda, oa = occ_q[-off]
                    _, _, mdb, ob = occ_q[-off-1]
                    if int(round(oa.sum())) == ev_l["occ"] and int(round(oa.sum()-ob.sum())) == ev_l["d_n"]:
                        if ev_l["d_n"] > 0:
                            dz = np.round(oa - ob).astype(int)
                            dg = pol.v9_hmm.last_event_diag
                            h2 = ma // 60
                            for z in np.flatnonzero(dz > 0):
                                err = float(dg["dy_w"][z]) - 70.0 * int(dz[z])
                                pk_errs[ev_l["pre_kind"]].append(abs(err))
                                if h2 == 6 and len(samples_06) < 8:
                                    qht = qh_true_q[-off] if len(qh_true_q) >= off else np.zeros(nz)
                                    qht_p = qh_true_q[-off-1] if len(qh_true_q) >= off+1 else np.zeros(nz)
                                    dqht = float(qht[z] - qht_p[z])
                                    samples_06.append(
                                        f"d{da} {ma//60:02d}:{ma%60:02d} dn=+{ev_l['d_n']} pk={ev_l['pre_kind']} z={z:2d} "
                                        f"dy={dg['dy_w'][z]:+6.1f} (d1={dg['d1_w'][z]:+6.1f}) "
                                        f"dqh_e={dg['dqh'][z]:+6.0f} dqh_t={dqht:+6.0f} (err={dg['dqh'][z]-dqht:+5.0f}) sg={dg['sig_w'][z]:5.1f}"
                                    )
                                if h2 in (9, 10, 11) and abs(err) > 12.0 and len(samples_10) < 6:
                                    qht = qh_true_q[-off] if len(qh_true_q) >= off else np.zeros(nz)
                                    qht_p = qh_true_q[-off-1] if len(qh_true_q) >= off+1 else np.zeros(nz)
                                    dqht = float(qht[z] - qht_p[z])
                                    samples_10.append(
                                        f"d{da} {ma//60:02d}:{ma%60:02d} dn=+{ev_l['d_n']} pk={ev_l['pre_kind']} z={z:2d} "
                                        f"dy={dg['dy_w'][z]:+6.1f} (d1={dg['d1_w'][z]:+6.1f}) "
                                        f"dqh_e={dg['dqh'][z]:+6.0f} dqh_t={dqht:+6.0f} (err={dg['dqh'][z]-dqht:+5.0f}) sg={dg['sig_w'][z]:5.1f}"
                                    )
                        break

        obs, _, _, _, _ = env.step(eval_mod.validate_action(raw, spec))
        # Read true applied per-zone HVAC heat directly from `sim.building.input_q` minus internal_gain & occ!
        qht_now = np.zeros(nz, dtype=np.float64)
        frac = 1.0 if mode_now else float(getattr(sim, "_internal_gain_standby_fraction", 0.2))
        ig_wm2 = float(getattr(sim, "_internal_gain_w_per_m2", 10.0))
        cv_a = (float(sim.building.cv_size_cm) / 100.0) ** 2
        iq = sim.building.input_q
        rdict = sim.building.room_dict
        for i, zid in enumerate(pol.zone_ids):
            rname = sim.hvac.get_zones_for_vav(zid)[0]
            coords = rdict[rname]
            q_tot = float(sum(iq[r, c] for r, c in coords))
            q_ig = ig_wm2 * cv_a * frac * len(coords)
            q_oc = 70.0 * float(to_z[i])
            qht_now[i] = q_tot - q_ig - q_oc
        qh_true_q.append(qht_now)
        if len(qh_true_q) > 6: qh_true_q.pop(0)

    # Analyze exact HVAC reconstruction error on Day 2-3 (by hour bucket)
    # Also test causal ARX model fitted on d_n == 0 (days 0..2 morning) -> evaluated on days 2..3!
    out = [f"\n================ {sc} (nz={nz}, recs={len(recs)}) ================"]
    out.append("  pre_kind |err| p50 (06-12h): " + ", ".join(f"pk={k}: n={len(v)} p50={np.median(v):.1f}W p90={np.quantile(v,0.9):.1f}W" if v else f"pk={k}: n=0" for k,v in pk_errs.items()))
    out.append("  06h arrival samples:")
    for s in samples_06: out.append("    " + s)
    if samples_10:
        out.append("  09-11h >12W err samples:")
        for s in samples_10: out.append("    " + s)

    # Check qh_est vs qh_true diff error by period on day >= 2
    for label, cond in [
        ("06h", lambda d, m, md: d >= 2 and md == 1 and 360 <= m < 420),
        ("07-08h", lambda d, m, md: d >= 2 and md == 1 and 420 <= m < 540),
        ("09-12h", lambda d, m, md: d >= 2 and md == 1 and 540 <= m < 780),
        ("13-18h", lambda d, m, md: d >= 2 and md == 1 and 780 <= m < 1130),
    ]:
        errs_dqh = []
        errs_qh = []
        errs_qh_m1 = []
        wdiffs = []
        for k in range(1, len(recs)):
            r, rp = recs[k], recs[k-1]
            if cond(r[0], r[1], r[2]):
                dqe = r[6] - rp[6]; dqt = r[7] - rp[7]
                errs_dqh.append(np.abs(dqe - dqt))
                errs_qh.append(np.abs(r[6] - r[7]))
                errs_qh_m1.append(np.abs(r[6] - r[14]))
                wdiffs.append(r[15])
        if errs_dqh:
            a = np.concatenate(errs_dqh); b = np.concatenate(errs_qh); bm1 = np.concatenate(errs_qh_m1)
            out.append(f"  qh_recon {label:7s}: |qh_e-qht[-2]| p50={np.median(b):5.1f}W p90={np.quantile(b,0.9):6.1f}W ([-1]={np.median(bm1):5.1f}W) | |dqh_e-dqht| p50={np.median(a):5.1f}W p90={np.quantile(a,0.9):6.1f}W | dw={np.median(wdiffs):.2f}K")

    # Offline causal ARX comparison (strictly train on stationary phi & d_n == 0, evaluate on d>=2 arrivals!)
    if len(recs) > 400:
        phi_id = recs[-1][13]
        idx_phi = [k for k in range(3, len(recs)) if recs[k][13] == phi_id and recs[k-1][13] == phi_id and recs[k-2][13] == phi_id]
        def build_feat(k, mode_kind):
            r, r1, r2 = recs[k], recs[k-1], recs[k-2]
            if mode_kind == "base3":
                return np.stack([r[8], r[9], r[10]], axis=1)  # dt0, t1-294, door_d
            elif mode_kind == "lag6":
                return np.stack([r[8], r1[8], r2[8], r[9], r[10], r[11]], axis=1)  # dt0,1,2, t1-294, door, wall
            elif mode_kind == "lag_qh8":
                return np.stack([r[8], r1[8], r2[8], r[9], r[10], r[11], r[6], r1[6]], axis=1)
            elif mode_kind == "lag_mode9":
                ms0 = np.full(nz, float(r[2] - r1[2])) * pol.v9_geom.area_m2
                ms1 = np.full(nz, float(r1[2] - r2[2])) * pol.v9_geom.area_m2
                return np.stack([r[8], r1[8], r2[8], r[9], r[10], r[11], r[6], ms0, ms1], axis=1)

        for mk in ("base3", "lag6", "lag_qh8", "lag_mode9"):
            # d1 diff on d_n == 0 (strictly causal: use all idx_phi with dn==0 & d<=2 for fit, eval on d==3!)
            # Actually eval on d>=2 using other steps (quick upper bound with dn==0)
            X_tr, Y_tr = [], []
            for k in idx_phi:
                r, r1 = recs[k], recs[k-1]
                dn = int(round((r[3] - r1[3]).sum())) if (r[2] and r1[2]) else (0 if (not r[2] and not r1[2]) else 99)
                if dn == 0 and abs(r[12] - r1[12]) < 0.25:
                    # d2 regression!
                    if k >= 4 and recs[k-2][13] == phi_id:
                        r2 = recs[k-2]
                        dn1 = int(round((r1[3] - r2[3]).sum())) if (r1[2] and r2[2]) else (0 if (not r1[2] and not r2[2]) else 99)
                        if dn1 == 0:
                            fx = build_feat(k, mk) - 2.0*build_feat(k-1, mk) + build_feat(k-2, mk)
                            fy = -(r[5] - 2.0*r1[5] + r2[5])
                            X_tr.append(fx); Y_tr.append(fy)
            if len(X_tr) < 40:
                continue
            X = np.stack(X_tr, axis=0)  # (M, nz, F)
            Y = np.stack(Y_tr, axis=0)  # (M, nz)
            F = X.shape[2]
            W = np.zeros((nz, F))
            for z in range(nz):
                xz = X[:, z, :]; yz = Y[:, z]
                ok = np.abs(yz) < 3000.0
                if ok.sum() < 20: continue
                xz = xz[ok]; yz = yz[ok]
                sc_f = np.maximum(np.std(xz, axis=0), 1e-6)
                xn = xz / sc_f
                wt = np.ones(len(yz))
                for _ in range(3):
                    A = (xn * wt[:,None]).T @ xn + 2.0 * np.eye(F)
                    b = (xn * wt[:,None]).T @ yz
                    wn = np.linalg.solve(A, b)
                    res = np.abs(yz - xn @ wn)
                    wt = np.minimum(1.0, 5.0 / np.maximum(res, 1e-6))
                W[z] = wn / sc_f
            # Evaluate on true +70W arrivals in 06h, 07-12h, and -70W in 13-18h (using true d2!)
            e06, e07, e13, q06_unm = [], [], [], []
            for k in idx_phi:
                r, r1, r2 = recs[k], recs[k-1], recs[k-2]
                if r[0] < 2 or r[2] == 0: continue
                dz = np.round(r[3] - r1[3]).astype(int)
                if int(dz.sum()) == 0: continue
                qc0 = r[5] + np.einsum("ij,ij->i", W, build_feat(k, mk))
                qc1 = r1[5] + np.einsum("ij,ij->i", W, build_feat(k-1, mk))
                qc2 = r2[5] + np.einsum("ij,ij->i", W, build_feat(k-2, mk))
                d1 = qc0 - qc1
                # Compare with previous step slope (minus true prev jump to isolate physics vs detrending!)
                dz_prev = np.round(r1[3] - r2[3]).astype(int) if r1[2] else np.zeros(nz, dtype=int)
                s_prev = (qc1 - qc2) - 70.0 * dz_prev
                dy = d1 - s_prev
                dy -= np.median(dy[dz == 0]) if np.any(dz == 0) else 0.0
                h = r[1] // 60
                for z in np.flatnonzero(dz != 0):
                    er = abs(float(dy[z]) - 70.0 * int(dz[z]))
                    if h == 6: e06.append(er)
                    elif 7 <= h <= 12: e07.append(er)
                    elif 13 <= h <= 18: e13.append(er)
                if h == 6 and np.any(dz == 0):
                    q06_unm.append(float(np.median(np.abs(dy[dz == 0])) * 1.4826))
            def fmt(a):
                if not a: return "n=0"
                ar = np.asarray(a)
                return f"{np.sum(ar<=15)}/{len(ar)}({np.mean(ar<=15)*100:.0f}%,p50={np.median(ar):.1f}W)"
            out.append(f"  ARX {mk:9s} (M={len(X_tr):3d}): 06h={fmt(e06)} [unmMAD={np.median(q06_unm) if q06_unm else 0:.1f}W] | 07-12h={fmt(e07)} | 13-18h={fmt(e13)}")
    return "\n".join(out)

if __name__ == "__main__":
    scs = ["ood_b0/minneapolis_1", "ood_b4/fairbanks_1", "building_train_1/fairbanks_1", "ood_b0/phoenix_5"]
    for s in scs:
        if s.startswith("ood_"): diag.pair_directory(s)
    t0 = time.monotonic()
    with ProcessPoolExecutor(max_workers=4, mp_context=multiprocessing.get_context("spawn")) as ex:
        for res in ex.map(run_one, scs):
            print(res, flush=True)
    print(f"\n[done] {time.monotonic()-t0:.1f}s", flush=True)
'''

def main():
    from experiments.v8_colab_utils import account, cli, stop_session
    compile(SCRIPT, "morn_xray.py", "exec")
    print("[before]", account(), flush=True)
    sname = f"sbmx_{uuid.uuid4().hex[:5]}"
    t0 = time.monotonic()
    try:
        print(cli("new", "-s", sname, "--high-mem", timeout=180), flush=True)
        with tempfile.TemporaryDirectory() as tmp:
            zpath = Path(tmp) / "mx.zip"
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
                zf.writestr("morn_xray.py", SCRIPT)
            bootstrap_and_stage_vm(sname, zpath)
            launcher = Path(tmp) / "run_mx.py"
            launcher.write_text(
                "import subprocess, sys\n"
                "p = subprocess.run(['/usr/bin/python3', '-u', '/content/work/morn_xray.py'], capture_output=True, text=True)\n"
                "print(p.stdout, flush=True)\n"
                "if p.stderr: print(p.stderr, file=sys.stderr, flush=True)\n"
                "if p.returncode != 0: raise SystemExit(p.returncode)\n"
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
