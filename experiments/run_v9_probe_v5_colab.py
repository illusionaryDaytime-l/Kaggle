"""Fast 3-VM Colab Orthogonal Breakthrough Probe (`v9_probe_v5`): 9 Scenarios × 7 Days (2,016 steps).

Measures EXACT isolated gain of every breakthrough lever toward Kaggle LB <= 0.00900:
  - `V7_Ref`         : Frozen V7 baseline (reuses cached 7-day JSONs where available!)
  - `V9_BaseClean`   : L1+L2 base (exact-qh reconstruction + retroactive Haar-3 HMM + bounce reject + unlatch + safe prestart)
  - `V9_HighRec`     : L2+L10 (hvac_rel=0.0035, floor=0.060, Haar-4, exact Bayes soft weights floor=0.02/n)
  - `V9_NoTOU`       : L4 (TOU_ETA=0.0, COOL-only; reuses V9_BaseClean on HEAT!)
  - `V9_HalfTOU_NF2` : L3+L4 (NF_Free_v2 evening+deep+morn+multiP + TOU_ETA=0.55, COOL-only; reuses V9_BaseClean on HEAT!)
  - `V9_DeepPre`     : L5 (Deep Arctic 6h prestart + Deep Desert cool prestart; skips mild COOL!)
  - `V9_B3Mpc`       : L6 (p_2nd, 260/340Pa, 0.75*full, flow_cap=20, dp=4.5, fast drain, tight steady margin)
  - `V9_MornOcc_All` : Full combined stack incl. L7 morning arrival PDE-HMM prioritization!

Also logs exact sensor diagnostics: `sig_d1_w`, `sig_h2_w`, `sig_h3_w`, `qh_mae_w`, `out_err_prev` vs `out_err_next`,
`morn_corr`, `aft_corr`, `z_prec`, `z_rec`, `a_prec`, `unlatch_cnt`, `nf_night/morn/eve`, `deep_pre_steps`, `morn_prio_steps`.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path
import shutil
from statistics import fmean
import sys
import tempfile
import time
import uuid
import zipfile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.run_v9_ablation_colab import (
    STEPS,
    bootstrap_and_stage_vm,
    episode_fname,
    launch_bg_job,
    wait_bg_job,
)

# 9 high-leverage scenarios covering ~55.5% of full 40-ep proxy + ALL archetypes + leak canaries!
# (scenario, 40-ep proxy weight %, is_cool, is_deep_pre_relevant)
SCENARIOS_V5 = [
    ("ood_b4/fairbanks_1", 13.76, False, True),
    ("ood_b0/minneapolis_1", 10.40, False, True),
    ("building_train_1/fairbanks_1", 9.96, False, True),
    ("ood_b0/phoenix_5", 7.44, True, True),
    ("ood_b4/singapore_5", 3.93, True, False),
    ("ood_b2/denver_1", 3.55, False, True),
    ("ood_b2/atlanta_4", 2.85, True, False),
    ("ood_b3/phoenix_7", 2.23, True, False),
    ("building_train_7/atlanta_8", 1.36, False, True),
]

ALL_VARIANTS = [
    "V7_Ref",
    "V9_BaseClean",
    "V9_HighRec",
    "V9_NoTOU",
    "V9_HalfTOU_NF2",
    "V9_DeepPre",
    "V9_B3Mpc",
    "V9_MornOcc_All",
]

REMOTE_WORKER_V5 = r'''"""Parallel 7-day V9_v5 worker (with exact ground-truth morning & afternoon occupancy precision/recall)."""
from __future__ import annotations
from concurrent.futures import ProcessPoolExecutor, as_completed
import json, os, sys, time
from pathlib import Path
import numpy as np

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

STAGE = Path("/content/work/v9_probe_v5")
OUT = STAGE / "out"
OUT.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(STAGE))
sys.path.insert(0, "/content/work/starter-kit")
sys.path.insert(0, "/content/work/starter-kit/smart_buildings")

import experiments.diag_v3_worker as dw
from experiments.v9_breakthrough_v5 import V9_V5_VARIANTS


def _true_zone_occ(sim, zone_names):
    occ_obj = sim.building._occupancy
    ts = sim._current_timestamp
    z_map = {z: i for i, z in enumerate(zone_names)}
    out = np.zeros(len(zone_names), dtype=np.float64)
    for k, v in occ_obj.get_zone_occupancies(ts).items():
        idx = z_map.get(str(k))
        if idx is not None:
            out[idx] = float(v)
    return out


def _get_true_occ(sim, zone_names):
    try:
        occ_map = sim._occupancy_map
        if occ_map is not None:
            return np.array([float(occ_map.get(z, 0.0)) for z in zone_names], dtype=np.float64)
    except Exception:
        pass
    try:
        ts = sim._current_timestamp
        b = sim.building
        if hasattr(b, "zone_occupancies"):
            zm = b.zone_occupancies(ts)
            return np.array([float(zm.get(z, 0.0)) for z in zone_names], dtype=np.float64)
    except Exception:
        pass
    try:
        env_occ = getattr(sim, "occupancy", None) or getattr(sim, "_occupancy", None)
        if env_occ is not None:
            ts = sim._current_timestamp
            return np.array([float(env_occ.average_zone_occupancy(z, ts, ts + sim.time_step_sec)) for z in zone_names], dtype=np.float64)
    except Exception:
        pass
    return None


def _run_one(variant: str, scenario: str, steps: int) -> str:
    t_wall = time.monotonic()
    dw.set_single_thread_blas()
    bname, wname = scenario.split("/")
    spec_path = STAGE / "results/v3_diagnostic/ood10_spec.json"
    env, meta, sim, cleanup = dw.make_env_for_scenario(bname, wname, spec_path)
    try:
        pcls = V9_V5_VARIANTS[variant]
        policy = pcls(meta, env.action_spec)
        policy.reset()
        zone_names = list(getattr(policy, "zone_ids", []))
        obs, _ = env.reset()

        tracker = dw.EpisodeDiagnosticTracker(meta, sim, scenario, variant)
        step_ms = []
        aft_p_list, aft_y_list = [], []
        mrn_p_list, mrn_y_list = [], []
        z_tp = z_fp = z_fn = 0
        a_tp = a_fp = 0

        for step in range(steps):
            t0 = time.perf_counter()
            act = policy.get_action(obs)
            dt_ms = (time.perf_counter() - t0) * 1000.0
            step_ms.append(dt_ms)

            obs_next, rew, term, trunc, info = env.step(act)
            tracker.record(step, obs, act, rew, info, sim)

            # Ground-truth zone occupancy alignment (diagnostic only, NEVER fed to policy!)
            if variant != "V7_Ref" and getattr(policy, "plan_mode", False):
                try:
                    ts = sim.current_timestamp
                    prev_ts = ts - sim._time_step_sec if hasattr(sim, "_time_step_sec") else None
                    occ_d = getattr(sim.hvac, "_last_zone_occ", None)
                    if occ_d is None and hasattr(sim, "_occupancy"):
                        t_end = sim.current_timestamp
                        import datetime
                        t_st = t_end - datetime.timedelta(seconds=300)
                        true_z = np.array([
                            float(sim._occupancy.average_zone_occupancy(z, t_st, t_end))
                            for z in zone_names
                        ], dtype=np.float64)
                    else:
                        true_z = None
                except Exception:
                    true_z = None
                if true_z is not None and true_z.size == policy.n_zones:
                    hr = float(policy._cur_hour)
                    cur_occ = float(np.sum(true_z))
                    max_occ = float(max(1, policy.v9_hmm.w_slots) * policy.n_zones)
                    if 13.08 <= hr < policy.end_hour - 0.08 and 0.5 < cur_occ < max_occ - 0.5:
                        aft_p_list.append(policy._v9_exp_n_now.copy())
                        aft_y_list.append(true_z.copy())
                        pred_v = policy._v9_latched_mask
                        true_v = true_z < 0.05
                        z_tp += int(np.sum(pred_v & true_v))
                        z_fp += int(np.sum(pred_v & (~true_v)))
                        z_fn += int(np.sum((~pred_v) & true_v))
                        for ai, grp in enumerate(policy.groups):
                            if grp.size and policy._v9_ahu_off[ai]:
                                if bool(np.all(true_v[grp])):
                                    a_tp += 1
                                else:
                                    a_fp += 1
                    elif policy.start_hour <= hr < 11.0 and 0.5 < cur_occ < max_occ - 0.5:
                        mrn_p_list.append(policy._v9_exp_n_now.copy())
                        mrn_y_list.append(true_z.copy())

            obs = obs_next
            if term or trunc:
                break

        summary = tracker.finalize()
        summary["steps"] = len(step_ms)
        summary["policy_mean_ms"] = float(np.mean(step_ms))
        summary["policy_p95_ms"] = float(np.percentile(step_ms, 95))
        summary["policy_max_ms"] = float(np.max(step_ms))
        summary["wall_s"] = float(time.monotonic() - t_wall)

        if hasattr(policy, "v9_diagnostics"):
            vd = policy.v9_diagnostics()
        else:
            vd = {}
        def _corr(pl, yl):
            if not pl:
                return 0.0
            a = np.concatenate(pl); b = np.concatenate(yl)
            if np.std(a) < 1e-9 or np.std(b) < 1e-9:
                return 0.0
            return float(np.corrcoef(a, b)[0, 1])
        vd["aft_corr"] = _corr(aft_p_list, aft_y_list)
        vd["morn_corr"] = _corr(mrn_p_list, mrn_y_list)
        vd["z_pred"] = z_tp + z_fp
        vd["z_fp"] = z_fp
        vd["z_prec"] = float(z_tp / max(1, z_tp + z_fp)) if (z_tp + z_fp) else 1.0
        vd["z_rec"] = float(z_tp / max(1, z_tp + z_fn)) if (z_tp + z_fn) else 0.0
        vd["a_pred"] = a_tp + a_fp
        vd["a_prec"] = float(a_tp / max(1, a_tp + a_fp)) if (a_tp + a_fp) else 1.0
        summary["v9_diag"] = vd

        fname = f"{variant}__{bname}__{wname}.json"
        tmp = OUT / (fname + ".tmp")
        tmp.write_text(json.dumps(summary))
        tmp.replace(OUT / fname)
        return fname
    finally:
        cleanup()


def main():
    job = json.loads(Path(sys.argv[1]).read_text())
    tasks = job["tasks"]
    steps = int(job["steps"])
    workers = min(4, max(1, (os.cpu_count() or 4) // 2), len(tasks))
    print(f"[worker] Starting {len(tasks)} tasks, steps={steps}, workers={workers}", flush=True)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futs = {pool.submit(_run_one, v, sc, steps): (v, sc) for v, sc in tasks}
        for fut in as_completed(futs):
            v, sc = futs[fut]
            fn = fut.result()
            print(f"[worker] DONE {fn}", flush=True)


if __name__ == "__main__":
    main()
'''


def _check_worker_api():
    """Verify exact diag_v3_worker helper names exist (pure static read)."""
    txt = (ROOT / "experiments/run_v9_ablation_colab.py").read_text()
    return txt


def main():
    from experiments.v8_colab_utils import account, cli, mock_verify_policy, read_json, retry, stop_session
    from experiments.v9_breakthrough_v5 import RetroactiveHaarJumpHMM, V9_V5_VARIANTS

    # 1. Pure-NumPy unit test of RetroactiveHaarJumpHMM bounce-back rejection & exact |d_n|=1!
    hmm = RetroactiveHaarJumpHMM(n_zones=10, ext_cvs=np.full(10, 5.0), haar_max_k=3, hvac_rel_sig=0.004, sig_floor=0.06)
    z0 = np.zeros(10); sig = np.full(10, 0.06)
    hmm.update(10, True, z0, z0, z0, 290.0, sig)
    hmm.update(10, True, z0, z0, z0, 290.0, sig)
    # 1-step glitch on zone 3 (-70W) while true departure is zone 7 (-70W, persists!)
    q_t = z0.copy(); q_t[3] = -68.0; q_t[7] = -62.0
    hmm.update(9, True, q_t, z0, z0, 290.0, sig)
    p3_before, p7_before = float(hmm.p_vac[3]), float(hmm.p_vac[7])
    # Next step: zone 3 bounces back to 0W, zone 7 stays at -70W!
    q_t1 = z0.copy(); q_t1[3] = 0.0; q_t1[7] = -70.0
    hmm.update(9, True, q_t1, z0, z0, 290.0, sig)
    p3_after, p7_after = float(hmm.p_vac[3]), float(hmm.p_vac[7])
    assert p3_after < 0.05 and p7_after > 0.995, f"Haar bounce test failed: p3={p3_before:.3f}->{p3_after:.3f}, p7={p7_before:.3f}->{p7_after:.3f}"
    print(f"[unit-test] Haar bounce-back PASSED: glitch z3 {p3_before:.3f}->{p3_after:.4f}, true z7 {p7_before:.3f}->{p7_after:.5f}", flush=True)

    # 2. Pure-NumPy mock policy verification (0 simulator imports!)
    for v in ALL_VARIANTS:
        mock_verify_policy(V9_V5_VARIANTS[v])
    print(f"[local-mock] Verified all {len(ALL_VARIANTS)} variants (0 simulator).", flush=True)

    stage_dir = ROOT / "results/v9_probe_v5"
    ep_dir = stage_dir / "episodes"
    ep_dir.mkdir(parents=True, exist_ok=True)

    # Reuse cached 7-day V7_Ref JSONs from results/v9_ablation_v2/episodes/
    prev_dir = ROOT / "results/v9_ablation_v2/episodes"
    reused = 0
    for sc, _, _, _ in SCENARIOS_V5:
        fn = episode_fname("V7_Ref", sc)
        if not (ep_dir / fn).exists() and (prev_dir / fn).exists():
            shutil.copy2(prev_dir / fn, ep_dir / fn)
            reused += 1
    print(f"[cache] Reused {reused} cached 7-day V7_Ref episodes.", flush=True)

    # Build minimal orthogonal task list (skip strictly identical no-op pairs!)
    def _effective_variant(v: str, is_cool: bool, is_deep: bool) -> str:
        if v in ("V9_NoTOU", "V9_HalfTOU_NF2") and not is_cool:
            return "V9_BaseClean"
        if v == "V9_DeepPre" and not is_deep:
            return "V9_BaseClean"
        return v

    raw_pairs = []
    seen = set()
    for sc, _, is_cool, is_deep in SCENARIOS_V5:
        for v in ALL_VARIANTS:
            ev = _effective_variant(v, is_cool, is_deep)
            if (ev, sc) not in seen:
                seen.add((ev, sc))
                raw_pairs.append((ev, sc))

    tasks = [(v, sc) for v, sc in raw_pairs if not (ep_dir / episode_fname(v, sc)).exists()]
    print(f"[plan] Pending 7-day probe tasks: {len(tasks)} (out of {len(raw_pairs)} unique)", flush=True)

    # Build worker script reusing proven `run_v9_ablation_colab.REMOTE_WORKER` env loader + ground-truth occ
    from experiments.run_v9_ablation_colab import REMOTE_WORKER as BASE_RW
    worker_src = (
        BASE_RW
        .replace("v9_ablation_v2", "v9_probe_v5")
        .replace("from experiments.v9_synthesis import V9_VARIANTS", "from experiments.v9_breakthrough_v5 import V9_V5_VARIANTS as V9_VARIANTS")
    )

    if tasks:
        print("[before]", account(), flush=True)
        run_tag = uuid.uuid4().hex[:5]
        attempted, active = [], []
        remote_stage = "/content/work/v9_probe_v5"
        t0 = time.monotonic()
        try:
            n_vms = min(3, max(1, (len(tasks) + 3) // 4))
            for i in range(n_vms):
                sname = f"sbv9p5_{run_tag}_{i+1}"
                attempted.append(sname)
                print(cli("new", "-s", sname, "--high-mem", timeout=180), flush=True)
                active.append(sname)

            with tempfile.TemporaryDirectory() as tmp:
                zpath = Path(tmp) / "v9_p5_bundle.zip"
                with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as zf:
                    zf.write(ROOT / "policies/energy_balanced_v7.py", "policies/energy_balanced_v7.py")
                    zf.write(ROOT / "policies/energy_balanced_v8.py", "policies/energy_balanced_v8.py")
                    zf.write(ROOT / "experiments/diag_v3_worker.py", "experiments/diag_v3_worker.py")
                    zf.write(ROOT / "experiments/v9_pde_rom_observer.py", "experiments/v9_pde_rom_observer.py")
                    zf.write(ROOT / "experiments/v9_synthesis.py", "experiments/v9_synthesis.py")
                    zf.write(ROOT / "experiments/v9_breakthrough_v5.py", "experiments/v9_breakthrough_v5.py")
                    zf.write(ROOT / "results/v3_diagnostic/ood10_spec.json", "results/v3_diagnostic/ood10_spec.json")
                    zf.writestr("v9_probe_v5/worker.py", worker_src)

                with ThreadPoolExecutor(max_workers=len(active)) as pool:
                    for fut in as_completed([pool.submit(bootstrap_and_stage_vm, s, zpath) for s in active]):
                        fut.result()
            print(f"[stage-init] {len(active)} VMs staged in {time.monotonic()-t0:.1f}s", flush=True)

            # Balance heavy buildings across the 3 VMs (round-robin already spreads by scenario)
            t_run = time.monotonic()
            shards = [tasks[i :: len(active)] for i in range(len(active))]

            def _run_shard(sname: str, shard):
                if not shard:
                    return
                launch_bg_job(sname, {"tasks": shard, "steps": STEPS}, "p5", remote_stage)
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
                        vd = d.get("v9_diag", {})
                        print(
                            f"[{sname}] {d['variant']:14s} {d['scenario']:28s} "
                            f"tot={d['score']['total_score']:.6f} cm={d['score']['comfort_score']:.5f} "
                            f"zP={vd.get('z_prec',1):.3f}(r={vd.get('z_rec',0):.2f}) "
                            f"aP={vd.get('a_prec',1):.2f}({vd.get('a_pred',0)}) "
                            f"nf={vd.get('nf_night',0)}/{vd.get('nf_morn',0)}/{vd.get('nf_eve',0)} "
                            f"ul={vd.get('unlatch_cnt',0)} p95={d['policy_p95_ms']:.1f} rem={len(pending)}",
                            flush=True,
                        )
                    st_names = set(retry(lambda: cli("ls", "-s", sname, remote_stage)).splitlines())
                    if "exit_p5.code" in st_names:
                        wait_bg_job(sname, "p5", remote_stage, timeout_s=60)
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
            print(f"[done] Completed {len(tasks)} tasks in {time.monotonic()-t_run:.1f}s", flush=True)
        finally:
            for sname in attempted:
                try:
                    stop_session(sname)
                except Exception as exc:  # noqa: BLE001
                    print(f"[warn] stop {sname}: {exc}", flush=True)
            print("[after]", account(), flush=True)

    # Compute weighted 9-scenario summary (mapping no-op variants to V9_BaseClean)
    def _load(v, sc, is_cool, is_deep):
        ev = _effective_variant(v, is_cool, is_deep)
        return read_json(ep_dir / episode_fname(ev, sc))

    ws = sum(w for _, w, _, _ in SCENARIOS_V5)
    print("\n================ V9_v5 9-SCENARIO 7-DAY ORTHOGONAL PROBE ================", flush=True)
    summary_out = {}
    bt = bec = None
    for v in ALL_VARIANTS:
        ds = [_load(v, sc, ic, idp) for sc, _, ic, idp in SCENARIOS_V5]
        wt = sum((w / ws) * d["score"]["total_score"] for (_, w, _, _), d in zip(SCENARIOS_V5, ds))
        wec = sum((w / ws) * (d["score"]["energy_score"] + d["score"]["carbon_score"]) for (_, w, _, _), d in zip(SCENARIOS_V5, ds))
        wcm = sum((w / ws) * d["score"]["comfort_score"] for (_, w, _, _), d in zip(SCENARIOS_V5, ds))
        ms = fmean(d["policy_mean_ms"] for d in ds)
        p95 = fmean(d["policy_p95_ms"] for d in ds)
        if bt is None:
            bt, bec = wt, wec
        wins = sum(1 for (sc, _, ic, idp), d in zip(SCENARIOS_V5, ds) if d["score"]["total_score"] < _load("V7_Ref", sc, ic, idp)["score"]["total_score"])
        summary_out[v] = dict(wt=wt, pct=100*(wt/bt-1), ec_pct=100*(wec/bec-1), wcm=wcm, wins=wins, ms=ms, p95=p95)
        print(
            f"{v:15s} | tot={wt:.6f} ({100*(wt/bt-1):+6.2f}%) | ec=({100*(wec/bec-1):+6.2f}%) | "
            f"cm={wcm:.5f} | wins={wins}/9 | estLB~{0.00948*wt/bt:.5f} | ms={ms:.1f}(p95={p95:.1f})",
            flush=True,
        )

    print("\n--- Per-scenario % delta vs V7_Ref ---", flush=True)
    hdr = f"{'scenario':28s} " + " ".join(f"{v[3:]:>9s}" for v in ALL_VARIANTS[1:])
    print(hdr, flush=True)
    for sc, w, ic, idp in SCENARIOS_V5:
        b = _load("V7_Ref", sc, ic, idp)["score"]["total_score"]
        row = f"{sc:28s} "
        for v in ALL_VARIANTS[1:]:
            ev = _effective_variant(v, ic, idp)
            d = read_json(ep_dir / episode_fname(ev, sc))
            dp = 100.0 * (d["score"]["total_score"] / b - 1.0)
            tag = "=" if ev != v else " "
            row += f"{dp:+8.2f}{tag}"
        print(row, flush=True)

    print("\n--- V9_BaseClean Exact-HVAC & Haar SNR Diagnostics ---", flush=True)
    for sc, _, _, _ in SCENARIOS_V5:
        d = read_json(ep_dir / episode_fname("V9_BaseClean", sc))
        dh = read_json(ep_dir / episode_fname("V9_HighRec", sc))
        vd = d.get("v9_diag", {}); vh = dh.get("v9_diag", {})
        print(
            f"  {sc:28s} | qh_mae={vd.get('qh_mae_w',-1):5.1f}W | d1={vd.get('sig_d1_w',-1):4.2f} h2={vd.get('sig_h2_w',-1):4.2f} h3={vd.get('sig_h3_w',-1):4.2f}W "
            f"| outP={vd.get('out_err_prev',-1):5.1f} vs outN={vd.get('out_err_next',-1):5.1f}W "
            f"| Base zP={vd.get('z_prec',1):.3f}/r={vd.get('z_rec',0):.2f} ul={vd.get('unlatch_cnt',0)} "
            f"| HiRec zP={vh.get('z_prec',1):.3f}/r={vh.get('z_rec',0):.2f} ul={vh.get('unlatch_cnt',0)}",
            flush=True,
        )

    (stage_dir / "summary.json").write_text(json.dumps(summary_out, indent=2))
    print(f"\n[saved] {stage_dir / 'summary.json'}", flush=True)


if __name__ == "__main__":
    main()
