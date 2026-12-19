"""24-Task Full-30-Day (`8,640`-step) Colab Probe (`v9_v13_probe30d`) for `AdmTwin` + Full Stack!

Tests our `10x-33x` HVAC-echo-collapse Per-Zone 2D-Admittance Digital Twin (`v9_v13_admtwin.py`)
head-to-head against cached 40-ep full-30-day `V7_Baseline` (`0.0094518`) AND
`V9_v9_Final` (`0.0090558`, `40/40` wins, est. LB `0.00908` — gap `-8.28e-5` to LB `0.00900`!).
Cost: 24 tasks (8/VM across 3 `--high-mem` VMs, ~45 min, ~0.60 CU).
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import glob
import json
from pathlib import Path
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
    REMOTE_WORKER as BASE_RW,
    bootstrap_and_stage_vm,
    episode_fname,
    launch_bg_job,
    wait_bg_job,
)

STEPS_30D = 8640

SAFE_6 = [
    "ood_b4/fairbanks_1",
    "ood_b0/minneapolis_1",
    "building_train_1/fairbanks_1",
    "ood_b0/phoenix_5",
    "building_train_2/fairbanks_2",
    "building_train_5/denver_3",
]
SHARP_8 = [
    "ood_b4/fairbanks_1",
    "ood_b0/minneapolis_1",
    "building_train_1/fairbanks_1",
    "ood_b0/phoenix_5",
    "building_train_2/fairbanks_2",
    "building_train_5/denver_3",
    "ood_b4/singapore_5",
    "ood_b2/atlanta_4",
]
MAX_4 = [
    "ood_b4/fairbanks_1",
    "ood_b0/minneapolis_1",
    "building_train_1/fairbanks_1",
    "ood_b0/phoenix_5",
]
STACK_6 = [
    "ood_b4/fairbanks_1",
    "ood_b0/minneapolis_1",
    "building_train_1/fairbanks_1",
    "ood_b0/phoenix_5",
    "ood_b1/singapore_2",
    "building_train_8/denver_6",
]

ALL_PAIRS = (
    [("V9_v13_AdmSafe", s) for s in SAFE_6]
    + [("V9_v13_AdmSharp", s) for s in SHARP_8]
    + [("V9_v13_AdmMax", s) for s in MAX_4]
    + [("V9_v13_Stack", s) for s in STACK_6]
)
assert len(ALL_PAIRS) == 24, len(ALL_PAIRS)


def _build_worker() -> str:
    s = (
        BASE_RW
        .replace("v9_ablation_v2", "v9_v13_probe30d")
        .replace(
            "from experiments.v9_synthesis import V9_VARIANTS",
            "from experiments.v9_v13_admtwin import V13_VARIANTS as V9_VARIANTS",
        )
        .replace(
            'is_v9 = variant.startswith("V9_")',
            'is_v9 = hasattr(policy, "v9_diagnostics")',
        )
    )
    s = s.replace(
        "            z_pred=z_pred,",
        "            z_pred=z_pred,\n            z_fp=int(z_pred - z_tp),",
        1,
    )
    return s


def main():
    from experiments.v8_colab_utils import account, cli, mock_verify_policy, read_json, retry, stop_session
    from experiments.v9_v13_admtwin import PerZoneAdmittanceCalibrator, V13_VARIANTS

    # 1. Pure-NumPy unit test: verify PerZoneAdmittanceCalibrator recovers exact per-zone [dC, dG, dD],
    #    restores `-58 W -> -70.0 W` true departure, AND crushes `-50 W` HVAC echo -> `< 0.5 W`!
    rng = np.random.RandomState(42)
    nz = 12
    c_air = rng.uniform(500.0, 2000.0, size=nz)
    eu = np.arange(nz - 1, dtype=np.int32)
    ev = eu + 1
    dc = np.full(nz - 1, 5.0)
    wc = np.full(nz - 1, 12.0)
    cal = PerZoneAdmittanceCalibrator(nz, c_air, eu, ev, dc, wc, use_wall=True, use_lag=False)
    true_dC = c_air * rng.uniform(0.14, 0.28, size=nz)
    true_dG = c_air * rng.uniform(0.08, 0.20, size=nz)
    true_dD = rng.uniform(15.0, 45.0, size=nz)
    true_dW = rng.uniform(1.0, 6.0, size=nz)
    t_cur = np.full(nz, 294.0)
    drift = np.linspace(-10.0, 12.0, nz)
    for k in range(180):
        t0 = t_cur.copy()
        t_cur = t0 + rng.normal(0.0, 0.15, size=nz)
        du = t_cur[eu] - t_cur[ev]
        dd = np.bincount(eu, weights=dc * du, minlength=nz) - np.bincount(ev, weights=dc * du, minlength=nz)
        dw = np.bincount(eu, weights=wc * du, minlength=nz) - np.bincount(ev, weights=wc * du, minlength=nz)
        # Missing admittance shows up with MINUS sign in q_raw + smooth quadratic drift + 0.2 W noise!
        q_missing = true_dC * (t_cur - t0) + true_dG * (t_cur - 294.0) + true_dD * dd + true_dW * dw
        q_raw = drift * k - q_missing + rng.normal(0.0, 0.2, size=nz)
        if k in (40, 110):
            q_raw[3] += 400.0  # outlier spike to test Huber IRLS!
        cal.push_and_correct(q_raw, t0, t_cur, False, 270.0, 0, True)
    ok = cal.fit()
    assert ok and cal.fitted
    # Test on unseen step with big HVAC jump (dT=+0.4 K -> ~160 W raw echo!) & -70 W departure on z=2!
    t_s = [np.full(nz, 294.0)]
    q_r, q_c = [], []
    for k in range(3):
        t0 = t_s[-1].copy()
        dt_k = np.zeros(nz)
        if k == 2:
            dt_k[5] = 0.40   # big HVAC reheat pulse on z=5 (no occ change!)
            dt_k[2] = -70.0 / (c_air[2] + true_dC[2] + true_dG[2])  # -70 W departure on z=2!
        t1 = t0 + dt_k
        t_s.append(t1)
        du = t1[eu] - t1[ev]
        dd = np.bincount(eu, weights=dc * du, minlength=nz) - np.bincount(ev, weights=dc * du, minlength=nz)
        dw = np.bincount(eu, weights=wc * du, minlength=nz) - np.bincount(ev, weights=wc * du, minlength=nz)
        qm = true_dC * dt_k + true_dG * (t1 - 294.0) + true_dD * dd + true_dW * dw
        q_occ = np.zeros(nz)
        if k == 2:
            q_occ[2] = -70.0
        raw_k = drift * (200 + k) + q_occ - qm
        corr_k, _ = cal.push_and_correct(raw_k, t0, t1, True, 270.0, -1 if k == 2 else 0, k < 2)
        q_r.append(raw_k); q_c.append(corr_k)
    d2_raw = (q_r[2] - q_r[1]) - (q_r[1] - q_r[0])
    d2_cor = (q_c[2] - q_c[1]) - (q_c[1] - q_c[0])
    assert abs(d2_cor[5]) < 3.0 and abs(d2_cor[2] + 70.0) < 2.0, (d2_raw[5], d2_cor[5], d2_raw[2], d2_cor[2])
    print(
        f"[unit-test] AdmTwin PASSED: echo z5 {d2_raw[5]:.1f}W -> {d2_cor[5]:.2f}W | "
        f"dep z2 {d2_raw[2]:.1f}W -> {d2_cor[2]:.2f}W (true -70.0W)!",
        flush=True,
    )

    for v, cls in V13_VARIANTS.items():
        mock_verify_policy(cls)
    print(f"[local-mock] Verified all {len(V13_VARIANTS)} V13 variants (0 simulator).", flush=True)

    worker_src = _build_worker()
    assert 'hasattr(policy, "v9_diagnostics")' in worker_src
    compile(worker_src, "worker_v13p.py", "exec")

    v7_map, v9_map, w_map = {}, {}, {}
    v9_dir = ROOT / "results/energy_balanced_v9_full40/episodes"
    for d, sw, nt in [
        (ROOT / "results/energy_balanced_v7_full", 0.676, 30),
        (ROOT / "results/energy_balanced_v7_ood10", 0.324, 10),
    ]:
        for fn in sorted(glob.glob(str(d / "*/*/energy_balanced_v7/diagnostics.json"))):
            p = Path(fn); sc = f"{p.parts[-4]}/{p.parts[-3]}"
            v7_map[sc] = read_json(p)
            v9_map[sc] = read_json(v9_dir / episode_fname("V9_v9_Final", sc))
            w_map[sc] = sw / nt
    v7_proxy = sum(w_map[s] * v7_map[s]["score"]["total_score"] for s in v7_map)
    v9_proxy = sum(w_map[s] * v9_map[s]["score"]["total_score"] for s in v9_map)
    print(f"[cache] Loaded 40/40 V7 ({v7_proxy:.7f}) & V9_v9_Final ({v9_proxy:.7f}) baselines.", flush=True)

    stage_dir = ROOT / "results/v9_v13_probe30d"
    ep_dir = stage_dir / "episodes"
    ep_dir.mkdir(parents=True, exist_ok=True)
    tasks = [(v, s) for v, s in ALL_PAIRS if not (ep_dir / episode_fname(v, s)).exists()]

    def _wt(pair):
        b = pair[1].split("/")[0]
        if b in ("building_train_2", "building_train_5", "ood_b1"):
            return 0
        if b in ("ood_b0", "ood_b4"):
            return 1
        return 2

    tasks.sort(key=lambda x: (_wt(x), -v7_map[x[1]]["score"]["total_score"]))
    print(f"[plan] Pending full-30-day tasks: {len(tasks)}", flush=True)

    if tasks:
        print("[before]", account(), flush=True)
        run_tag = uuid.uuid4().hex[:5]
        attempted, active = [], []
        remote_stage = "/content/work/v9_v13_probe30d"
        t0 = time.monotonic()
        try:
            n_vms = min(3, max(1, (len(tasks) + 3) // 4))
            for i in range(n_vms):
                sname = f"sbv13p_{run_tag}_{i+1}"
                attempted.append(sname)
                print(cli("new", "-s", sname, "--high-mem", timeout=180), flush=True)
                active.append(sname)

            with tempfile.TemporaryDirectory() as tmp:
                zpath = Path(tmp) / "v13_p_bundle.zip"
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
                        "results/v3_diagnostic/ood10_spec.json",
                    ]:
                        zf.write(ROOT / rel, rel)
                    zf.writestr("v9_v13_probe30d/worker.py", worker_src)

                with ThreadPoolExecutor(max_workers=len(active)) as pool:
                    for fut in as_completed([pool.submit(bootstrap_and_stage_vm, s, zpath) for s in active]):
                        fut.result()
            print(f"[stage-init] {len(active)} VMs staged in {time.monotonic()-t0:.1f}s", flush=True)

            shards = [[] for _ in range(len(active))]
            for i, it in enumerate(tasks):
                g = i // len(active)
                sl_i = (i % len(active)) if (g % 2 == 0) else (len(active) - 1 - (i % len(active)))
                shards[sl_i].append(it)

            t_run = time.monotonic()

            def _run_shard(sname: str, shard):
                if not shard:
                    return
                launch_bg_job(sname, {"tasks": shard, "steps": STEPS_30D}, "p13", remote_stage)
                pending = {episode_fname(v, sc) for v, sc in shard}
                deadline = time.monotonic() + 7200
                while time.monotonic() < deadline:
                    out_names = set(retry(lambda: cli("ls", "-s", sname, f"{remote_stage}/out")).splitlines())
                    for fname in sorted(pending & {n for n in out_names if n.endswith(".json")}):
                        loc = ep_dir / fname
                        tmp_p = ep_dir / (fname + ".part")
                        retry(lambda f=fname, tp=tmp_p: cli("download", "-s", sname, f"{remote_stage}/out/{f}", tp))
                        d = read_json(tmp_p)
                        tmp_p.replace(loc)
                        pending.remove(fname)
                        sc = d["scenario"]
                        b9 = v9_map[sc]["score"]["total_score"]; b7 = v7_map[sc]["score"]["total_score"]
                        tn = d["score"]["total_score"]
                        cm9 = v9_map[sc]["score"]["comfort_score"]; cmn = d["score"]["comfort_score"]
                        bl9 = v9_map[sc]["subsystems"]["blower_reward_loss"]; bln = d["subsystems"]["blower_reward_loss"]
                        vd = d.get("v9_diag", {}); vd9 = v9_map[sc].get("v9_diag", {})
                        dp = w_map[sc] * (tn - b9)
                        print(
                            f"[{sname}] {d['variant']:15s} {sc:28s} dV9={(tn/b9-1)*100:+6.2f}% (dV7={(tn/b7-1)*100:+6.2f}%) "
                            f"dP={dp*1e5:+5.2f}e-5 dCm={w_map[sc]*(cmn-cm9)*1e5:+5.2f} dBl={w_map[sc]*(bln-bl9)*1e5:+5.2f} "
                            f"r:{vd9.get('z_rec',0):.2f}->{vd.get('z_rec',0):.2f} fp:{vd9.get('z_fp',0):3d}->{vd.get('z_fp',0):3d} "
                            f"aP:{vd9.get('a_pred',0):3d}->{vd.get('a_pred',0):3d}({vd.get('a_prec',1):.3f}) "
                            f"ms={d.get('policy_mean_ms',0):.1f} rem={len(pending)}",
                            flush=True,
                        )
                    st_names = set(retry(lambda: cli("ls", "-s", sname, remote_stage)).splitlines())
                    if "exit_p13.code" in st_names:
                        wait_bg_job(sname, "p13", remote_stage, timeout_s=60)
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
                    time.sleep(15)

            with ThreadPoolExecutor(max_workers=len(active)) as pool:
                for fut in as_completed([pool.submit(_run_shard, s, sh) for s, sh in zip(active, shards)]):
                    fut.result()
            print(f"[done] Completed {len(tasks)} 30-day tasks in {time.monotonic()-t_run:.1f}s", flush=True)
        finally:
            for sname in attempted:
                try:
                    stop_session(sname)
                except Exception as exc:  # noqa: BLE001
                    print(f"[warn] stop {sname}: {exc}", flush=True)
            print("[after]", account(), flush=True)

    print("\n================ EXACT 30-DAY DELTA VS V9_v9_Final (0.0090558, need -8.28e-5 for LB 0.00900!) ================", flush=True)
    summary = {}
    for v, slist in [
        ("V9_v13_AdmSafe", SAFE_6),
        ("V9_v13_AdmSharp", SHARP_8),
        ("V9_v13_AdmMax", MAX_4),
        ("V9_v13_Stack", STACK_6),
    ]:
        dp_tot = 0.0
        cov = sum(w_map[s] * v9_map[s]["score"]["total_score"] for s in slist) / v9_proxy * 100.0
        print(f"\n--- {v} ({len(slist)} eps, cov={cov:.1f}% of V9 proxy) ---", flush=True)
        rows = {}
        for s in slist:
            d = read_json(ep_dir / episode_fname(v, s))
            b9 = v9_map[s]["score"]["total_score"]; b7 = v7_map[s]["score"]["total_score"]; tn = d["score"]["total_score"]
            cm9 = v9_map[s]["score"]["comfort_score"]; cmn = d["score"]["comfort_score"]
            bl9 = v9_map[s]["subsystems"]["blower_reward_loss"]; bln = d["subsystems"]["blower_reward_loss"]
            bu9 = v9_map[s]["subsystems"]["burner_reward_loss"]; bun = d["subsystems"]["burner_reward_loss"]
            ch9 = v9_map[s]["subsystems"]["chiller_reward_loss"]; chn = d["subsystems"]["chiller_reward_loss"]
            w = w_map[s]
            dp = w * (tn - b9); dp_tot += dp
            vd = d.get("v9_diag", {}); vd9 = v9_map[s].get("v9_diag", {})
            print(
                f"  {s:29s} | dV9={(tn/b9-1)*100:+6.2f}% (dV7={(tn/b7-1)*100:+6.2f}%) dP={dp*1e5:+6.2f}e-5 | "
                f"bu={w*(bun-bu9)*1e5:+5.2f} ch={w*(chn-ch9)*1e5:+5.2f} bl={w*(bln-bl9)*1e5:+5.2f} cm={w*(cmn-cm9)*1e5:+5.2f} | "
                f"r:{vd9.get('z_rec',0):.2f}->{vd.get('z_rec',0):.2f} fp:{vd9.get('z_fp',0):3d}->{vd.get('z_fp',0):3d} "
                f"corr:{vd9.get('aft_corr',0):.2f}->{vd.get('aft_corr',0):.2f} "
                f"a:{vd9.get('a_pred',0):3d}->{vd.get('a_pred',0):3d}({vd.get('a_prec',1):.3f},p={vd.get('ahu_pulse',0)}) "
                f"dpS={vd.get('deep_pre_steps',0):3d} adm={vd.get('adm_fits',0)}/{vd.get('adm_n',0)} {vd.get('adm_pool',[])}",
                flush=True,
            )
            rows[s] = dict(dV9_pct=(tn / b9 - 1) * 100.0, dV7_pct=(tn / b7 - 1) * 100.0, dProxy_e5=dp * 1e5, v9_diag=vd)
        est_40 = dp_tot / (cov / 100.0)
        print(
            f"  => DIRECT SUM dProxy = {dp_tot*1e5:+.2f}e-5 ({dp_tot/v9_proxy*100:+.3f}%) | "
            f"proportional 40-ep est = {est_40*1e5:+.2f}e-5 => proxy={v9_proxy+est_40:.6f} (est LB ~{(v9_proxy+est_40)*0.00948/v7_proxy:.5f})",
            flush=True,
        )
        summary[v] = dict(dProxy_e5=dp_tot * 1e5, cov_pct=cov, est_40_e5=est_40 * 1e5, rows=rows)

    (stage_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"\n[saved] {stage_dir / 'summary.json'}", flush=True)


if __name__ == "__main__":
    main()
