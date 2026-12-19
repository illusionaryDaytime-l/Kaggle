"""Targeted 24-Task Full-30-Day (`8,640`-step!) Orthogonal Probe (`v9_v10_probe30d`) on 3 Colab VMs.

Zero short-window extrapolation error: compares directly against ALL 40 cached full-30-day
`V7_Baseline` (`0.0094518`) AND `V9_v9_Final` (`0.0090558`, `40/40` wins!) episodes!
Cost: 24 tasks (~8/VM across 3 `--high-mem` VMs, ~30 min, ~0.42 CU).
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

HEAT_TOP4 = [
    "ood_b4/fairbanks_1",
    "ood_b0/minneapolis_1",
    "building_train_1/fairbanks_1",
    "building_train_8/fairbanks_8",
]
RECALL_6 = [
    "ood_b4/fairbanks_1",
    "ood_b0/minneapolis_1",
    "building_train_1/fairbanks_1",
    "building_train_8/fairbanks_8",
    "ood_b0/phoenix_5",
    "building_train_1/singapore_8",
]
COOL_8 = [
    "ood_b0/phoenix_5",
    "ood_b4/singapore_5",
    "ood_b1/singapore_2",
    "building_train_1/singapore_8",
    "ood_b2/atlanta_4",
    "building_train_5/atlanta_6",
    "building_train_8/denver_6",
    "building_train_2/atlanta_3",
]
KAPPA_2 = [
    "ood_b4/fairbanks_1",
    "building_train_1/fairbanks_1",
]

ALL_PAIRS = (
    [("V10_PreNoDeep4h", s) for s in HEAT_TOP4]
    + [("V10_PreTight5h5_Mon", s) for s in HEAT_TOP4]
    + [("V10_RecallW2", s) for s in RECALL_6]
    + [("V10_CoolFix", s) for s in COOL_8]
    + [("V10_Kappa26", s) for s in KAPPA_2]
)


def _build_worker() -> str:
    s = (
        BASE_RW
        .replace("v9_ablation_v2", "v9_v10_probe30d")
        .replace(
            "from experiments.v9_synthesis import V9_VARIANTS",
            "from experiments.v9_v10_push import V10_VARIANTS as V9_VARIANTS",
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
    from experiments.v9_v10_push import AdaptiveQuietDetrendHMM, V10_VARIANTS

    # Unit test AdaptiveQuietDetrendHMM on w=2 consecutive rush-hour departures + 1-step glitch!
    hmm = AdaptiveQuietDetrendHMM(n_zones=10, ext_cvs=np.full(10, 5.0), quiet_sig_floor=0.030, consec_post=True)
    z0 = np.zeros(10); sig = np.full(10, 0.02)
    sl = np.linspace(-12.0, 14.0, 10)
    for k in range(8):
        hmm.update(20, True, sl * k, z0, z0, 290.0, sig)
    # t=8: z1 departs (-70W) + z4 1-step glitch (-65W); t=9: z4 bounces back, z1 departs AGAIN (-70W -> empty!)
    q8 = sl * 8; q8[1] -= 70.0; q8[4] -= 65.0
    hmm.update(19, True, q8, z0, z0, 290.0, sig)
    q9 = sl * 9; q9[1] -= 140.0
    hmm.update(18, True, q9, z0, z0, 290.0, sig)
    assert hmm.p_vac[1] > 0.999 and hmm.exp_n[4] > 1.98, f"AdaptiveQuiet test failed: pv1={hmm.p_vac[1]:.4f}, en4={hmm.exp_n[4]:.4f}"
    print(f"[unit-test] AdaptiveQuiet w=2 consec-bounce PASSED: z1_pv={hmm.p_vac[1]:.6f}, z4_en={hmm.exp_n[4]:.5f}", flush=True)

    for v, cls in V10_VARIANTS.items():
        mock_verify_policy(cls)
    print(f"[local-mock] Verified all {len(V10_VARIANTS)} V10 variants (0 simulator).", flush=True)

    # Load cached 30-day V7 & V9_v9_Final scores + proxy weights
    v7_map, v9_map, w_map = {}, {}, {}
    v9_dir = ROOT / "results/energy_balanced_v9_full40/episodes"
    for sp, d, sw, nt in [("TR", ROOT / "results/energy_balanced_v7_full", 0.676, 30), ("OD", ROOT / "results/energy_balanced_v7_ood10", 0.324, 10)]:
        for fn in sorted(glob.glob(str(d / "*/*/energy_balanced_v7/diagnostics.json"))):
            p = Path(fn); sc = f"{p.parts[-4]}/{p.parts[-3]}"
            v7_map[sc] = read_json(p)
            v9_map[sc] = read_json(v9_dir / episode_fname("V9_v9_Final", sc))
            w_map[sc] = sw / nt
    v7_proxy = sum(w_map[s] * v7_map[s]["score"]["total_score"] for s in v7_map)
    v9_proxy = sum(w_map[s] * v9_map[s]["score"]["total_score"] for s in v9_map)
    print(f"[cache] Loaded 40/40 V7 ({v7_proxy:.6f}) & V9_v9_Final ({v9_proxy:.6f}) 30-day baselines.", flush=True)

    stage_dir = ROOT / "results/v9_v10_probe30d"
    ep_dir = stage_dir / "episodes"
    ep_dir.mkdir(parents=True, exist_ok=True)

    tasks = [(v, s) for v, s in ALL_PAIRS if not (ep_dir / episode_fname(v, s)).exists()]
    # Order heaviest scenarios first for even 3-VM finish
    def _wt(pair):
        b = pair[1].split("/")[0]
        return 0 if b == "building_train_2" else (1 if b in ("ood_b0", "ood_b4", "ood_b1", "building_train_5") else 2)
    tasks.sort(key=lambda x: (_wt(x), -v7_map[x[1]]["score"]["total_score"]))
    print(f"[plan] Pending full-30-day (8,640-step) probe tasks: {len(tasks)}", flush=True)

    worker_src = _build_worker()
    compile(worker_src, "worker_v10p.py", "exec")

    if tasks:
        print("[before]", account(), flush=True)
        run_tag = uuid.uuid4().hex[:5]
        attempted, active = [], []
        remote_stage = "/content/work/v9_v10_probe30d"
        t0 = time.monotonic()
        try:
            n_vms = min(3, max(1, (len(tasks) + 3) // 4))
            for i in range(n_vms):
                sname = f"sbv10p_{run_tag}_{i+1}"
                attempted.append(sname)
                print(cli("new", "-s", sname, "--high-mem", timeout=180), flush=True)
                active.append(sname)

            with tempfile.TemporaryDirectory() as tmp:
                zpath = Path(tmp) / "v10_p_bundle.zip"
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
                        "experiments/v9_v10_push.py",
                        "results/v3_diagnostic/ood10_spec.json",
                    ]:
                        zf.write(ROOT / rel, rel)
                    zf.writestr("v9_v10_probe30d/worker.py", worker_src)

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
                launch_bg_job(sname, {"tasks": shard, "steps": STEPS_30D}, "p10", remote_stage)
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
                        b9 = v9_map[sc]["score"]["total_score"]
                        b7 = v7_map[sc]["score"]["total_score"]
                        tn = d["score"]["total_score"]
                        vd = d.get("v9_diag", {})
                        dp_proxy = w_map[sc] * (tn - b9)
                        print(
                            f"[{sname}] {d['variant']:19s} {sc:28s} dV9={(tn/b9-1)*100:+6.2f}% (dV7={(tn/b7-1)*100:+6.2f}%) "
                            f"dP={dp_proxy*1e5:+5.1f}e-5 cm={d['score']['comfort_score']:.5f} "
                            f"fp={vd.get('z_fp',0):3d}(r={vd.get('z_rec',0):.2f}) wk={d['time_of_day']['weekend_or_holiday']['total_loss']:4.1f} rem={len(pending)}",
                            flush=True,
                        )
                    st_names = set(retry(lambda: cli("ls", "-s", sname, remote_stage)).splitlines())
                    if "exit_p10.code" in st_names:
                        wait_bg_job(sname, "p10", remote_stage, timeout_s=60)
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

    # Report exact 30-day proxy impact (`dProxy` vs V9_v9_Final `0.0090558`, target gap = `-8.3e-5`!)
    print("\n================ EXACT 30-DAY ORTHOGONAL DELTA VS V9_v9_Final (0.0090558, need -8.3e-5 for LB 0.00900!) ================", flush=True)
    summary = {}
    for v, slist in [
        ("V10_PreNoDeep4h", HEAT_TOP4),
        ("V10_PreTight5h5_Mon", HEAT_TOP4),
        ("V10_RecallW2", RECALL_6),
        ("V10_CoolFix", COOL_8),
        ("V10_Kappa26", KAPPA_2),
    ]:
        dp_tot = 0.0
        print(f"\n--- {v} ({len(slist)} scenarios, cov={sum(w_map[s]*v7_map[s]['score']['total_score'] for s in slist)/v7_proxy*100:.1f}% of 40-ep) ---", flush=True)
        rows = {}
        for s in slist:
            d = read_json(ep_dir / episode_fname(v, s))
            b9 = v9_map[s]["score"]["total_score"]; b7 = v7_map[s]["score"]["total_score"]; tn = d["score"]["total_score"]
            dp = w_map[s] * (tn - b9); dp_tot += dp
            vd = d["v9_diag"]; vd9 = v9_map[s]["v9_diag"]
            wk9 = v9_map[s]["time_of_day"]["weekend_or_holiday"]["total_loss"]
            wkn = d["time_of_day"]["weekend_or_holiday"]["total_loss"]
            print(
                f"  {s:29s} | v9={b9:.5f} -> {tn:.5f} (dV9={(tn/b9-1)*100:+6.2f}%, dV7={(tn/b7-1)*100:+6.2f}%) "
                f"dP={dp*1e5:+6.2f}e-5 | r:{vd9['z_rec']:.2f}->{vd['z_rec']:.2f} fp:{vd9['z_fp']}->{vd['z_fp']} wk:{wk9:4.1f}->{wkn:4.1f}",
                flush=True,
            )
            rows[s] = dict(dV9_pct=(tn/b9-1)*100, dV7_pct=(tn/b7-1)*100, dProxy=dp)
        print(f"  => DIRECT MEASURED SUM dProxy = {dp_tot*1e5:+.2f}e-5 ({dp_tot/v9_proxy*100:+.3f}% of entire 40-ep!)", flush=True)
        summary[v] = dict(dProxy=dp_tot, dProxy_pct_of_v9=dp_tot/v9_proxy*100, rows=rows)

    (stage_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"\n[saved] {stage_dir / 'summary.json'}", flush=True)


if __name__ == "__main__":
    main()
