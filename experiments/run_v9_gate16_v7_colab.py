"""16+1 Scenario 14-Day (4,032-step) Gate-16 Verification of `V9_v7_Safe` and `V9_v7_Plus` on 3 Colab VMs.

Reuses ALL 16 cached 14-day `V7_Baseline`, `V8_Synthesis_v10`, and `V9_v4` episodes from
`results/v9_gate16_v9_v4_14d/episodes/`, plus evaluates 14-day `ood_b3/phoenix_7` (`V7_Baseline`,
`V9_v7_Safe`, `V9_v7_Plus`) to confirm our fixed `NF_Free_v2` cool-night gain over a full 2-week run!
Total pending tasks: 35 (12/VM across 3 `--high-mem` Colab VMs, ~28 min, ~0.40 CU).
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
    REMOTE_WORKER as BASE_RW,
    bootstrap_and_stage_vm,
    episode_fname,
    launch_bg_job,
    wait_bg_job,
)

STEPS_14D = 4032

# Exact canonical 16-scenario Gate-16 split (`9` Train + `7` Frozen OOD, proxy16 = 0.676*tr9 + 0.324*od7)
GATE16_TRAIN = [
    "building_train_1/fairbanks_1",
    "building_train_1/phoenix_5",
    "building_train_2/denver_8",
    "building_train_2/fairbanks_2",
    "building_train_4/denver_2",
    "building_train_4/singapore_3",
    "building_train_7/atlanta_8",
    "building_train_7/singapore_6",
    "building_train_8/fairbanks_8",
]
GATE16_OOD = [
    "ood_b0/minneapolis_1",
    "ood_b0/phoenix_5",
    "ood_b2/atlanta_4",
    "ood_b2/denver_1",
    "ood_b3/minneapolis_2",
    "ood_b4/fairbanks_1",
    "ood_b4/singapore_5",
]
EXTRA_COOL = ["ood_b3/phoenix_7"]
ALL_SCEN = GATE16_TRAIN + GATE16_OOD + EXTRA_COOL


def _build_worker() -> str:
    s = (
        BASE_RW
        .replace("v9_ablation_v2", "v9_gate16_v7")
        .replace(
            "from experiments.v9_synthesis import V9_VARIANTS",
            "from experiments.v9_v7_candidates import V9_V7_VARIANTS as V9_VARIANTS",
        )
    )
    s = s.replace(
        "            z_pred=z_pred,",
        "            z_pred=z_pred,\n            z_fp=int(z_pred - z_tp),",
        1,
    )
    return s


def _verify_nf_desert_night_unit():
    """Pure-NumPy unit test verifying `NF_Free_v2` fires on 294.2 K desert night air (`phoenix_7`)!"""
    from experiments.v9_v7_candidates import V9v7SafePolicy

    p = object.__new__(V9v7SafePolicy)
    p.V9_ENABLE_NIGHT_FLUSH = True
    p._cur_hour = 2.0
    p.start_hour = 6.0
    p.end_hour = 19.0
    p.comfort_band = (294.0, 297.0)
    p.plan_mode = False
    p.weekend = False
    p._standby_all_off = True
    p.off_prediction = None
    p.theta = np.zeros((4, 6), dtype=np.float64)
    p.theta[:, 5] = 0.08
    p.step_meta = {"rem_to_start_h": 4.0}
    p._outside_samples = []
    p._v9_nf_night = p._v9_nf_morn = p._v9_nf_eve = 0
    p._peak_outside_est = lambda out: 304.0
    grp = np.arange(4)
    t = np.array([296.5, 296.8, 297.0, 296.9])
    free = np.full(4, 0.01)
    mf = np.full(4, 2.0)
    res = p._v9_try_night_flush(grp, t, free, mf, 294.2)
    assert res is not None and res["run"] == 1 and res["recirc"] == 0.0, f"NF desert unit test failed: {res}"
    # Also test morning recirc-blended economizer when 1 corner zone is cool (294.25 K) and out = 289.0 K!
    p.plan_mode = True
    p._standby_all_off = False
    p._cur_hour = 7.5
    t_m = np.array([294.26, 295.8, 296.3, 296.0])
    res_m = p._v9_try_night_flush(grp, t_m, np.full(4, 0.02), mf, 289.0)
    assert res_m is not None and res_m["run"] == 1 and res_m["recirc"] >= 0.0, f"NF morn unit test failed: {res_m}"
    print(
        f"[unit-test] NF_Free_v2 PASSED: desert_night P={res['pressure']} rec={res['recirc']} | "
        f"morn_blend P={res_m['pressure']} rec={res_m['recirc']}",
        flush=True,
    )


def main():
    from experiments.v8_colab_utils import account, cli, mock_verify_policy, read_json, retry, stop_session
    from experiments.v9_v7_candidates import EnhancedDetrendJumpHMM, V9_V7_VARIANTS

    _verify_nf_desert_night_unit()

    # Pure-NumPy unit test of consecutive-step `c_pre` cleanup + bounce rejection
    hmm = EnhancedDetrendJumpHMM(n_zones=8, ext_cvs=np.full(8, 5.0), sig_floor=0.045)
    z0 = np.zeros(8); sig = np.full(8, 0.04)
    sl = np.linspace(-15.0, 18.0, 8)
    for k in range(8):
        hmm.update(8, True, sl * k, z0, z0, 290.0, sig)
    q8 = sl * 8; q8[1] -= 70.0
    hmm.update(7, True, q8, z0, z0, 290.0, sig)
    q9 = sl * 9; q9[1] -= 70.0; q9[5] -= 70.0  # consecutive departure!
    hmm.update(6, True, q9, z0, z0, 290.0, sig)
    assert hmm.p_vac[1] > 0.999 and hmm.p_vac[5] > 0.999, f"Consec test failed: {hmm.p_vac}"
    print(f"[unit-test] Consecutive-step detrend PASSED: z1={hmm.p_vac[1]:.6f}, z5={hmm.p_vac[5]:.6f}", flush=True)

    for v in ("V9_v7_Safe", "V9_v7_Plus"):
        mock_verify_policy(V9_V7_VARIANTS[v])
    print("[local-mock] Verified V9_v7_Safe & V9_v7_Plus (0 simulator).", flush=True)

    stage_dir = ROOT / "results/v9_gate16_v7_14d"
    ep_dir = stage_dir / "episodes"
    ep_dir.mkdir(parents=True, exist_ok=True)

    prev_g16 = ROOT / "results/v9_gate16_v9_v4_14d/episodes"
    copied = 0
    for sc in GATE16_TRAIN + GATE16_OOD:
        for v in ("V7_Baseline", "V8_Synthesis_v10", "V9_v4"):
            fn = episode_fname(v, sc)
            if not (ep_dir / fn).exists() and (prev_g16 / fn).exists():
                shutil.copy2(prev_g16 / fn, ep_dir / fn)
                copied += 1
    print(f"[cache] Reused {copied} cached 14-day Gate-16 episodes (V7/V8/V9_v4).", flush=True)

    # Order heaviest scenarios first so round-robin shards finish evenly across all 3 VMs!
    heavy_order = [
        "ood_b4/fairbanks_1",
        "building_train_1/fairbanks_1",
        "ood_b0/minneapolis_1",
        "building_train_2/fairbanks_2",
        "ood_b0/phoenix_5",
        "building_train_8/fairbanks_8",
        "ood_b3/minneapolis_2",
        "ood_b4/singapore_5",
        "ood_b2/denver_1",
        "building_train_1/phoenix_5",
        "ood_b2/atlanta_4",
        "ood_b3/phoenix_7",
        "building_train_2/denver_8",
        "building_train_4/denver_2",
        "building_train_4/singapore_3",
        "building_train_7/atlanta_8",
        "building_train_7/singapore_6",
    ]
    tasks = []
    for sc in heavy_order:
        vlist = ("V7_Baseline", "V9_v7_Safe", "V9_v7_Plus") if sc in EXTRA_COOL else ("V9_v7_Safe", "V9_v7_Plus")
        for v in vlist:
            if not (ep_dir / episode_fname(v, sc)).exists():
                tasks.append((v, sc))
    print(f"[plan] Pending 14-day (4,032-step) tasks: {len(tasks)}", flush=True)

    worker_src = _build_worker()
    compile(worker_src, "worker_g16_v7.py", "exec")

    if tasks:
        print("[before]", account(), flush=True)
        run_tag = uuid.uuid4().hex[:5]
        attempted, active = [], []
        remote_stage = "/content/work/v9_gate16_v7"
        t0 = time.monotonic()
        try:
            n_vms = min(3, max(1, (len(tasks) + 3) // 4))
            for i in range(n_vms):
                sname = f"sbv9g7_{run_tag}_{i+1}"
                attempted.append(sname)
                print(cli("new", "-s", sname, "--high-mem", timeout=180), flush=True)
                active.append(sname)

            with tempfile.TemporaryDirectory() as tmp:
                zpath = Path(tmp) / "v9_g16_v7_bundle.zip"
                with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as zf:
                    zf.write(ROOT / "policies/energy_balanced_v7.py", "policies/energy_balanced_v7.py")
                    zf.write(ROOT / "policies/energy_balanced_v8.py", "policies/energy_balanced_v8.py")
                    zf.write(ROOT / "experiments/diag_v3_worker.py", "experiments/diag_v3_worker.py")
                    zf.write(ROOT / "experiments/v9_pde_rom_observer.py", "experiments/v9_pde_rom_observer.py")
                    zf.write(ROOT / "experiments/v9_synthesis.py", "experiments/v9_synthesis.py")
                    zf.write(ROOT / "experiments/v9_breakthrough_v5.py", "experiments/v9_breakthrough_v5.py")
                    zf.write(ROOT / "experiments/v9_detrend_v6.py", "experiments/v9_detrend_v6.py")
                    zf.write(ROOT / "experiments/v9_v7_candidates.py", "experiments/v9_v7_candidates.py")
                    zf.write(ROOT / "results/v3_diagnostic/ood10_spec.json", "results/v3_diagnostic/ood10_spec.json")
                    zf.writestr("v9_gate16_v7/worker.py", worker_src)

                with ThreadPoolExecutor(max_workers=len(active)) as pool:
                    for fut in as_completed([pool.submit(bootstrap_and_stage_vm, s, zpath) for s in active]):
                        fut.result()
            print(f"[stage-init] {len(active)} VMs staged in {time.monotonic()-t0:.1f}s", flush=True)

            t_run = time.monotonic()
            shards = [tasks[i :: len(active)] for i in range(len(active))]

            def _run_shard(sname: str, shard):
                if not shard:
                    return
                launch_bg_job(sname, {"tasks": shard, "steps": STEPS_14D}, "g7", remote_stage)
                pending = {episode_fname(v, sc) for v, sc in shard}
                deadline = time.monotonic() + 5400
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
                            f"[{sname}] {d['variant']:11s} {d['scenario']:28s} "
                            f"tot={d['score']['total_score']:.6f} cm={d['score']['comfort_score']:.5f} "
                            f"zP={vd.get('z_prec',1):.4f}(r={vd.get('z_rec',0):.2f},fp={vd.get('z_fp',0)}) "
                            f"aP={vd.get('a_prec',1):.2f}({vd.get('a_pred',0)}) "
                            f"nf={vd.get('nf_night',0)}/{vd.get('nf_morn',0)}/{vd.get('nf_eve',0)} "
                            f"p95={d['policy_p95_ms']:.1f} rem={len(pending)}",
                            flush=True,
                        )
                    st_names = set(retry(lambda: cli("ls", "-s", sname, remote_stage)).splitlines())
                    if "exit_g7.code" in st_names:
                        wait_bg_job(sname, "g7", remote_stage, timeout_s=60)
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
                    time.sleep(12)

            with ThreadPoolExecutor(max_workers=len(active)) as pool:
                for fut in as_completed([pool.submit(_run_shard, s, sh) for s, sh in zip(active, shards)]):
                    fut.result()
            print(f"[done] Completed {len(tasks)} 14-day tasks in {time.monotonic()-t_run:.1f}s", flush=True)
        finally:
            for sname in attempted:
                try:
                    stop_session(sname)
                except Exception as exc:  # noqa: BLE001
                    print(f"[warn] stop {sname}: {exc}", flush=True)
            print("[after]", account(), flush=True)

    # Canonical Gate-16 report
    print("\n================ CANONICAL 16-SCENARIO 14-DAY GATE-16 ================", flush=True)
    summary = {}
    base_p16 = base_ec16 = None
    for v in ("V7_Baseline", "V8_Synthesis_v10", "V9_v4", "V9_v7_Safe", "V9_v7_Plus"):
        trs = [read_json(ep_dir / episode_fname(v, sc)) for sc in GATE16_TRAIN]
        ods = [read_json(ep_dir / episode_fname(v, sc)) for sc in GATE16_OOD]
        tr_m = fmean(d["score"]["total_score"] for d in trs)
        od_m = fmean(d["score"]["total_score"] for d in ods)
        p16 = 0.676 * tr_m + 0.324 * od_m
        ec_tr = fmean(d["score"]["energy_score"] + d["score"]["carbon_score"] for d in trs)
        ec_od = fmean(d["score"]["energy_score"] + d["score"]["carbon_score"] for d in ods)
        ec16 = 0.676 * ec_tr + 0.324 * ec_od
        cm16 = 0.676 * fmean(d["score"]["comfort_score"] for d in trs) + 0.324 * fmean(d["score"]["comfort_score"] for d in ods)
        ms = fmean(d["policy_mean_ms"] for d in trs + ods)
        p95 = fmean(d["policy_p95_ms"] for d in trs + ods)
        if base_p16 is None:
            base_p16, base_ec16 = p16, ec16
        wins_v7 = sum(
            1 for sc in GATE16_TRAIN + GATE16_OOD
            if read_json(ep_dir / episode_fname(v, sc))["score"]["total_score"]
            < read_json(ep_dir / episode_fname("V7_Baseline", sc))["score"]["total_score"]
        )
        # Global zone & AHU precision across all 16 scenarios
        z_pred = sum(d.get("v9_diag", {}).get("z_pred", 0) for d in trs + ods)
        z_fp = sum(d.get("v9_diag", {}).get("z_fp", 0) for d in trs + ods)
        a_pred = sum(d.get("v9_diag", {}).get("a_pred", 0) for d in trs + ods)
        a_tp = sum(round(d.get("v9_diag", {}).get("a_prec", 1.0) * d.get("v9_diag", {}).get("a_pred", 0)) for d in trs + ods)
        ratio_tr = tr_m / fmean(read_json(ep_dir / episode_fname("V7_Baseline", sc))["score"]["total_score"] for sc in GATE16_TRAIN)
        ratio_od = od_m / fmean(read_json(ep_dir / episode_fname("V7_Baseline", sc))["score"]["total_score"] for sc in GATE16_OOD)
        proj40 = 0.676 * 0.0066091 * ratio_tr + 0.324 * 0.0153829 * ratio_od
        summary[v] = dict(
            proxy16=p16, pct=100*(p16/base_p16-1), ec_pct=100*(ec16/base_ec16-1),
            tr9=tr_m, od7=od_m, cm16=cm16, wins_v7=wins_v7, proj40=proj40,
            ms=ms, p95=p95, z_pred=z_pred, z_fp=z_fp, a_tp=a_tp, a_pred=a_pred,
        )
        prec_s = f"zP={(z_pred-z_fp)/z_pred:.5f}(fp={z_fp}/{z_pred}) aP={a_tp}/{a_pred}" if z_pred else ""
        print(
            f"{v:17s} | p16={p16:.6f} ({100*(p16/base_p16-1):+6.2f}%) | ec=({100*(ec16/base_ec16-1):+6.2f}%) | "
            f"tr={tr_m:.6f} od={od_m:.6f} | cm={cm16:.5f} | w={wins_v7:2d}/16 | "
            f"p40~{proj40:.6f} | ms={ms:4.1f}(p95={p95:4.1f}) {prec_s}",
            flush=True,
        )

    print("\n--- Per-scenario 14-day % delta vs V7_Baseline (+ extra ood_b3/phoenix_7) ---", flush=True)
    print(f"{'scenario':30s} {'V7_tot':>8s} {'V8%':>7s} {'V9v4%':>7s} {'Safe%':>7s} {'Plus%':>7s} {'S_cm':>7s} {'S_zP/r(fp)':>16s} {'S_aP':>9s} {'S_nf':>10s}", flush=True)
    for sc in GATE16_TRAIN + GATE16_OOD + EXTRA_COOL:
        v7 = read_json(ep_dir / episode_fname("V7_Baseline", sc))["score"]["total_score"]
        vs = read_json(ep_dir / episode_fname("V9_v7_Safe", sc))
        vp = read_json(ep_dir / episode_fname("V9_v7_Plus", sc))
        vd = vs["v9_diag"]
        v8s = f"{(read_json(ep_dir / episode_fname('V8_Synthesis_v10', sc))['score']['total_score']/v7-1)*100:+6.2f}%" if sc not in EXTRA_COOL else "    n/a"
        v4s = f"{(read_json(ep_dir / episode_fname('V9_v4', sc))['score']['total_score']/v7-1)*100:+6.2f}%" if sc not in EXTRA_COOL else "    n/a"
        print(
            f"{sc:30s} {v7:8.5f} {v8s} {v4s} "
            f"{(vs['score']['total_score']/v7-1)*100:+6.2f}% {(vp['score']['total_score']/v7-1)*100:+6.2f}% "
            f"{vs['score']['comfort_score']:7.5f} "
            f"{vd['z_prec']:.4f}/{vd['z_rec']:.2f}({vd.get('z_fp',0):2d}) "
            f"{vd['a_prec']:.2f}({vd['a_pred']:3d}) "
            f"{vd.get('nf_night',0)}/{vd.get('nf_morn',0)}/{vd.get('nf_eve',0)}",
            flush=True,
        )

    (stage_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"\n[saved] {stage_dir / 'summary.json'}", flush=True)


if __name__ == "__main__":
    main()
