"""Fast 21-Task (~18 min, ~0.24 CU) 14-Day (4,032-step) Head-to-Head Verification of `V9_v8_A/B/C`.

Tests the 7 pivotal scenarios representing 51.9% of full 40-ep proxy (ALL cached for V7, V8, V9_v7_Safe!):
  1. ood_b4/fairbanks_1          (13.76%, morning cm +3.10 target)
  2. ood_b0/minneapolis_1        (10.40%, holiday wk 5.60 target)
  3. building_train_1/fairbanks_1( 9.96%, Arctic train sanity)
  4. ood_b0/phoenix_5            ( 7.44%, blower +0.329m & mrn cm +0.76 target)
  5. ood_b2/atlanta_4            ( 2.85%, P=200Pa NF_Free fan savings target)
  6. building_train_2/fairbanks_2( 2.38%, 85-zone fp=141 fix target)
  7. ood_b3/phoenix_7            ( 2.23%, P=200Pa desert night-flush sanity)
Plus `building_train_2/denver_8` (0.81%, fast 85-zone sanity -> 24 tasks, 8/VM on 3 VMs!).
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

PIVOT_SCENS = [
    ("ood_b4/fairbanks_1", 13.76),
    ("building_train_1/fairbanks_1", 9.96),
    ("ood_b0/minneapolis_1", 10.40),
    ("building_train_2/fairbanks_2", 2.38),
    ("ood_b0/phoenix_5", 7.44),
    ("ood_b2/atlanta_4", 2.85),
    ("ood_b3/phoenix_7", 2.23),
    ("building_train_2/denver_8", 0.81),
]
TEST_VARS = ["V9_v8_A", "V9_v8_B", "V9_v8_C"]


def _build_worker() -> str:
    s = (
        BASE_RW
        .replace("v9_ablation_v2", "v9_v8_tune")
        .replace(
            "from experiments.v9_synthesis import V9_VARIANTS",
            "from experiments.v9_v8_candidates import V9_V8_VARIANTS as V9_VARIANTS",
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
    from experiments.v9_v8_candidates import SafeConsecDetrendJumpHMM, V9_V8_VARIANTS

    # Unit test: missed departure at t-1 MUST NOT corrupt c_pre at t!
    hmm = SafeConsecDetrendJumpHMM(n_zones=10, ext_cvs=np.full(10, 5.0), sig_floor=0.05)
    z0 = np.zeros(10); sig = np.full(10, 0.04)
    sl = np.linspace(-10.0, 12.0, 10)
    for k in range(8):
        hmm.update(20, True, sl * k, z0, z0, 290.0, sig)
    # t=8: huge dq_hvac spike masks zone 3 departure (-70 W)
    q8 = sl * 8; q8[3] -= 70.0; qh8 = z0.copy(); qh8[3] = 20000.0
    hmm.update(19, True, q8, qh8, z0, 290.0, sig)
    # t=9: real departure on zone 6 (-70 W); zone 3 stays -70 W
    q9 = sl * 9; q9[3] -= 70.0; q9[6] -= 70.0
    hmm.update(18, True, q9, qh8, z0, 290.0, sig)
    assert hmm.exp_n[6] < 1.05 and hmm.p_vac[3] < 0.05, f"SafeConsec failed: exp={hmm.exp_n}, pv={hmm.p_vac}"
    print(f"[unit-test] SafeConsec missed-jump immunity PASSED: z3_pv={hmm.p_vac[3]:.5f}, z6_exp={hmm.exp_n[6]:.4f}", flush=True)

    for v in TEST_VARS:
        mock_verify_policy(V9_V8_VARIANTS[v])
    print(f"[local-mock] Verified {TEST_VARS} (0 simulator).", flush=True)

    stage_dir = ROOT / "results/v9_v8_tune_14d"
    ep_dir = stage_dir / "episodes"
    ep_dir.mkdir(parents=True, exist_ok=True)

    prev = ROOT / "results/v9_gate16_v7_14d/episodes"
    copied = 0
    for sc, _ in PIVOT_SCENS:
        for v in ("V7_Baseline", "V8_Synthesis_v10", "V9_v7_Safe"):
            fn = episode_fname(v, sc)
            if not (ep_dir / fn).exists() and (prev / fn).exists():
                shutil.copy2(prev / fn, ep_dir / fn)
                copied += 1
    print(f"[cache] Reused {copied} cached 14-day baseline/v7_Safe episodes.", flush=True)

    tasks = [(v, sc) for sc, _ in PIVOT_SCENS for v in TEST_VARS if not (ep_dir / episode_fname(v, sc)).exists()]
    print(f"[plan] Pending 14-day (4,032-step) tasks: {len(tasks)}", flush=True)

    worker_src = _build_worker()
    compile(worker_src, "worker_v8_tune.py", "exec")

    if tasks:
        print("[before]", account(), flush=True)
        run_tag = uuid.uuid4().hex[:5]
        attempted, active = [], []
        remote_stage = "/content/work/v9_v8_tune"
        t0 = time.monotonic()
        try:
            n_vms = min(3, max(1, (len(tasks) + 3) // 4))
            for i in range(n_vms):
                sname = f"sbv9t8_{run_tag}_{i+1}"
                attempted.append(sname)
                print(cli("new", "-s", sname, "--high-mem", timeout=180), flush=True)
                active.append(sname)

            with tempfile.TemporaryDirectory() as tmp:
                zpath = Path(tmp) / "v9_t8_bundle.zip"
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
                        "results/v3_diagnostic/ood10_spec.json",
                    ]:
                        zf.write(ROOT / rel, rel)
                    zf.writestr("v9_v8_tune/worker.py", worker_src)

                with ThreadPoolExecutor(max_workers=len(active)) as pool:
                    for fut in as_completed([pool.submit(bootstrap_and_stage_vm, s, zpath) for s in active]):
                        fut.result()
            print(f"[stage-init] {len(active)} VMs staged in {time.monotonic()-t0:.1f}s", flush=True)

            t_run = time.monotonic()
            shards = [tasks[i :: len(active)] for i in range(len(active))]

            def _run_shard(sname: str, shard):
                if not shard:
                    return
                launch_bg_job(sname, {"tasks": shard, "steps": STEPS_14D}, "t8", remote_stage)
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
                            f"[{sname}] {d['variant']:8s} {d['scenario']:28s} "
                            f"tot={d['score']['total_score']:.6f} cm={d['score']['comfort_score']:.5f} "
                            f"fp={vd.get('z_fp',0):3d}(r={vd.get('z_rec',0):.2f}) "
                            f"aP={vd.get('a_prec',1):.2f}({vd.get('a_pred',0)}) "
                            f"nf={vd.get('nf_night',0)}/{vd.get('nf_morn',0)}/{vd.get('nf_eve',0)} "
                            f"p95={d.get('policy_p95_ms',0):.1f} rem={len(pending)}",
                            flush=True,
                        )
                    st_names = set(retry(lambda: cli("ls", "-s", sname, remote_stage)).splitlines())
                    if "exit_t8.code" in st_names:
                        wait_bg_job(sname, "t8", remote_stage, timeout_s=60)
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
            print(f"[done] Completed {len(tasks)} tasks in {time.monotonic()-t_run:.1f}s", flush=True)
        finally:
            for sname in attempted:
                try:
                    stop_session(sname)
                except Exception as exc:  # noqa: BLE001
                    print(f"[warn] stop {sname}: {exc}", flush=True)
            print("[after]", account(), flush=True)

    # Full comparison table + updated stratified 40-ep proxy projection!
    print("\n================ 8-PIVOT 14-DAY HEAD-TO-HEAD (49.8% of 40-ep) ================", flush=True)
    ws = sum(w for _, w in PIVOT_SCENS)
    v7_w = sum((w/ws)*read_json(ep_dir/episode_fname("V7_Baseline", s))["score"]["total_score"] for s, w in PIVOT_SCENS)
    v7_ec = sum((w/ws)*(read_json(ep_dir/episode_fname("V7_Baseline", s))["score"]["energy_score"]+read_json(ep_dir/episode_fname("V7_Baseline", s))["score"]["carbon_score"]) for s, w in PIVOT_SCENS)
    summary = {}
    for v in ["V7_Baseline", "V9_v7_Safe"] + TEST_VARS:
        ds = [read_json(ep_dir / episode_fname(v, s)) for s, _ in PIVOT_SCENS]
        wt = sum((w/ws)*d["score"]["total_score"] for (_, w), d in zip(PIVOT_SCENS, ds))
        wec = sum((w/ws)*(d["score"]["energy_score"]+d["score"]["carbon_score"]) for (_, w), d in zip(PIVOT_SCENS, ds))
        wcm = sum((w/ws)*d["score"]["comfort_score"] for (_, w), d in zip(PIVOT_SCENS, ds))
        ms = fmean(d.get("policy_mean_ms", 0.0) for d in ds)
        p95 = fmean(d.get("policy_p95_ms", 0.0) for d in ds)
        fp = sum(d.get("v9_diag", {}).get("z_fp", 0) for d in ds)
        zp = sum(d.get("v9_diag", {}).get("z_pred", 0) for d in ds)
        wins = sum(1 for (s, _), d in zip(PIVOT_SCENS, ds) if d["score"]["total_score"] < read_json(ep_dir/episode_fname("V7_Baseline", s))["score"]["total_score"])
        summary[v] = dict(wt=wt, pct=100*(wt/v7_w-1), ec_pct=100*(wec/v7_ec-1), wcm=wcm, wins=wins, fp=fp, zp=zp, ms=ms, p95=p95)
        print(f"{v:13s} | tot={wt:.6f} ({100*(wt/v7_w-1):+6.2f}%) | ec=({100*(wec/v7_ec-1):+6.2f}%) | cm={wcm:.5f} | w={wins}/8 | fp={fp:3d}/{zp:<6d} | ms={ms:4.1f}(p95={p95:4.1f})", flush=True)

    print("\n--- Per-scenario % delta vs V7_Baseline (and fp) ---", flush=True)
    print(f"{'scenario':29s} {'v7S%':>8s} {'v8A%':>8s} {'v8B%':>8s} {'v8C%':>8s} | {'fp_S/A/B/C':>15s} | {'cm_S/A/B/C(m)':>23s}", flush=True)
    for s, _ in PIVOT_SCENS:
        b = read_json(ep_dir / episode_fname("V7_Baseline", s))["score"]["total_score"]
        ds = [read_json(ep_dir / episode_fname(v, s)) for v in ("V9_v7_Safe", "V9_v8_A", "V9_v8_B", "V9_v8_C")]
        ps = " ".join(f"{(d['score']['total_score']/b-1)*100:+7.2f}%" for d in ds)
        fps = "/".join(str(d["v9_diag"].get("z_fp", 0)) for d in ds)
        cms = "/".join(f"{d['score']['comfort_score']*1000:.2f}" for d in ds)
        print(f"{s:29s} {ps} | {fps:>15s} | {cms:>23s}", flush=True)

    # Also compute exact substituted Gate-16 (replacing these 7 overlapping Gate-16 scenarios!)
    TR = [
        "building_train_1/fairbanks_1", "building_train_1/phoenix_5", "building_train_2/denver_8",
        "building_train_2/fairbanks_2", "building_train_4/denver_2", "building_train_4/singapore_3",
        "building_train_7/atlanta_8", "building_train_7/singapore_6", "building_train_8/fairbanks_8",
    ]
    OD = [
        "ood_b0/minneapolis_1", "ood_b0/phoenix_5", "ood_b2/atlanta_4",
        "ood_b2/denver_1", "ood_b3/minneapolis_2", "ood_b4/fairbanks_1", "ood_b4/singapore_5",
    ]
    piv_set = {s for s, _ in PIVOT_SCENS}
    v7_p16 = 0.676*fmean(read_json(prev/episode_fname("V7_Baseline", s))["score"]["total_score"] for s in TR) + 0.324*fmean(read_json(prev/episode_fname("V7_Baseline", s))["score"]["total_score"] for s in OD)
    print("\n--- Substituted Gate-16 & Stratified 40-ep Est ---", flush=True)
    import glob
    for v in ["V9_v7_Safe"] + TEST_VARS:
        def _sc(s):
            if s in piv_set and v != "V9_v7_Safe":
                return read_json(ep_dir / episode_fname(v, s))["score"]["total_score"]
            return read_json(prev / episode_fname("V9_v7_Safe", s))["score"]["total_score"]
        p16 = 0.676*fmean(_sc(s) for s in TR) + 0.324*fmean(_sc(s) for s in OD)
        meas = {s: _sc(s)/read_json(prev/episode_fname("V7_Baseline", s))["score"]["total_score"] for s in TR+OD+["ood_b3/phoenix_7"]}
        cn_r = fmean([meas["ood_b2/atlanta_4"], meas["ood_b3/phoenix_7"]])
        tr_r = fmean([meas["ood_b4/singapore_5"], meas["building_train_4/singapore_3"], meas["building_train_7/singapore_6"]])
        hd_r = fmean([meas["ood_b0/phoenix_5"], meas["building_train_1/phoenix_5"]])
        mh_r = fmean([meas["ood_b2/denver_1"], meas["building_train_4/denver_2"], meas["building_train_7/atlanta_8"], meas["building_train_2/denver_8"]])
        ch_r = fmean([meas["building_train_8/fairbanks_8"], meas["ood_b3/minneapolis_2"]])
        t7s = t9s = 0.0
        for sp, d, sw, nt in [("TR", "results/energy_balanced_v7_full", 0.676, 30), ("OD", "results/energy_balanced_v7_ood10", 0.324, 10)]:
            for fn in sorted(glob.glob(f"{d}/*/*/energy_balanced_v7/diagnostics.json")):
                j = read_json(Path(fn)); pts = Path(fn).parts; sc = f"{pts[2]}/{pts[3]}"
                t7 = j["score"]["total_score"]; rh = j["subsystems"]["coil_reheat_kwh"]; ch = j["subsystems"]["chiller_elec_kwh"]
                if sc in meas: r = meas[sc]
                elif ch > 3 * rh:
                    r = tr_r if "singapore" in sc else (hd_r if "phoenix_5" in sc else (0.5*(hd_r+cn_r) if ("phoenix_4" in sc or "phoenix_6" in sc) else cn_r))
                else:
                    r = ch_r if ("fairbanks_3" in sc or "fairbanks_7" in sc) else mh_r
                t7s += (sw/nt)*t7; t9s += (sw/nt)*t7*r
        print(f"  {v:11s}: sub_p16={p16:.6f} ({100*(p16/v7_p16-1):+6.2f}%) | strat40={t9s:.6f} ({100*(t9s/t7s-1):+6.2f}%) => estLB~{0.00948*t9s/t7s:.5f}", flush=True)

    (stage_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"\n[saved] {stage_dir / 'summary.json'}", flush=True)


if __name__ == "__main__":
    main()
