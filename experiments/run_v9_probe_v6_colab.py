"""Fast 3-VM Colab Probe (`v9_probe_v6`): 9 Scenarios × 7 Days (ONLY 36 tasks -> ~13 min, ~0.22 CU!).

Reuses ALL 9 cached 7-day `V7_Ref` JSONs from `results/v9_probe_v5/episodes/`.
Tests:
  1. `V9_v6_Detrend` : 2nd-diff linear/quadratic detrended PDE-HMM + HalfTOU + NF_Free_v2 + Clean B3 + Safe Prestart
  2. `V9_v6_HiRec`   : Same with tight `hvac_rel=0.0045, sig_floor=0.040`, exact Bayes soft floor `0.05/n`
  3. `V9_v6_RLS`     : Detrend + per-zone 4-feature online RLS (`[d1_qh, d2_qh, d1_qn, d2_qn]`)
  4. `V9_v6_NoFloor` : HEAT-only (`270 K` full Arctic afternoon coast; reuses `Detrend` on COOL!)
  5. `V9_v6_NF3`     : COOL-only (deep `291.9 K` slab night-flush + `293.2 K` evening + `TOU_ETA=0`; reuses `Detrend` on HEAT!)

Also dumps exact `fp_events[:6]` forensics for any false-positive zone-latch!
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
    STEPS,
    bootstrap_and_stage_vm,
    episode_fname,
    launch_bg_job,
    wait_bg_job,
)

SCENARIOS_V6 = [
    ("ood_b4/fairbanks_1", 13.76, False),
    ("ood_b0/minneapolis_1", 10.40, False),
    ("building_train_1/fairbanks_1", 9.96, False),
    ("ood_b0/phoenix_5", 7.44, True),
    ("ood_b4/singapore_5", 3.93, True),
    ("ood_b2/denver_1", 3.55, False),
    ("ood_b2/atlanta_4", 2.85, True),
    ("ood_b3/phoenix_7", 2.23, True),
    ("building_train_7/atlanta_8", 1.36, False),
]

ALL_VARIANTS = [
    "V7_Ref",
    "V9_v6_Detrend",
    "V9_v6_HiRec",
    "V9_v6_RLS",
    "V9_v6_NoFloor",
    "V9_v6_NF3",
]


def _patch_worker_with_fp_forensics(src: str) -> str:
    s = (
        src
        .replace("v9_ablation_v2", "v9_probe_v6")
        .replace(
            "from experiments.v9_synthesis import V9_VARIANTS",
            "from experiments.v9_detrend_v6 import V9_V6_VARIANTS as V9_VARIANTS",
        )
    )
    s = s.replace(
        "    z_tp = z_pred = z_true_emp = a_tp = a_pred = 0",
        "    z_tp = z_pred = z_true_emp = a_tp = a_pred = 0\n    fp_log = []\n    prev_fp = None",
        1,
    )
    fp_hook = (
        "                    z_tp += int(np.sum(emp & lm))\n"
        "                    fp_m = lm & (~emp)\n"
        "                    if prev_fp is None:\n"
        "                        prev_fp = np.zeros_like(fp_m)\n"
        "                    new_fp = np.flatnonzero(fp_m & (~prev_fp))\n"
        "                    for zi in new_fp:\n"
        "                        if len(fp_log) < 8:\n"
        "                            dg = getattr(policy.v9_hmm, 'last_event_diag', {}) or {}\n"
        "                            fp_log.append(dict(\n"
        "                                hr=round(float(getattr(policy, '_cur_hour', 0.0)), 2),\n"
        "                                z=int(zi),\n"
        "                                occ=int(round(float(policy.step_meta.get('occ_total', 0)))),\n"
        "                                pv=round(float(policy._v9_p_vac_now[zi]), 6),\n"
        "                                d1=round(float(dg['d1_w'][zi]), 1) if 'd1_w' in dg else None,\n"
        "                                d2=round(float(dg['d2_w'][zi]), 1) if 'd2_w' in dg else None,\n"
        "                                dp=round(float(dg['dp_w'][zi]), 1) if 'dp_w' in dg else None,\n"
        "                                sig=round(float(dg['sig_w'][zi]), 1) if 'sig_w' in dg else None,\n"
        "                                dqh=round(float(dg['dqh'][zi]), 0) if 'dqh' in dg else None,\n"
        "                                dqn=round(float(dg['dqn'][zi]), 0) if 'dqn' in dg else None,\n"
        "                                dto=round(float(dg['dto'][zi]), 2) if 'dto' in dg else None,\n"
        "                            ))\n"
        "                    prev_fp = fp_m.copy()"
    )
    s = s.replace("                    z_tp += int(np.sum(emp & lm))", fp_hook, 1)
    s = s.replace(
        "            z_pred=z_pred,",
        "            z_pred=z_pred,\n            z_fp=int(z_pred - z_tp),\n            fp_log=fp_log,",
        1,
    )
    return s


def main():
    from experiments.v8_colab_utils import account, cli, mock_verify_policy, read_json, retry, stop_session
    from experiments.v9_detrend_v6 import LinearDetrendJumpHMM, V9_V6_VARIANTS

    # 1. Pure-NumPy unit test: linear + quadratic 15 W/step thermal drift + 1-step -70W glitch!
    hmm = LinearDetrendJumpHMM(n_zones=10, ext_cvs=np.full(10, 5.0), sig_floor=0.04)
    z0 = np.zeros(10); sig = np.full(10, 0.05)
    slopes = np.linspace(-18.0, 22.0, 10)  # HUGE per-zone drift (would crush Haar-3!)
    quads = np.linspace(-1.5, 1.8, 10)
    for k in range(10):
        q = slopes * k + quads * (k ** 2)
        hmm.update(10, True, q, z0, z0, 290.0, sig)
    # Step 10: 1-step glitch -68W on zone 2, true departure -70W on zone 8!
    q6 = slopes * 10 + quads * 100.0
    q6[2] -= 68.0
    q6[8] -= 70.0
    hmm.update(9, True, q6, z0, z0, 290.0, sig)
    p2_a, p8_a = float(hmm.p_vac[2]), float(hmm.p_vac[8])
    # Step 11: glitch z2 bounces back; true z8 stays -70W!
    q7 = slopes * 11 + quads * 121.0
    q7[8] -= 70.0
    hmm.update(9, True, q7, z0, z0, 290.0, sig)
    p2_b, p8_b = float(hmm.p_vac[2]), float(hmm.p_vac[8])
    assert p2_b < 0.02 and p8_b > 0.999, f"Detrend test failed: z2 {p2_a:.3f}->{p2_b:.4f}, z8 {p8_a:.3f}->{p8_b:.5f}"
    print(f"[unit-test] Quad-drift + glitch PASSED: z2 {p2_a:.3f}->{p2_b:.5f}, z8 {p8_a:.3f}->{p8_b:.6f}", flush=True)

    # 2. Local mock verify (0 simulator imports!)
    for v in ALL_VARIANTS:
        mock_verify_policy(V9_V6_VARIANTS[v])
    print(f"[local-mock] Verified all {len(ALL_VARIANTS)} variants (0 simulator).", flush=True)

    stage_dir = ROOT / "results/v9_probe_v6"
    ep_dir = stage_dir / "episodes"
    ep_dir.mkdir(parents=True, exist_ok=True)

    prev_dir = ROOT / "results/v9_probe_v5/episodes"
    reused = 0
    for sc, _, _ in SCENARIOS_V6:
        fn = episode_fname("V7_Ref", sc)
        if not (ep_dir / fn).exists() and (prev_dir / fn).exists():
            shutil.copy2(prev_dir / fn, ep_dir / fn)
            reused += 1
    print(f"[cache] Reused {reused}/9 cached 7-day V7_Ref episodes.", flush=True)

    def _eff(v: str, is_cool: bool) -> str:
        if v == "V9_v6_NoFloor" and is_cool:
            return "V9_v6_Detrend"
        if v == "V9_v6_NF3" and not is_cool:
            return "V9_v6_Detrend"
        return v

    raw, seen = [], set()
    for sc, _, ic in SCENARIOS_V6:
        for v in ALL_VARIANTS:
            ev = _eff(v, ic)
            if (ev, sc) not in seen:
                seen.add((ev, sc))
                raw.append((ev, sc))

    tasks = [(v, sc) for v, sc in raw if not (ep_dir / episode_fname(v, sc)).exists()]
    print(f"[plan] Pending 7-day tasks: {len(tasks)} (out of {len(raw)} unique)", flush=True)

    worker_src = _patch_worker_with_fp_forensics(BASE_RW)

    if tasks:
        print("[before]", account(), flush=True)
        run_tag = uuid.uuid4().hex[:5]
        attempted, active = [], []
        remote_stage = "/content/work/v9_probe_v6"
        t0 = time.monotonic()
        try:
            n_vms = min(3, max(1, (len(tasks) + 3) // 4))
            for i in range(n_vms):
                sname = f"sbv9p6_{run_tag}_{i+1}"
                attempted.append(sname)
                print(cli("new", "-s", sname, "--high-mem", timeout=180), flush=True)
                active.append(sname)

            with tempfile.TemporaryDirectory() as tmp:
                zpath = Path(tmp) / "v9_p6_bundle.zip"
                with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as zf:
                    zf.write(ROOT / "policies/energy_balanced_v7.py", "policies/energy_balanced_v7.py")
                    zf.write(ROOT / "policies/energy_balanced_v8.py", "policies/energy_balanced_v8.py")
                    zf.write(ROOT / "experiments/diag_v3_worker.py", "experiments/diag_v3_worker.py")
                    zf.write(ROOT / "experiments/v9_pde_rom_observer.py", "experiments/v9_pde_rom_observer.py")
                    zf.write(ROOT / "experiments/v9_synthesis.py", "experiments/v9_synthesis.py")
                    zf.write(ROOT / "experiments/v9_breakthrough_v5.py", "experiments/v9_breakthrough_v5.py")
                    zf.write(ROOT / "experiments/v9_detrend_v6.py", "experiments/v9_detrend_v6.py")
                    zf.write(ROOT / "results/v3_diagnostic/ood10_spec.json", "results/v3_diagnostic/ood10_spec.json")
                    zf.writestr("v9_probe_v6/worker.py", worker_src)

                with ThreadPoolExecutor(max_workers=len(active)) as pool:
                    for fut in as_completed([pool.submit(bootstrap_and_stage_vm, s, zpath) for s in active]):
                        fut.result()
            print(f"[stage-init] {len(active)} VMs staged in {time.monotonic()-t0:.1f}s", flush=True)

            t_run = time.monotonic()
            shards = [tasks[i :: len(active)] for i in range(len(active))]

            def _run_shard(sname: str, shard):
                if not shard:
                    return
                launch_bg_job(sname, {"tasks": shard, "steps": STEPS}, "p6", remote_stage)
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
                            f"[{sname}] {d['variant']:13s} {d['scenario']:28s} "
                            f"tot={d['score']['total_score']:.6f} cm={d['score']['comfort_score']:.5f} "
                            f"d1/d2/sy={vd.get('sig_d1_w',-1):.2f}/{vd.get('sig_d2_w',-1):.2f}/{vd.get('sig_sym_w',-1):.2f} "
                            f"zP={vd.get('z_prec',1):.4f}(r={vd.get('z_rec',0):.2f}) "
                            f"aP={vd.get('a_prec',1):.2f}({vd.get('a_pred',0)}) "
                            f"nf={vd.get('nf_night',0)}/{vd.get('nf_morn',0)}/{vd.get('nf_eve',0)} "
                            f"p95={d['policy_p95_ms']:.1f} rem={len(pending)}",
                            flush=True,
                        )
                    st_names = set(retry(lambda: cli("ls", "-s", sname, remote_stage)).splitlines())
                    if "exit_p6.code" in st_names:
                        wait_bg_job(sname, "p6", remote_stage, timeout_s=60)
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

    def _load(v, sc, ic):
        return read_json(ep_dir / episode_fname(_eff(v, ic), sc))

    ws = sum(w for _, w, _ in SCENARIOS_V6)
    print("\n================ V9_v6 9-SCENARIO 7-DAY DETREND PROBE ================", flush=True)
    summary = {}
    bt = bec = None
    for v in ALL_VARIANTS:
        ds = [_load(v, sc, ic) for sc, _, ic in SCENARIOS_V6]
        wt = sum((w / ws) * d["score"]["total_score"] for (_, w, _), d in zip(SCENARIOS_V6, ds))
        wec = sum((w / ws) * (d["score"]["energy_score"] + d["score"]["carbon_score"]) for (_, w, _), d in zip(SCENARIOS_V6, ds))
        wcm = sum((w / ws) * d["score"]["comfort_score"] for (_, w, _), d in zip(SCENARIOS_V6, ds))
        ms = fmean(d["policy_mean_ms"] for d in ds)
        p95 = fmean(d["policy_p95_ms"] for d in ds)
        if bt is None:
            bt, bec = wt, wec
        wins = sum(1 for (sc, _, ic), d in zip(SCENARIOS_V6, ds) if d["score"]["total_score"] < _load("V7_Ref", sc, ic)["score"]["total_score"])
        summary[v] = dict(wt=wt, pct=100*(wt/bt-1), ec_pct=100*(wec/bec-1), wcm=wcm, wins=wins, ms=ms, p95=p95)
        print(
            f"{v:14s} | tot={wt:.6f} ({100*(wt/bt-1):+6.2f}%) | ec=({100*(wec/bec-1):+6.2f}%) | "
            f"cm={wcm:.5f} | wins={wins}/9 | naiveLB~{0.00948*wt/bt:.5f} | ms={ms:.1f}(p95={p95:.1f})",
            flush=True,
        )

    print("\n--- Per-scenario % delta vs V7_Ref ---", flush=True)
    print(f"{'scenario':28s} " + " ".join(f"{v[6:]:>9s}" for v in ALL_VARIANTS[1:]), flush=True)
    for sc, _, ic in SCENARIOS_V6:
        b = _load("V7_Ref", sc, ic)["score"]["total_score"]
        row = f"{sc:28s} "
        for v in ALL_VARIANTS[1:]:
            ev = _eff(v, ic)
            d = read_json(ep_dir / episode_fname(ev, sc))
            dp = 100.0 * (d["score"]["total_score"] / b - 1.0)
            row += f"{dp:+8.2f}{'=' if ev != v else ' '}"
        print(row, flush=True)

    print("\n--- Detrend Noise Collapse (`d1 -> d2 -> sym -> rls`, W) & Precision/Recall ---", flush=True)
    for sc, _, _ in SCENARIOS_V6:
        dd = read_json(ep_dir / episode_fname("V9_v6_Detrend", sc))["v9_diag"]
        dh = read_json(ep_dir / episode_fname("V9_v6_HiRec", sc))["v9_diag"]
        dr = read_json(ep_dir / episode_fname("V9_v6_RLS", sc))["v9_diag"]
        print(
            f"  {sc:28s} | d1={dd['sig_d1_w']:4.2f} d2={dd['sig_d2_w']:4.2f} sym={dd['sig_sym_w']:4.2f} rls={dr['sig_rls_w']:4.2f}W "
            f"| Det zP={dd['z_prec']:.4f}/r={dd['z_rec']:.2f}(fp={dd.get('z_fp',0)}) "
            f"| HiR zP={dh['z_prec']:.4f}/r={dh['z_rec']:.2f}(fp={dh.get('z_fp',0)}) "
            f"| RLS zP={dr['z_prec']:.4f}/r={dr['z_rec']:.2f}(fp={dr.get('z_fp',0)})",
            flush=True,
        )
        if dd.get("fp_log"):
            print(f"    Det FP: {dd['fp_log'][:3]}", flush=True)

    (stage_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"\n[saved] {stage_dir / 'summary.json'}", flush=True)


if __name__ == "__main__":
    main()
