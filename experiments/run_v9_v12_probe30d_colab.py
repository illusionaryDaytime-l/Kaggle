"""24-Task Full-30-Day (`8,640`-step) Probe (`v9_v12_probe30d`) on 3 Colab VMs.

Includes:
  - `V9_v12_OracleOcc` (4 flagship eps, 42% of proxy): exact white-box afternoon-occupancy ceiling!
  - `V9_v12_FreshSlope` (6 eps): fixes frozen-at-12:55 `slope_ema` bug on `w=2` rush hours!
  - `V9_v12_RealDeep13` (4 eps) & `V9_v12_RealDeep20` (2 eps): TRUE `13h / 20h` deep Arctic prestart!
  - `V9_v12_Cool200` (4 eps): proven `CoolLowP` cleaned of `glitch_margin` + pushed to `200 Pa / 12h`!
  - `V9_v12_NFPlus` (4 eps): dual-regime `NF_Free` (`roi=1.28` warm night + cold-night guard + 30h >2kW reheat gate)!
Cost: 24 tasks (8/VM across 3 `--high-mem` VMs, ~42 min, ~0.55 CU).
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

ORACLE_4 = [
    "ood_b4/fairbanks_1",
    "ood_b0/minneapolis_1",
    "building_train_1/fairbanks_1",
    "ood_b0/phoenix_5",
]
FRESH_6 = [
    "ood_b4/fairbanks_1",
    "ood_b0/minneapolis_1",
    "building_train_1/fairbanks_1",
    "ood_b0/phoenix_5",
    "building_train_2/fairbanks_2",
    "building_train_5/denver_3",
]
DEEP13_4 = [
    "ood_b4/fairbanks_1",
    "ood_b0/minneapolis_1",
    "building_train_1/fairbanks_1",
    "ood_b3/minneapolis_2",
]
TOP2_HEAT = [
    "ood_b4/fairbanks_1",
    "ood_b0/minneapolis_1",
]
COOL_4 = [
    "ood_b0/phoenix_5",
    "building_train_1/phoenix_5",
    "ood_b4/singapore_5",
    "ood_b1/singapore_2",
]
NF_4 = [
    "ood_b2/atlanta_4",
    "ood_b3/phoenix_7",
    "ood_b0/phoenix_5",
    "building_train_8/denver_6",
]

ALL_PAIRS = (
    [("V9_v12_OracleOcc", s) for s in ORACLE_4]
    + [("V9_v12_FreshSlope", s) for s in FRESH_6]
    + [("V9_v12_RealDeep13", s) for s in DEEP13_4]
    + [("V9_v12_RealDeep20", s) for s in TOP2_HEAT]
    + [("V9_v12_Cool200", s) for s in COOL_4]
    + [("V9_v12_NFPlus", s) for s in NF_4]
)
assert len(ALL_PAIRS) == 24, len(ALL_PAIRS)


def _build_worker() -> str:
    s = (
        BASE_RW
        .replace("v9_ablation_v2", "v9_v12_probe30d")
        .replace(
            "from experiments.v9_synthesis import V9_VARIANTS",
            "from experiments.v9_v12_push import V12_VARIANTS as V9_VARIANTS",
        )
        .replace(
            'is_v9 = variant.startswith("V9_")',
            'is_v9 = hasattr(policy, "v9_diagnostics")',
        )
    )
    # Inject exact true zone occupancy ONLY for pure diagnostic `V9_v12_OracleOcc`!
    s = s.replace(
        "        true_occ = get_true_zone_occ(sim, policy) if (is_v9 and 785 <= minute < 1135) else None",
        "        true_occ = get_true_zone_occ(sim, policy) if (is_v9 and 780 <= minute < 1135) else None\n"
        "        if variant == 'V9_v12_OracleOcc':\n"
        "            policy._v12_oracle_zone_occ = true_occ",
        1,
    )
    s = s.replace(
        "            z_pred=z_pred,",
        "            z_pred=z_pred,\n            z_fp=int(z_pred - z_tp),",
        1,
    )
    return s


def main():
    from experiments.v8_colab_utils import account, cli, mock_verify_policy, read_json, retry, stop_session
    from experiments.v9_v12_push import FreshSlopeDetrendJumpHMM, V12_VARIANTS

    # Unit test FreshSlopeDetrendJumpHMM: 12 consecutive rush-hour steps (`d_n = -1` EVERY step!)
    # with accelerating quadratic drift (`0.5 * a * k^2`) — `slope_ema` MUST stay fresh!
    hmm = FreshSlopeDetrendJumpHMM(n_zones=20, ext_cvs=np.full(20, 4.0), consec_post=True)
    z0 = np.zeros(20); sig = np.full(20, 0.02)
    a = np.linspace(-0.8, 0.8, 20)
    occ = 40  # w = 2!
    for k in range(8):
        hmm.update(occ, True, 0.5 * a * (k ** 2), z0, z0, 290.0, sig)
    cum_occ = np.zeros(20)
    # Consecutive departures on zones 0, 1, 2, 0 (z0 empties!), 3, 4 (EVERY single step `d_n = -1`!)
    for step_i, dep_z in enumerate([0, 1, 2, 0, 3, 4]):
        k = 8 + step_i
        occ -= 1
        cum_occ[dep_z] -= 70.0
        q_k = 0.5 * a * (k ** 2) + cum_occ
        hmm.update(occ, True, q_k, z0, z0, 290.0, sig)
    assert hmm.fresh_slope_updates >= 5 and hmm.consec_sym_refines >= 4, (
        hmm.fresh_slope_updates, hmm.consec_sym_refines
    )
    assert hmm.p_vac[0] > 0.9999 and float(np.max(hmm.p_vac[5:])) < 1e-4, (
        hmm.p_vac[0], float(np.max(hmm.p_vac[5:]))
    )
    print(
        f"[unit-test] FreshSlope w=2 6-consec-step quadratic PASSED: "
        f"z0_pv={hmm.p_vac[0]:.6f}, max_other={np.max(hmm.p_vac[5:]):.2e}, "
        f"fresh_sl={hmm.fresh_slope_updates}, csym={hmm.consec_sym_refines}",
        flush=True,
    )

    for v, cls in V12_VARIANTS.items():
        mock_verify_policy(cls)
    print(f"[local-mock] Verified all {len(V12_VARIANTS)} V12 variants (0 simulator).", flush=True)

    worker_src = _build_worker()
    assert 'hasattr(policy, "v9_diagnostics")' in worker_src
    assert "_v12_oracle_zone_occ" in worker_src
    compile(worker_src, "worker_v12p.py", "exec")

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

    stage_dir = ROOT / "results/v9_v12_probe30d"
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
        remote_stage = "/content/work/v9_v12_probe30d"
        t0 = time.monotonic()
        try:
            n_vms = min(3, max(1, (len(tasks) + 3) // 4))
            for i in range(n_vms):
                sname = f"sbv12p_{run_tag}_{i+1}"
                attempted.append(sname)
                print(cli("new", "-s", sname, "--high-mem", timeout=180), flush=True)
                active.append(sname)

            with tempfile.TemporaryDirectory() as tmp:
                zpath = Path(tmp) / "v12_p_bundle.zip"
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
                        "results/v3_diagnostic/ood10_spec.json",
                    ]:
                        zf.write(ROOT / rel, rel)
                    zf.writestr("v9_v12_probe30d/worker.py", worker_src)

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
                launch_bg_job(sname, {"tasks": shard, "steps": STEPS_30D}, "p12", remote_stage)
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
                        cm9 = v9_map[sc]["score"]["comfort_score"]; cmn = d["score"]["comfort_score"]
                        bl9 = v9_map[sc]["subsystems"]["blower_reward_loss"]; bln = d["subsystems"]["blower_reward_loss"]
                        vd = d.get("v9_diag", {})
                        dp = w_map[sc] * (tn - b9)
                        print(
                            f"[{sname}] {d['variant']:17s} {sc:28s} dV9={(tn/b9-1)*100:+6.2f}% (dV7={(tn/b7-1)*100:+6.2f}%) "
                            f"dP={dp*1e5:+5.2f}e-5 dCm={w_map[sc]*(cmn-cm9)*1e5:+5.2f} dBl={w_map[sc]*(bln-bl9)*1e5:+5.2f} "
                            f"fp={vd.get('z_fp',0):3d}(r={vd.get('z_rec',0):.2f}) dpS={vd.get('deep_pre_steps',0):3d} "
                            f"hpD={vd.get('hp_day_max',0):.2f} ms={d.get('policy_mean_ms',0):.1f} rem={len(pending)}",
                            flush=True,
                        )
                    st_names = set(retry(lambda: cli("ls", "-s", sname, remote_stage)).splitlines())
                    if "exit_p12.code" in st_names:
                        wait_bg_job(sname, "p12", remote_stage, timeout_s=60)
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
        ("V9_v12_OracleOcc", ORACLE_4),
        ("V9_v12_FreshSlope", FRESH_6),
        ("V9_v12_RealDeep13", DEEP13_4),
        ("V9_v12_RealDeep20", TOP2_HEAT),
        ("V9_v12_Cool200", COOL_4),
        ("V9_v12_NFPlus", NF_4),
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
                f"fp:{vd9.get('z_fp',0):3d}->{vd.get('z_fp',0):3d} r:{vd9.get('z_rec',0):.2f}->{vd.get('z_rec',0):.2f} "
                f"dpS={vd.get('deep_pre_steps',0):3d} hpD={vd.get('hp_day_max',0):.2f} fsl={vd.get('fresh_sl',0)}",
                flush=True,
            )
            rows[s] = dict(dV9_pct=(tn / b9 - 1) * 100.0, dV7_pct=(tn / b7 - 1) * 100.0, dProxy_e5=dp * 1e5, v9_diag=vd)
        print(f"  => DIRECT MEASURED SUM dProxy = {dp_tot*1e5:+.2f}e-5 ({dp_tot/v9_proxy*100:+.3f}% of 40-ep!)", flush=True)
        summary[v] = dict(dProxy_e5=dp_tot * 1e5, dProxy_pct_of_v9=dp_tot / v9_proxy * 100.0, rows=rows)

    (stage_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"\n[saved] {stage_dir / 'summary.json'}", flush=True)


if __name__ == "__main__":
    main()
