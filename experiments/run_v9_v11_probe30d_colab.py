"""Targeted 24-Task Full-30-Day (`8,640`-step) Orthogonal Probe (`v9_v11_probe30d`) on 3 Colab VMs.

Compares directly against cached 40-ep full-30-day `V7_Baseline` (`0.0094518`) AND
`V9_v9_Final` (`0.0090558`, `40/40` wins, est. LB `0.00908` — gap `-8.28e-5` to LB `0.00900`!).
Patches `is_v9 = hasattr(policy, "v9_diagnostics")` and logs `morn_corr` (`06:00-11:00`).
Cost: 24 tasks (8/VM across 3 `--high-mem` VMs, 4 workers/VM = 2 balanced waves, ~35-45 min, ~0.55 CU).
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

MORN_5 = [
    "ood_b4/fairbanks_1",
    "ood_b0/minneapolis_1",
    "building_train_1/fairbanks_1",
    "ood_b3/minneapolis_2",
    "ood_b0/phoenix_5",
]
DEEP14_4 = [
    "ood_b4/fairbanks_1",
    "ood_b0/minneapolis_1",
    "building_train_1/fairbanks_1",
    "ood_b3/minneapolis_2",
]
TOP2_HEAT = [
    "ood_b4/fairbanks_1",
    "ood_b0/minneapolis_1",
]
NF_5 = [
    "ood_b2/atlanta_4",
    "ood_b3/phoenix_7",
    "building_train_8/denver_6",
    "building_train_5/phoenix_1",
    "building_train_5/denver_3",
]
NF_TOP2 = [
    "ood_b2/atlanta_4",
    "ood_b3/phoenix_7",
]
COOL_4 = [
    "ood_b0/phoenix_5",
    "building_train_1/phoenix_5",
    "ood_b4/singapore_5",
    "ood_b1/singapore_2",
]

ALL_PAIRS = (
    [("V9_v11_MornOcc", s) for s in MORN_5]
    + [("V9_v11_Deep14", s) for s in DEEP14_4]
    + [("V9_v11_Deep20", s) for s in TOP2_HEAT]
    + [("V9_v11_MornDeep", s) for s in TOP2_HEAT]
    + [("V9_v11_NFTime", s) for s in NF_5]
    + [("V9_v11_NFNoEve", s) for s in NF_TOP2]
    + [("V9_v11_CoolLowP", s) for s in COOL_4]
)
assert len(ALL_PAIRS) == 24, f"Expected 24 tasks, got {len(ALL_PAIRS)}"


def _build_worker() -> str:
    s = (
        BASE_RW
        .replace("v9_ablation_v2", "v9_v11_probe30d")
        .replace(
            "from experiments.v9_synthesis import V9_VARIANTS",
            "from experiments.v9_v11_push import V11_VARIANTS as V9_VARIANTS",
        )
        .replace(
            'is_v9 = variant.startswith("V9_")',
            'is_v9 = hasattr(policy, "v9_diagnostics")',
        )
    )
    # Also log morning arrival occupancy correlation (`06:00-11:00`, minutes 365..660) + z_fp!
    s = s.replace(
        "    corr_list = []",
        "    corr_list = []\n    morn_corr_list = []",
        1,
    )
    s = s.replace(
        "        true_occ = get_true_zone_occ(sim, policy) if (is_v9 and 785 <= minute < 1135) else None",
        "        true_occ = get_true_zone_occ(sim, policy) if (is_v9 and (785 <= minute < 1135 or 365 <= minute < 660)) else None",
        1,
    )
    s = s.replace(
        "        if is_v9 and true_occ is not None:",
        "        if is_v9 and true_occ is not None and 365 <= minute < 660:\n"
        "            en_m = getattr(policy, '_v9_exp_n_now', None)\n"
        "            if en_m is not None and float(np.std(true_occ)) > 1e-6 and float(np.std(en_m)) > 1e-6:\n"
        "                morn_corr_list.append(float(np.corrcoef(true_occ, en_m)[0, 1]))\n"
        "        if is_v9 and true_occ is not None and 785 <= minute < 1135:",
        1,
    )
    s = s.replace(
        "            z_pred=z_pred,",
        "            z_pred=z_pred,\n            z_fp=int(z_pred - z_tp),\n"
        "            morn_corr=round(float(np.mean(morn_corr_list)), 4) if morn_corr_list else 0.0,",
        1,
    )
    return s


def main():
    from experiments.v8_colab_utils import account, cli, mock_verify_policy, read_json, retry, stop_session
    from experiments.v9_v11_push import StandbySeedDetrendJumpHMM, V11_VARIANTS

    # 1. Unit test StandbySeedDetrendJumpHMM:
    #    (a) Exact `06:00` very-first arrival detection via 4-step standby pre-seed (on top of linear thermal drift!)
    #    (b) Extreme `-250 W` single-step glitch rejected (`L(1)/L(0) == 1.0`) during `d_n = -1` departure!
    hmm = StandbySeedDetrendJumpHMM(n_zones=10, ext_cvs=np.full(10, 5.0), seed_standby=True, glitch_margin=0.90)
    z0 = np.zeros(10)
    sig = np.full(10, 0.02)
    sl = np.linspace(-18.0, 22.0, 10)  # strong 2D diffusion drift!
    for k in range(4):
        hmm.update(0, False, sl * k, z0, z0, 260.0, sig)
    # 06:00 VERY FIRST arrival into zone 3 (+70 W)!
    q_arr = sl * 4
    q_arr[3] += 70.0
    hmm.update(1, True, q_arr, z0, z0, 260.0, sig)
    assert hmm.exp_n[3] > 0.999 and hmm.p_vac[3] < 0.001, (
        f"Standby pre-seed 06:00 test failed: en3={hmm.exp_n[3]:.5f}, pv3={hmm.p_vac[3]:.5f}"
    )
    print(f"[unit-test] Standby pre-seed 06:00 arrival PASSED: z3_en={hmm.exp_n[3]:.6f}", flush=True)

    # Now full afternoon w=1: (b1) zone 7 departs (-70 W) while zone 5 suffers -250 W glitch!
    for k in range(5, 13):
        hmm.update(10, True, sl * k, z0, z0, 260.0, sig)
    q_dep = sl * 13
    q_dep[7] -= 70.0
    q_dep[5] -= 250.0  # -3.57 occ glitch!
    hmm.update(9, True, q_dep, z0, z0, 260.0, sig)
    assert hmm.p_vac[7] > 0.999 and hmm.p_vac[5] < 0.001 and hmm.glitch_rejected >= 1, (
        f"Glitch reject failed: pv7={hmm.p_vac[7]:.5f}, pv5={hmm.p_vac[5]:.5f}, rej={hmm.glitch_rejected}"
    )
    # (b2) Even if true departure is completely masked (all others 0 W), NEITHER -250 W glitch NOR
    #      +250 W opposite-sign bounce-back (`z5`!) may falsely latch due to Student-t fat tails!
    q_mask = sl * 14
    q_mask[7] -= 70.0
    q_mask[2] -= 250.0
    hmm.update(8, True, q_mask, z0, z0, 260.0, sig)
    assert hmm.p_vac[2] < 0.25 and hmm.p_vac[5] < 0.25, (
        f"Masked/opposite glitch false-latch failed: pv2={hmm.p_vac[2]:.5f}, pv5={hmm.p_vac[5]:.5f}"
    )
    print(f"[unit-test] Two-sided Student-t glitch rejection PASSED: z7_pv={hmm.p_vac[7]:.6f}, z5_pv={hmm.p_vac[5]:.4f}, z2_pv={hmm.p_vac[2]:.4f}, rej={hmm.glitch_rejected}", flush=True)

    # 2. Pure-NumPy synthetic mock test of ALL 7 V11 variants (0 simulator imports!)
    for v, cls in V11_VARIANTS.items():
        mock_verify_policy(cls)
    print(f"[local-mock] Verified all {len(V11_VARIANTS)} V11 variants (0 simulator).", flush=True)

    # 3. Verify worker compiles cleanly & patches actually matched
    worker_src = _build_worker()
    assert 'hasattr(policy, "v9_diagnostics")' in worker_src, "is_v9 patch missed!"
    assert "morn_corr_list" in worker_src, "morn_corr patch missed!"
    compile(worker_src, "worker_v11p.py", "exec")

    # 4. Load cached 40/40 full-30-day V7 & V9_v9_Final scores
    v7_map, v9_map, w_map = {}, {}, {}
    v9_dir = ROOT / "results/energy_balanced_v9_full40/episodes"
    for d, sw, nt in [
        (ROOT / "results/energy_balanced_v7_full", 0.676, 30),
        (ROOT / "results/energy_balanced_v7_ood10", 0.324, 10),
    ]:
        for fn in sorted(glob.glob(str(d / "*/*/energy_balanced_v7/diagnostics.json"))):
            p = Path(fn)
            sc = f"{p.parts[-4]}/{p.parts[-3]}"
            v7_map[sc] = read_json(p)
            v9_map[sc] = read_json(v9_dir / episode_fname("V9_v9_Final", sc))
            w_map[sc] = sw / nt
    v7_proxy = sum(w_map[s] * v7_map[s]["score"]["total_score"] for s in v7_map)
    v9_proxy = sum(w_map[s] * v9_map[s]["score"]["total_score"] for s in v9_map)
    print(f"[cache] Loaded 40/40 V7 ({v7_proxy:.7f}) & V9_v9_Final ({v9_proxy:.7f}) 30-day baselines.", flush=True)

    stage_dir = ROOT / "results/v9_v11_probe30d"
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
    print(f"[plan] Pending full-30-day (8,640-step) probe tasks: {len(tasks)}", flush=True)

    if tasks:
        print("[before]", account(), flush=True)
        run_tag = uuid.uuid4().hex[:5]
        attempted, active = [], []
        remote_stage = "/content/work/v9_v11_probe30d"
        t0 = time.monotonic()
        try:
            n_vms = min(3, max(1, (len(tasks) + 3) // 4))
            for i in range(n_vms):
                sname = f"sbv11p_{run_tag}_{i+1}"
                attempted.append(sname)
                print(cli("new", "-s", sname, "--high-mem", timeout=180), flush=True)
                active.append(sname)

            with tempfile.TemporaryDirectory() as tmp:
                zpath = Path(tmp) / "v11_p_bundle.zip"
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
                        "experiments/v9_v11_push.py",
                        "results/v3_diagnostic/ood10_spec.json",
                    ]:
                        zf.write(ROOT / rel, rel)
                    zf.writestr("v9_v11_probe30d/worker.py", worker_src)

                with ThreadPoolExecutor(max_workers=len(active)) as pool:
                    for fut in as_completed([pool.submit(bootstrap_and_stage_vm, s, zpath) for s in active]):
                        fut.result()
            print(f"[stage-init] {len(active)} VMs staged in {time.monotonic()-t0:.1f}s", flush=True)

            # Snake-draft sharding for balanced wall-clock finish across 3 VMs
            shards = [[] for _ in range(len(active))]
            for i, it in enumerate(tasks):
                g = i // len(active)
                sl_i = (i % len(active)) if (g % 2 == 0) else (len(active) - 1 - (i % len(active)))
                shards[sl_i].append(it)

            t_run = time.monotonic()

            def _run_shard(sname: str, shard):
                if not shard:
                    return
                launch_bg_job(sname, {"tasks": shard, "steps": STEPS_30D}, "p11", remote_stage)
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
                        cm9 = v9_map[sc]["score"]["comfort_score"]
                        cmn = d["score"]["comfort_score"]
                        bl9 = v9_map[sc]["subsystems"]["blower_reward_loss"]
                        bln = d["subsystems"]["blower_reward_loss"]
                        vd = d.get("v9_diag", {})
                        dp_proxy = w_map[sc] * (tn - b9)
                        print(
                            f"[{sname}] {d['variant']:16s} {sc:28s} dV9={(tn/b9-1)*100:+6.2f}% (dV7={(tn/b7-1)*100:+6.2f}%) "
                            f"dP={dp_proxy*1e5:+5.2f}e-5 dCm={w_map[sc]*(cmn-cm9)*1e5:+5.2f} dBl={w_map[sc]*(bln-bl9)*1e5:+4.2f} "
                            f"fp={vd.get('z_fp',0):3d} mc={vd.get('morn_corr',0):.2f} "
                            f"mf/j={vd.get('morn_fill',0)}/{vd.get('morn_jet',0)} hpD={vd.get('hp_day_max',0):.2f} "
                            f"ms={d.get('policy_mean_ms',0):.1f} rem={len(pending)}",
                            flush=True,
                        )
                    st_names = set(retry(lambda: cli("ls", "-s", sname, remote_stage)).splitlines())
                    if "exit_p11.code" in st_names:
                        wait_bg_job(sname, "p11", remote_stage, timeout_s=60)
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

    # Full exact 30-day orthogonal delta report vs V9_v9_Final (0.0090558; gap = -8.28e-5 to LB 0.00900!)
    print("\n================ EXACT 30-DAY DELTA VS V9_v9_Final (0.0090558, need -8.28e-5 for LB 0.00900!) ================", flush=True)
    summary = {}
    for v, slist in [
        ("V9_v11_MornOcc", MORN_5),
        ("V9_v11_Deep14", DEEP14_4),
        ("V9_v11_Deep20", TOP2_HEAT),
        ("V9_v11_MornDeep", TOP2_HEAT),
        ("V9_v11_NFTime", NF_5),
        ("V9_v11_NFNoEve", NF_TOP2),
        ("V9_v11_CoolLowP", COOL_4),
    ]:
        dp_tot = 0.0
        cov = sum(w_map[s] * v9_map[s]["score"]["total_score"] for s in slist) / v9_proxy * 100.0
        print(f"\n--- {v} ({len(slist)} eps, cov={cov:.1f}% of V9 proxy) ---", flush=True)
        rows = {}
        for s in slist:
            d = read_json(ep_dir / episode_fname(v, s))
            b9 = v9_map[s]["score"]["total_score"]
            b7 = v7_map[s]["score"]["total_score"]
            tn = d["score"]["total_score"]
            cm9 = v9_map[s]["score"]["comfort_score"]
            cmn = d["score"]["comfort_score"]
            bl9 = v9_map[s]["subsystems"]["blower_reward_loss"]
            bln = d["subsystems"]["blower_reward_loss"]
            dp = w_map[s] * (tn - b9)
            dp_tot += dp
            vd = d.get("v9_diag", {})
            vd9 = v9_map[s].get("v9_diag", {})
            print(
                f"  {s:29s} | dV9={(tn/b9-1)*100:+6.2f}% (dV7={(tn/b7-1)*100:+6.2f}%) "
                f"dP={dp*1e5:+6.2f}e-5 | dCm={w_map[s]*(cmn-cm9)*1e5:+5.2f} dBl={w_map[s]*(bln-bl9)*1e5:+5.2f} | "
                f"fp:{vd9.get('z_fp',0):3d}->{vd.get('z_fp',0):3d} r:{vd9.get('z_rec',0):.2f}->{vd.get('z_rec',0):.2f} "
                f"mc={vd.get('morn_corr',0):.2f} mf/j={vd.get('morn_fill',0)}/{vd.get('morn_jet',0)} "
                f"dpS={vd.get('deep_pre_steps',0)} hpD={vd.get('hp_day_max',0):.2f} gr={vd.get('glitch_rej',0)} "
                f"ms={d.get('policy_mean_ms',0):.1f}",
                flush=True,
            )
            rows[s] = dict(
                dV9_pct=(tn / b9 - 1) * 100.0,
                dV7_pct=(tn / b7 - 1) * 100.0,
                dProxy_e5=dp * 1e5,
                dCm_e5=w_map[s] * (cmn - cm9) * 1e5,
                dBl_e5=w_map[s] * (bln - bl9) * 1e5,
                v9_diag=vd,
            )
        print(f"  => DIRECT MEASURED SUM dProxy = {dp_tot*1e5:+.2f}e-5 ({dp_tot/v9_proxy*100:+.3f}% of 40-ep!)", flush=True)
        summary[v] = dict(dProxy_e5=dp_tot * 1e5, dProxy_pct_of_v9=dp_tot / v9_proxy * 100.0, rows=rows)

    (stage_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"\n[saved] {stage_dir / 'summary.json'}", flush=True)


if __name__ == "__main__":
    main()
