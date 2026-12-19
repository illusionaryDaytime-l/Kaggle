"""24-Task Full-30-Day (`8,640`-step) Targeted Colab Probe (`v9_v17_probe30d`, 3 VMs, ~48 min, ~0.60 CU)!

Evaluates 3 clean Pareto bracket points (`V9_v17_Clean`, `V9_v17_Bayes`, `V9_v17_DeepOpt`) across
8 of the heaviest full-30-day episodes (`56.3%` of total 40-ep proxy, incl. 85-zone `train_2/fb2` FP
stress + both desert cooling eps + tropical `singapore_5` + all 4 top heating eps!) directly against
cached 40-ep `V7` (`0.0094518`, LB `0.00948`) AND `V9_v9_Final` (`0.0090558`, LB `0.00908`).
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
TOP_8 = [
    "ood_b4/fairbanks_1",
    "ood_b0/minneapolis_1",
    "building_train_1/fairbanks_1",
    "ood_b0/phoenix_5",
    "ood_b3/minneapolis_2",
    "ood_b4/singapore_5",
    "building_train_1/phoenix_5",
    "building_train_2/fairbanks_2",
]
VARIANTS = ["V9_v17_Clean", "V9_v17_Bayes", "V9_v17_DeepOpt"]
ALL_PAIRS = [(v, s) for v in VARIANTS for s in TOP_8]
assert len(ALL_PAIRS) == 24


def _build_worker() -> str:
    return (
        BASE_RW
        .replace("v9_ablation_v2", "v9_v17_probe30d")
        .replace(
            "    from experiments.v9_synthesis import V9_VARIANTS",
            "    from experiments.v9_v17_probe import V17_VARIANTS as V9_VARIANTS",
        )
        .replace(
            'is_v9 = variant.startswith("V9_")',
            'is_v9 = hasattr(policy, "v9_diagnostics")',
        )
        .replace(
            "            z_pred=z_pred,",
            "            z_pred=z_pred,\n            z_fp=int(z_pred - z_tp),",
            1,
        )
    )


def main():
    from experiments.v8_colab_utils import account, cli, mock_verify_policy, read_json, retry, stop_session
    from experiments.v9_v17_probe import V17_VARIANTS

    for v, cls in V17_VARIANTS.items():
        mock_verify_policy(cls)
    print(f"[local-mock] Verified all {len(V17_VARIANTS)} V17 variants (0 simulator).", flush=True)

    worker_src = _build_worker()
    assert 'hasattr(policy, "v9_diagnostics")' in worker_src
    compile(worker_src, "worker_v17p.py", "exec")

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
    top8_share = sum(w_map[s] * v9_map[s]["score"]["total_score"] for s in TOP_8) / v9_proxy
    print(f"[cache] V7={v7_proxy:.7f} | V9_v9_Final={v9_proxy:.7f} | TOP_8 share={top8_share*100:.1f}%", flush=True)

    stage_dir = ROOT / "results/v9_v17_probe30d"
    ep_dir = stage_dir / "episodes"
    ep_dir.mkdir(parents=True, exist_ok=True)
    tasks = [(v, s) for v, s in ALL_PAIRS if not (ep_dir / episode_fname(v, s)).exists()]

    def _wt(pair):
        b = pair[1].split("/")[0]
        if b == "building_train_2":
            return 0  # 85z: exactly 1 per VM!
        if b == "ood_b4":
            return 1  # 51z: exactly 2 per VM!
        if b == "building_train_1":
            return 2  # 39z: exactly 2 per VM!
        return 3      # 32z: exactly 3 per VM!

    tasks.sort(key=lambda x: (_wt(x), x[1], x[0]))
    print(f"[plan] Pending full-30-day tasks: {len(tasks)}/{len(ALL_PAIRS)}", flush=True)

    if tasks:
        print("[before]", account(), flush=True)
        run_tag = uuid.uuid4().hex[:5]
        attempted, active = [], []
        remote_stage = "/content/work/v9_v17_probe30d"
        t0 = time.monotonic()
        try:
            n_vms = min(3, max(1, (len(tasks) + 3) // 4))
            for i in range(n_vms):
                sname = f"sbv17p_{run_tag}_{i+1}"
                attempted.append(sname)
                print(cli("new", "-s", sname, "--high-mem", timeout=180), flush=True)
                active.append(sname)

            with tempfile.TemporaryDirectory() as tmp:
                zpath = Path(tmp) / "v17_p_bundle.zip"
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
                        "experiments/v9_v15_emdeconv.py",
                        "experiments/v9_v16_plant.py",
                        "experiments/v9_v17_probe.py",
                        "results/v3_diagnostic/ood10_spec.json",
                    ]:
                        zf.write(ROOT / rel, rel)
                    zf.writestr("v9_v17_probe30d/worker.py", worker_src)

                with ThreadPoolExecutor(max_workers=len(active)) as pool:
                    for fut in as_completed([pool.submit(bootstrap_and_stage_vm, s, zpath) for s in active]):
                        fut.result()
            print(f"[stage-init] {len(active)} VMs staged in {time.monotonic()-t0:.1f}s", flush=True)

            # Snake-shard so every VM gets 1x 85z, 2x 51z, 2x 39z, 3x 32z!
            shards = [[] for _ in range(len(active))]
            for i, it in enumerate(tasks):
                g = i // len(active)
                sl_i = (i % len(active)) if (g % 2 == 0) else (len(active) - 1 - (i % len(active)))
                shards[sl_i].append(it)

            def _run_shard(sname: str, shard):
                if not shard:
                    return
                launch_bg_job(sname, {"tasks": shard, "steps": STEPS_30D}, "p17", remote_stage)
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
                            f"[{sname}] {d['variant']:14s} {sc:28s} dV9={(tn/b9-1)*100:+6.2f}% (dV7={(tn/b7-1)*100:+6.2f}%) "
                            f"dP={dp*1e5:+5.2f}e-5 dCm={w_map[sc]*(cmn-cm9)*1e5:+5.2f} dBl={w_map[sc]*(bln-bl9)*1e5:+5.2f} "
                            f"r:{vd9.get('z_rec',0):.2f}->{vd.get('z_rec',0):.2f} fp:{vd9.get('z_fp',0):3d}->{vd.get('z_fp',0):3d} "
                            f"aP:{vd9.get('a_pred',0):3d}->{vd.get('a_pred',0):3d}({vd.get('a_prec',1):.3f}) "
                            f"ms={d.get('policy_mean_ms',0):.1f} rem={len(pending)}",
                            flush=True,
                        )
                    st_names = set(retry(lambda: cli("ls", "-s", sname, remote_stage)).splitlines())
                    if "exit_p17.code" in st_names:
                        wait_bg_job(sname, "p17", remote_stage, timeout_s=60)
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
            print(f"[done] All 24 full-30-day tasks finished in {time.monotonic()-t0:.1f}s", flush=True)
        finally:
            for sname in attempted:
                try:
                    stop_session(sname)
                except Exception as exc:
                    print(f"[warn] stop {sname}: {exc}", flush=True)
            print("[after]", account(), flush=True)

    # Full-30-day summary table & 40-ep proxy projection!
    summary = {}
    print(f"\n=== FULL 30-DAY (`8,640`-STEP) V17 PROBE SUMMARY (TOP 8 = {top8_share*100:.1f}% of proxy) ===", flush=True)
    for v in VARIANTS:
        rows = {}
        sum_dp = sum_bu = sum_ch = sum_bl = sum_cm = 0.0
        wins_v9 = wins_v7 = tot_fp = 0
        for sc in TOP_8:
            p = ep_dir / episode_fname(v, sc)
            if not p.exists():
                continue
            d = read_json(p)
            b9 = v9_map[sc]; b7 = v7_map[sc]; w = w_map[sc]
            tn = d["score"]["total_score"]; t9 = b9["score"]["total_score"]; t7 = b7["score"]["total_score"]
            dp = w * (tn - t9) * 1e5
            dbu = w * (d["subsystems"]["burner_reward_loss"] - b9["subsystems"]["burner_reward_loss"]) * 1e5
            dch = w * (d["subsystems"]["chiller_reward_loss"] - b9["subsystems"]["chiller_reward_loss"]) * 1e5
            dbl = w * (d["subsystems"]["blower_reward_loss"] - b9["subsystems"]["blower_reward_loss"]) * 1e5
            dcm = w * (d["score"]["comfort_score"] - b9["score"]["comfort_score"]) * 1e5
            sum_dp += dp; sum_bu += dbu; sum_ch += dch; sum_bl += dbl; sum_cm += dcm
            if tn < t9: wins_v9 += 1
            if tn < t7: wins_v7 += 1
            vd = d.get("v9_diag", {})
            tot_fp += int(vd.get("z_fp", 0))
            rows[sc] = dict(dV9_pct=(tn/t9-1)*100, dV7_pct=(tn/t7-1)*100, dP_e5=dp, dBu=dbu, dCh=dch, dBl=dbl, dCm=dcm,
                            z_rec=vd.get("z_rec", 0), z_fp=vd.get("z_fp", 0), a_pred=vd.get("a_pred", 0), a_prec=vd.get("a_prec", 1),
                            deep_pre=vd.get("deep_pre_steps", 0), ms=d.get("policy_mean_ms", 0))
        extrap_dp = sum_dp / top8_share if top8_share > 0 else sum_dp
        proj_proxy = v9_proxy + extrap_dp * 1e-5
        # Kaggle calibration offset: V7 LB 0.00948 vs proxy 0.0094518 => +0.0000282
        proj_lb = proj_proxy + (0.00948 - v7_proxy)
        summary[v] = dict(n=len(rows), wins_v9=wins_v9, wins_v7=wins_v7, sum_dP_e5=sum_dp,
                          sum_dBu=sum_bu, sum_dCh=sum_ch, sum_dBl=sum_bl, sum_dCm=sum_cm,
                          tot_fp=tot_fp, extrap_40_dP_e5=extrap_dp, proj_proxy=proj_proxy, proj_lb=proj_lb, rows=rows)
        print(
            f"\n[{v}] ({wins_v9}/{len(rows)} beat V9, {wins_v7}/{len(rows)} beat V7, tot_fp={tot_fp}) "
            f"| TOP8 dP={sum_dp:+6.2f}e-5 (bu={sum_bu:+5.2f} ch={sum_ch:+5.2f} bl={sum_bl:+5.2f} cm={sum_cm:+5.2f}) "
            f"| Extrap40={extrap_dp:+6.2f}e-5 => proxy={proj_proxy:.7f} (est LB={proj_lb:.5f})",
            flush=True,
        )
        for sc, r in rows.items():
            print(
                f"  {sc:28s} dV9={r['dV9_pct']:+6.2f}% dV7={r['dV7_pct']:+6.2f}% dP={r['dP_e5']:+5.2f} "
                f"(bu={r['dBu']:+5.2f} ch={r['dCh']:+5.2f} bl={r['dBl']:+5.2f} cm={r['dCm']:+5.2f}) "
                f"r={r['z_rec']:.3f} fp={r['z_fp']:3d} aP={r['a_pred']:3d}({r['a_prec']:.3f}) dpS={r['deep_pre']:3d} ms={r['ms']:.1f}",
                flush=True,
            )

    (stage_dir / "summary.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
