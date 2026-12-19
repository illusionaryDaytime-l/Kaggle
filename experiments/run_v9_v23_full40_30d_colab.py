"""OFFICIAL FULL 40-EPISODE 30-DAY (`8,640`-STEP) COLAB VERIFICATION of `V9_v23_Champ`!

Evaluates ALL 30 Train + ALL 10 Frozen OOD scenarios (`40 * 8,640 = 345,600` simulator steps!)
across 3 concurrent Colab `--high-mem` CPU VMs (~55 min, ~0.75 CU), comparing 1-to-1 against:
  - `V7`          (`0.0094518`, Kaggle LB `0.00948`, offset `+0.0000282`)
  - `V9_v9_Final` (`0.0090558`, est. LB `0.009084`, `40/40` wins vs V7)
Target for **Kaggle LB <= 0.00900**: **`40-ep weighted proxy <= 0.008973` (`dV9 <= -8.28e-5`)**!

100% Colab simulation (0% local). Always stops all VMs in `finally:` and prints balance.
Resumable: skips any episode JSON already cached in `results/energy_balanced_v9_v23_full40/episodes/`.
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
VARIANT = "V9_v23_Champ"


def _build_worker() -> str:
    return (
        BASE_RW
        .replace("v9_ablation_v2", "v9_v23_full40")
        .replace(
            "    from experiments.v9_synthesis import V9_VARIANTS",
            "    from experiments.v9_v23_champ import V23_VARIANTS as V9_VARIANTS",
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
    from experiments.v9_v23_champ import V23_VARIANTS

    mock_verify_policy(V23_VARIANTS[VARIANT])
    print(f"[local-mock] Verified {VARIANT} (0 simulator).", flush=True)

    worker_src = _build_worker()
    assert 'hasattr(policy, "v9_diagnostics")' in worker_src
    compile(worker_src, "worker_v23_f40.py", "exec")

    v7_map, v9_map, w_map, split_map = {}, {}, {}, {}
    v9_dir = ROOT / "results/energy_balanced_v9_full40/episodes"
    for split, d, sw, nt in [
        ("train", ROOT / "results/energy_balanced_v7_full", 0.676, 30),
        ("ood", ROOT / "results/energy_balanced_v7_ood10", 0.324, 10),
    ]:
        for fn in sorted(glob.glob(str(d / "*/*/energy_balanced_v7/diagnostics.json"))):
            p = Path(fn)
            sc = f"{p.parts[-4]}/{p.parts[-3]}"
            v7_map[sc] = read_json(p)
            v9_map[sc] = read_json(v9_dir / episode_fname("V9_v9_Final", sc))
            w_map[sc] = sw / nt
            split_map[sc] = split
    assert len(v7_map) == 40, f"Expected 40 scenarios, got {len(v7_map)}"
    all_scs = sorted(v7_map.keys())
    v7_proxy = sum(w_map[s] * v7_map[s]["score"]["total_score"] for s in all_scs)
    v9_proxy = sum(w_map[s] * v9_map[s]["score"]["total_score"] for s in all_scs)
    tr_v7 = sum(v7_map[s]["score"]["total_score"] for s in all_scs if split_map[s] == "train") / 30.0
    od_v7 = sum(v7_map[s]["score"]["total_score"] for s in all_scs if split_map[s] == "ood") / 10.0
    tr_v9 = sum(v9_map[s]["score"]["total_score"] for s in all_scs if split_map[s] == "train") / 30.0
    od_v9 = sum(v9_map[s]["score"]["total_score"] for s in all_scs if split_map[s] == "ood") / 10.0
    print(
        f"[cache] V7={v7_proxy:.7f} (TR30={tr_v7:.7f}, OD10={od_v7:.7f}) | "
        f"V9_v9_Final={v9_proxy:.7f} (TR30={tr_v9:.7f}, OD10={od_v9:.7f}) | "
        f"Target <= {0.00900 - (0.00948 - v7_proxy):.7f}",
        flush=True,
    )

    stage_dir = ROOT / "results/energy_balanced_v9_v23_full40"
    ep_dir = stage_dir / "episodes"
    ep_dir.mkdir(parents=True, exist_ok=True)
    tasks = [(VARIANT, s) for s in all_scs if not (ep_dir / episode_fname(VARIANT, s)).exists()]

    # Heavy buildings first (85z train_2, 65z train_5, ood_b4, ood_b0, train_1) for tight LPT balance across 3 VMs!
    def _wt(pair):
        b = pair[1].split("/")[0]
        order = {
            "building_train_2": 0,
            "building_train_5": 1,
            "ood_b4": 2,
            "building_train_4": 3,
            "building_train_1": 4,
            "ood_b0": 5,
            "ood_b3": 6,
            "building_train_8": 7,
            "ood_b2": 8,
            "building_train_7": 9,
            "ood_b1": 10,
        }
        return (order.get(b, 99), -v9_map[pair[1]]["score"]["total_score"] * w_map[pair[1]])

    tasks.sort(key=_wt)
    print(f"[plan] Pending FULL 40-ep 30-day tasks: {len(tasks)}/40", flush=True)

    if tasks:
        print("[before]", account(), flush=True)
        run_tag = uuid.uuid4().hex[:5]
        attempted, active = [], []
        remote_stage = "/content/work/v9_v23_full40"
        t0 = time.monotonic()
        try:
            n_vms = min(3, max(1, (len(tasks) + 3) // 4))
            for i in range(n_vms):
                sname = f"sbv23f_{run_tag}_{i+1}"
                attempted.append(sname)
                print(cli("new", "-s", sname, "--high-mem", timeout=180), flush=True)
                active.append(sname)

            with tempfile.TemporaryDirectory() as tmp:
                zpath = Path(tmp) / "v23_f40_bundle.zip"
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
                        "experiments/v9_v19_breakthrough.py",
                        "experiments/v9_v21_fullbp.py",
                        "experiments/v9_v22_aftbp.py",
                        "experiments/v9_v23_champ.py",
                        "results/v3_diagnostic/ood10_spec.json",
                    ]:
                        zf.write(ROOT / rel, rel)
                    zf.writestr("v9_v23_full40/worker.py", worker_src)

                with ThreadPoolExecutor(max_workers=len(active)) as pool:
                    for fut in as_completed([pool.submit(bootstrap_and_stage_vm, s, zpath) for s in active]):
                        fut.result()
            print(f"[stage-init] {len(active)} VMs staged in {time.monotonic()-t0:.1f}s", flush=True)

            # Snake-draft sharding for balanced wall time across 3 VMs
            shards = [[] for _ in range(len(active))]
            for i, it in enumerate(tasks):
                g = i // len(active)
                sl = (i % len(active)) if (g % 2 == 0) else (len(active) - 1 - (i % len(active)))
                shards[sl].append(it)
            print(f"[shards] counts={[len(s) for s in shards]}", flush=True)

            def _run_shard(sname: str, shard):
                if not shard:
                    return
                launch_bg_job(sname, {"tasks": shard, "steps": STEPS_30D}, "f23", remote_stage)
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
                        w = w_map[sc]
                        vd = d.get("v9_diag", {}); vd9 = v9_map[sc].get("v9_diag", {})
                        dp = w * (tn - b9) * 1e5
                        dcm = w * (d["score"]["comfort_score"] - v9_map[sc]["score"]["comfort_score"]) * 1e5
                        print(
                            f"[{sname}] {sc:30s} dV9={(tn/b9-1)*100:+6.2f}% (dV7={(tn/b7-1)*100:+6.2f}%) "
                            f"dP={dp:+5.2f}e-5 dCm={dcm:+5.2f} r:{vd9.get('z_rec',0):.2f}->{vd.get('z_rec',0):.2f} "
                            f"fp:{vd9.get('z_fp',0):3d}->{vd.get('z_fp',0):3d} "
                            f"aP:{vd9.get('a_pred',0):3d}->{vd.get('a_pred',0):3d}({vd.get('a_prec',1):.3f}) "
                            f"dpS={vd.get('deep_pre_steps',0):3d} jit={vd.get('jit_skip',0):2d} bp={vd.get('bp_aft',0):3d} "
                            f"ms={d.get('policy_mean_ms',0):.1f}/{d.get('policy_p95_ms',0):.1f} rem={len(pending)}",
                            flush=True,
                        )
                    st_names = set(retry(lambda: cli("ls", "-s", sname, remote_stage)).splitlines())
                    if "exit_f23.code" in st_names:
                        wait_bg_job(sname, "f23", remote_stage, timeout_s=60)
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
            print(f"[done] All 40 FULL-30-DAY V23 tasks finished in {time.monotonic()-t0:.1f}s", flush=True)
        finally:
            for sname in attempted:
                try:
                    stop_session(sname)
                except Exception as exc:
                    print(f"[warn] stop {sname}: {exc}", flush=True)
            print("[after]", account(), flush=True)

    # Compute exact official 40-episode weighted summary!
    rows = {}
    tr_sum = od_sum = ec_sum = cm_sum = 0.0
    bu_sum = ch_sum = bl_sum = pm_sum = 0.0
    bu9 = ch9 = bl9 = pm9 = cm9 = 0.0
    wins_v7 = wins_v9 = tot_fp = tot_fp9 = 0
    tr_wv7 = od_wv7 = tr_wv9 = od_wv9 = 0
    for sc in all_scs:
        p = ep_dir / episode_fname(VARIANT, sc)
        if not p.exists():
            continue
        d = read_json(p); b9 = v9_map[sc]; b7 = v7_map[sc]; w = w_map[sc]
        tn = d["score"]["total_score"]; t9 = b9["score"]["total_score"]; t7 = b7["score"]["total_score"]
        if split_map[sc] == "train":
            tr_sum += tn
            if tn < t7: tr_wv7 += 1
            if tn < t9: tr_wv9 += 1
        else:
            od_sum += tn
            if tn < t7: od_wv7 += 1
            if tn < t9: od_wv9 += 1
        if tn < t7: wins_v7 += 1
        if tn < t9: wins_v9 += 1
        ec_sum += w * (d["score"]["energy_score"] + d["score"]["carbon_score"])
        cm_sum += w * d["score"]["comfort_score"]
        bu_sum += w * d["subsystems"]["burner_reward_loss"]
        ch_sum += w * d["subsystems"]["chiller_reward_loss"]
        bl_sum += w * d["subsystems"]["blower_reward_loss"]
        pm_sum += w * d["subsystems"].get("pump_reward_loss", 0.0)
        bu9 += w * b9["subsystems"]["burner_reward_loss"]
        ch9 += w * b9["subsystems"]["chiller_reward_loss"]
        bl9 += w * b9["subsystems"]["blower_reward_loss"]
        pm9 += w * b9["subsystems"].get("pump_reward_loss", 0.0)
        cm9 += w * b9["score"]["comfort_score"]
        vd = d.get("v9_diag", {}); vd9 = b9.get("v9_diag", {})
        tot_fp += int(vd.get("z_fp", 0))
        tot_fp9 += int(vd9.get("z_fp", 0))
        rows[sc] = dict(
            split=split_map[sc], weight=w, v7=t7, v9=t9, v23=tn,
            dV7_pct=(tn / t7 - 1.0) * 100.0, dV9_pct=(tn / t9 - 1.0) * 100.0,
            dP_v7_e5=w * (tn - t7) * 1e5, dP_v9_e5=w * (tn - t9) * 1e5,
            dBu_e5=w * (d["subsystems"]["burner_reward_loss"] - b9["subsystems"]["burner_reward_loss"]) * 1e5,
            dCh_e5=w * (d["subsystems"]["chiller_reward_loss"] - b9["subsystems"]["chiller_reward_loss"]) * 1e5,
            dBl_e5=w * (d["subsystems"]["blower_reward_loss"] - b9["subsystems"]["blower_reward_loss"]) * 1e5,
            dCm_e5=w * (d["score"]["comfort_score"] - b9["score"]["comfort_score"]) * 1e5,
            z_rec=vd.get("z_rec", 0), z_prec=vd.get("z_prec", 1), z_fp=vd.get("z_fp", 0),
            z_fp9=vd9.get("z_fp", 0), a_pred=vd.get("a_pred", 0), a_prec=vd.get("a_prec", 1),
            bp_aft=vd.get("bp_aft", 0), bp_fail=vd.get("bp_fail", 0), dpS=vd.get("deep_pre_steps", 0),
            jit=vd.get("jit_skip", 0), ms=d.get("policy_mean_ms", 0), p95=d.get("policy_p95_ms", 0),
        )
    tr_mean = tr_sum / 30.0
    od_mean = od_sum / 10.0
    proxy = 0.676 * tr_mean + 0.324 * od_mean
    lb_offset = 0.00948 - v7_proxy
    est_lb = proxy + lb_offset
    summary = dict(
        variant=VARIANT, n_episodes=len(rows), steps=STEPS_30D,
        v7_proxy=v7_proxy, v9_proxy=v9_proxy, proxy=proxy,
        est_lb=est_lb, lb_offset=lb_offset,
        dV7_pct=(proxy / v7_proxy - 1.0) * 100.0, dV7_e5=(proxy - v7_proxy) * 1e5,
        dV9_pct=(proxy / v9_proxy - 1.0) * 100.0, dV9_e5=(proxy - v9_proxy) * 1e5,
        tr30=tr_mean, od10=od_mean, tr30_dV7_pct=(tr_mean / tr_v7 - 1) * 100, od10_dV7_pct=(od_mean / od_v7 - 1) * 100,
        tr30_dV9_pct=(tr_mean / tr_v9 - 1) * 100, od10_dV9_pct=(od_mean / od_v9 - 1) * 100,
        ec=ec_sum, cm=cm_sum,
        subsystems_e5=dict(burner=bu_sum*1e5, chiller=ch_sum*1e5, blower=bl_sum*1e5, pump=pm_sum*1e5, comfort=cm_sum*1e5),
        delta_v9_sub_e5=dict(burner=(bu_sum-bu9)*1e5, chiller=(ch_sum-ch9)*1e5, blower=(bl_sum-bl9)*1e5, pump=(pm_sum-pm9)*1e5, comfort=(cm_sum-cm9)*1e5),
        wins_v7=wins_v7, tr_wins_v7=tr_wv7, od_wins_v7=od_wv7,
        wins_v9=wins_v9, tr_wins_v9=tr_wv9, od_wins_v9=od_wv9,
        tot_fp=tot_fp, tot_fp_v9=tot_fp9, rows=rows,
    )
    (stage_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(
        f"\n================ OFFICIAL FULL 40-EP 30-DAY SUMMARY: {VARIANT} ================\n"
        f"  Proxy        : {proxy:.7f}  (Est. Kaggle LB = {est_lb:.5f}, offset = +{lb_offset:.7f})\n"
        f"  vs V7        : {summary['dV7_pct']:+.2f}%  ({summary['dV7_e5']:+.2f}e-5) | Wins: {wins_v7}/40 (TR {tr_wv7}/30, OD {od_wv7}/10)\n"
        f"  vs V9_v9_Fin : {summary['dV9_pct']:+.2f}%  ({summary['dV9_e5']:+.2f}e-5) | Wins: {wins_v9}/40 (TR {tr_wv9}/30, OD {od_wv9}/10)\n"
        f"  Splits       : TR30={tr_mean:.7f} (dV7 {summary['tr30_dV7_pct']:+.2f}%, dV9 {summary['tr30_dV9_pct']:+.2f}%) | "
        f"OD10={od_mean:.7f} (dV7 {summary['od10_dV7_pct']:+.2f}%, dV9 {summary['od10_dV9_pct']:+.2f}%)\n"
        f"  dSub vs V9   : bu={(bu_sum-bu9)*1e5:+.2f} ch={(ch_sum-ch9)*1e5:+.2f} bl={(bl_sum-bl9)*1e5:+.2f} pm={(pm_sum-pm9)*1e5:+.2f} cm={(cm_sum-cm9)*1e5:+.2f} (1e-5)\n"
        f"  Global FPs   : {tot_fp} (down from {tot_fp9} in V9_v9_Final!)\n"
        f"================================================================================",
        flush=True,
    )
    for sc, r in sorted(rows.items(), key=lambda kv: kv[1]["dP_v9_e5"]):
        print(
            f"  {sc:30s} [{r['split']:5s}] dV9={r['dV9_pct']:+6.2f}% ({r['dP_v9_e5']:+5.2f}e-5) "
            f"dV7={r['dV7_pct']:+6.2f}% | bu={r['dBu_e5']:+5.2f} ch={r['dCh_e5']:+5.2f} bl={r['dBl_e5']:+5.2f} cm={r['dCm_e5']:+5.2f} "
            f"| r={r['z_rec']:.3f} fp:{r['z_fp9']:3d}->{r['z_fp']:3d} aP={r['a_pred']:3d}({r['a_prec']:.3f}) dpS={r['dpS']:3d} jit={r['jit']:2d} ms={r['ms']:.1f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
