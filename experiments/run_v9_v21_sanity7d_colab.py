"""Fast 7-Day (`2,016`-step) Colab Screen for `V9_v21` Sparse Full-Day Bipartite BP + Calibrated `06h` Sigmas!

Tests on the 6 heaviest / most diagnostic episodes (incl. `85z building_train_2/fairbanks_2`!), reusing
3 ALREADY-CACHED `V9_v19_Base` JSONs from `results/v9_v19_sanity7d/episodes/` (`21` pending tasks, 3 VMs,
~12 min, ~0.15 CU!):
  - `V9_v19_Base`      : Forward-only ExactDP + legacy `hi_rel=0.026` baseline.
  - `V9_v21_FullBP`    : Isolated Causal Sparse Active-Set Full-Day Bipartite BP (`06:00 -> t_now`).
  - `V9_v21_SharpBP`   : `FullBP` + Domino EM re-deconv + post-AdmTwin calibrated `06h` sigmas (`hi_rel=0.0095, nu=3.6`) + `JITHeat`.
  - `V9_v21_UltraSharp`: Upper-bracket calibrated `06h` sigmas (`hi_rel=0.0058, nu=3.0`) matching `morn_xray` `p50=3.7-5.8W`!
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path
import shutil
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

STEPS_7D = 2016
SCENARIOS = [
    ("ood_b4/fairbanks_1", 0.324 / 10),
    ("ood_b0/minneapolis_1", 0.324 / 10),
    ("building_train_1/fairbanks_1", 0.676 / 30),
    ("ood_b0/phoenix_5", 0.324 / 10),
    ("ood_b4/singapore_5", 0.324 / 10),
    ("building_train_8/fairbanks_8", 0.676 / 30),
]
VARIANTS = ["V9_v19_Base", "V9_v21_FullBP", "V9_v21_SharpBP", "V9_v21_UltraSharp"]
ALL_PAIRS = [(v, s) for v in VARIANTS for s, _ in SCENARIOS]
W_MAP = dict(SCENARIOS)


def _build_worker() -> str:
    return (
        BASE_RW
        .replace("v9_ablation_v2", "v9_v21_sanity7d")
        .replace(
            "    from experiments.v9_synthesis import V9_VARIANTS",
            "    from experiments.v9_v21_fullbp import V21_VARIANTS as V9_VARIANTS",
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
    from experiments.v9_v21_fullbp import V21_VARIANTS

    for v, cls in V21_VARIANTS.items():
        mock_verify_policy(cls)
    print(f"[local-mock] Verified all {len(V21_VARIANTS)} V21 variants (0 simulator).", flush=True)

    worker_src = _build_worker()
    compile(worker_src, "worker_v21s.py", "exec")

    stage_dir = ROOT / "results/v9_v21_sanity7d"
    ep_dir = stage_dir / "episodes"
    ep_dir.mkdir(parents=True, exist_ok=True)
    # Reuse already-cached `V9_v19_Base` 7-day JSONs!
    v19_dir = ROOT / "results/v9_v19_sanity7d/episodes"
    reused = 0
    for sc, _ in SCENARIOS:
        fn = episode_fname("V9_v19_Base", sc)
        if not (ep_dir / fn).exists() and (v19_dir / fn).exists():
            shutil.copy2(v19_dir / fn, ep_dir / fn)
            reused += 1
    if reused:
        print(f"[cache] Reused {reused} cached 7-day V9_v19_Base episodes.", flush=True)

    tasks = [(v, s) for v, s in ALL_PAIRS if not (ep_dir / episode_fname(v, s)).exists()]
    def _wt(pair):
        b = pair[1].split("/")[0]
        if b == "building_train_2": return 0
        if b == "ood_b4": return 1
        return 2
    tasks.sort(key=lambda x: (_wt(x), x[1], x[0]))
    print(f"[plan] Pending 7-day V21 tasks: {len(tasks)}/{len(ALL_PAIRS)}", flush=True)

    if tasks:
        print("[before]", account(), flush=True)
        run_tag = uuid.uuid4().hex[:5]
        attempted, active = [], []
        remote_stage = "/content/work/v9_v21_sanity7d"
        t0 = time.monotonic()
        try:
            for i in range(min(3, max(1, (len(tasks) + 3) // 4))):
                sname = f"sbv21s_{run_tag}_{i+1}"
                attempted.append(sname)
                print(cli("new", "-s", sname, "--high-mem", timeout=180), flush=True)
                active.append(sname)

            with tempfile.TemporaryDirectory() as tmp:
                zpath = Path(tmp) / "v21_s_bundle.zip"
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
                        "results/v3_diagnostic/ood10_spec.json",
                    ]:
                        zf.write(ROOT / rel, rel)
                    zf.writestr("v9_v21_sanity7d/worker.py", worker_src)

                with ThreadPoolExecutor(max_workers=len(active)) as pool:
                    for fut in as_completed([pool.submit(bootstrap_and_stage_vm, s, zpath) for s in active]):
                        fut.result()
            print(f"[stage-init] {len(active)} VMs staged in {time.monotonic()-t0:.1f}s", flush=True)

            shards = [[] for _ in range(len(active))]
            for i, it in enumerate(tasks):
                g = i // len(active)
                sl = (i % len(active)) if (g % 2 == 0) else (len(active) - 1 - (i % len(active)))
                shards[sl].append(it)

            def _run_shard(sname: str, shard):
                launch_bg_job(sname, {"tasks": shard, "steps": STEPS_7D}, "s21", remote_stage)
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
                            f"[{sname}] {d['variant']:17s} {d['scenario']:28s} tot={d['score']['total_score']:.6f} "
                            f"cm={d['score']['comfort_score']:.6f} r={vd.get('z_rec',0):.3f} fp={vd.get('z_fp',0):3d} "
                            f"ac={vd.get('aft_corr',0):.3f} aP={vd.get('a_pred',0):3d}({vd.get('a_prec',1):.3f}) "
                            f"bp={vd.get('bp_ok',0)}/{vd.get('bp_fail',0)} dom={vd.get('bp_dom',0)} "
                            f"ms={d.get('policy_mean_ms',0):.1f} rem={len(pending)}",
                            flush=True,
                        )
                    st_names = set(retry(lambda: cli("ls", "-s", sname, remote_stage)).splitlines())
                    if "exit_s21.code" in st_names:
                        wait_bg_job(sname, "s21", remote_stage, timeout_s=60)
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
            print(f"[done] All V21 fast 7-day tasks finished in {time.monotonic()-t0:.1f}s", flush=True)
        finally:
            for sname in attempted:
                try:
                    stop_session(sname)
                except Exception as exc:
                    print(f"[warn] stop {sname}: {exc}", flush=True)
            print("[after]", account(), flush=True)

    base_map = {sc: read_json(ep_dir / episode_fname("V9_v19_Base", sc)) for sc, _ in SCENARIOS}
    summary = {}
    print("\n=== FAST 7-DAY V21 FULL-DAY BP + SHARP 06h SIGMA SCREEN (vs V9_v19_Base) ===", flush=True)
    for v in VARIANTS:
        rows = {}
        sum_dp = sum_bu = sum_ch = sum_bl = sum_cm = 0.0
        wins = tot_fp = 0
        for sc, w in SCENARIOS:
            d = read_json(ep_dir / episode_fname(v, sc))
            b = base_map[sc]
            tn, tb = d["score"]["total_score"], b["score"]["total_score"]
            dp = w * (tn - tb) * 1e5
            dbu = w * (d["subsystems"]["burner_reward_loss"] - b["subsystems"]["burner_reward_loss"]) * 1e5
            dch = w * (d["subsystems"]["chiller_reward_loss"] - b["subsystems"]["chiller_reward_loss"]) * 1e5
            dbl = w * (d["subsystems"]["blower_reward_loss"] - b["subsystems"]["blower_reward_loss"]) * 1e5
            dcm = w * (d["score"]["comfort_score"] - b["score"]["comfort_score"]) * 1e5
            sum_dp += dp; sum_bu += dbu; sum_ch += dch; sum_bl += dbl; sum_cm += dcm
            if tn < tb - 1e-12: wins += 1
            vd = d.get("v9_diag", {}); vdb = b.get("v9_diag", {})
            tot_fp += int(vd.get("z_fp", 0))
            rows[sc] = dict(
                dBase_pct=(tn/tb-1)*100, dP_e5=dp, dBu=dbu, dCh=dch, dBl=dbl, dCm=dcm,
                r0=vdb.get("z_rec", 0), z_rec=vd.get("z_rec", 0), z_fp=vd.get("z_fp", 0),
                ac0=vdb.get("aft_corr", 0), aft_corr=vd.get("aft_corr", 0),
                a_pred=vd.get("a_pred", 0), a_prec=vd.get("a_prec", 1),
                bp_ok=vd.get("bp_ok", 0), bp_fail=vd.get("bp_fail", 0), bp_dom=vd.get("bp_dom", 0),
                ms=d.get("policy_mean_ms", 0),
            )
        summary[v] = dict(wins=wins, sum_dP_e5=sum_dp, dBu=sum_bu, dCh=sum_ch, dBl=sum_bl, dCm=sum_cm, tot_fp=tot_fp, rows=rows)
        print(
            f"\n[{v}] ({wins}/6 beat Base, tot_fp={tot_fp}) | dP={sum_dp:+6.2f}e-5 "
            f"(bu={sum_bu:+5.2f} ch={sum_ch:+5.2f} bl={sum_bl:+5.2f} cm={sum_cm:+5.2f})",
            flush=True,
        )
        for sc, r in rows.items():
            print(
                f"  {sc:28s} dB={r['dBase_pct']:+6.2f}% dP={r['dP_e5']:+5.2f} "
                f"(bu={r['dBu']:+5.2f} ch={r['dCh']:+5.2f} bl={r['dBl']:+5.2f} cm={r['dCm']:+5.2f}) "
                f"r:{r['r0']:.3f}->{r['z_rec']:.3f} ac:{r['ac0']:.3f}->{r['aft_corr']:.3f} "
                f"fp={r['z_fp']:3d} aP={r['a_pred']:3d}({r['a_prec']:.3f}) bp={r['bp_ok']}/{r['bp_fail']} ms={r['ms']:.1f}",
                flush=True,
            )
    (stage_dir / "summary.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
