"""Fast 7-Day (`2,016`-step) 3-VM Colab Screen (`v9_v15_sanity7d`, ~7 min, ~0.08 CU)!

Reuses cached 7-day `V9_v9_Final` & `V9_v14_ExactSafe` from `results/v9_v14_sanity7d/episodes/`
and tests all 4 orthogonal breakthroughs cleanly across the 4 heaviest proxy episodes (41.9% of proxy):
  - `V9_v15_EMSafe`    (EM-Deconvolved Consecutive Slopes + 2-Pass EM Replay + Rich AdmTwin)
  - `V9_v15_Dual06`    (+ 15-min Dual-Control Quiet-`06:00` pre-arrival soak)
  - `V9_v15_EMStack`   (+ Cool215 + strict `hp_day>=48` deep-prestart skip + 30h reheat gate; 2 core eps)
  - `V9_v15_BayesAHU`  (EMStack + exact permanent-OA/fan-loss Bayes-optimal bounded-drift AHU shutoff)
  - `V9_v15_DualBayes` (Dual06 + BayesAHU + EMStack combined!)
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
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

STEPS_7D = 2016
CORE_4 = [
    "ood_b0/minneapolis_1",
    "ood_b4/fairbanks_1",
    "building_train_1/fairbanks_1",
    "ood_b0/phoenix_5",
]
ALL_PAIRS = (
    [("V9_v15_EMSafe", s) for s in CORE_4]
    + [("V9_v15_Dual06", s) for s in CORE_4]
    + [("V9_v15_BayesAHU", s) for s in CORE_4]
    + [("V9_v15_DualBayes", s) for s in CORE_4]
    + [("V9_v15_EMStack", "ood_b0/minneapolis_1"), ("V9_v15_EMStack", "ood_b0/phoenix_5")]
)
assert len(ALL_PAIRS) == 18


def _build_worker() -> str:
    return (
        BASE_RW
        .replace("v9_ablation_v2", "v9_v15_sanity7d")
        .replace(
            "    from experiments.v9_synthesis import V9_VARIANTS",
            "    from experiments.v9_v15_emdeconv import V15_VARIANTS as V9_VARIANTS",
        )
        .replace(
            'is_v9 = variant.startswith("V9_")',
            'is_v9 = hasattr(policy, "v9_diagnostics")',
        )
        .replace(
            "    corr_list = []",
            "    corr_list = []\n    c13_list = []",
            1,
        )
        .replace(
            "                    corr_list.append(float(np.corrcoef(true_occ, en_est)[0, 1]))",
            "                    _cc = float(np.corrcoef(true_occ, en_est)[0, 1])\n"
            "                    corr_list.append(_cc)\n"
            "                    if minute == 785:\n"
            "                        c13_list.append(_cc)",
            1,
        )
        .replace(
            "            z_pred=z_pred,",
            "            z_pred=z_pred,\n"
            "            z_fp=int(z_pred - z_tp),\n"
            "            corr_1300=float(np.mean(c13_list)) if c13_list else 0.0,",
            1,
        )
    )


def main():
    from experiments.v8_colab_utils import account, cli, read_json, retry, stop_session

    worker_src = _build_worker()
    assert 'hasattr(policy, "v9_diagnostics")' in worker_src
    compile(worker_src, "worker_v15s7.py", "exec")

    prev_dir = ROOT / "results/v9_v14_sanity7d/episodes"
    stage_dir = ROOT / "results/v9_v15_sanity7d"
    ep_dir = stage_dir / "episodes"
    ep_dir.mkdir(parents=True, exist_ok=True)
    tasks = [(v, s) for v, s in ALL_PAIRS if not (ep_dir / episode_fname(v, s)).exists()]
    print(f"[plan] V15 7-day screen pending: {len(tasks)}/{len(ALL_PAIRS)}", flush=True)

    b9_map = {}
    for sc in CORE_4:
        p = prev_dir / episode_fname("V9_v9_Final", sc)
        if p.exists():
            b9_map[sc] = read_json(p)

    if tasks:
        print("[before]", account(), flush=True)
        run_tag = uuid.uuid4().hex[:5]
        attempted, active = [], []
        remote_stage = "/content/work/v9_v15_sanity7d"
        t0 = time.monotonic()
        try:
            n_vms = min(3, max(1, (len(tasks) + 5) // 6))
            for i in range(n_vms):
                sname = f"sbv15s_{run_tag}_{i+1}"
                attempted.append(sname)
                print(cli("new", "-s", sname, "--high-mem", timeout=180), flush=True)
                active.append(sname)

            with tempfile.TemporaryDirectory() as tmp:
                zpath = Path(tmp) / "v15_s7.zip"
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
                        "results/v3_diagnostic/ood10_spec.json",
                    ]:
                        zf.write(ROOT / rel, rel)
                    zf.writestr("v9_v15_sanity7d/worker.py", worker_src)

                with ThreadPoolExecutor(max_workers=len(active)) as pool:
                    for fut in as_completed([pool.submit(bootstrap_and_stage_vm, s, zpath) for s in active]):
                        fut.result()
            print(f"[stage-init] {len(active)} VMs staged in {time.monotonic()-t0:.1f}s", flush=True)

            # Balance ood_b4 (51z, slowest) evenly across all 3 VMs
            tasks.sort(key=lambda x: (0 if "ood_b4" in x[1] else (1 if "train_1" in x[1] else 2), x[1], x[0]))
            shards = [[] for _ in range(len(active))]
            for i, it in enumerate(tasks):
                shards[i % len(active)].append(it)

            def _run_shard(sname: str, shard):
                if not shard:
                    return
                launch_bg_job(sname, {"tasks": shard, "steps": STEPS_7D}, "s15", remote_stage)
                pending = {episode_fname(v, sc) for v, sc in shard}
                deadline = time.monotonic() + 2400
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
                        b = b9_map.get(d["scenario"])
                        dv9 = f"{(d['score']['total_score']/b['score']['total_score']-1)*100:+6.2f}%" if b else "   n/a "
                        dcm = (d["score"]["comfort_score"] - b["score"]["comfort_score"]) * 1e5 if b else 0.0
                        print(
                            f"[{sname}] {d['variant']:16s} {d['scenario']:28s} dV9={dv9} dCm={dcm:+6.2f} "
                            f"c13={vd.get('corr_1300',0):.3f} caft={vd.get('aft_corr',0):.3f} "
                            f"rec={vd.get('z_rec',0):.3f} fp={vd.get('z_fp',0):3d} "
                            f"aP={vd.get('a_pred',0):3d}({vd.get('a_prec',1):.3f}) "
                            f"ms={d.get('policy_mean_ms',0):.1f} rem={len(pending)}",
                            flush=True,
                        )
                    st_names = set(retry(lambda: cli("ls", "-s", sname, remote_stage)).splitlines())
                    if "exit_s15.code" in st_names:
                        wait_bg_job(sname, "s15", remote_stage, timeout_s=60)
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
            print(f"[done] All V15 7-day tasks finished in {time.monotonic()-t0:.1f}s", flush=True)
        finally:
            for sname in attempted:
                try:
                    stop_session(sname)
                except Exception as exc:
                    print(f"[warn] stop {sname}: {exc}", flush=True)
            print("[after]", account(), flush=True)

    # Full comparison table including cached V9_v9_Final & V9_v14_ExactSafe!
    w_map = {
        "ood_b0/minneapolis_1": 0.324 / 10,
        "ood_b4/fairbanks_1": 0.324 / 10,
        "ood_b0/phoenix_5": 0.324 / 10,
        "building_train_1/fairbanks_1": 0.676 / 30,
    }
    res = {}
    for sc in CORE_4:
        for v in ("V9_v9_Final", "V9_v14_ExactSafe"):
            p = prev_dir / episode_fname(v, sc)
            if p.exists():
                res[(v, sc)] = read_json(p)
        for v in ("V9_v15_EMSafe", "V9_v15_Dual06", "V9_v15_EMStack", "V9_v15_BayesAHU", "V9_v15_DualBayes"):
            p = ep_dir / episode_fname(v, sc)
            if p.exists():
                res[(v, sc)] = read_json(p)

    print("\n=== 7-DAY PROGRESSION (V9 -> V14 -> V15 EM / Dual06 / EMStack / BayesAHU / DualBayes) ===", flush=True)
    for sc in CORE_4:
        b = res.get(("V9_v9_Final", sc))
        print(f"\n--- {sc} (w={w_map[sc]:.5f}) ---")
        for v in ("V9_v9_Final", "V9_v14_ExactSafe", "V9_v15_EMSafe", "V9_v15_Dual06", "V9_v15_EMStack", "V9_v15_BayesAHU", "V9_v15_DualBayes"):
            d = res.get((v, sc))
            if not d:
                continue
            vd = d.get("v9_diag", {})
            tot = d["score"]["total_score"]
            bt = b["score"]["total_score"]
            sb, sn = b["subsystems"], d["subsystems"]
            dv9 = (tot / bt - 1) * 100
            dp = w_map[sc] * (tot - bt) * 1e5
            print(
                f"  {v:16s} | dV9={dv9:+6.2f}% (dP={dp:+5.2f}e-5) "
                f"dBu={(sn['burner_reward_loss']-sb['burner_reward_loss'])*1e5:+6.1f} "
                f"dCh={(sn['chiller_reward_loss']-sb['chiller_reward_loss'])*1e5:+6.1f} "
                f"dBl={(sn['blower_reward_loss']-sb['blower_reward_loss'])*1e5:+5.1f} "
                f"dCm={(d['score']['comfort_score']-b['score']['comfort_score'])*1e5:+6.1f} | "
                f"c13={vd.get('corr_1300',0):.3f} caft={vd.get('aft_corr',0):.3f} "
                f"rec={vd.get('z_rec',0):.3f} fp={vd.get('z_fp',0):3d} aP={vd.get('a_pred',0):3d}({vd.get('a_prec',1):.3f}) ms={d.get('policy_mean_ms',0):.1f}",
                flush=True,
            )

    print("\n=== 4-EP WEIGHTED SUM (dProxy_e5 vs V9_v9_Final; 7d proxy scale) ===", flush=True)
    for v in ("V9_v14_ExactSafe", "V9_v15_EMSafe", "V9_v15_Dual06", "V9_v15_BayesAHU", "V9_v15_DualBayes"):
        if all((v, sc) in res for sc in CORE_4):
            s_dp = sum(w_map[sc] * (res[(v, sc)]["score"]["total_score"] - res[("V9_v9_Final", sc)]["score"]["total_score"]) * 1e5 for sc in CORE_4)
            s_ec = sum(w_map[sc] * ((res[(v, sc)]["score"]["total_score"] - res[(v, sc)]["score"]["comfort_score"]) - (res[("V9_v9_Final", sc)]["score"]["total_score"] - res[("V9_v9_Final", sc)]["score"]["comfort_score"])) * 1e5 for sc in CORE_4)
            s_cm = s_dp - s_ec
            print(f"  {v:16s} | sum_dP = {s_dp:+6.2f}e-5  (energy={s_ec:+6.2f}e-5, cm={s_cm:+6.2f}e-5)", flush=True)

    (stage_dir / "summary.json").write_text(json.dumps(
        {f"{v}__{sc}": {
            "total": d["score"]["total_score"],
            "comfort": d["score"]["comfort_score"],
            "v9_diag": d.get("v9_diag", {}),
            "policy_mean_ms": d.get("policy_mean_ms", 0),
        } for (v, sc), d in res.items()}, indent=2
    ))


if __name__ == "__main__":
    main()
