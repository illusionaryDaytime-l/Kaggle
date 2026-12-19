"""Fast 7-Day (`2,016`-step) 2-VM Colab Sanity Check (`v9_v14_sanity7d`) for Exact-DP `v14`!

Runs 12 fast 7-day tasks (6/VM across 2 `--high-mem` VMs, ~4-5 min, ~0.05 CU):
  - `V9_v9_Final` baseline on the 4 heaviest proxy episodes (41.9% of proxy)
  - `V9_v14_ExactSafe` on those 4 + 85-zone `building_train_2/fairbanks_2` (FP & speed stress)
  - Ablations (`V9_v14_NoSeed`, `V9_v14_NoReplay`, `V9_v14_NoSurv`) on `ood_b0/minneapolis_1`

Logs exact `c13` (13:05 post-replay correlation), `aft_corr`, `z_rec`, `z_fp`, `a_pred`,
`a_prec`, `mad2_max_w`, `replays`, `mean_ms`, and exact 7-day `dV9%` delta before any 30-day run!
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
    [("V9_v9_Final", s) for s in CORE_4]
    + [("V9_v14_ExactSafe", s) for s in CORE_4 + ["building_train_2/fairbanks_2"]]
    + [
        ("V9_v14_NoSeed", "ood_b0/minneapolis_1"),
        ("V9_v14_NoReplay", "ood_b0/minneapolis_1"),
        ("V9_v14_NoSurv", "ood_b0/minneapolis_1"),
    ]
)
assert len(ALL_PAIRS) == 12


def _build_worker() -> str:
    s = (
        BASE_RW
        .replace("v9_ablation_v2", "v9_v14_sanity7d")
        .replace(
            "    from experiments.v9_synthesis import V9_VARIANTS",
            "    from experiments.v9_final_v9 import V9_FINAL_VARIANTS\n"
            "    from experiments.v9_v14_exactbayes import V14_VARIANTS\n"
            "    V9_VARIANTS = {**V9_FINAL_VARIANTS, **V14_VARIANTS}",
        )
        .replace(
            'is_v9 = variant.startswith("V9_")',
            'is_v9 = hasattr(policy, "v9_diagnostics")',
        )
        .replace(
            "    corr_list = []",
            "    corr_list = []\n    c13_list = []\n    pv_miss_sum = 0.0\n    pv_miss_n = 0",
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
            "                    z_tp += int(np.sum(emp & lm))",
            "                    z_tp += int(np.sum(emp & lm))\n"
            "                _miss = emp & (~lm)\n"
            "                if np.any(_miss):\n"
            "                    pv_miss_sum += float(np.sum(policy._v9_p_vac_now[_miss]))\n"
            "                    pv_miss_n += int(np.sum(_miss))",
            1,
        )
        .replace(
            "            z_pred=z_pred,",
            "            z_pred=z_pred,\n"
            "            z_fp=int(z_pred - z_tp),\n"
            "            corr_1300=float(np.mean(c13_list)) if c13_list else 0.0,\n"
            "            pv_miss_mean=float(pv_miss_sum / max(1, pv_miss_n)),",
            1,
        )
    )
    return s


def main():
    from experiments.v8_colab_utils import account, cli, read_json, retry, stop_session

    worker_src = _build_worker()
    assert 'hasattr(policy, "v9_diagnostics")' in worker_src
    compile(worker_src, "worker_v14s7.py", "exec")

    stage_dir = ROOT / "results/v9_v14_sanity7d"
    ep_dir = stage_dir / "episodes"
    ep_dir.mkdir(parents=True, exist_ok=True)
    tasks = [(v, s) for v, s in ALL_PAIRS if not (ep_dir / episode_fname(v, s)).exists()]
    print(f"[plan] 7-day sanity tasks pending: {len(tasks)}/{len(ALL_PAIRS)}", flush=True)

    if tasks:
        print("[before]", account(), flush=True)
        run_tag = uuid.uuid4().hex[:5]
        attempted, active = [], []
        remote_stage = "/content/work/v9_v14_sanity7d"
        t0 = time.monotonic()
        try:
            n_vms = min(2, max(1, (len(tasks) + 5) // 6))
            for i in range(n_vms):
                sname = f"sbv14s_{run_tag}_{i+1}"
                attempted.append(sname)
                print(cli("new", "-s", sname, "--high-mem", timeout=180), flush=True)
                active.append(sname)

            with tempfile.TemporaryDirectory() as tmp:
                zpath = Path(tmp) / "v14_s7_bundle.zip"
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
                        "results/v3_diagnostic/ood10_spec.json",
                    ]:
                        zf.write(ROOT / rel, rel)
                    zf.writestr("v9_v14_sanity7d/worker.py", worker_src)

                with ThreadPoolExecutor(max_workers=len(active)) as pool:
                    for fut in as_completed([pool.submit(bootstrap_and_stage_vm, s, zpath) for s in active]):
                        fut.result()
            print(f"[stage-init] {len(active)} VMs staged in {time.monotonic()-t0:.1f}s", flush=True)

            # Put 85z train_2 first on VM 0 for balanced wall-clock
            tasks.sort(key=lambda x: (0 if "train_2" in x[1] else (1 if "ood_b4" in x[1] or "ood_b0" in x[1] else 2), x[1], x[0]))
            shards = [[] for _ in range(len(active))]
            for i, it in enumerate(tasks):
                shards[i % len(active)].append(it)

            def _run_shard(sname: str, shard):
                if not shard:
                    return
                launch_bg_job(sname, {"tasks": shard, "steps": STEPS_7D}, "s14", remote_stage)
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
                        print(
                            f"[{sname}] {d['variant']:16s} {d['scenario']:28s} "
                            f"tot={d['score']['total_score']:.6f} cm={d['score']['comfort_score']*1e5:5.2f} "
                            f"c13={vd.get('corr_1300',0):.3f} caft={vd.get('aft_corr',0):.3f} "
                            f"rec={vd.get('z_rec',0):.3f} fp={vd.get('z_fp',0):3d} "
                            f"aP={vd.get('a_pred',0):3d}({vd.get('a_prec',1):.3f}) "
                            f"m2max={vd.get('mad2_max_w',0):4.1f}W rep={vd.get('replays',0)} "
                            f"ms={d.get('policy_mean_ms',0):.2f} rem={len(pending)}",
                            flush=True,
                        )
                    st_names = set(retry(lambda: cli("ls", "-s", sname, remote_stage)).splitlines())
                    if "exit_s14.code" in st_names:
                        wait_bg_job(sname, "s14", remote_stage, timeout_s=60)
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
            print(f"[done] All 7-day tasks finished in {time.monotonic()-t0:.1f}s", flush=True)
        finally:
            for sname in attempted:
                try:
                    stop_session(sname)
                except Exception as exc:
                    print(f"[warn] stop {sname}: {exc}", flush=True)
            print("[after]", account(), flush=True)

    # Summary table
    res = {}
    for v, sc in ALL_PAIRS:
        p = ep_dir / episode_fname(v, sc)
        if p.exists():
            res[(v, sc)] = read_json(p)

    print("\n=== 7-DAY SANITY SUMMARY (Exact-DP v14 vs V9_v9_Final) ===", flush=True)
    for sc in CORE_4 + ["building_train_2/fairbanks_2"]:
        b = res.get(("V9_v9_Final", sc))
        for v in ("V9_v9_Final", "V9_v14_ExactSafe", "V9_v14_NoSeed", "V9_v14_NoReplay", "V9_v14_NoSurv"):
            d = res.get((v, sc))
            if not d:
                continue
            vd = d.get("v9_diag", {})
            tot = d["score"]["total_score"]
            dv9 = f"{(tot / b['score']['total_score'] - 1) * 100:+6.2f}%" if b else "   n/a "
            print(
                f"{sc:28s} | {v:16s} | tot={tot:.6f} ({dv9}) | "
                f"c13={vd.get('corr_1300',0):.3f} caft={vd.get('aft_corr',0):.3f} "
                f"rec={vd.get('z_rec',0):.3f} missPv={vd.get('pv_miss_mean',0):.3f} "
                f"fp={vd.get('z_fp',0):3d} aP={vd.get('a_pred',0):3d}({vd.get('a_prec',1):.3f}) "
                f"m2max={vd.get('mad2_max_w',0):4.1f}W ms={d.get('policy_mean_ms',0):.2f}",
                flush=True,
            )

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
