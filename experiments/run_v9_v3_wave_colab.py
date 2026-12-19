"""Single-Wave (~5 min) 6-Scenario 7-Day Colab Verification of V9_v3_A and V9_v3_B (12 tasks on 3 VMs!).

Reuses all 8 cached `V7_Ref` and `V9_OnV7_P990` JSONs from `results/v9_ablation_v2/episodes/`.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path
from statistics import fmean
import sys
import tempfile
import time
import uuid
import zipfile

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.run_v9_ablation_colab import (
    REMOTE_WORKER,
    SCENARIOS,
    STEPS,
    bootstrap_and_stage_vm,
    episode_fname,
    launch_bg_job,
    wait_bg_job,
)

# 6 scenarios where comfort fix matters + atlanta_4 sanity check (plus singapore_5 & train_1/fb1 for full 8 = 16 tasks!)
WAVE_SCENARIOS = [sc for sc, _ in SCENARIOS]
NEW_VARIANTS = ["V9_v3_A", "V9_v3_B"]


def main():
    from experiments.v8_colab_utils import account, cli, mock_verify_policy, read_json, retry, stop_session
    from experiments.v9_synthesis import V9_VARIANTS

    for v in NEW_VARIANTS:
        mock_verify_policy(V9_VARIANTS[v])
    print(f"[local-mock] Verified {NEW_VARIANTS} (0 simulator).", flush=True)

    stage_dir = ROOT / "results/v9_ablation_v2"
    ep_dir = stage_dir / "episodes"
    ep_dir.mkdir(parents=True, exist_ok=True)

    tasks = [(v, sc) for sc in WAVE_SCENARIOS for v in NEW_VARIANTS if not (ep_dir / episode_fname(v, sc)).exists()]
    print(f"[plan] Pending V9_v3 7-day tasks: {len(tasks)}", flush=True)

    if tasks:
        print("[before]", account(), flush=True)
        run_tag = uuid.uuid4().hex[:5]
        attempted, active = [], []
        remote_stage = "/content/work/v9_ablation_v2"
        t0 = time.monotonic()
        try:
            n_vms = min(3, max(1, (len(tasks) + 3) // 4))
            for i in range(n_vms):
                sname = f"sbv9v3_{run_tag}_{i+1}"
                attempted.append(sname)
                print(cli("new", "-s", sname, "--high-mem", timeout=180), flush=True)
                active.append(sname)

            with tempfile.TemporaryDirectory() as tmp:
                zpath = Path(tmp) / "v9_v3_bundle.zip"
                with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as zf:
                    zf.write(ROOT / "policies/energy_balanced_v7.py", "policies/energy_balanced_v7.py")
                    zf.write(ROOT / "policies/energy_balanced_v8.py", "policies/energy_balanced_v8.py")
                    zf.write(ROOT / "experiments/diag_v3_worker.py", "experiments/diag_v3_worker.py")
                    zf.write(ROOT / "experiments/v9_pde_rom_observer.py", "experiments/v9_pde_rom_observer.py")
                    zf.write(ROOT / "experiments/v9_synthesis.py", "experiments/v9_synthesis.py")
                    zf.write(ROOT / "results/v3_diagnostic/ood10_spec.json", "results/v3_diagnostic/ood10_spec.json")
                    zf.writestr("v9_ablation_v2/worker.py", REMOTE_WORKER)

                with ThreadPoolExecutor(max_workers=len(active)) as pool:
                    for fut in as_completed([pool.submit(bootstrap_and_stage_vm, s, zpath) for s in active]):
                        fut.result()
            print(f"[stage-init] {len(active)} VMs staged in {time.monotonic()-t0:.1f}s", flush=True)

            t_run = time.monotonic()
            shards = [tasks[i :: len(active)] for i in range(len(active))]

            def _run_shard(sname: str, shard):
                if not shard:
                    return
                launch_bg_job(sname, {"tasks": shard, "steps": STEPS}, "v3", remote_stage)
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
                            f"[{sname}] {d['variant']:10s} {d['scenario']:28s} "
                            f"tot={d['score']['total_score']:.6f} cm={d['score']['comfort_score']:.5f} "
                            f"r={vd['aft_corr']:.3f} zP={vd['z_prec']:.3f}(rec={vd['z_rec']:.2f},n={vd['z_pred']}) "
                            f"aP={vd['a_prec']:.2f}({vd['a_pred']}) nf={vd['nf_night']}/{vd['nf_morn']} "
                            f"p95={d['policy_p95_ms']:.1f} rem={len(pending)}",
                            flush=True,
                        )
                    st_names = set(retry(lambda: cli("ls", "-s", sname, remote_stage)).splitlines())
                    if "exit_v3.code" in st_names:
                        wait_bg_job(sname, "v3", remote_stage, timeout_s=60)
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
                    time.sleep(8)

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

    ws = sum(w for _, w in SCENARIOS)
    all_v = ["V7_Ref", "V9_OnV7_P990", "V9_v3_A", "V9_v3_B"]
    print("\n================ V9_v3 8-SCENARIO 7-DAY COMPARISON ================", flush=True)
    bt = bec = None
    for v in all_v:
        ds = [read_json(ep_dir / episode_fname(v, sc)) for sc, _ in SCENARIOS]
        wt = sum((w / ws) * d["score"]["total_score"] for (_, w), d in zip(SCENARIOS, ds))
        wec = sum((w / ws) * (d["score"]["energy_score"] + d["score"]["carbon_score"]) for (_, w), d in zip(SCENARIOS, ds))
        wcm = sum((w / ws) * d["score"]["comfort_score"] for (_, w), d in zip(SCENARIOS, ds))
        ms = fmean(d["policy_mean_ms"] for d in ds)
        p95 = fmean(d["policy_p95_ms"] for d in ds)
        if bt is None:
            bt, bec = wt, wec
        print(
            f"{v:14s} | tot={wt:.6f} ({100*(wt/bt-1):+6.2f}%) | ec=({100*(wec/bec-1):+6.2f}%) | "
            f"cm={wcm:.5f} | naive_LB~{0.00948*wt/bt:.5f} | ms={ms:.1f} (p95={p95:.1f})",
            flush=True,
        )
    print("\nPer-scenario % delta vs V7_Ref:", flush=True)
    for sc, _ in SCENARIOS:
        b = read_json(ep_dir / episode_fname("V7_Ref", sc))["score"]["total_score"]
        parts = []
        for v in all_v[1:]:
            d = read_json(ep_dir / episode_fname(v, sc))
            vd = d["v9_diag"]
            dp = 100.0 * (d["score"]["total_score"] / b - 1.0)
            parts.append(f"{v[3:]:9s}:{dp:+6.2f}%(cm={d['score']['comfort_score']:.4f},zP={vd['z_prec']:.3f},r={vd['z_rec']:.2f})")
        print(f"  {sc:28s} | " + " | ".join(parts), flush=True)


if __name__ == "__main__":
    main()
