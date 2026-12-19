"""ThermoBalance V11 Probe 2 Colab Runner: 10-Day (`2,880`-step) X-Ray-Driven Orthogonal Screen on 3 Colab VMs.

Reuses the 10 already-cached `V9_Base` 10-day episodes from `results/v11_probe1_10d/episodes/`
so only 50 new episodes run across 3 `--high-mem` Colab VMs (~16-18 min, ~0.25 CU).
100% Google Colab simulation / 0% local simulation.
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

STEPS_10D = 2880
W_OD = 0.324 / 10.0
W_TR = 0.676 / 30.0

SCENARIOS = [
    ("ood_b4/fairbanks_1", W_OD),
    ("ood_b0/minneapolis_1", W_OD),
    ("building_train_1/fairbanks_1", W_TR),
    ("ood_b0/phoenix_5", W_OD),
    ("ood_b3/minneapolis_2", W_OD),
    ("ood_b4/singapore_5", W_OD),
    ("ood_b2/atlanta_4", W_OD),
    ("ood_b3/phoenix_7", W_OD),
    ("building_train_2/fairbanks_2", W_TR),
    ("ood_b1/fairbanks_3", W_OD),
]
VARIANTS = [
    "V11_P2_LiveBP",
    "V11_P2_LiveBP_Lag",
    "V11_P2_LiveBP_AHU",
    "V11_P2_PlantClean",
    "V11_P2_Plant_CoolCap",
]


def _build_worker() -> str:
    return (
        BASE_RW
        .replace("v9_ablation_v2", "v11_probe2")
        .replace(
            "    from experiments.v9_synthesis import V9_VARIANTS",
            "    from experiments.v11_probe2 import V11_PROBE2_VARIANTS as V9_VARIANTS",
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


def _bundle_zip(zpath: Path, worker_src: str) -> None:
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as zf:
        for folder_name in ("policies", "experiments", "colab_tools"):
            fd = ROOT / folder_name
            if fd.exists():
                for p in sorted(fd.glob("*.py")):
                    if folder_name == "experiments" and p.name.startswith("run_"):
                        continue
                    zf.write(p, f"{folder_name}/{p.name}")
        for extra_rel, arc_name in (
            ("results/v3_diagnostic/ood10_spec.json", "results/v3_diagnostic/ood10_spec.json"),
            ("results/v3_diagnostic/ood10_spec.json", "ood10_spec.json"),
            ("policies/v6_weights.json", "policies/v6_weights.json"),
        ):
            ep = ROOT / extra_rel
            if ep.exists():
                zf.write(ep, arc_name)
        zf.writestr("v11_probe2/worker.py", worker_src)


def _cost(task: tuple[str, str]) -> float:
    _, sc = task
    if "fairbanks_2" in sc:
        return 2.4
    if "ood_b1" in sc:
        return 1.7
    return 1.0


def main() -> None:
    from experiments.v8_colab_utils import account, cli, read_json, retry, stop_session

    worker_src = _build_worker()
    compile(worker_src, "worker_v11_p2.py", "exec")

    out_dir = ROOT / "results/v11_probe2_10d"
    ep_dir = out_dir / "episodes"
    ep_dir.mkdir(parents=True, exist_ok=True)

    # Reuse exact cached 10-day `V9_Base` episodes from Probe 1 (same seed, worker & scenarios!)
    p1_ep_dir = ROOT / "results/v11_probe1_10d/episodes"
    for sc, _ in SCENARIOS:
        fn = episode_fname("V9_Base", sc)
        dst = ep_dir / fn
        if not dst.exists():
            src = p1_ep_dir / fn
            if not src.exists():
                raise FileNotFoundError(f"Missing cached V9_Base episode: {src}")
            shutil.copy2(src, dst)

    all_tasks = [(v, sc) for sc, _ in SCENARIOS for v in VARIANTS]
    pending_tasks = [(v, sc) for v, sc in all_tasks if not (ep_dir / episode_fname(v, sc)).exists()]
    pending_tasks.sort(key=_cost, reverse=True)
    print(f"[plan] Pending 10d V11 Probe 2 tasks: {len(pending_tasks)}/{len(all_tasks)} (10 V9_Base cached)", flush=True)

    if pending_tasks:
        print("[before]", retry(account, attempts=8, delay=5.0), flush=True)
        run_tag = uuid.uuid4().hex[:5]
        attempted, active = [], []
        remote_stage = "/content/work/v11_probe2"
        t0 = time.monotonic()
        try:
            for i in range(3):
                sname = f"sbv11p2_{run_tag}_{i+1}"
                attempted.append(sname)
                print(retry(lambda sn=sname: cli("new", "-s", sn, "--high-mem", timeout=180), attempts=5, delay=5.0), flush=True)
                active.append(sname)

            with tempfile.TemporaryDirectory() as tmp:
                zpath = Path(tmp) / "v11_p2_bundle.zip"
                _bundle_zip(zpath, worker_src)
                print(f"[bundle] {zpath.stat().st_size / 1024:.1f} KB", flush=True)
                with ThreadPoolExecutor(max_workers=len(active)) as pool:
                    def _stage(idx: int, sn: str):
                        if idx > 0:
                            time.sleep(idx * 4.0)
                        try:
                            retry(lambda: bootstrap_and_stage_vm(sn, zpath), attempts=3, delay=6.0)
                            return sn, None
                        except Exception as exc:
                            return sn, exc

                    futs = [pool.submit(_stage, i, s) for i, s in enumerate(active)]
                    healthy = []
                    for fut in as_completed(futs):
                        sn, err = fut.result()
                        if err is None:
                            healthy.append(sn)
                        else:
                            print(f"[stage-warn] Dropping flaky VM {sn}: {err}", flush=True)
                            try:
                                retry(lambda s=sn: stop_session(s), attempts=5, delay=4.0)
                            except Exception:
                                pass
                    if not healthy:
                        raise RuntimeError("All VMs failed bootstrap!")
                    active = sorted(healthy)
            print(f"[stage-init] {len(active)} healthy VMs staged in {time.monotonic()-t0:.1f}s", flush=True)

            shards: list[list[tuple[str, str]]] = [[] for _ in range(len(active))]
            loads = [0.0] * len(active)
            for task in pending_tasks:
                bi = int(min(range(len(active)), key=lambda i: loads[i]))
                shards[bi].append(task)
                loads[bi] += _cost(task)

            def _run_vm(sname: str, shard: list[tuple[str, str]]) -> None:
                if not shard:
                    return
                retry(lambda: launch_bg_job(sname, {"tasks": shard, "steps": STEPS_10D}, "p2", remote_stage), attempts=6, delay=6.0)
                pending = {episode_fname(v, sc) for v, sc in shard}
                deadline = time.monotonic() + 2400
                consec_err = 0
                while time.monotonic() < deadline:
                    try:
                        out_names = set(
                            retry(lambda: cli("ls", "-s", sname, f"{remote_stage}/out"), attempts=8, delay=6.0).splitlines()
                        )
                        consec_err = 0
                    except Exception as exc:
                        consec_err += 1
                        print(f"[{sname}] poll err ({consec_err}/6): {exc}", flush=True)
                        if consec_err >= 6:
                            raise
                        time.sleep(12)
                        continue
                    for fname in sorted(pending & {n for n in out_names if n.endswith(".json")}):
                        loc = ep_dir / fname
                        tmp_p = ep_dir / (fname + ".part")
                        retry(
                            lambda f=fname, tp=tmp_p: cli("download", "-s", sname, f"{remote_stage}/out/{f}", tp),
                            attempts=8, delay=6.0,
                        )
                        d = read_json(tmp_p)
                        tmp_p.replace(loc)
                        pending.remove(fname)
                        vd = d.get("v9_diag", {})
                        print(
                            f"[{sname}] {d['variant']:20s} {d['scenario']:28s} "
                            f"tot={d['score']['total_score']:.6f} cm={d['score']['comfort_score']:.5f} "
                            f"r={vd.get('z_rec',0):.3f} fp={vd.get('z_fp',0):2d} "
                            f"ms={d.get('policy_mean_ms',0):.1f}/{d.get('policy_p95_ms',0):.1f} rem={len(pending)}",
                            flush=True,
                        )
                    try:
                        st_names = set(
                            retry(lambda: cli("ls", "-s", sname, remote_stage), attempts=8, delay=6.0).splitlines()
                        )
                    except Exception:
                        time.sleep(12)
                        continue
                    if "exit_p2.code" in st_names:
                        retry(lambda: wait_bg_job(sname, "p2", remote_stage, timeout_s=60), attempts=5, delay=5.0)
                        out_names = set(
                            retry(lambda: cli("ls", "-s", sname, f"{remote_stage}/out"), attempts=8, delay=6.0).splitlines()
                        )
                        for fname in sorted(pending & {n for n in out_names if n.endswith(".json")}):
                            loc = ep_dir / fname
                            tmp_p = ep_dir / (fname + ".part")
                            retry(
                                lambda f=fname, tp=tmp_p: cli("download", "-s", sname, f"{remote_stage}/out/{f}", tp),
                                attempts=8, delay=6.0,
                            )
                            tmp_p.replace(loc)
                            pending.remove(fname)
                        if pending:
                            raise RuntimeError(f"{sname}: missing after exit: {pending}")
                        break
                    time.sleep(10)

            with ThreadPoolExecutor(max_workers=len(active)) as pool:
                futs = [pool.submit(_run_vm, s, shards[i]) for i, s in enumerate(active)]
                for fut in as_completed(futs):
                    fut.result()
            print(f"[done] All 50 10-day Probe 2 tasks finished in {time.monotonic()-t0:.1f}s", flush=True)
        finally:
            for sname in attempted:
                try:
                    retry(lambda sn=sname: stop_session(sn), attempts=8, delay=5.0)
                except Exception as exc:
                    print(f"[warn] stop {sname}: {exc}", flush=True)
            try:
                print("[after]", retry(account, attempts=8, delay=5.0), flush=True)
            except Exception as exc:
                print(f"[warn] after account: {exc}", flush=True)

    # Full structured comparison vs cached V9_Base
    base_map = {sc: read_json(ep_dir / episode_fname("V9_Base", sc)) for sc, _ in SCENARIOS}
    summary = {}
    print("\n=== V11 PROBE 2 (10-DAY / 2,880-STEP) SUMMARY vs V9_Base (10 SCENARIOS = 57.2% PROXY) ===", flush=True)
    for v in VARIANTS:
        sdp = sbu = sch = sbl = scm = 0.0
        wins = fp_v = fp_b = 0
        per_sc = {}
        print(f"\n--- {v} ---", flush=True)
        for sc, w in SCENARIOS:
            d = read_json(ep_dir / episode_fname(v, sc))
            b = base_map[sc]
            tn, tb = d["score"]["total_score"], b["score"]["total_score"]
            dp = w * (tn - tb) * 1e5
            bu = w * (d["subsystems"]["burner_reward_loss"] - b["subsystems"]["burner_reward_loss"]) * 1e5
            ch = w * (d["subsystems"]["chiller_reward_loss"] - b["subsystems"]["chiller_reward_loss"]) * 1e5
            bl = w * (d["subsystems"]["blower_reward_loss"] - b["subsystems"]["blower_reward_loss"]) * 1e5
            cm = w * (d["score"]["comfort_score"] - b["score"]["comfort_score"]) * 1e5
            vd, vdb = d.get("v9_diag", {}), b.get("v9_diag", {})
            fv, fb = int(vd.get("z_fp", 0)), int(vdb.get("z_fp", 0))
            sdp += dp; sbu += bu; sch += ch; sbl += bl; scm += cm
            fp_v += fv; fp_b += fb
            if dp < 0:
                wins += 1
            extra = {k: vd[k] for k in ("bp_ok", "bp_aft", "bp_live", "ld_bay", "ps_cut", "ps_fix", "w350", "drain", "eod_dr") if k in vd}
            per_sc[sc] = dict(pct=(tn / tb - 1) * 100, dP=dp, bu=bu, ch=ch, bl=bl, cm=cm, r_b=vdb.get("z_rec", 0), r_v=vd.get("z_rec", 0), fp_b=fb, fp_v=fv, ms=d.get("policy_mean_ms", 0), p95=d.get("policy_p95_ms", 0), extra=extra)
            print(
                f"  {sc:28s} {(tn/tb-1)*100:+6.2f}% ({dp:+5.2f}) bu={bu:+5.2f} ch={ch:+5.2f} bl={bl:+5.2f} cm={cm:+5.2f} "
                f"r:{vdb.get('z_rec',0):.3f}->{vd.get('z_rec',0):.3f} fp:{fb}->{fv} ms={d.get('policy_mean_ms',0):.1f}/{d.get('policy_p95_ms',0):.1f} {extra}",
                flush=True,
            )
        summary[v] = dict(wins=wins, dP=sdp, bu=sbu, ch=sch, bl=sbl, cm=scm, fp_b=fp_b, fp_v=fp_v, per_sc=per_sc)
        print(f"==> {v:22s}: {wins}/10 wins | dP={sdp:+6.2f}e-5 (bu={sbu:+.2f} ch={sch:+.2f} bl={sbl:+.2f} cm={scm:+.2f}) | fp:{fp_b}->{fp_v}", flush=True)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
