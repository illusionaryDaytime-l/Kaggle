"""ThermoBalance V13 Probe 2 Colab Runner: 5 Surgical Breakthroughs vs Cached `V12_Base`.

100% Google Colab simulation / 0% local simulation.
Reuses exact cached 10-day `V12_Base` episodes from `results/v13_probe1_10d/episodes/` (`seed=0` identical!)
-> runs ONLY `5 variants x 9 scenarios = 45` 10-day tasks across 3 Colab VMs (~22 min, ~0.45 CU)!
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
    episode_fname,
    launch_bg_job,
    wait_bg_job,
)
from experiments.v12_colab_helper import build_starter_kit_tar, robust_stage_vm

STEPS_10D = 2880
W_OD = 0.324 / 10.0
W_TR = 0.676 / 30.0

SCENARIOS = [
    ("ood_b4/fairbanks_1", W_OD),
    ("ood_b0/minneapolis_1", W_OD),
    ("building_train_1/fairbanks_1", W_TR),
    ("ood_b0/phoenix_5", W_OD),
    ("ood_b4/singapore_5", W_OD),
    ("ood_b2/denver_1", W_OD),
    ("ood_b2/atlanta_4", W_OD),
    ("building_train_2/fairbanks_2", W_TR),
    ("ood_b1/fairbanks_3", W_OD),
]
VARIANTS = [
    "V13_Q1_PreBurst_Clean",
    "V13_Q2_PreBurst_TrimDeep",
    "V13_Q3_PostRush_Kappa16",
    "V13_Q4_PostRush_Kappa11",
    "V13_Q5_MiddayDuty_Fixed",
]


def _build_worker() -> str:
    return (
        BASE_RW
        .replace("v9_ablation_v2", "v13_probe2")
        .replace(
            "    from experiments.v9_synthesis import V9_VARIANTS",
            "    from experiments.v13_probe2 import V13_PROBE2_VARIANTS as V9_VARIANTS",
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
    keep_policies = {"__init__.py", "energy_balanced_v7.py", "energy_balanced_v8.py"}
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as zf:
        for folder_name in ("policies", "experiments", "colab_tools"):
            fd = ROOT / folder_name
            if fd.exists():
                for p in sorted(fd.glob("*.py")):
                    if folder_name == "experiments" and p.name.startswith("run_"):
                        continue
                    if folder_name == "policies" and p.name not in keep_policies:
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
        zf.writestr("v13_probe2/worker.py", worker_src)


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
    compile(worker_src, "worker_v13_p2.py", "exec")

    out_dir = ROOT / "results/v13_probe2_10d"
    ep_dir = out_dir / "episodes"
    ep_dir.mkdir(parents=True, exist_ok=True)

    # Reuse exact cached `V12_Base` episodes from Probe 1
    base_src_dir = ROOT / "results/v13_probe1_10d/episodes"
    for sc, _ in SCENARIOS:
        fn = episode_fname("V12_Base", sc)
        if not (ep_dir / fn).exists() and (base_src_dir / fn).exists():
            shutil.copy2(base_src_dir / fn, ep_dir / fn)

    all_tasks = [(v, sc) for sc, _ in SCENARIOS for v in VARIANTS]
    pending_tasks = [(v, sc) for v, sc in all_tasks if not (ep_dir / episode_fname(v, sc)).exists()]
    pending_tasks.sort(key=_cost, reverse=True)
    print(f"[plan] Pending 10d V13 Probe 2 tasks: {len(pending_tasks)}/{len(all_tasks)}", flush=True)

    if pending_tasks:
        print("[before]", retry(account, attempts=8, delay=5.0), flush=True)
        run_tag = uuid.uuid4().hex[:5]
        attempted, active = [], []
        remote_stage = "/content/work/v13_probe2"
        t0 = time.monotonic()
        try:
            for i in range(3):
                sname = f"sbv13p2_{run_tag}_{i+1}"
                attempted.append(sname)
                print(retry(lambda sn=sname: cli("new", "-s", sn, "--high-mem", timeout=180), attempts=6, delay=8.0), flush=True)
                active.append(sname)
            time.sleep(10.0)

            with tempfile.TemporaryDirectory() as tmp:
                sk_tar = build_starter_kit_tar(Path(tmp) / "starter-kit.tar.gz")
                zpath = Path(tmp) / "v13_p2_bundle.zip"
                _bundle_zip(zpath, worker_src)
                print(f"[bundle] sk={sk_tar.stat().st_size / 1024:.1f} KB, code={zpath.stat().st_size / 1024:.1f} KB", flush=True)
                healthy = []
                for sn in active:
                    try:
                        robust_stage_vm(sn, sk_tar, zpath)
                        healthy.append(sn)
                    except Exception as exc:
                        print(f"[stage-warn] Dropping flaky VM {sn}: {exc}", flush=True)
                        try:
                            retry(lambda s=sn: stop_session(s), attempts=6, delay=5.0)
                        except Exception:
                            pass
                if not healthy:
                    raise RuntimeError("All VMs failed bootstrap!")
                active = sorted(healthy)
            print(f"[stage-init] {len(active)} healthy VMs staged in {time.monotonic()-t0:.1f}s", flush=True)

            shards: list[list[tuple[str, str]]] = [[] for _ in range(len(active))]
            loads = [0.0] * len(active)
            for t_item in pending_tasks:
                j = min(range(len(active)), key=lambda k: loads[k])
                shards[j].append(t_item)
                loads[j] += _cost(t_item)

            def _run_vm(sname: str, shard: list[tuple[str, str]]) -> None:
                if not shard:
                    return
                retry(lambda: launch_bg_job(sname, {"tasks": shard, "steps": STEPS_10D}, "p2", remote_stage), attempts=6, delay=6.0)
                pending = {episode_fname(v, sc) for v, sc in shard}
                deadline = time.monotonic() + 5400.0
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
                        onf = d.get("control", {}).get("ahu_on_frac_occupied", 0.0)
                        print(
                            f"[{sname}] {d['variant']:24s} {d['scenario']:28s} "
                            f"tot={d['score']['total_score']:.6f} cm={d['score']['comfort_score']:.5f} "
                            f"on={onf:.3f} pH={vd.get('p_h_off',0):3d}/{vd.get('p_h_chg',0):3d} "
                            f"mH={vd.get('md_h_off',0):3d} mC={vd.get('md_c_off',0):3d} "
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
                futs = [pool.submit(_run_vm, sn, sh) for sn, sh in zip(active, shards)]
                for f in as_completed(futs):
                    f.result()
            print(f"[done] 10d V13 Probe 2 finished in {time.monotonic() - t0:.1f}s", flush=True)
        finally:
            for sn in attempted:
                try:
                    retry(lambda s=sn: stop_session(s), attempts=8, delay=5.0)
                except Exception as exc:
                    print(f"[warn] stop {sn}: {exc}", flush=True)
            print("[after]", retry(account, attempts=8, delay=5.0), flush=True)

    def _load(v: str, sc: str):
        p = ep_dir / episode_fname(v, sc)
        return read_json(p) if p.exists() else None

    base_map = {sc: _load("V12_Base", sc) for sc, _ in SCENARIOS}
    summary: dict[str, Any] = {}
    print("\n================ V13 PROBE 2 (10-DAY, 61.6% OF PROXY) vs V12_Base ================")
    for v in VARIANTS:
        wins = 0
        sum_dp = dbu = dch = dbl = dpm = dcm = 0.0
        fp0 = fpv = 0
        rows = {}
        print(f"\n--- {v} vs V12_Base ---")
        for sc, w in SCENARIOS:
            b, r = base_map[sc], _load(v, sc)
            if not b or not r:
                continue
            bt, rt = float(b["score"]["total_score"]), float(r["score"]["total_score"])
            dp = w * (rt - bt) * 1e5
            pct = (rt / bt - 1.0) * 100.0
            bs, rs = b["subsystems"], r["subsystems"]
            bu = w * (rs["burner_reward_loss"] - bs["burner_reward_loss"]) * 1e5
            ch = w * (rs["chiller_reward_loss"] - bs["chiller_reward_loss"]) * 1e5
            bl = w * (rs["blower_reward_loss"] - bs["blower_reward_loss"]) * 1e5
            pm = w * (rs["pump_reward_loss"] - bs["pump_reward_loss"]) * 1e5
            cm = w * (r["score"]["comfort_score"] - b["score"]["comfort_score"]) * 1e5
            if rt < bt:
                wins += 1
            sum_dp += dp; dbu += bu; dch += ch; dbl += bl; dpm += pm; dcm += cm
            bd, rd = b.get("v9_diag", {}), r.get("v9_diag", {})
            f0, fv = int(bd.get("z_fp", 0)), int(rd.get("z_fp", 0))
            fp0 += f0; fpv += fv
            bon = b.get("control", {}).get("ahu_on_frac_occupied", 0.0)
            ron = r.get("control", {}).get("ahu_on_frac_occupied", 0.0)
            ext = (
                f"on={bon:.3f}->{ron:.3f} "
                f"pH={rd.get('p_h_off',0)}/{rd.get('p_h_chg',0)} "
                f"pC={rd.get('p_c_off',0)}/{rd.get('p_c_chg',0)} "
                f"mH={rd.get('md_h_off',0)}/{rd.get('md_h_chg',0)} "
                f"mC={rd.get('md_c_off',0)}/{rd.get('md_c_chg',0)}"
            )
            print(
                f"  {sc:29s}: {pct:+6.2f}% ({dp:+6.2f}e-5) | Bu={bu:+6.2f} Ch={ch:+6.2f} Bl={bl:+5.2f} Pm={pm:+4.2f} Cm={cm:+5.2f} | "
                f"r={bd.get('z_rec',0):.3f}->{rd.get('z_rec',0):.3f} fp={f0}->{fv} ms={r['policy_mean_ms']:.1f} {ext}"
            )
            rows[sc] = dict(
                pct=pct, dP_e5=dp, dBu=bu, dCh=ch, dBl=bl, dPm=pm, dCm=cm,
                z_rec=rd.get("z_rec", 0), fp=fv, ms=r["policy_mean_ms"], on_frac=ron,
            )
        print(
            f"  ==> {v:24s}: wins={wins}/{len(rows)} | SUM dP={sum_dp:+6.2f}e-5 (extrap 40ep ~ {sum_dp/0.616:+6.2f}e-5) | "
            f"Bu={dbu:+6.2f} Ch={dch:+6.2f} Bl={dbl:+5.2f} Pm={dpm:+4.2f} Cm={dcm:+5.2f} | fp={fp0}->{fpv}"
        )
        summary[v] = dict(wins=wins, n=len(rows), sum_dP_e5=sum_dp, dBu=dbu, dCh=dch, dBl=dbl, dPm=dpm, dCm=dcm, rows=rows)

    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"\n[saved] {out_dir / 'summary.json'}", flush=True)


if __name__ == "__main__":
    main()
