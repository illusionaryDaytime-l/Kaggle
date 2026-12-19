"""Fast 7-Day (`2,016`-step) Colab Screen for ThermoBalance V10 Probe 5 across 12 Scenarios (`67.8%` of Proxy!).

Reuses all 10 cached `V10_Base` JSONs from Probe 1 and computes `V10_Base` ONLY for the 2 newly added
high-weight OOD scenarios (`ood_b3/minneapolis_2`, `ood_b2/atlanta_4`).
Total = 50 fast selective tasks across 3 staggered `--high-mem` CPU VMs (~15-18 min, ~0.32 CU).
100% Colab simulation / 0% local simulation.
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
W_OD = 0.324 / 10.0
W_TR = 0.676 / 30.0

HEAT_SCENARIOS = [
    ("ood_b4/fairbanks_1", W_OD),
    ("ood_b0/minneapolis_1", W_OD),
    ("building_train_1/fairbanks_1", W_TR),
    ("building_train_8/fairbanks_8", W_TR),
    ("ood_b3/minneapolis_2", W_OD),
    ("ood_b2/denver_1", W_OD),
    ("ood_b1/fairbanks_3", W_OD),
    ("building_train_2/fairbanks_2", W_TR),
]
COOL_SCENARIOS = [
    ("ood_b0/phoenix_5", W_OD),
    ("ood_b4/singapore_5", W_OD),
    ("ood_b2/atlanta_4", W_OD),
    ("ood_b3/phoenix_7", W_OD),
]
ALL_SCENARIOS = HEAT_SCENARIOS + COOL_SCENARIOS
W_MAP = dict(ALL_SCENARIOS)

NEW_BASE_SCENARIOS = ["ood_b3/minneapolis_2", "ood_b2/atlanta_4"]

VARIANT_SCENARIOS: dict[str, list[str]] = {
    "V10_PreAll_Opt": [s for s, _ in HEAT_SCENARIOS],
    "V10_PreAll_DeepCut": [s for s, _ in HEAT_SCENARIOS],
    "V10_CoolOmni": [s for s, _ in COOL_SCENARIOS],
    "V10_CoolTropMorn": [s for s, _ in COOL_SCENARIOS],
    "V10_MpcPhysics": [s for s, _ in ALL_SCENARIOS],
    "V10_OccUpgrade": [s for s, _ in ALL_SCENARIOS],
}
ALL_PAIRS = [("V10_Base", sc) for sc in NEW_BASE_SCENARIOS] + [
    (v, sc) for v, scs in VARIANT_SCENARIOS.items() for sc in scs
]
assert len(ALL_PAIRS) == 50, len(ALL_PAIRS)


def _build_worker() -> str:
    return (
        BASE_RW
        .replace("v9_ablation_v2", "v10_probe5_7d")
        .replace(
            "    from experiments.v9_synthesis import V9_VARIANTS",
            "    from experiments.v10_probe5 import V10_PROBE5_VARIANTS as V9_VARIANTS",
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


def _extra_tag(variant: str, vd: dict) -> str:
    if variant in ("V10_PreAll_Opt", "V10_PreAll_DeepCut"):
        return f"cut={vd.get('ps_cut',0)} fix={vd.get('ps_fix',0)} wk={vd.get('ps_wk',[])} dp={vd.get('deep_pre_steps',0)}"
    if variant in ("V10_CoolOmni", "V10_CoolTropMorn"):
        return (
            f"ec={vd.get('co_econ',0)} diu={vd.get('co_diu',0)} sub={vd.get('co_sub',0)} "
            f"tm={vd.get('co_tropm',0)} nf={vd.get('nf_night',0)}/{vd.get('nf_morn',0)}"
        )
    if variant == "V10_MpcPhysics":
        return f"qopt={vd.get('mp_qopt',0)} drft={vd.get('mp_drft',0)} eodA={vd.get('mp_eodA',0)}"
    if variant == "V10_OccUpgrade":
        return f"admK={vd.get('adm_k',3)} d1={vd.get('sig_d1_w',0):.1f}W ldB={vd.get('ld_bay',0)}"
    return ""


def _bundle_zip(zpath: Path, worker_src: str) -> None:
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as zf:
        for p in sorted((ROOT / "policies").glob("*.py")):
            zf.write(p, f"policies/{p.name}")
        for p in sorted((ROOT / "experiments").glob("*.py")):
            if p.name.startswith("run_"):
                continue
            zf.write(p, f"experiments/{p.name}")
        zf.write(ROOT / "results/v3_diagnostic/ood10_spec.json", "results/v3_diagnostic/ood10_spec.json")
        zf.write(ROOT / "results/v3_diagnostic/ood10_spec.json", "ood10_spec.json")
        v6w = ROOT / "policies" / "v6_weights.json"
        if v6w.exists():
            zf.write(v6w, "policies/v6_weights.json")
        zf.writestr("v10_probe5_7d/worker.py", worker_src)


def _cost_rank(pair: tuple[str, str]) -> tuple[int, str]:
    v, sc = pair
    # Schedule V10_Base for new scenarios first so live prints can diff against them immediately!
    if v == "V10_Base":
        return (-1, f"{v}:{sc}")
    w_sc = 0 if "fairbanks_2" in sc else (1 if "fairbanks_3" in sc or "ood_b4" in sc else 2)
    return (w_sc, f"{v}:{sc}")


def main() -> None:
    from experiments.v8_colab_utils import account, cli, mock_verify_policy, read_json, retry, stop_session
    from experiments.v10_probe5 import V10_PROBE5_VARIANTS

    for v, cls in V10_PROBE5_VARIANTS.items():
        mock_verify_policy(cls)
    print(f"[local-mock] Verified all {len(V10_PROBE5_VARIANTS)} V10 Probe 5 variants (0 simulator).", flush=True)

    worker_src = _build_worker()
    compile(worker_src, "worker_v10_p5.py", "exec")

    base_dir = ROOT / "results/v10_probe1_7d/episodes"
    stage_dir = ROOT / "results/v10_probe5_7d"
    ep_dir = stage_dir / "episodes"
    ep_dir.mkdir(parents=True, exist_ok=True)

    base_map: dict[str, dict] = {}
    for sc, _ in ALL_SCENARIOS:
        p1 = base_dir / episode_fname("V10_Base", sc)
        p5 = ep_dir / episode_fname("V10_Base", sc)
        if p1.exists():
            base_map[sc] = read_json(p1)
            if not p5.exists():
                shutil.copy2(p1, p5)
        elif p5.exists():
            base_map[sc] = read_json(p5)

    tasks = [(v, sc) for v, sc in ALL_PAIRS if not (ep_dir / episode_fname(v, sc)).exists()]
    tasks.sort(key=_cost_rank)
    print(f"[plan] Pending 7-day V10 Probe 5 tasks: {len(tasks)}/{len(ALL_PAIRS)} (reusing {len(base_map)} cached V10_Base)", flush=True)

    if tasks:
        print("[before]", retry(account, attempts=5, delay=4.0), flush=True)
        run_tag = uuid.uuid4().hex[:5]
        attempted, active = [], []
        remote_stage = "/content/work/v10_probe5_7d"
        t0 = time.monotonic()
        try:
            n_vms = min(3, max(1, (len(tasks) + 4) // 5))
            for i in range(n_vms):
                sname = f"sbv10p5_{run_tag}_{i+1}"
                attempted.append(sname)
                print(retry(lambda sn=sname: cli("new", "-s", sn, "--high-mem", timeout=180), attempts=4, delay=5.0), flush=True)
                active.append(sname)

            with tempfile.TemporaryDirectory() as tmp:
                zpath = Path(tmp) / "v10_p5_bundle.zip"
                _bundle_zip(zpath, worker_src)
                print(f"[bundle] {zpath.stat().st_size / 1024:.1f} KB", flush=True)
                with ThreadPoolExecutor(max_workers=len(active)) as pool:
                    def _stage(idx: int, sn: str):
                        if idx > 0:
                            time.sleep(idx * 5.0)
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
            for i, it in enumerate(tasks):
                g = i // len(active)
                sl = (i % len(active)) if (g % 2 == 0) else (len(active) - 1 - (i % len(active)))
                shards[sl].append(it)

            def _run_shard(sname: str, shard: list[tuple[str, str]]) -> None:
                retry(lambda: launch_bg_job(sname, {"tasks": shard, "steps": STEPS_7D}, "p5", remote_stage), attempts=4, delay=5.0)
                pending = {episode_fname(v, sc) for v, sc in shard}
                deadline = time.monotonic() + 3600
                while time.monotonic() < deadline:
                    out_names = set(
                        retry(lambda: cli("ls", "-s", sname, f"{remote_stage}/out"), attempts=5, delay=4.0).splitlines()
                    )
                    for fname in sorted(pending & {n for n in out_names if n.endswith(".json")}):
                        loc = ep_dir / fname
                        tmp_p = ep_dir / (fname + ".part")
                        retry(
                            lambda f=fname, tp=tmp_p: cli("download", "-s", sname, f"{remote_stage}/out/{f}", tp),
                            attempts=5,
                            delay=4.0,
                        )
                        d = read_json(tmp_p)
                        tmp_p.replace(loc)
                        pending.remove(fname)
                        vn = d["variant"]; sc = d["scenario"]; w = W_MAP[sc]
                        vd = d.get("v9_diag", {})
                        if vn == "V10_Base":
                            base_map[sc] = d
                            shutil.copy2(loc, base_dir / fname)
                            print(
                                f"[{sname}] {vn:20s} {sc:28s} score={d['score']['total_score']:.6f} "
                                f"cm={w*d['score']['comfort_score']*1e5:4.2f} r={vd.get('z_rec',0):.3f} "
                                f"fp={vd.get('z_fp',0):2d} ms={d.get('policy_mean_ms',0):.1f} rem={len(pending)}",
                                flush=True,
                            )
                        elif sc in base_map:
                            b = base_map[sc]
                            tn, tb = d["score"]["total_score"], b["score"]["total_score"]
                            vdb = b.get("v9_diag", {})
                            dp = w * (tn - tb) * 1e5
                            dcm = w * (d["score"]["comfort_score"] - b["score"]["comfort_score"]) * 1e5
                            print(
                                f"[{sname}] {vn:20s} {sc:28s} dB={(tn/tb-1)*100:+6.2f}% dP={dp:+5.2f} dCm={dcm:+5.2f} "
                                f"r:{vdb.get('z_rec',0):.3f}->{vd.get('z_rec',0):.3f} fp={vd.get('z_fp',0):2d} "
                                f"ms={d.get('policy_mean_ms',0):.1f} {_extra_tag(vn, vd)} rem={len(pending)}",
                                flush=True,
                            )
                        else:
                            print(
                                f"[{sname}] {vn:20s} {sc:28s} score={d['score']['total_score']:.6f} "
                                f"fp={vd.get('z_fp',0):2d} ms={d.get('policy_mean_ms',0):.1f} {_extra_tag(vn, vd)} rem={len(pending)}",
                                flush=True,
                            )
                    st_names = set(
                        retry(lambda: cli("ls", "-s", sname, remote_stage), attempts=5, delay=4.0).splitlines()
                    )
                    if "exit_p5.code" in st_names:
                        retry(lambda: wait_bg_job(sname, "p5", remote_stage, timeout_s=60), attempts=3, delay=4.0)
                        out_names = set(
                            retry(lambda: cli("ls", "-s", sname, f"{remote_stage}/out"), attempts=5, delay=4.0).splitlines()
                        )
                        for fname in sorted(pending & {n for n in out_names if n.endswith(".json")}):
                            loc = ep_dir / fname
                            tmp_p = ep_dir / (fname + ".part")
                            retry(
                                lambda f=fname, tp=tmp_p: cli("download", "-s", sname, f"{remote_stage}/out/{f}", tp),
                                attempts=5,
                                delay=4.0,
                            )
                            tmp_p.replace(loc)
                            pending.remove(fname)
                        if pending:
                            raise RuntimeError(f"{sname}: missing after exit: {pending}")
                        break
                    time.sleep(10)

            with ThreadPoolExecutor(max_workers=len(active)) as pool:
                for fut in as_completed([pool.submit(_run_shard, s, sh) for s, sh in zip(active, shards)]):
                    fut.result()
            print(f"[done] All {len(tasks)} fast 7-day V10 Probe 5 tasks finished in {time.monotonic()-t0:.1f}s", flush=True)
        finally:
            for sname in attempted:
                try:
                    retry(lambda sn=sname: stop_session(sn), attempts=8, delay=5.0)
                except Exception as exc:
                    print(f"[warn] stop {sname}: {exc}", flush=True)
            try:
                print("[after]", retry(account, attempts=5, delay=4.0), flush=True)
            except Exception as exc:
                print(f"[warn] after account: {exc}", flush=True)

    # Reload all 12 V10_Base JSONs cleanly
    for sc, _ in ALL_SCENARIOS:
        p = ep_dir / episode_fname("V10_Base", sc)
        if p.exists():
            base_map[sc] = read_json(p)
            p1 = base_dir / episode_fname("V10_Base", sc)
            if not p1.exists():
                shutil.copy2(p, p1)

    print("\n=== FAST 7-DAY V10 PROBE 5 SCREEN (12 Scenarios = 67.8% Proxy, vs V10_Base) ===", flush=True)
    summary = {}
    for v, scs in VARIANT_SCENARIOS.items():
        rows = {}
        sum_dp = sum_bu = sum_ch = sum_bl = sum_pm = sum_cm = 0.0
        wins = tot_fp = base_fp = 0
        print(f"\n--- {v} ({len(scs)} eps) ---", flush=True)
        for sc in scs:
            d = read_json(ep_dir / episode_fname(v, sc))
            b = base_map[sc]; w = W_MAP[sc]
            tn, tb = d["score"]["total_score"], b["score"]["total_score"]
            dp = w * (tn - tb) * 1e5
            bu = w * (d["subsystems"]["burner_reward_loss"] - b["subsystems"]["burner_reward_loss"]) * 1e5
            ch = w * (d["subsystems"]["chiller_reward_loss"] - b["subsystems"]["chiller_reward_loss"]) * 1e5
            bl = w * (d["subsystems"]["blower_reward_loss"] - b["subsystems"]["blower_reward_loss"]) * 1e5
            pm = w * (d["subsystems"]["pump_reward_loss"] - b["subsystems"]["pump_reward_loss"]) * 1e5
            cm = w * (d["score"]["comfort_score"] - b["score"]["comfort_score"]) * 1e5
            vd = d.get("v9_diag", {}); vdb = b.get("v9_diag", {})
            fp = int(vd.get("z_fp", 0)); bfp = int(vdb.get("z_fp", 0))
            rec = float(vd.get("z_rec", 0.0)); brec = float(vdb.get("z_rec", 0.0))
            sum_dp += dp; sum_bu += bu; sum_ch += ch; sum_bl += bl; sum_pm += pm; sum_cm += cm
            tot_fp += fp; base_fp += bfp
            if dp < 0:
                wins += 1
            rows[sc] = dict(dP_e5=dp, pct=(tn / tb - 1.0) * 100.0, dBu=bu, dCh=ch, dBl=bl, dPm=pm, dCm=cm, fp=fp, rec=rec, tag=_extra_tag(v, vd))
            print(
                f"  {sc:28s} {(tn/tb-1)*100:+6.2f}% ({dp:+5.2f}e-5) bu={bu:+5.2f} ch={ch:+5.2f} bl={bl:+5.2f} "
                f"cm={cm:+5.2f} r:{brec:.3f}->{rec:.3f} fp:{bfp}->{fp} {_extra_tag(v, vd)}",
                flush=True,
            )
        summary[v] = dict(
            n=len(scs), wins=wins, sum_dP_e5=sum_dp, dBu=sum_bu, dCh=sum_ch, dBl=sum_bl, dPm=sum_pm, dCm=sum_cm,
            tot_fp=tot_fp, base_fp=base_fp, rows=rows,
        )
        print(
            f"  ==> {v:20s}: {wins:2d}/{len(scs):2d} wins | sum dP = {sum_dp:+6.2f}e-5 "
            f"(bu={sum_bu:+5.2f} ch={sum_ch:+5.2f} bl={sum_bl:+5.2f} pm={sum_pm:+5.2f} cm={sum_cm:+5.2f}) "
            f"fp:{base_fp}->{tot_fp}",
            flush=True,
        )

    (stage_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"\n[summary] Saved {stage_dir / 'summary.json'}", flush=True)


if __name__ == "__main__":
    main()
