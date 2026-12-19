"""Fast 7-Day (`2,016`-step) Colab Run for V10 Probe 6:
  - Finish remaining 5 heating eps of `V10_PreAll_Opt` & `V10_PreAll_DeepCut` (complete 8/8 scoreboard!)
  - Test Revelation #2 `V10_NF_CleanCut` on 4 cooling eps (`phx5, sg5, atl4, phx7`)
  - Measure `V10_NoV6Advisor` & `Diag_OracleOcc_Aft` (exact afternoon occupancy ceiling!) on 6 monster eps
  - Dump full 24-hour X-ray physics/energy/comfort/actuator profile (`Diag_Xray_V9`) on 4 monster eps!

Total = 30 fast 7-day tasks on 3 `--high-mem` Colab VMs (~10 min, ~0.20 CU).
Hardened against transient Colab SSL blips (`attempts=10, delay=6.0` on polling & downloads + flaky-VM drop).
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
MONSTER6 = [
    "ood_b4/fairbanks_1",
    "ood_b0/minneapolis_1",
    "building_train_1/fairbanks_1",
    "ood_b0/phoenix_5",
    "ood_b4/singapore_5",
    "ood_b2/atlanta_4",
]
XRAY4 = [
    "ood_b4/fairbanks_1",
    "ood_b0/minneapolis_1",
    "ood_b0/phoenix_5",
    "ood_b2/atlanta_4",
]
ALL_SCENARIOS = HEAT_SCENARIOS + COOL_SCENARIOS
W_MAP = dict(ALL_SCENARIOS)

VARIANT_SCENARIOS: dict[str, list[str]] = {
    "V10_PreAll_Opt": [s for s, _ in HEAT_SCENARIOS],
    "V10_PreAll_DeepCut": [s for s, _ in HEAT_SCENARIOS],
    "V10_NF_CleanCut": [s for s, _ in COOL_SCENARIOS],
    "V10_NoV6Advisor": MONSTER6,
    "Diag_OracleOcc_Aft": MONSTER6,
    "Diag_Xray_V9": XRAY4,
}


def _build_worker() -> str:
    # Patch BASE_RW to: (1) load V10_PROBE6_VARIANTS, (2) feed `_diag_true_occ` for Diag_OracleOcc_Aft,
    # (3) accumulate exact 24-hour energy/comfort/temp/occ histogram for Diag_Xray_V9!
    w = (
        BASE_RW
        .replace("v9_ablation_v2", "v10_probe6_7d")
        .replace(
            "    from experiments.v9_synthesis import V9_VARIANTS",
            "    from experiments.v10_xray_probe6 import V10_PROBE6_VARIANTS as V9_VARIANTS",
        )
        .replace(
            'is_v9 = variant.startswith("V9_")',
            'is_v9 = hasattr(policy, "v9_diagnostics")',
        )
        .replace(
            "    total_loss = comfort_loss = energy_loss = carbon_loss = 0.0",
            "    total_loss = comfort_loss = energy_loss = carbon_loss = 0.0\n"
            "    xr_h = [{k: 0.0 for k in ('n','tot','cm','ec','tmin','tmean','tmax','tout','occ')} for _ in range(24)]",
            1,
        )
        .replace(
            "        t0 = time.perf_counter()\n        raw = policy.get_action(obs)",
            "        if hasattr(policy, '_diag_true_occ'):\n"
            "            policy._diag_true_occ = true_occ\n"
            "        t0 = time.perf_counter()\n        raw = policy.get_action(obs)",
            1,
        )
        .replace(
            "        total_loss += tot; comfort_loss += c; energy_loss += en; carbon_loss += cb",
            "        total_loss += tot; comfort_loss += c; energy_loss += en; carbon_loss += cb\n"
            "        if variant == 'Diag_Xray_V9':\n"
            "            hb = xr_h[int(local.hour) % 24]\n"
            "            bv = list(before.values()) if isinstance(before, dict) else list(before)\n"
            "            hb['n'] += 1.0; hb['tot'] += tot; hb['cm'] += c; hb['ec'] += en + cb\n"
            "            hb['tmin'] += float(min(bv)); hb['tmean'] += float(sum(bv)/max(1,len(bv))); hb['tmax'] += float(max(bv))\n"
            "            hb['tout'] += float(outside)\n"
            "            if true_occ is not None: hb['occ'] += float(np.sum(true_occ))",
            1,
        )
        .replace(
            "            z_pred=z_pred,",
            "            z_pred=z_pred,\n            z_fp=int(z_pred - z_tp),",
            1,
        )
        .replace(
            '        v9_diag=v9d,',
            '        v9_diag=v9d,\n        xr_hourly_env=(xr_h if variant == "Diag_Xray_V9" else None),',
            1,
        )
    )
    return w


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
        zf.writestr("v10_probe6_7d/worker.py", worker_src)


def _cost_rank(pair: tuple[str, str]) -> tuple[int, str]:
    v, sc = pair
    w_sc = 0 if "fairbanks_2" in sc else (1 if "fairbanks_3" in sc or "ood_b4" in sc else 2)
    return (w_sc, f"{v}:{sc}")


def main() -> None:
    from experiments.v8_colab_utils import account, cli, mock_verify_policy, read_json, retry, stop_session
    from experiments.v10_xray_probe6 import V10_PROBE6_VARIANTS

    for v, cls in V10_PROBE6_VARIANTS.items():
        mock_verify_policy(cls)
    print(f"[local-mock] Verified all {len(V10_PROBE6_VARIANTS)} V10 Probe 6 variants (0 simulator).", flush=True)

    worker_src = _build_worker()
    compile(worker_src, "worker_v10_p6.py", "exec")

    base_dir = ROOT / "results/v10_probe1_7d/episodes"
    p5_dir = ROOT / "results/v10_probe5_7d/episodes"
    stage_dir = ROOT / "results/v10_probe6_7d"
    ep_dir = stage_dir / "episodes"
    ep_dir.mkdir(parents=True, exist_ok=True)

    # Reuse all 12 cached V10_Base JSONs (from p1 + p5) AND the 6 already-completed PreAll_Opt/DeepCut from p5!
    base_map: dict[str, dict] = {}
    for sc, _ in ALL_SCENARIOS:
        for src in (base_dir / episode_fname("V10_Base", sc), p5_dir / episode_fname("V10_Base", sc)):
            if src.exists():
                base_map[sc] = read_json(src)
                break
        assert sc in base_map, f"Missing cached V10_Base for {sc}"
    for v in ("V10_PreAll_Opt", "V10_PreAll_DeepCut"):
        for sc, _ in HEAT_SCENARIOS:
            src = p5_dir / episode_fname(v, sc)
            dst = ep_dir / episode_fname(v, sc)
            if src.exists() and not dst.exists():
                shutil.copy2(src, dst)

    all_pairs = [(v, sc) for v, scs in VARIANT_SCENARIOS.items() for sc in scs]
    tasks = [(v, sc) for v, sc in all_pairs if not (ep_dir / episode_fname(v, sc)).exists()]
    tasks.sort(key=_cost_rank)
    print(f"[plan] Pending 7-day V10 Probe 6 tasks: {len(tasks)}/{len(all_pairs)} (reusing 12 cached Base + 6 p5 PreAll)", flush=True)

    if tasks:
        print("[before]", retry(account, attempts=8, delay=5.0), flush=True)
        run_tag = uuid.uuid4().hex[:5]
        attempted, active = [], []
        remote_stage = "/content/work/v10_probe6_7d"
        t0 = time.monotonic()
        try:
            n_vms = min(3, max(1, (len(tasks) + 4) // 5))
            for i in range(n_vms):
                sname = f"sbv10p6_{run_tag}_{i+1}"
                attempted.append(sname)
                print(retry(lambda sn=sname: cli("new", "-s", sn, "--high-mem", timeout=180), attempts=5, delay=5.0), flush=True)
                active.append(sname)

            with tempfile.TemporaryDirectory() as tmp:
                zpath = Path(tmp) / "v10_p6_bundle.zip"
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
                retry(lambda: launch_bg_job(sname, {"tasks": shard, "steps": STEPS_7D}, "p6", remote_stage), attempts=6, delay=6.0)
                pending = {episode_fname(v, sc) for v, sc in shard}
                deadline = time.monotonic() + 3600
                consec_poll_err = 0
                while time.monotonic() < deadline:
                    try:
                        out_names = set(
                            retry(lambda: cli("ls", "-s", sname, f"{remote_stage}/out"), attempts=8, delay=6.0).splitlines()
                        )
                        consec_poll_err = 0
                    except Exception as exc:
                        consec_poll_err += 1
                        print(f"[{sname}] transient poll err ({consec_poll_err}/6): {exc}", flush=True)
                        if consec_poll_err >= 6:
                            raise
                        time.sleep(15)
                        continue

                    for fname in sorted(pending & {n for n in out_names if n.endswith(".json")}):
                        loc = ep_dir / fname
                        tmp_p = ep_dir / (fname + ".part")
                        retry(
                            lambda f=fname, tp=tmp_p: cli("download", "-s", sname, f"{remote_stage}/out/{f}", tp),
                            attempts=8,
                            delay=6.0,
                        )
                        d = read_json(tmp_p)
                        tmp_p.replace(loc)
                        pending.remove(fname)
                        vn = d["variant"]; sc = d["scenario"]; b = base_map[sc]; w = W_MAP[sc]
                        tn, tb = d["score"]["total_score"], b["score"]["total_score"]
                        vd = d.get("v9_diag", {}); vdb = b.get("v9_diag", {})
                        dp = w * (tn - tb) * 1e5
                        dcm = w * (d["score"]["comfort_score"] - b["score"]["comfort_score"]) * 1e5
                        print(
                            f"[{sname}] {vn:20s} {sc:28s} dB={(tn/tb-1)*100:+6.2f}% dP={dp:+5.2f} dCm={dcm:+5.2f} "
                            f"r:{vdb.get('z_rec',0):.3f}->{vd.get('z_rec',0):.3f} fp={vd.get('z_fp',0):2d} "
                            f"ms={d.get('policy_mean_ms',0):.1f} rem={len(pending)}",
                            flush=True,
                        )
                    try:
                        st_names = set(
                            retry(lambda: cli("ls", "-s", sname, remote_stage), attempts=8, delay=6.0).splitlines()
                        )
                    except Exception as exc:
                        print(f"[{sname}] transient status err: {exc}", flush=True)
                        time.sleep(15)
                        continue
                    if "exit_p6.code" in st_names:
                        retry(lambda: wait_bg_job(sname, "p6", remote_stage, timeout_s=60), attempts=5, delay=5.0)
                        out_names = set(
                            retry(lambda: cli("ls", "-s", sname, f"{remote_stage}/out"), attempts=8, delay=6.0).splitlines()
                        )
                        for fname in sorted(pending & {n for n in out_names if n.endswith(".json")}):
                            loc = ep_dir / fname
                            tmp_p = ep_dir / (fname + ".part")
                            retry(
                                lambda f=fname, tp=tmp_p: cli("download", "-s", sname, f"{remote_stage}/out/{f}", tp),
                                attempts=8,
                                delay=6.0,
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
            print(f"[done] All {len(tasks)} Probe 6 tasks finished in {time.monotonic()-t0:.1f}s", flush=True)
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

    print("\n=== FAST 7-DAY V10 PROBE 6 SUMMARY (vs Cached V10_Base) ===", flush=True)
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
            rows[sc] = dict(dP_e5=dp, pct=(tn / tb - 1.0) * 100.0, dBu=bu, dCh=ch, dBl=bl, dPm=pm, dCm=cm, fp=fp, rec=rec)
            print(
                f"  {sc:28s} {(tn/tb-1)*100:+6.2f}% ({dp:+5.2f}e-5) bu={bu:+5.2f} ch={ch:+5.2f} bl={bl:+5.2f} "
                f"cm={cm:+5.2f} r:{brec:.3f}->{rec:.3f} fp:{bfp}->{fp}",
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
