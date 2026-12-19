"""ThermoBalance V12 Phase-0 Grand Physics-Ceiling & Deep X-Ray Colab Runner.

100% Google Colab simulation / 0% local simulation.
Runs 6 variants x 8 high-weight 10-day scenarios (58.4% of official 40-ep proxy = 48 tasks) on 3 Colab VMs (~10 min).
Uses READ-ONLY `o._occupancy_state` inspection for `_diag_occ_now` (ZERO RNG mutation -> 100% bit-exact same
occupancy trajectories across all 6 variants!).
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
    ("building_train_2/fairbanks_2", W_TR),
    ("ood_b1/fairbanks_3", W_OD),
]
W_MAP = dict(SCENARIOS)
VARIANTS = [
    "V11_Base",
    "C1_OracleAft",
    "C2a_OracleFull_Mild",
    "C2b_OracleFull_Deep",
    "C3_PulseCoast_FullBand",
    "C4_SlabPreCool_LatePre",
]


def _build_worker() -> str:
    # Read-only helper that inspects `sim._occupancy._zone_occupants` WITHOUT advancing RNG or cache!
    ro_helper = """
def get_readonly_occ_now(sim, policy) -> np.ndarray:
    out = np.zeros(policy.n_zones, dtype=np.float64)
    occ = getattr(sim, "_occupancy", None)
    zo = getattr(occ, "_zone_occupants", None)
    if not zo:
        return out
    for i, zid in enumerate(policy.zone_ids):
        rname = sim.hvac.get_zones_for_vav(zid)[0]
        occs = zo.get(rname)
        if occs:
            out[i] = float(sum(1 for o in occs if getattr(o._occupancy_state, "value", 0) == 2))
    return out
"""
    w = (
        BASE_RW
        .replace("v9_ablation_v2", "v12_ceiling")
        .replace(
            "    from experiments.v9_synthesis import V9_VARIANTS",
            "    from experiments.v12_ceiling import V12_CEILING_VARIANTS as V9_VARIANTS",
        )
        .replace(
            'is_v9 = variant.startswith("V9_")',
            'is_v9 = hasattr(policy, "v9_diagnostics")',
        )
        .replace(
            "def get_true_zone_occ(sim, policy) -> np.ndarray:",
            ro_helper + "\ndef get_true_zone_occ(sim, policy) -> np.ndarray:",
            1,
        )
        .replace(
            "        t0 = time.perf_counter()\n        raw = policy.get_action(obs)",
            "        if hasattr(policy, '_diag_occ_now'):\n"
            "            policy._diag_occ_now = get_readonly_occ_now(sim, policy)\n"
            "        t0 = time.perf_counter()\n        raw = policy.get_action(obs)",
            1,
        )
        .replace(
            "            z_pred=z_pred,",
            "            z_pred=z_pred,\n            z_fp=int(z_pred - z_tp),",
            1,
        )
    )
    return w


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
        zf.writestr("v12_ceiling/worker.py", worker_src)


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
    compile(worker_src, "worker_v12_ceil.py", "exec")

    out_dir = ROOT / "results/v12_ceiling_10d"
    ep_dir = out_dir / "episodes"
    ep_dir.mkdir(parents=True, exist_ok=True)

    all_tasks = [(v, sc) for sc, _ in SCENARIOS for v in VARIANTS]
    pending_tasks = [(v, sc) for v, sc in all_tasks if not (ep_dir / episode_fname(v, sc)).exists()]
    pending_tasks.sort(key=_cost, reverse=True)
    print(f"[plan] Pending 10d V12 Ceiling tasks: {len(pending_tasks)}/{len(all_tasks)}", flush=True)

    if pending_tasks:
        print("[before]", retry(account, attempts=8, delay=5.0), flush=True)
        run_tag = uuid.uuid4().hex[:5]
        attempted, active = [], []
        remote_stage = "/content/work/v12_ceiling"
        t0 = time.monotonic()
        try:
            for i in range(3):
                sname = f"sbv12c_{run_tag}_{i+1}"
                attempted.append(sname)
                print(retry(lambda sn=sname: cli("new", "-s", sn, "--high-mem", timeout=180), attempts=5, delay=5.0), flush=True)
                active.append(sname)

            with tempfile.TemporaryDirectory() as tmp:
                zpath = Path(tmp) / "v12_ceil_bundle.zip"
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

                    futs = [pool.submit(_stage, i, sn) for i, sn in enumerate(active)]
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
            for t_item in pending_tasks:
                j = min(range(len(active)), key=lambda k: loads[k])
                shards[j].append(t_item)
                loads[j] += _cost(t_item)

            def _run_vm(sname: str, shard: list[tuple[str, str]]) -> None:
                if not shard:
                    return
                retry(lambda: launch_bg_job(sname, {"tasks": shard, "steps": STEPS_10D}, "c0", remote_stage), attempts=6, delay=6.0)
                pending = {episode_fname(v, sc) for v, sc in shard}
                deadline = time.monotonic() + 3000.0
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
                            f"[{sname}] {d['variant']:22s} {d['scenario']:28s} "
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
                    if "exit_c0.code" in st_names:
                        retry(lambda: wait_bg_job(sname, "c0", remote_stage, timeout_s=60), attempts=5, delay=5.0)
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
            print(f"[done] 10d V12 Ceiling finished in {time.monotonic() - t0:.1f}s", flush=True)
        finally:
            for sn in attempted:
                try:
                    retry(lambda s=sn: stop_session(s), attempts=8, delay=5.0)
                except Exception as exc:
                    print(f"[warn] stop {sn}: {exc}", flush=True)
            print("[after]", retry(account, attempts=8, delay=5.0), flush=True)

    # Summarize all variants vs V11_Base!
    def _load(v: str, sc: str):
        p = ep_dir / episode_fname(v, sc)
        return read_json(p) if p.exists() else None

    base_map = {sc: _load("V11_Base", sc) for sc, _ in SCENARIOS}
    summary: dict[str, Any] = {}
    print("\n================ V12 PHASE-0 GRAND CEILING (10-DAY, 58.4% OF PROXY) ================")
    for v in VARIANTS:
        if v == "V11_Base":
            print("\n--- V11_Base DEEP X-RAY ---")
            for sc, _ in SCENARIOS:
                b = base_map[sc]
                if not b:
                    continue
                d = b.get("v9_diag", {})
                tod = b.get("time_of_day", {})
                n = b.get("steps", STEPS_10D)
                w = W_MAP[sc]
                wk = w * tod.get("weekend_or_holiday", {}).get("total_loss", 0) / n * 1e5
                ni = w * tod.get("night_idle", {}).get("total_loss", 0) / n * 1e5
                ep = w * tod.get("early_prestart", {}).get("total_loss", 0) / n * 1e5
                print(
                    f"  {sc:29s}: tot={b['score']['total_score']:.5f} | "
                    f"mornEmpZ={d.get('xr_morn_emp_z_frac',0):.2f} mornEmpA={d.get('xr_morn_emp_a_frac',0):.2f} | "
                    f"06mae={d.get('xr_06h_mae',0):.3f} 12mae={d.get('xr_noon_mae',0):.3f} | "
                    f"miss={d.get('xr_aft_miss',0):4d}(nHi={d.get('xr_miss_noon_hi',0):4d},dep={d.get('xr_miss_dep',0):4d},ld={d.get('xr_miss_ld',0):4d}) | "
                    f"aRec={d.get('xr_aft_ahu_rec',0):.2f} zRec={d.get('z_rec',0):.3f} fp={d.get('z_fp',0)} | "
                    f"wk={wk:.2f} ni={ni:.2f} pre={ep:.2f}"
                )
            continue

        wins = 0
        sum_dp = dbu = dch = dbl = dpm = dcm = 0.0
        fp0 = fpv = 0
        rows = {}
        print(f"\n--- {v} vs V11_Base ---")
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
            ext = ""
            if "pc_off" in rd:
                ext = f"pcOff={rd['pc_off']} pcChg={rd['pc_chg']}"
            elif "c4_pc" in rd:
                ext = f"c4Pc={rd['c4_pc']}"
            print(
                f"  {sc:29s}: {pct:+6.2f}% ({dp:+6.2f}e-5) | Bu={bu:+5.2f} Ch={ch:+5.2f} Bl={bl:+5.2f} Cm={cm:+5.2f} | "
                f"zRec={bd.get('z_rec',0):.3f}->{rd.get('z_rec',0):.3f} fp={f0}->{fv} ms={r['policy_mean_ms']:.1f} {ext}"
            )
            rows[sc] = dict(pct=pct, dP_e5=dp, dBu=bu, dCh=ch, dBl=bl, dPm=pm, dCm=cm, z_rec=rd.get("z_rec", 0), fp=fv, ms=r["policy_mean_ms"])
        print(
            f"  ==> {v:24s}: wins={wins}/{len(rows)} | SUM dP={sum_dp:+6.2f}e-5 (extrap 40ep ~ {sum_dp/0.584:+6.2f}e-5) | "
            f"Bu={dbu:+5.2f} Ch={dch:+5.2f} Bl={dbl:+5.2f} Cm={dcm:+5.2f} | fp={fp0}->{fpv}"
        )
        summary[v] = dict(wins=wins, n=len(rows), sum_dP_e5=sum_dp, dBu=dbu, dCh=dch, dBl=dbl, dPm=dpm, dCm=dcm, rows=rows)

    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"\n[saved] {out_dir / 'summary.json'}", flush=True)


if __name__ == "__main__":
    main()
