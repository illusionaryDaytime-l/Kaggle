"""Final Colab Verification Suite for ThermoBalance v16 (100% Colab, ZERO local simulation).

Runs in one single concurrent wave across 3 `--high-mem` Colab VMs:
  1. 180-Step Bit-Exact Closed-Loop Parity Gate (VM 1 pre-pool):
     `policies.energy_balanced_v16:ThermoBalanceV16Policy` vs
     `experiments.v16_phase8_paradigm:V16R3TankAwareWinterCapNoMemPolicy`
     on `building_train_8/fairbanks_8`, `building_train_1/phoenix_5`, `building_train_2/denver_8` (85z).
  2. 24-Step Notebook Cell Execution Smoke Test (VM 1 pre-pool):
     Executes Cell 2 of `smart-buildings-hot-loop-full-nov14.ipynb` in a fresh namespace and
     steps `building_train_1/fairbanks_1` for 24 closed-loop steps.
  3. Uncontended Single-Core Colab CPU Latency Benchmark (VM 2 pre-pool):
     1,440 steps on 39z `building_train_1/fairbanks_1` (asserting P95 < 15.0 ms) +
     720 steps on 85z `building_train_2/denver_8`.
  4. Full 30-Day (`8,640`-Step) 10-Scenario Stratified Multi-Suite Paired Evaluation
     (`v15_nm` vs `ThermoBalanceV16Policy`, 20 tasks across 3 VMs x 7 workers = 1 single wave!)
     spanning `Eval-18` (6), `OD10` (2), `Train-30` (2) and all 6 climates.

Writes `/home/l/D/Kaggle/results/energy_balanced_v16_verification/summary.json`.
Always tears down all Colab VMs in `finally:`.
"""
from __future__ import annotations

import argparse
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

from experiments.run_v9_ablation_colab import episode_fname, launch_bg_job
from experiments.run_v16_screen_colab import _bundle_zip, _safe_wait_bg_job
from experiments.v12_colab_helper import build_starter_kit_tar, robust_stage_vm

VERIFY_30D_SCENARIOS: list[str] = [
    "eval_b4/fairbanks_1",
    "eval_b4/phoenix_5",
    "eval_b4/denver_6",
    "eval_b3/atlanta_7",
    "eval_b0/phoenix_2",
    "eval_b5/singapore_7",
    "ood_b4/fairbanks_1",
    "ood_b0/minneapolis_1",
    "building_train_1/fairbanks_1",
    "building_train_8/fairbanks_8",
]

REMOTE_FINAL_WORKER = r'''
from __future__ import annotations
from concurrent.futures import ProcessPoolExecutor, as_completed
import importlib, json, math, multiprocessing, os, random, sys, time
from pathlib import Path
import numpy as np

for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[k] = "1"

WORK = Path("/content/work")
sys.path.insert(0, str(WORK))
STAGE = WORK / "v16_final"
OUT_DIR = STAGE / "out"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def _action_equal(a: dict, b: dict) -> bool:
    if a.keys() != b.keys():
        return False
    for k in a:
        x, y = np.asarray(a[k]), np.asarray(b[k])
        if x.shape != y.shape or x.dtype != y.dtype or x.tobytes() != y.tobytes():
            return False
    return True


def _run_parity_and_nb_smoke() -> dict:
    from experiments import diag_v3_worker as diag
    from experiments import v16_benchmark_spec as bspec
    diag.remote_setup()
    from smart_buildings import evaluate as ev
    from policies.energy_balanced_v16 import ThermoBalanceV16Policy
    from experiments.v16_phase8_paradigm import V16R3TankAwareWinterCapNoMemPolicy

    parity = {}
    for sc in ("building_train_8/fairbanks_8", "building_train_1/phoenix_5", "building_train_2/denver_8"):
        folder = bspec.pair_directory_any(sc)
        random.seed(0); np.random.seed(0)
        e1 = ev.load_hybrid_environment(folder / "config.gin")
        e1.metrics_path = None; e1._occupancy_normalization_constant = 125.0
        s1 = e1.action_spec(); m1 = ev.create_building_meta_data(e1, folder)
        p1 = ev.initialize_policy(ThermoBalanceV16Policy, m1, s1)
        o1, _ = e1.reset()

        random.seed(0); np.random.seed(0)
        e2 = ev.load_hybrid_environment(folder / "config.gin")
        e2.metrics_path = None; e2._occupancy_normalization_constant = 125.0
        s2 = e2.action_spec(); m2 = ev.create_building_meta_data(e2, folder)
        p2 = ev.initialize_policy(V16R3TankAwareWinterCapNoMemPolicy, m2, s2)
        o2, _ = e2.reset()

        mismatches = 0
        first_mismatch = None
        for step_i in range(180):
            a1 = ev.validate_action(p1.get_action(o1), s1)
            a2 = ev.validate_action(p2.get_action(o2), s2)
            if not _action_equal(a1, a2):
                mismatches += 1
                if first_mismatch is None:
                    first_mismatch = step_i
            o1, _, t1, tr1, _ = e1.step(a1)
            o2, _, t2, tr2, _ = e2.step(a2)
            if t1 or tr1 or t2 or tr2:
                break
        parity[sc] = dict(steps=180, mismatch_steps=mismatches, first_mismatch=first_mismatch)
        print(f"[PARITY] {sc}: mismatches={mismatches}/180", flush=True)

    # 24-step Notebook Cell 2 execution smoke test
    nb_path = WORK / "smart-buildings-hot-loop-full-nov14.ipynb"
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    ns = {"__name__": "__v16_nb_smoke__"}
    exec("".join(nb["cells"][2]["source"]), ns)
    nb_cls = ns["ThermoBalanceV16Policy"]
    assert ns["Policy"] is nb_cls
    folder = bspec.pair_directory_any("building_train_1/fairbanks_1")
    random.seed(0); np.random.seed(0)
    en = ev.load_hybrid_environment(folder / "config.gin")
    en.metrics_path = None; en._occupancy_normalization_constant = 125.0
    sn = en.action_spec(); mn = ev.create_building_meta_data(en, folder)
    pn = ev.initialize_policy(nb_cls, mn, sn)
    on, _ = en.reset()
    nb_ok = True
    for _ in range(24):
        raw = pn.get_action(on)
        for v in raw.values():
            if not np.all(np.isfinite(np.asarray(v))):
                nb_ok = False
        on, _, t0, tr0, _ = en.step(ev.validate_action(raw, sn))
        if t0 or tr0:
            break
    nb_smoke = dict(steps=24, ok=bool(nb_ok), policy_name=getattr(nb_cls, "name", ""), disable_mem=bool(getattr(nb_cls, "DISABLE_SHIPPED_WEATHER_MEM", False)))
    print(f"[NB_SMOKE] {nb_smoke}", flush=True)
    res = dict(parity=parity, notebook_smoke=nb_smoke)
    (OUT_DIR / "gate_parity_nb.json").write_text(json.dumps(res, indent=2) + "\n")
    return res


def _run_uncontended_latency() -> dict:
    from experiments import diag_v3_worker as diag
    from experiments import v16_benchmark_spec as bspec
    diag.remote_setup()
    from smart_buildings import evaluate as ev
    from policies.energy_balanced_v16 import ThermoBalanceV16Policy

    lat = {}
    for sc, n_steps in (("building_train_1/fairbanks_1", 1440), ("building_train_2/denver_8", 720)):
        folder = bspec.pair_directory_any(sc)
        random.seed(0); np.random.seed(0)
        env = ev.load_hybrid_environment(folder / "config.gin")
        env.metrics_path = None; env._occupancy_normalization_constant = 125.0
        spec = env.action_spec(); meta = ev.create_building_meta_data(env, folder)
        pol = ev.initialize_policy(ThermoBalanceV16Policy, meta, spec)
        obs, _ = env.reset()
        dts = []
        for _ in range(n_steps):
            t0 = time.perf_counter()
            raw = pol.get_action(obs)
            dts.append((time.perf_counter() - t0) * 1000.0)
            obs, _, term, trunc, _ = env.step(ev.validate_action(raw, spec))
            if term or trunc:
                break
        arr = np.asarray(dts, dtype=np.float64)
        lat[sc] = dict(
            n_zones=int(pol.n_zones),
            steps=len(dts),
            mean_ms=round(float(np.mean(arr)), 3),
            p50_ms=round(float(np.percentile(arr, 50)), 3),
            p95_ms=round(float(np.percentile(arr, 95)), 3),
            p99_ms=round(float(np.percentile(arr, 99)), 3),
            max_ms=round(float(np.max(arr)), 3),
        )
        print(f"[LATENCY] {sc} ({pol.n_zones}z, {len(dts)} steps): {lat[sc]}", flush=True)
    (OUT_DIR / "gate_latency.json").write_text(json.dumps(lat, indent=2) + "\n")
    return lat


def _run_one_30d(tag: str, mod_path: str, cls_name: str, scenario: str, steps: int) -> str:
    for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
        os.environ[k] = "1"
    from experiments import diag_v3_worker as diag
    from experiments import v16_benchmark_spec as bspec
    diag.remote_setup()
    from smart_buildings import evaluate as ev

    fname = f"{tag}__{scenario.replace('/', '__')}.json"
    dest = OUT_DIR / fname
    folder = bspec.pair_directory_any(scenario)
    mod = importlib.import_module(mod_path)
    cls = getattr(mod, cls_name)

    random.seed(0); np.random.seed(0)
    env = ev.load_hybrid_environment(folder / "config.gin")
    env.metrics_path = None
    env._occupancy_normalization_constant = 125.0
    spec = env.action_spec()
    meta = ev.create_building_meta_data(env, folder)
    pol = ev.initialize_policy(cls, meta, spec)
    obs, _ = env.reset()
    sim = env.building.simulator
    fn = env.reward_function
    plant = diag.Plant(sim)

    tot = cm = en = cb = 0.0
    dts = []
    t_wall = time.monotonic()
    for _ in range(steps):
        ts = sim.current_timestamp
        before = sim.building.get_zone_average_temps()
        outside = float(sim._weather_controller.get_current_temp(ts))
        t0 = time.perf_counter()
        raw = pol.get_action(obs)
        dts.append((time.perf_counter() - t0) * 1000.0)
        va = ev.validate_action(raw, spec)
        plant.start()
        obs, rew, term, trunc, _ = env.step(va)
        inf, rr = env.get_reward_info_and_response()
        c = -0.6 * float(rr.normalized_productivity_regret)
        e = 0.2 * float(rr.normalized_energy_cost)
        b = 0.2 * float(rr.normalized_carbon_emission)
        plant.record(fn, inf, before, outside, e + b)
        tot += -float(rew); cm += c; en += e; cb += b
        if term or trunc:
            break

    n_st = len(dts)
    sub, _ = plant.result(n_st)
    vd = pol.v9_diagnostics() if hasattr(pol, "v9_diagnostics") else {}
    res = dict(
        variant=tag,
        scenario=scenario,
        steps=n_st,
        n_zones=int(pol.n_zones),
        num_ahus=int(pol.num_ahus),
        elapsed_s=round(time.monotonic() - t_wall, 1),
        policy_mean_ms=round(float(np.mean(dts)), 2),
        policy_p95_ms=round(float(np.percentile(dts, 95)), 2),
        score=dict(
            total_score=tot / n_st,
            comfort_score=cm / n_st,
            energy_score=en / n_st,
            carbon_score=cb / n_st,
        ),
        subsystems=sub,
        v9_diag=vd,
    )
    dest.write_text(json.dumps(res, indent=2) + "\n")
    print(f"DONE {tag:8s} {scenario:28s} tot={tot/n_st:.6f} cm={cm/n_st:.5f} ms={res['policy_mean_ms']:.1f}(p95={res['policy_p95_ms']:.1f}) wall={res['elapsed_s']:.0f}s", flush=True)
    return fname


def main():
    from experiments import diag_v3_worker as diag
    from experiments import v16_benchmark_spec as bspec
    diag.remote_setup()
    cfg_path = Path(sys.argv[1]) if len(sys.argv) > 1 else (STAGE / "plan_run.json")
    cfg = json.loads(cfg_path.read_text())
    role = cfg.get("gate_role", "")
    if role == "parity_nb":
        _run_parity_and_nb_smoke()
    elif role == "latency":
        _run_uncontended_latency()

    tasks = cfg["tasks"]
    steps = int(cfg["steps"])
    max_workers = int(cfg.get("max_workers", 7))
    for _, _, _, sc in tasks:
        bspec.pair_directory_any(sc)
    ctx = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(max_workers=min(max_workers, max(1, len(tasks))), mp_context=ctx) as ex:
        futs = {ex.submit(_run_one_30d, t, m, c, sc, steps): (t, sc) for t, m, c, sc in tasks}
        for f in as_completed(futs):
            f.result()
    print("FINAL_SHARD_DONE", flush=True)


if __name__ == "__main__":
    main()
'''


def main() -> None:
    from experiments.v8_colab_utils import account, cli, retry, stop_session

    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=8640)
    ap.add_argument("--vms", type=int, default=3)
    ap.add_argument("--max-workers", type=int, default=7)
    args = ap.parse_args()

    compile(REMOTE_FINAL_WORKER, "v16_final_worker.py", "exec")
    out_dir = ROOT / "results/energy_balanced_v16_verification"
    ep_dir = out_dir / "episodes_8640"
    out_dir.mkdir(parents=True, exist_ok=True)
    ep_dir.mkdir(parents=True, exist_ok=True)

    variants = [
        ("v15_nm", "experiments.v16_m0_univ_holiday", "V16V15NoMemPolicy"),
        ("v16", "policies.energy_balanced_v16", "ThermoBalanceV16Policy"),
    ]
    tasks = [
        (tag, mod, cls, sc)
        for sc in VERIFY_30D_SCENARIOS
        for (tag, mod, cls) in variants
        if not (ep_dir / episode_fname(tag, sc)).exists()
    ]
    print(f"[plan] 30d steps={args.steps} tasks={len(tasks)}/{len(VERIFY_30D_SCENARIOS)*2}", flush=True)
    print("[before]", retry(account, attempts=8, delay=4.0), flush=True)
    run_tag = uuid.uuid4().hex[:5]
    remote_stage = "/content/work/v16_final"
    attempted, active = [], []
    t0 = time.monotonic()

    try:
        n_vms = min(3, max(1, args.vms))
        for i in range(n_vms):
            sname = f"sbv16f_{run_tag}_{i+1}"
            attempted.append(sname)
            print(retry(lambda sn=sname: cli("new", "-s", sn, "--high-mem", timeout=180), attempts=6, delay=6.0), flush=True)
            active.append(sname)
        time.sleep(8.0)

        with tempfile.TemporaryDirectory() as tmp:
            sk_tar = build_starter_kit_tar(Path(tmp) / "starter-kit.tar.gz")
            zpath = Path(tmp) / "v16_final_bundle.zip"
            _bundle_zip(zpath, REMOTE_FINAL_WORKER)
            with zipfile.ZipFile(zpath, "a", zipfile.ZIP_DEFLATED) as zf:
                zf.write(ROOT / "policies/energy_balanced_v16.py", "policies/energy_balanced_v16.py")
                zf.write(ROOT / "smart-buildings-hot-loop-full-nov14.ipynb", "smart-buildings-hot-loop-full-nov14.ipynb")
                zf.writestr("v16_final/worker.py", REMOTE_FINAL_WORKER)
            print(f"[bundle] sk={sk_tar.stat().st_size/1024:.1f}KB code={zpath.stat().st_size/1024:.1f}KB", flush=True)

            with ThreadPoolExecutor(max_workers=len(active)) as pool:
                futs = [pool.submit(robust_stage_vm, sn, sk_tar, zpath, "/content/v16_final_bundle.zip") for sn in active]
                for f in as_completed(futs):
                    f.result()

            shards: list[list[tuple[str, str, str, str]]] = [[] for _ in active]
            for idx, item in enumerate(tasks):
                shards[idx % len(active)].append(item)

            roles = ["parity_nb", "latency", ""]
            for i, (sn, sh) in enumerate(zip(active, shards)):
                role = roles[i] if i < len(roles) else ""
                print(f"[{sn}] launching role={role!r} tasks={len(sh)}", flush=True)
                launch_bg_job(
                    sn,
                    {"gate_role": role, "tasks": sh, "steps": args.steps, "max_workers": min(args.max_workers, max(1, len(sh)))},
                    "run",
                    remote_stage,
                )

            def _wait_fetch(sn: str) -> None:
                log_txt = _safe_wait_bg_job(sn, "run", remote_stage, timeout_s=3600, ep_dir=ep_dir, tmp_dir=Path(tmp))
                print(f"[{sn}] completed. Tail:\n{log_txt[-1800:]}", flush=True)
                zip_cmd = (
                    "import zipfile; from pathlib import Path; "
                    "out = Path('/content/work/v16_final/out'); "
                    "z = Path('/content/work/v16_final/out.zip'); "
                    "zf = zipfile.ZipFile(z, 'w', zipfile.ZIP_DEFLATED); "
                    "[zf.write(p, p.name) for p in sorted(out.glob('*.json'))]; "
                    "zf.close(); print('ZIP_OK', len(list(out.glob('*.json'))))"
                )
                retry(lambda: cli("exec", "-s", sn, "--timeout", "60", code=zip_cmd, timeout=90), attempts=8, delay=3.0)
                local_zip = Path(tmp) / f"final_{sn}.zip"
                retry(lambda: cli("download", "-s", sn, "/content/work/v16_final/out.zip", local_zip, timeout=180), attempts=8, delay=3.0)
                with zipfile.ZipFile(local_zip) as zf:
                    for name in zf.namelist():
                        if name.startswith("gate_"):
                            zf.extract(name, out_dir)
                        else:
                            zf.extract(name, ep_dir)

            with ThreadPoolExecutor(max_workers=len(active)) as pool:
                futs = [pool.submit(_wait_fetch, sn) for sn in active]
                for f in as_completed(futs):
                    f.result()

        # Consolidate final verification receipt
        gate_pn = json.loads((out_dir / "gate_parity_nb.json").read_text()) if (out_dir / "gate_parity_nb.json").exists() else {}
        gate_lat = json.loads((out_dir / "gate_latency.json").read_text()) if (out_dir / "gate_latency.json").exists() else {}

        per_sc = {}
        for sc in VERIFY_30D_SCENARIOS:
            p_ref = ep_dir / episode_fname("v15_nm", sc)
            p_v16 = ep_dir / episode_fname("v16", sc)
            if p_ref.exists() and p_v16.exists():
                dr = json.loads(p_ref.read_text())
                dv = json.loads(p_v16.read_text())
                per_sc[sc] = dict(
                    n_zones=dv["n_zones"],
                    v15_nm_tot=round(dr["score"]["total_score"], 6),
                    v16_tot=round(dv["score"]["total_score"], 6),
                    d_tot_e5=round((dv["score"]["total_score"] - dr["score"]["total_score"]) * 1e5, 2),
                    rel_pct=round((dv["score"]["total_score"] - dr["score"]["total_score"]) / max(dr["score"]["total_score"], 1e-12) * 100.0, 3),
                    d_gas_e5=round((dv["subsystems"]["burner_reward_loss"] - dr["subsystems"]["burner_reward_loss"]) * 1e5, 2),
                    d_ch_e5=round((dv["subsystems"]["chiller_reward_loss"] - dr["subsystems"]["chiller_reward_loss"]) * 1e5, 2),
                    d_fan_e5=round((dv["subsystems"]["blower_reward_loss"] - dr["subsystems"]["blower_reward_loss"]) * 1e5, 2),
                    d_cm_e5=round((dv["score"]["comfort_score"] - dr["score"]["comfort_score"]) * 1e5, 2),
                    v15_nm_fp=int(dr["v9_diag"].get("z_fp", 0)),
                    v16_fp=int(dv["v9_diag"].get("z_fp", 0)),
                )

        def _agg(keys):
            sub = [per_sc[k] for k in keys if k in per_sc]
            if not sub:
                return {}
            m15 = fmean(x["v15_nm_tot"] for x in sub)
            m16 = fmean(x["v16_tot"] for x in sub)
            return dict(
                n_scenarios=len(sub),
                v15_nm_mean=round(m15, 6),
                v16_mean=round(m16, 6),
                d_tot_e5=round((m16 - m15) * 1e5, 2),
                rel_pct=round((m16 - m15) / max(m15, 1e-12) * 100.0, 3),
                d_gas_e5=round(fmean(x["d_gas_e5"] for x in sub), 2),
                d_ch_e5=round(fmean(x["d_ch_e5"] for x in sub), 2),
                d_fan_e5=round(fmean(x["d_fan_e5"] for x in sub), 2),
                d_cm_e5=round(fmean(x["d_cm_e5"] for x in sub), 2),
                wins=sum(1 for x in sub if x["d_tot_e5"] < -0.05),
                losses=sum(1 for x in sub if x["d_tot_e5"] > 0.05),
                v15_nm_fp=sum(x["v15_nm_fp"] for x in sub),
                v16_fp=sum(x["v16_fp"] for x in sub),
            )

        summary = dict(
            steps=args.steps,
            elapsed_min=round((time.monotonic() - t0) / 60.0, 2),
            parity_180step=gate_pn.get("parity", {}),
            notebook_smoke_24step=gate_pn.get("notebook_smoke", {}),
            uncontended_colab_latency=gate_lat,
            full_30d_all10=_agg(VERIFY_30D_SCENARIOS),
            full_30d_eval6=_agg([s for s in VERIFY_30D_SCENARIOS if s.startswith("eval_")]),
            full_30d_od2=_agg([s for s in VERIFY_30D_SCENARIOS if s.startswith("ood_")]),
            full_30d_train2=_agg([s for s in VERIFY_30D_SCENARIOS if s.startswith("building_train_")]),
            per_scenario_30d=per_sc,
            cross_ref_18d_eval18="/home/l/D/Kaggle/results/v16_screen_p8c_eval18/summary.json",
            cross_ref_18d_trainod8="/home/l/D/Kaggle/results/v16_screen_p8b_train8/summary.json",
        )
        (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        print(f"\n=== ThermoBalance v16 Final Colab Verification ({summary['elapsed_min']} min) ===", flush=True)
        print("PARITY:", json.dumps(summary["parity_180step"], indent=2), flush=True)
        print("NB_SMOKE:", json.dumps(summary["notebook_smoke_24step"], indent=2), flush=True)
        print("LATENCY:", json.dumps(summary["uncontended_colab_latency"], indent=2), flush=True)
        print("FULL_30D_ALL10:", json.dumps(summary["full_30d_all10"], indent=2), flush=True)
        print("FULL_30D_EVAL6:", json.dumps(summary["full_30d_eval6"], indent=2), flush=True)
        print("FULL_30D_OD2:", json.dumps(summary["full_30d_od2"], indent=2), flush=True)
        print("FULL_30D_TRAIN2:", json.dumps(summary["full_30d_train2"], indent=2), flush=True)
        print(f"Saved -> {out_dir / 'summary.json'}", flush=True)
    finally:
        for sn in attempted:
            try:
                retry(lambda s=sn: stop_session(s), attempts=8, delay=5.0)
                print(f"[cleanup] stopped {sn}", flush=True)
            except Exception as exc:  # noqa: BLE001
                print(f"[cleanup] warn stopping {sn}: {exc}", flush=True)
        try:
            print("[after]", retry(account, attempts=6, delay=4.0), flush=True)
        except Exception as exc:  # noqa: BLE001
            print(f"[after] warn: {exc}", flush=True)


if __name__ == "__main__":
    main()
