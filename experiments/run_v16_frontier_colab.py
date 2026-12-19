"""Phase 1 Colab Orchestrator: White-Box Frontier & Unseen-Weather Holiday Diagnostic Probe.

Runs 100% on 3 parallel `--high-mem` Google Colab VMs (max_workers=5, ZERO local simulation!):
  - Evaluates 8 holiday-bearing 30-day (`8,640`-step) episodes across:
      1. `v15_no_mem`: plain ThermoBalanceV15Policy with `_V14_HOLIDAY_HISTORY` disabled
         (simulates Kaggle's held-out unseen weather strips).
      2. `M0_no_mem`: V16M0UnivHolidayPolicy with `_V14_HOLIDAY_HISTORY` disabled.
      3. `M0_full`: V16M0UnivHolidayPolicy with `_V14_HOLIDAY_HISTORY` enabled as bonus.
    And compares against cached full-memory `v15` results from `eval18_anchors` / `summary_40ep_30d.json`.
  - Records rich time-of-day + subsystem loss breakdown (`prestart_00_06`, `morn_06_07`,
    `morn_07_12`, `aft_12_1730`, `eod_1730_19`, `holiday_day`, `night_19_24`) and plant headroom
    diagnostics (neural `self._next` vs linear `predicted` MAE, multi-AHU HWS `dP` outlier ratio,
    low-coil-utilization prestart steps, TOU chiller fraction, zero-coil-load fan steps).

Writes `/home/l/D/Kaggle/results/v16_frontier_probe/summary.json`.
Always stops all Colab VMs in `finally:`.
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

from experiments.run_v9_ablation_colab import episode_fname, launch_bg_job
from experiments.run_v16_screen_colab import _safe_wait_bg_job
from experiments.v12_colab_helper import build_starter_kit_tar, robust_stage_vm
from experiments.v16_benchmark_spec import STEPS_30D

FRONTIER_SCENARIOS: list[str] = [
    "eval_b4/fairbanks_1",
    "eval_b1/atlanta_4",
    "eval_b2/denver_4",
    "eval_b4/denver_6",
    "building_train_1/fairbanks_1",
    "building_train_8/fairbanks_8",
    "ood_b3/minneapolis_2",
    "building_train_8/atlanta_1",
]

VARIANTS: list[tuple[str, str, str]] = [
    ("v15_no_mem", "experiments.v16_m0_univ_holiday", "V16V15NoMemPolicy"),
    ("M0_no_mem", "experiments.v16_m0_univ_holiday", "V16M0NoMemPolicy"),
    ("M0_full", "experiments.v16_m0_univ_holiday", "V16M0UnivHolidayPolicy"),
]

OUT_DIR = ROOT / "results/v16_frontier_probe"
EP_DIR = OUT_DIR / "episodes"

REMOTE_WORKER = r'''
from __future__ import annotations
from concurrent.futures import ProcessPoolExecutor, as_completed
import importlib, json, math, multiprocessing, os, random, sys, time
from pathlib import Path
import numpy as np
import pandas as pd

for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[k] = "1"

WORK = Path("/content/work")
sys.path.insert(0, str(WORK))
STAGE = WORK / "v16_frontier"
OUT_DIR = STAGE / "out"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def eval_one(tag: str, mod_path: str, cls_name: str, scenario: str, steps: int) -> str:
    for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
        os.environ[k] = "1"
    from experiments import diag_v3_worker as diag
    from experiments import v16_benchmark_spec as bspec
    diag.remote_setup()
    from smart_buildings import evaluate as ev
    from smart_buildings.smart_control.utils import conversion_utils

    fname = f"{tag}__{scenario.replace('/', '__')}.json"
    dest = OUT_DIR / fname
    if dest.exists():
        return fname

    folder = bspec.pair_directory_any(scenario)
    random.seed(0)
    np.random.seed(0)
    env = ev.load_hybrid_environment(folder / "config.gin")
    env.metrics_path = None
    env._occupancy_normalization_constant = 125.0
    spec = env.action_spec()
    meta = ev.create_building_meta_data(env, folder)

    mod = importlib.import_module(mod_path)
    pol_cls = getattr(mod, cls_name)
    policy = ev.initialize_policy(pol_cls, meta, spec)

    obs, _ = env.reset()
    sim, fn = env.building.simulator, env.reward_function
    plant = diag.Plant(sim)

    total_loss = comfort_loss = energy_loss = carbon_loss = 0.0
    step_ms = []

    buckets = {
        k: {"tot": 0.0, "cm": 0.0, "en_cb": 0.0, "steps": 0}
        for k in (
            "prestart_00_06",
            "morn_06_07",
            "morn_07_12",
            "aft_12_1730",
            "eod_1730_19",
            "holiday_day",
            "night_19_24",
            "weekend_other",
        )
    }

    # White-box plant headroom trackers
    lin_err_sum = nn_err_sum = 0.0
    pred_n = 0
    prev_lin_pred = None
    prev_nn_pred = None
    dp_outlier_ratios = []
    prestart_low_util_steps = 0
    prestart_on_steps = 0
    zero_coil_fan_steps = 0
    zero_coil_fan_kwh = 0.0
    tou_peak_chiller_kwh = 0.0
    tot_chiller_kwh = 0.0
    holiday_dates = set()
    holiday_occ_steps = 0

    for _ in range(steps):
        ts = sim.current_timestamp
        local = sim.hvac.schedule._localize_or_convert_timezone(ts)
        minute = local.hour * 60 + local.minute
        is_wknd = local.weekday() >= 5
        is_wd = conversion_utils.is_work_day(local)
        is_hol = (not is_wknd) and (not is_wd)
        if is_hol:
            holiday_dates.add(str(local.date()))

        before = sim.building.get_zone_average_temps()
        outside = float(sim._weather_controller.get_current_temp(ts))

        # Compare previous step linear vs neural predictions against observed `before`
        if prev_lin_pred is not None and prev_nn_pred is not None:
            cur_t = np.array([before[z] for z in policy.zone_ids], dtype=float)
            if np.all(np.isfinite(cur_t)):
                lin_err_sum += float(np.mean(np.abs(cur_t - prev_lin_pred)))
                nn_err_sum += float(np.mean(np.abs(cur_t - prev_nn_pred)))
                pred_n += 1
        prev_lin_pred = None
        prev_nn_pred = None

        t0 = time.perf_counter()
        raw = policy.get_action(obs)
        step_ms.append((time.perf_counter() - t0) * 1000.0)

        # Record linear vs neural 1-step prediction for the applied command (sampled every 4 steps)
        if policy.step_count >= 12 and (policy.step_count % 4 == 0) and policy.history:
            try:
                hist = policy.history[-1]
                t_obs = np.array([before[z] for z in policy.zone_ids], dtype=float)
                g_a = np.asarray(hist["conductance"], dtype=float)
                sa_a = np.asarray(hist["supply"], dtype=float)
                q_a = np.asarray(hist["reheat"], dtype=float)
                gain = np.maximum(policy.theta[:, 5], 1e-6)
                d_free = policy.off_prediction[:, 0] if getattr(policy, "off_prediction", None) is not None else np.zeros(policy.n_zones)
                lin_p = (t_obs + d_free + (gain * 0.001) * (g_a * sa_a + q_a)) / (1.0 + (gain * 0.001) * g_a)
                nn_p = np.empty_like(t_obs)
                for grp in policy.groups:
                    nn_p[grp] = policy._next(grp, t_obs[grp], g_a[grp], sa_a[grp], q_a[grp])
                if np.all(np.isfinite(lin_p)) and np.all(np.isfinite(nn_p)):
                    prev_lin_pred = lin_p
                    prev_nn_pred = nn_p
            except Exception:
                pass

        # Plant headroom counters from applied history
        if policy.history:
            hist = policy.history[-1]
            q_a = np.asarray(hist["reheat"], dtype=float)
            g_a = np.asarray(hist["conductance"], dtype=float)
            sa_a = np.asarray(hist["supply"], dtype=float)
            # Multi-AHU pump dP outlier ratio across building
            w_t = float(policy.observed_water_for_reserve)
            kv = policy.WATER_VALVE_CAPACITY * np.maximum(w_t - sa_a, 0.5)
            vsdp = q_a / kv
            pos_v = vsdp[vsdp > 0.05]
            if pos_v.size >= 3:
                p_med = float(np.median(pos_v))
                if p_med > 0.05:
                    dp_outlier_ratios.append(float(np.max(pos_v) / p_med))
            # Prestart low-coil-utilization check (00:00-05:55 on workdays)
            if (not is_wknd) and (not is_hol) and (0 <= minute < 360) and float(np.sum(g_a)) > 1e-3:
                prestart_on_steps += 1
                q_sum = float(np.sum(q_a))
                q_air_cap = float(np.sum(g_a * np.maximum(policy.MAX_DISCHARGE_K - sa_a, 0.0)))
                if q_sum > 100.0 and q_air_cap > 1000.0 and (q_sum / q_air_cap) < 0.35:
                    prestart_low_util_steps += 1

        plant.start()
        obs, reward, done, truncated, _ = env.step(ev.validate_action(raw, spec))
        info, rr = env.get_reward_info_and_response()
        c = -0.6 * float(rr.normalized_productivity_regret)
        en = 0.2 * float(rr.normalized_energy_cost)
        cb = 0.2 * float(rr.normalized_carbon_emission)
        tot = -float(reward)
        plant.record(fn, info, before, outside, en + cb)
        total_loss += tot; comfort_loss += c; energy_loss += en; carbon_loss += cb

        # Check zero-coil-load fan steps and peak chiller kWh from simulator energy delta
        # (use plant's last recorded deltas via info)
        step_ch_w = 0.0
        step_fan_w = 0.0
        step_gas_w = 0.0
        for d_id, air_info in info.air_handler_reward_infos.items():
            step_fan_w += float(air_info.blower_electrical_energy_rate)
            step_ch_w += float(air_info.air_conditioning_electrical_energy_rate)
        for d_id, bo_info in info.boiler_reward_infos.items():
            step_gas_w += float(bo_info.natural_gas_heating_energy_rate)
        step_ch_kwh = step_ch_w * (300.0 / 3.6e6)
        tot_chiller_kwh += step_ch_kwh
        if (not is_wknd) and (12 <= local.hour < 19):
            tou_peak_chiller_kwh += step_ch_kwh
        if step_fan_w > 50.0 and step_ch_w < 5.0 and step_gas_w < 50.0:
            zero_coil_fan_steps += 1
            zero_coil_fan_kwh += step_fan_w * (300.0 / 3.6e6)

        # Bucket assignment
        if is_hol:
            if 360 <= minute < 1140:
                bkey = "holiday_day"
                holiday_occ_steps += 1
            elif minute < 360:
                bkey = "prestart_00_06"
            else:
                bkey = "night_19_24"
        elif is_wknd:
            bkey = "weekend_other"
        else:
            if minute < 360:
                bkey = "prestart_00_06"
            elif minute < 420:
                bkey = "morn_06_07"
            elif minute < 720:
                bkey = "morn_07_12"
            elif minute < 1050:
                bkey = "aft_12_1730"
            elif minute < 1140:
                bkey = "eod_1730_19"
            else:
                bkey = "night_19_24"
        b = buckets[bkey]
        b["tot"] += tot
        b["cm"] += c
        b["en_cb"] += (en + cb)
        b["steps"] += 1

    subsystems, control = plant.result(steps)
    arr_ms = np.asarray(step_ms, dtype=float)
    v9d = policy.v9_diagnostics() if hasattr(policy, "v9_diagnostics") else {}
    buckets_e5 = {
        k: {
            "tot_e5": round(v["tot"] / steps * 1e5, 3),
            "cm_e5": round(v["cm"] / steps * 1e5, 3),
            "en_cb_e5": round(v["en_cb"] / steps * 1e5, 3),
            "steps": v["steps"],
        }
        for k, v in buckets.items()
    }
    headroom = dict(
        lin_mae_k=round(lin_err_sum / max(1, pred_n), 4),
        nn_mae_k=round(nn_err_sum / max(1, pred_n), 4),
        pred_samples=pred_n,
        dp_outlier_ratio_mean=round(float(np.mean(dp_outlier_ratios)), 3) if dp_outlier_ratios else 0.0,
        dp_outlier_ratio_p90=round(float(np.percentile(dp_outlier_ratios, 90)), 3) if dp_outlier_ratios else 0.0,
        prestart_on_steps=prestart_on_steps,
        prestart_low_util_steps=prestart_low_util_steps,
        zero_coil_fan_steps=zero_coil_fan_steps,
        zero_coil_fan_kwh=round(zero_coil_fan_kwh, 2),
        tot_chiller_kwh=round(tot_chiller_kwh, 2),
        tou_peak_chiller_frac=round(tou_peak_chiller_kwh / max(tot_chiller_kwh, 1e-6), 4),
        holiday_dates=sorted(holiday_dates),
    )

    payload = dict(
        variant=tag,
        scenario=scenario,
        steps=steps,
        score=dict(
            total_score=total_loss / steps,
            comfort_score=comfort_loss / steps,
            energy_score=energy_loss / steps,
            carbon_score=carbon_loss / steps,
        ),
        subsystems=subsystems,
        control=control,
        buckets_e5=buckets_e5,
        headroom=headroom,
        policy_mean_ms=float(np.mean(arr_ms)),
        policy_p95_ms=float(np.percentile(arr_ms, 95)),
        policy_max_ms=float(np.max(arr_ms)),
        v9_diag=v9d,
    )
    tmp = dest.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, indent=2))
    tmp.replace(dest)
    return fname


def main():
    from experiments import diag_v3_worker as diag
    from experiments import v16_benchmark_spec as bspec
    diag.remote_setup()
    plan = json.loads(Path(sys.argv[1]).read_text())
    tasks = plan["tasks"]
    steps = int(plan["steps"])
    for sc in sorted({sc for _, _, _, sc in tasks}):
        bspec.pair_directory_any(sc)
    max_w = int(plan.get("max_workers", 5))
    workers = min(len(tasks), max(1, min(max_w, os.cpu_count() or 5)))
    with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        futs = {pool.submit(eval_one, t, m, c, sc, steps): (t, sc) for t, m, c, sc in tasks}
        for fut in as_completed(futs):
            fname = fut.result()
            d = json.loads((OUT_DIR / fname).read_text())
            print(
                f"DONE {d['variant']:10s} {d['scenario']:28s} tot={d['score']['total_score']:.6f} "
                f"hol_e5={d['buckets_e5']['holiday_day']['tot_e5']:.2f} "
                f"lin/nn={d['headroom']['lin_mae_k']:.3f}/{d['headroom']['nn_mae_k']:.3f} "
                f"ms={d['policy_mean_ms']:.1f}(p95={d['policy_p95_ms']:.1f})",
                flush=True,
            )
    print("SHARD_DONE", flush=True)


if __name__ == "__main__":
    main()
'''


def _bundle_zip(zpath: Path, worker_src: str) -> None:
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as zf:
        for p in ("policies/__init__.py", "policies/energy_balanced_v15.py"):
            fp = ROOT / p
            if fp.exists():
                zf.write(fp, p)
        for p in sorted((ROOT / "experiments").glob("v16_*.py")):
            zf.write(p, f"experiments/{p.name}")
        for name in ("__init__.py", "diag_v3_worker.py"):
            fp = ROOT / "experiments" / name
            if fp.exists():
                zf.write(fp, f"experiments/{name}")
        for rel, arc in (
            ("results/v3_diagnostic/ood10_spec.json", "results/v3_diagnostic/ood10_spec.json"),
            ("results/v3_diagnostic/ood10_spec.json", "ood10_spec.json"),
            ("results/v16_diagnostic/eval18_spec.json", "eval18_spec.json"),
            ("results/v16_diagnostic/eval18_spec.json", "results/v16_diagnostic/eval18_spec.json"),
        ):
            ep = ROOT / rel
            if ep.exists():
                zf.write(ep, arc)
        zf.writestr("v16_frontier/worker.py", worker_src)


def _load_cached_v15() -> dict[str, float]:
    out: dict[str, float] = {}
    eval_dir = ROOT / "results/v16_diagnostic/eval18_anchors"
    for sc in FRONTIER_SCENARIOS:
        p = eval_dir / episode_fname("v15", sc)
        if p.exists():
            out[sc] = float(json.loads(p.read_text())["score"]["total_score"])
    p40 = ROOT / "results/energy_balanced_v15_verification/summary_40ep_30d.json"
    if p40.exists():
        d40 = json.loads(p40.read_text())
        for block_key in ("train30", "ood10", "episodes", "per_scenario"):
            blk = d40.get(block_key)
            if isinstance(blk, dict):
                for sc, rec in blk.items():
                    if sc in FRONTIER_SCENARIOS and sc not in out:
                        if isinstance(rec, dict):
                            for k in ("v15", "v15_total", "total_score"):
                                if k in rec and isinstance(rec[k], (int, float)):
                                    out[sc] = float(rec[k])
                                    break
                            if sc not in out and isinstance(rec.get("v15"), dict):
                                out[sc] = float(rec["v15"]["total_score"])
        for grp in ("train30_rows", "ood10_rows", "rows"):
            rows = d40.get(grp)
            if isinstance(rows, list):
                for r in rows:
                    sc = r.get("scenario")
                    if sc in FRONTIER_SCENARIOS and sc not in out:
                        for k in ("v15", "v15_total", "total_score"):
                            if k in r and isinstance(r[k], (int, float)):
                                out[sc] = float(r[k])
                                break
    return out


def _report() -> None:
    v15_cached = _load_cached_v15()
    by_var: dict[str, dict[str, dict]] = {}
    for tag, _, _ in VARIANTS:
        by_var[tag] = {}
        for sc in FRONTIER_SCENARIOS:
            p = EP_DIR / episode_fname(tag, sc)
            if p.exists():
                by_var[tag][sc] = json.loads(p.read_text())

    summary = {
        "steps": STEPS_30D,
        "scenarios": FRONTIER_SCENARIOS,
        "cached_v15": v15_cached,
        "variants": {},
        "per_scenario": {},
        "headroom_aggregate": {},
    }

    print("\n=== Phase 1 Frontier & Unseen-Weather Holiday Probe (30-Day / 8,640 Steps) ===", flush=True)
    for tag, _, _ in VARIANTS:
        rows = by_var[tag]
        if len(rows) < len(FRONTIER_SCENARIOS):
            continue
        mean_tot = fmean(d["score"]["total_score"] for d in rows.values())
        mean_cm = fmean(d["score"]["comfort_score"] for d in rows.values())
        mean_hol = fmean(d["buckets_e5"]["holiday_day"]["tot_e5"] for d in rows.values())
        d_vs_v15 = None
        if len(v15_cached) == len(FRONTIER_SCENARIOS):
            v15_m = fmean(v15_cached[sc] for sc in FRONTIER_SCENARIOS)
            d_vs_v15 = round((mean_tot - v15_m) * 1e5, 2)
        d_vs_nomem = None
        if len(by_var["v15_no_mem"]) == len(FRONTIER_SCENARIOS):
            nm_m = fmean(by_var["v15_no_mem"][sc]["score"]["total_score"] for sc in FRONTIER_SCENARIOS)
            d_vs_nomem = round((mean_tot - nm_m) * 1e5, 2)
        summary["variants"][tag] = dict(
            mean_tot=mean_tot,
            mean_tot_e5=round(mean_tot * 1e5, 2),
            mean_cm_e5=round(mean_cm * 1e5, 2),
            mean_holiday_day_e5=round(mean_hol, 2),
            d_vs_cached_v15_e5=d_vs_v15,
            d_vs_v15_no_mem_e5=d_vs_nomem,
            max_p95_ms=round(max(d["policy_p95_ms"] for d in rows.values()), 2),
        )
        print(
            f"  {tag:10s} | mean={mean_tot*1e5:7.2f}e-5 (vs v15={d_vs_v15}e-5, vs no_mem={d_vs_nomem}e-5) "
            f"| hol_day={mean_hol:5.2f}e-5 | cm={mean_cm*1e5:5.2f}e-5 | p95max={summary['variants'][tag]['max_p95_ms']:.1f}ms",
            flush=True,
        )

    ref_tag = "M0_full" if len(by_var["M0_full"]) == len(FRONTIER_SCENARIOS) else "v15_no_mem"
    if len(by_var[ref_tag]) == len(FRONTIER_SCENARIOS):
        bkeys = list(next(iter(by_var[ref_tag].values()))["buckets_e5"].keys())
        agg_buckets = {
            k: {
                "tot_e5": round(fmean(by_var[ref_tag][sc]["buckets_e5"][k]["tot_e5"] for sc in FRONTIER_SCENARIOS), 2),
                "cm_e5": round(fmean(by_var[ref_tag][sc]["buckets_e5"][k]["cm_e5"] for sc in FRONTIER_SCENARIOS), 2),
            }
            for k in bkeys
        }
        summary["headroom_aggregate"] = dict(
            source_variant=ref_tag,
            buckets_e5=agg_buckets,
            mean_lin_mae_k=round(fmean(by_var[ref_tag][sc]["headroom"]["lin_mae_k"] for sc in FRONTIER_SCENARIOS), 4),
            mean_nn_mae_k=round(fmean(by_var[ref_tag][sc]["headroom"]["nn_mae_k"] for sc in FRONTIER_SCENARIOS), 4),
            mean_dp_outlier_ratio=round(fmean(by_var[ref_tag][sc]["headroom"]["dp_outlier_ratio_mean"] for sc in FRONTIER_SCENARIOS), 3),
            mean_prestart_low_util_frac=round(
                sum(by_var[ref_tag][sc]["headroom"]["prestart_low_util_steps"] for sc in FRONTIER_SCENARIOS)
                / max(1, sum(by_var[ref_tag][sc]["headroom"]["prestart_on_steps"] for sc in FRONTIER_SCENARIOS)),
                4,
            ),
            mean_zero_coil_fan_steps=round(fmean(by_var[ref_tag][sc]["headroom"]["zero_coil_fan_steps"] for sc in FRONTIER_SCENARIOS), 1),
            mean_tou_peak_chiller_frac=round(fmean(by_var[ref_tag][sc]["headroom"]["tou_peak_chiller_frac"] for sc in FRONTIER_SCENARIOS), 4),
        )
        print("\n  [Headroom Aggregate]", json.dumps(summary["headroom_aggregate"], indent=2), flush=True)

    for sc in FRONTIER_SCENARIOS:
        row = {"cached_v15_e5": round(v15_cached[sc] * 1e5, 2) if sc in v15_cached else None}
        for tag, _, _ in VARIANTS:
            if sc in by_var[tag]:
                d = by_var[tag][sc]
                row[tag] = dict(
                    tot_e5=round(d["score"]["total_score"] * 1e5, 2),
                    hol_day_e5=d["buckets_e5"]["holiday_day"]["tot_e5"],
                    prestart_e5=d["buckets_e5"]["prestart_00_06"]["tot_e5"],
                    m0_latches=d["v9_diag"].get("m0_latches", 0),
                    m0_unlatches=d["v9_diag"].get("m0_unlatches", 0),
                    lin_mae_k=d["headroom"]["lin_mae_k"],
                    nn_mae_k=d["headroom"]["nn_mae_k"],
                    dp_out_mean=d["headroom"]["dp_outlier_ratio_mean"],
                    holidays=d["headroom"]["holiday_dates"],
                )
        summary["per_scenario"][sc] = row
        print(f"    {sc:28s}: {row}", flush=True)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"Saved -> {OUT_DIR / 'summary.json'}", flush=True)


def main() -> None:
    from experiments.v8_colab_utils import account, cli, retry, stop_session

    compile(REMOTE_WORKER, "v16_frontier_worker.py", "exec")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    EP_DIR.mkdir(parents=True, exist_ok=True)

    pending = [
        (tag, mod, cls, sc)
        for tag, mod, cls in VARIANTS
        for sc in FRONTIER_SCENARIOS
        if not (EP_DIR / episode_fname(tag, sc)).exists()
    ]
    print(f"[frontier] pending={len(pending)}/{len(VARIANTS)*len(FRONTIER_SCENARIOS)} (steps={STEPS_30D})", flush=True)
    if not pending:
        _report()
        return

    print("[before]", retry(account, attempts=8, delay=4.0), flush=True)
    run_tag = uuid.uuid4().hex[:5]
    remote_stage = "/content/work/v16_frontier"
    attempted, active = [], []
    t0 = time.monotonic()

    try:
        n_vms = min(3, max(1, (len(pending) + 4) // 5))
        for i in range(n_vms):
            sname = f"sbv16f_{run_tag}_{i+1}"
            attempted.append(sname)
            print(retry(lambda sn=sname: cli("new", "-s", sn, "--high-mem", timeout=180), attempts=6, delay=6.0), flush=True)
            active.append(sname)
        time.sleep(8.0)

        with tempfile.TemporaryDirectory() as tmp:
            sk_tar = build_starter_kit_tar(Path(tmp) / "starter-kit.tar.gz")
            zpath = Path(tmp) / "v16_frontier_bundle.zip"
            _bundle_zip(zpath, REMOTE_WORKER)
            print(f"[bundle] sk={sk_tar.stat().st_size/1024:.1f}KB code={zpath.stat().st_size/1024:.1f}KB", flush=True)

            with ThreadPoolExecutor(max_workers=len(active)) as pool:
                futs = [pool.submit(robust_stage_vm, sn, sk_tar, zpath, "/content/v16_frontier_bundle.zip") for sn in active]
                for f in as_completed(futs):
                    f.result()

            shards: list[list[tuple[str, str, str, str]]] = [[] for _ in active]
            for idx, item in enumerate(pending):
                shards[idx % len(active)].append(item)

            for sn, shard in zip(active, shards):
                if shard:
                    print(f"[{sn}] launching {len(shard)} tasks (steps={STEPS_30D}, max_workers=5)", flush=True)
                    launch_bg_job(sn, {"tasks": shard, "steps": STEPS_30D, "max_workers": 5}, "run", remote_stage)

            def _wait_and_fetch(sn: str, shard: list) -> None:
                if not shard:
                    return
                log_txt = _safe_wait_bg_job(sn, "run", remote_stage, timeout_s=3600)
                print(f"[{sn}] completed {len(shard)} tasks. Tail:\n{log_txt[-1200:]}", flush=True)
                zip_cmd = (
                    "import zipfile; from pathlib import Path; "
                    "out = Path('/content/work/v16_frontier/out'); "
                    "z = Path('/content/work/v16_frontier/out.zip'); "
                    "zf = zipfile.ZipFile(z, 'w', zipfile.ZIP_DEFLATED); "
                    "[zf.write(p, p.name) for p in sorted(out.glob('*.json'))]; "
                    "zf.close(); print('ZIP_OK', len(list(out.glob('*.json'))))"
                )
                retry(lambda: cli("exec", "-s", sn, "--timeout", "60", code=zip_cmd, timeout=90), attempts=8, delay=3.0)
                local_zip = Path(tmp) / f"out_{sn}.zip"
                retry(lambda: cli("download", "-s", sn, "/content/work/v16_frontier/out.zip", local_zip, timeout=180), attempts=8, delay=3.0)
                with zipfile.ZipFile(local_zip) as zf:
                    zf.extractall(EP_DIR)

            with ThreadPoolExecutor(max_workers=len(active)) as pool:
                futs = [pool.submit(_wait_and_fetch, sn, sh) for sn, sh in zip(active, shards)]
                for f in as_completed(futs):
                    f.result()

        print(f"\n[done] Frontier probe finished in {(time.monotonic()-t0)/60.0:.1f} min", flush=True)
        _report()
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
