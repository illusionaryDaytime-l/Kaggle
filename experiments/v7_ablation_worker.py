"""Colab CPU worker for Task 014 V7 ablations and 40/85-zone speed verification."""
from __future__ import annotations

from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timedelta
import json
import math
import multiprocessing
import os
from pathlib import Path
import random
import re
import shutil
import sys
import tempfile
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np

from experiments import diag_v3_worker as diag
from experiments import v7_candidates as v7
from experiments.v5_full_worker import input_hashes
from policies.energy_balanced_v3 import ArcticWaterBalancedPolicy

SCORES = ("total_score", "comfort_score", "energy_score", "carbon_score")
ABLATION_STEPS = 4032  # 14 full days (matches Task 011b protocol)


def require_colab():
    if ROOT != Path("/content/work") or sys.platform != "linux":
        raise RuntimeError("V7 ablation worker must run on Google Colab CPU")
    import google.colab  # noqa: F401
    diag.remote_setup()


def run_episode(variant_name, key, steps=ABLATION_STEPS):
    require_colab()
    from smart_buildings import evaluate as ev

    cls = v7.VARIANTS[variant_name]
    folder = (diag.OOD if key.startswith("ood_") else diag.TRAIN) / key
    started = time.monotonic()
    random.seed(0)
    np.random.seed(0)
    env = ev.load_hybrid_environment(folder / "config.gin")
    env.metrics_path = None
    env._occupancy_normalization_constant = 125.0
    spec = env.action_spec()
    meta = ev.create_building_meta_data(env, folder)
    policy = ev.initialize_policy(cls, meta, spec)
    obs, _ = env.reset()
    sim, fn = env.building.simulator, env.reward_function
    plant = diag.Plant(sim)
    comfort = diag.Comfort(sim.hvac.schedule.comfort_temp_window)
    sums = Counter()
    policy_ns = 0
    for i in range(steps):
        ts = sim.current_timestamp
        local = sim.hvac.schedule._localize_or_convert_timezone(ts)
        minute = local.hour * 60 + local.minute
        before = sim.building.get_zone_average_temps()
        outside = sim._weather_controller.get_current_temp(ts)
        t0 = time.perf_counter_ns()
        raw = policy.get_action(obs)
        policy_ns += time.perf_counter_ns() - t0
        if raw.keys() != spec.keys() or any(not bounds.contains(raw[k]) for k, bounds in spec.items()):
            raise ValueError(f"{variant_name}/{key} step {i}: invalid action")
        plant.start()
        obs, reward, done, truncated, _ = env.step(ev.validate_action(raw, spec))
        info, rr = env.get_reward_info_and_response()
        c = -0.6 * rr.normalized_productivity_regret
        energy, carbon = 0.2 * rr.normalized_energy_cost, 0.2 * rr.normalized_carbon_emission
        total = -float(reward)
        if not all(math.isfinite(x) and x >= 0.0 for x in (total, c, energy, carbon)):
            raise ValueError(f"{variant_name}/{key} step {i}: invalid loss")
        n_on = plant.record(fn, info, before, outside, energy + carbon)
        graded = sim.hvac.schedule._localize_or_convert_timezone(sim.current_timestamp)
        comfort.record(
            local, graded, sim.hvac.is_comfort_mode(sim.current_timestamp), info,
            reward, c, energy + carbon, n_on, before,
        )
        comfort.daily[local.date()][diag.bucket(minute)].update(energy_loss=energy, carbon_loss=carbon)
        sums.update(dict(zip(SCORES, (total, c, energy, carbon))))
        if (done or truncated) and i + 1 != steps:
            raise ValueError(f"{variant_name}/{key} terminated early at {i+1}")
    meters, ctrl = plant.result(steps)
    details, buckets, _, _, holidays = comfort.result(steps)
    for b in buckets.values():
        b.update(energy_loss=0.0, carbon_loss=0.0)
    for day, slots in comfort.daily.items():
        for slot, value in slots.items():
            b = buckets["weekend_or_holiday" if day.isoformat() in holidays else slot]
            for field in ("energy_loss", "carbon_loss"):
                b[field] += value[field]
    scores = {k: sums[k] / steps for k in SCORES}
    return dict(
        variant=variant_name,
        scenario=key,
        steps=steps,
        score=scores,
        comfort=details,
        subsystems=meters,
        control=ctrl,
        time_of_day=buckets,
        policy_mean_ms=(policy_ns / 1e6) / steps,
        wall_seconds=time.monotonic() - started,
        policy_diagnostics=policy.experiment_diagnostics(),
        input_sha256=input_hashes(folder, diag.KIT),
    )


def run_timing_85(variant_names):
    require_colab()
    from smart_buildings import evaluate as ev

    source = diag.TRAIN / "building_train_2/denver_8"
    results = {}
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp) / "denver_8"
        shutil.copytree(source, folder)
        gin = folder / "config.gin"
        content = gin.read_text()
        found = re.search(r"^start_timestamp = '([^']+)'", content, flags=re.M)
        start = datetime.fromisoformat(found.group(1))
        days = (4 - start.weekday()) % 7 or 7
        friday = start + timedelta(days=days)
        gin.write_text(
            content[: found.start()] + f"start_timestamp = '{friday:%Y-%m-%d} 00:00'" + content[found.end() :]
        )
        all_models = [("V3_Ref", ArcticWaterBalancedPolicy)] + [(n, v7.VARIANTS[n]) for n in variant_names]
        for name, cls in all_models:
            random.seed(0)
            np.random.seed(0)
            env = ev.load_hybrid_environment(gin)
            env.metrics_path = None
            env._occupancy_normalization_constant = 125.0
            meta, spec = ev.create_building_meta_data(env, folder), env.action_spec()
            policy = cls(meta, spec)
            obs, _ = env.reset()
            pol_ms = []
            t_wall = time.perf_counter()
            for i in range(600):
                t0 = time.perf_counter_ns()
                action = policy.get_action(obs)
                pol_ms.append((time.perf_counter_ns() - t0) / 1e6)
                obs, reward, done, truncated, _ = env.step(ev.validate_action(action, spec))
                if not np.isfinite(reward) or done or truncated:
                    raise ValueError(f"Timing 85 failed on {name}/{i}")
            arr = np.asarray(pol_ms[24:], dtype=float)
            results[name] = dict(
                mean_ms=float(arr.mean()),
                median_ms=float(np.median(arr)),
                p95_ms=float(np.percentile(arr, 95)),
                max_ms=float(arr.max()),
                wall_seconds=float(time.perf_counter() - t_wall),
            )
    return results


def worker(plan_path):
    directory = plan_path.parent
    try:
        plan = json.loads(plan_path.read_text())
        require_colab()
        tasks = plan["tasks"]  # list of [variant_name, scenario_key]
        steps = int(plan.get("steps", ABLATION_STEPS))
        for _, skey in tasks:
            if skey.startswith("ood_"):
                diag.pair_directory(skey)
        if plan.get("run_timing_85"):
            timing = run_timing_85(plan["timing_variants"])
            diag.write_json(directory / "timing_85.json", timing)
            print("TIMING_85_DONE", flush=True)
        with ProcessPoolExecutor(
            max_workers=min(max(1, len(tasks)), len(os.sched_getaffinity(0))),
            mp_context=multiprocessing.get_context("spawn"),
        ) as pool:
            futures = {pool.submit(run_episode, vname, skey, steps): (vname, skey) for vname, skey in tasks}
            for future in as_completed(futures):
                vname, skey = futures[future]
                fname = f"{vname}__{skey.replace('/', '__')}.json"
                diag.write_json(directory / fname, future.result())
                print("CHECKPOINT", vname, skey, flush=True)
        diag.write_json(directory / "status.json", {"done": len(tasks)})
    except BaseException:
        diag.write_json(directory / "status.json", {"error": traceback.format_exc()})
        raise


if __name__ == "__main__":
    worker(Path(sys.argv[1]).resolve())
