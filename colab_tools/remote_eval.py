#!/usr/bin/env python3
"""Parallel evaluator intended to run on a Colab VM (or locally).

Evaluates either a standalone Python policy file (--policy-file + --policy-class)
or a built-in starter-kit policy (--policy) across Smart Buildings scenarios in
parallel using ProcessPoolExecutor, and writes the exact directory structure
expected by starter-kit/score_leaderboard.py.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import importlib.util
import json
import multiprocessing
import os
from pathlib import Path
import sys
import tarfile
import time
from typing import Any


def _ensure_starter_kit_on_path(starter_kit_dir: Path) -> None:
    path_str = str(starter_kit_dir.resolve())
    if path_str not in sys.path:
        sys.path.insert(0, path_str)


def _load_policy_class(
    starter_kit_dir: Path,
    policy_key: str | None,
    policy_file: Path | None,
    policy_class_name: str | None,
) -> tuple[type[Any], str]:
    _ensure_starter_kit_on_path(starter_kit_dir)
    if policy_file is not None:
        if not policy_class_name:
            raise ValueError("--policy-class is required when --policy-file is set.")
        spec = importlib.util.spec_from_file_location(
            "custom_submission_policy", str(policy_file)
        )
        if spec is None or spec.loader is None:
            raise ImportError(f"Could not load module from {policy_file}")
        module = importlib.util.module_from_spec(spec)
        sys.modules["custom_submission_policy"] = module
        spec.loader.exec_module(module)
        if not hasattr(module, policy_class_name):
            raise AttributeError(
                f"Class {policy_class_name!r} not found in {policy_file}"
            )
        return getattr(module, policy_class_name), policy_class_name

    from smart_buildings.evaluate import POLICY_MAP

    key = policy_key or "transfer"
    if key not in POLICY_MAP:
        raise ValueError(
            f"Unknown policy key {key!r}. Available: {sorted(POLICY_MAP.keys())}"
        )
    return POLICY_MAP[key], key


def _eval_one_scenario(task: dict[str, Any]) -> dict[str, Any]:
    """Run one building x weather scenario inside an isolated worker process."""
    t0 = time.time()
    os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl")
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")

    starter_kit_dir = Path(task["starter_kit_dir"])
    _ensure_starter_kit_on_path(starter_kit_dir)

    import numpy as np
    from smart_buildings.evaluate import (
        create_building_meta_data,
        get_policy_name,
        initialize_policy,
        load_hybrid_environment,
        run_policy,
        save_charts,
        save_data,
    )
    from smart_buildings.smart_control.utils.scenario_generator import SimulationTracker

    policy_file = Path(task["policy_file"]) if task["policy_file"] else None
    policy_cls, fallback_name = _load_policy_class(
        starter_kit_dir=starter_kit_dir,
        policy_key=task["policy_key"],
        policy_file=policy_file,
        policy_class_name=task["policy_class_name"],
    )

    input_dir = Path(task["input_dir"])
    results_dir = Path(task["results_dir"])
    num_steps = int(task["steps"])
    full_artifacts = bool(task["full_artifacts"])

    gin_config_path = input_dir / "config.gin"
    env = load_hybrid_environment(gin_config_path)
    tracker = SimulationTracker(env, vmin=280, vmax=310, capture_snapshots=False)
    env.metrics_path = None
    env._occupancy_normalization_constant = 125.0

    building_meta_data = create_building_meta_data(env, input_dir)
    action_spec = env.action_spec()

    policy = initialize_policy(policy_cls, building_meta_data, action_spec)
    policy_name = task["policy_name_override"] or get_policy_name(policy, fallback_name)

    compact_summary = run_policy(env, tracker, policy, num_steps)

    scenario_results_dir = results_dir / input_dir.parent.name / input_dir.name
    policy_dir = scenario_results_dir / policy_name
    policy_dir.mkdir(parents=True, exist_ok=True)

    if full_artifacts:
        save_charts(tracker, scenario_results_dir, policy_name)
        summary = save_data(tracker, scenario_results_dir, policy_name)
    else:
        rewards = [float(x) for x in tracker.rewards]
        occupancy = [float(x) for x in tracker.occupancy]
        summary = {
            "policy": policy_name,
            "total_reward": float(np.sum(rewards)) if rewards else 0.0,
            "total_steps": len(rewards),
            "avg_reward": float(np.mean(rewards)) if rewards else 0.0,
            "avg_occupancy": float(np.mean(occupancy)) if occupancy else 0.0,
            "avg_zone_temp": (
                float(np.mean([np.mean(t) for t in tracker.zone_temps]))
                if tracker.zone_temps
                else 0.0
            ),
            "productivity_weight": float(tracker.productivity_weight),
            "energy_weight": float(tracker.energy_weight),
            "carbon_weight": float(tracker.carbon_weight),
        }
        if tracker.reward_components:
            summary["total_normalized_productivity_regret"] = float(
                sum(
                    r.get("normalized_productivity_regret", 0)
                    for r in tracker.reward_components
                )
            )
            summary["total_normalized_energy_cost"] = float(
                sum(
                    r.get("normalized_energy_cost", 0)
                    for r in tracker.reward_components
                )
            )
            summary["total_normalized_carbon_emission"] = float(
                sum(
                    r.get("normalized_carbon_emission", 0)
                    for r in tracker.reward_components
                )
            )

    summary.update(
        {
            "seconds_per_step": compact_summary["seconds_per_step"],
            "n_discrete_action": building_meta_data["n_discrete_action"],
            "n_continuous_action": building_meta_data["n_continuous_action"],
            "num_zone_temp_features": len(building_meta_data["zone_temp_indices"]),
            "num_ahus": len(building_meta_data["ahu_zone_assignments"]),
            "wall_seconds": round(time.time() - t0, 2),
        }
    )

    if hasattr(policy, "experiment_diagnostics") and callable(
        policy.experiment_diagnostics
    ):
        try:
            summary["experiment_diagnostics"] = policy.experiment_diagnostics()
        except Exception as exc:  # noqa: BLE001
            summary["experiment_diagnostics_error"] = str(exc)

    with open(policy_dir / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    scenario_key = f"{input_dir.parent.name}/{input_dir.name}"
    mean_abs = abs(summary["total_reward"]) / max(summary["total_steps"], 1)
    return {
        "scenario": scenario_key,
        "policy_name": policy_name,
        "total_reward": summary["total_reward"],
        "total_steps": summary["total_steps"],
        "mean_abs_reward": mean_abs,
        "wall_seconds": summary["wall_seconds"],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Parallel Smart Buildings evaluator.")
    parser.add_argument("--starter-kit", type=Path, required=True)
    parser.add_argument("--results-dir", type=Path, required=True)
    parser.add_argument("--tar-out", type=Path, default=None)
    parser.add_argument("--policy", default="transfer")
    parser.add_argument("--policy-file", type=Path, default=None)
    parser.add_argument("--policy-class", default=None)
    parser.add_argument("--policy-name", default=None)
    parser.add_argument("--buildings", nargs="*", default=None)
    parser.add_argument("--weathers", nargs="*", default=None)
    parser.add_argument("--steps", type=int, default=8640)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--full-artifacts", action="store_true")
    args = parser.parse_args()

    starter_kit_dir = args.starter_kit.resolve()
    _ensure_starter_kit_on_path(starter_kit_dir)
    os.chdir(starter_kit_dir)

    from smart_buildings.evaluate import DEFAULT_SCENARIOS_DIR, resolve_config_dirs

    config_dirs = resolve_config_dirs(
        scenarios_dir=DEFAULT_SCENARIOS_DIR,
        buildings=args.buildings,
        weathers=args.weathers,
        generate_scenarios=False,
    )
    if not config_dirs:
        raise RuntimeError("No matching scenarios found.")

    args.results_dir.mkdir(parents=True, exist_ok=True)
    cpu_count = os.cpu_count() or 2
    max_workers = args.workers if args.workers > 0 else min(cpu_count, len(config_dirs))

    print(
        f"[remote_eval] CPUs={cpu_count} | workers={max_workers} | "
        f"scenarios={len(config_dirs)} | steps={args.steps}",
        flush=True,
    )

    tasks = [
        {
            "starter_kit_dir": str(starter_kit_dir),
            "input_dir": str(cfg.resolve()),
            "results_dir": str(args.results_dir.resolve()),
            "policy_key": args.policy,
            "policy_file": str(args.policy_file.resolve()) if args.policy_file else None,
            "policy_class_name": args.policy_class,
            "policy_name_override": args.policy_name,
            "steps": args.steps,
            "full_artifacts": args.full_artifacts,
        }
        for cfg in config_dirs
    ]

    t_start = time.time()
    records: list[dict[str, Any]] = []
    if max_workers == 1 or len(tasks) == 1:
        for idx, task in enumerate(tasks, 1):
            rec = _eval_one_scenario(task)
            records.append(rec)
            print(
                f"[{idx:02d}/{len(tasks):02d}] {rec['scenario']:<30} "
                f"reward={rec['total_reward']:>10.2f}  "
                f"score={rec['mean_abs_reward']:.5f}  ({rec['wall_seconds']:.1f}s)",
                flush=True,
            )
    else:
        ctx = multiprocessing.get_context("spawn")
        with ProcessPoolExecutor(max_workers=max_workers, mp_context=ctx) as pool:
            future_map = {
                pool.submit(_eval_one_scenario, task): task for task in tasks
            }
            done_count = 0
            for fut in as_completed(future_map):
                done_count += 1
                rec = fut.result()
                records.append(rec)
                print(
                    f"[{done_count:02d}/{len(tasks):02d}] {rec['scenario']:<30} "
                    f"reward={rec['total_reward']:>10.2f}  "
                    f"score={rec['mean_abs_reward']:.5f}  ({rec['wall_seconds']:.1f}s)",
                    flush=True,
                )

    elapsed = round(time.time() - t_start, 2)
    records.sort(key=lambda r: r["scenario"])
    policy_names = sorted({r["policy_name"] for r in records})
    policy_name = policy_names[0]
    mean_score = sum(r["mean_abs_reward"] for r in records) / len(records)

    meta = {
        "policy_name": policy_name,
        "policy_class": args.policy_class or args.policy,
        "steps": args.steps,
        "num_scenarios": len(records),
        "mean_abs_reward": mean_score,
        "elapsed_seconds": elapsed,
        "workers": max_workers,
        "cpu_count": cpu_count,
        "scenarios": records,
    }
    with open(args.results_dir / "meta.json", "w") as f:
        json.dump(meta, f, indent=2)

    print(
        f"[remote_eval] Done in {elapsed:.1f}s | policy={policy_name} | "
        f"mean |per-step reward| = {mean_score:.5f} over {len(records)} scenario(s)",
        flush=True,
    )

    if args.tar_out is not None:
        args.tar_out.parent.mkdir(parents=True, exist_ok=True)
        with tarfile.open(args.tar_out, "w:gz") as tar:
            tar.add(args.results_dir, arcname=args.results_dir.name)
        size_kb = args.tar_out.stat().st_size / 1024.0
        print(f"[remote_eval] Packed archive: {args.tar_out} ({size_kb:.1f} KB)", flush=True)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
