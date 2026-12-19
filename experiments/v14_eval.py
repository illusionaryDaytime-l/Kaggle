"""Independent local rollout. Example: python experiments/v14_eval.py 14 1/fairbanks_1"""
import argparse
import importlib
import json
import os
from pathlib import Path
import random
import sys
import time
import tempfile

for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[key] = "1"
ROOT = Path(__file__).resolve().parents[1]
KIT = ROOT / "starter-kit"
sys.path[:0] = [str(ROOT), str(KIT)]

import numpy as np
from smart_buildings import evaluate as ev


def run(version, scenario, steps, terminal_probe):
    os.chdir(KIT)
    cls = importlib.import_module("policies.energy_balanced_v" + version).Policy
    folder = KIT / "smart_buildings/training_scenarios" / ("building_train_" + scenario)
    if scenario.startswith("ood_"):
        from experiments import diag_v3_worker as diag
        building, weather = scenario.split("/")
        spec_path = ROOT / "results/v3_diagnostic/ood10_spec.json"
        config = json.loads(spec_path.read_text())["buildings"][building]["config"]
        workspace = tempfile.TemporaryDirectory()
        diag.OOD = Path(workspace.name)
        folder = diag.generate_pair(config, weather)
    random.seed(0)
    np.random.seed(0)
    env = ev.load_hybrid_environment(folder / "config.gin")
    env.metrics_path = None
    env._occupancy_normalization_constant = 125.0  # Same setup as evaluate.py
    spec = env.action_spec()
    policy = ev.initialize_policy(cls, ev.create_building_meta_data(env, folder), spec)
    obs, _ = env.reset()
    if terminal_probe and version == "14":
        policy.EPISODE_STEPS = steps
    losses = []
    latency = []
    for i in range(steps):
        start = time.perf_counter()
        act = policy.get_action(obs)
        latency.append(1000 * (time.perf_counter() - start))
        if not all(np.isfinite(a).all() for a in act.values()):
            raise ValueError(f"Nonfinite action at step {i}")
        obs, reward, done, trunc, _ = env.step(ev.validate_action(act, spec))
        _, rr = env.get_reward_info_and_response()
        losses.append([
            -float(reward), -0.6 * float(rr.normalized_productivity_regret),
            0.2 * float(rr.normalized_energy_cost), 0.2 * float(rr.normalized_carbon_emission),
        ])
        if (done or trunc) and i + 1 != steps:
            raise RuntimeError(f"Unexpected end after {i + 1} steps")
    print(json.dumps(dict(
        version=version, scenario=scenario, steps=steps, terminal_probe=terminal_probe,
        score_comfort_energy_carbon=np.mean(losses, axis=0).tolist(),
        ms=np.percentile(latency, [50, 95]).tolist(),
    ), allow_nan=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("version", choices=["13", "14"])
    parser.add_argument("scenario", help="Training building number and weather, e.g. 1/phoenix_5 or ood_b3/minneapolis_2")
    parser.add_argument("--steps", type=int, default=8640)
    parser.add_argument("--terminal-probe", action="store_true",
                        help="Move the v14 horizon to --steps for short diagnostic runs only")
    args = parser.parse_args()
    if not 1 <= args.steps <= 8640:
        parser.error("steps must be in [1, 8640]")
    run(**vars(args))
