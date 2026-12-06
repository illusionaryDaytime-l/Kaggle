"""Colab CPU benchmark for the exact and 1 K V6 candidates."""
from __future__ import annotations

import json
import os
from pathlib import Path
import random
import re
import shutil
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timedelta

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def prepare_threads(mode):
    if mode == "single":
        for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
                    "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
            os.environ[key] = "1"
    elif mode == "preimport":
        # Model a four-vCPU Kaggle process that initialized NumPy before Cell 2.
        for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
                    "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
            os.environ[key] = "4"
    else:
        raise ValueError("mode must be single or preimport")


def thread_info():
    from threadpoolctl import threadpool_info
    return [dict(p) for p in threadpool_info() if p.get("user_api") == "blas"]


def ensure_colab():
    if ROOT != Path("/content/work") or sys.platform != "linux":
        raise RuntimeError("This benchmark must run on Google Colab CPU")
    import google.colab  # noqa: F401
    from experiments import diag_v3_worker as diag
    diag.remote_setup()


def _digest(action, keys):
    import hashlib
    import numpy as np
    return hashlib.sha256(b"".join(np.asarray(action[k]).tobytes() for k in keys)).digest()


def _identical(left, right):
    import numpy as np
    if left.keys() != right.keys():
        return False
    for key in left:
        a, b = np.asarray(left[key]), np.asarray(right[key])
        if a.dtype != b.dtype or a.shape != b.shape or a.tobytes() != b.tobytes():
            return False
    return True


def neural_difference(candidates):
    import numpy as np
    exact = candidates.original.V6NeuralRuntime(
        json.loads(candidates.standalone.EMBEDDED_WEIGHTS_JSON))
    fast = candidates.V6FastNeuralRuntime(
        json.loads(candidates.standalone.EMBEDDED_WEIGHTS_JSON))
    rng = np.random.default_rng(13013)
    x = rng.normal(size=(85, 38)).astype(np.float32)
    idx = np.repeat(np.arange(9), [10, 10, 10, 10, 10, 10, 10, 8, 7])
    a, b = exact.dynamics(x, idx), fast.dynamics(x, idx)
    return float(np.max(np.abs(a-b)))


def _action_stats(values):
    import numpy as np
    arr = np.asarray(values, dtype=float)
    return dict(mean_ms=float(arr.mean()), median_ms=float(np.median(arr)),
                p95_ms=float(np.percentile(arr, 95)), max_ms=float(arr.max()))


def timing_40(candidates):
    import numpy as np
    from experiments import v6_latency as timing
    from experiments.v6_latency import digest_action
    from threadpoolctl import threadpool_info
    timing.VARIANTS = candidates.VARIANTS
    pools = threadpool_info()
    if not pools or any(p["user_api"] == "blas" and p["num_threads"] != 1 for p in pools):
        raise RuntimeError("BLAS guard did not leave every pool at one thread")
    traces = timing.capture()
    samples = {name: [] for name in timing.VARIANTS}
    for repeat in range(3):
        policies = {name: timing.VARIANTS[name](traces[name][0], traces[name][1])
                    for name in timing.VARIANTS}
        order = (list(timing.VARIANTS) if repeat % 2 == 0 else list(timing.VARIANTS)[::-1]) * 2
        for i in range(312):
            start = (i + repeat) % len(timing.VARIANTS)
            for name in order[start:start+len(timing.VARIANTS)]:
                obs, expected, hour = traces[name][2][i]
                begin = time.perf_counter_ns()
                action = policies[name].get_action(obs)
                elapsed = (time.perf_counter_ns()-begin)/1e6
                if digest_action(action, traces[name][3]) != expected:
                    raise ValueError(f"40-zone replay changed action: {name}/{i}")
                if i >= 24:
                    samples[name].append((hour, elapsed))
    variants = {}
    for name, rows in samples.items():
        vals = [v for _, v in rows]
        occupied = [v for hour, v in rows if 6 <= hour < 19]
        variants[name] = {**_action_stats(vals),
                          "occupied_mean_ms": float(sum(occupied)/max(1, len(occupied))),
                          "measured_calls": len(vals)}

    # Replay the reference's closed-loop trace into both policies and check
    # every action (both standby and occupied/prestart).
    ref_name = candidates.V6OrigPulseOff.name
    trace = traces[ref_name]
    ref = candidates.V6OrigPulseOff(trace[0], trace[1])
    fast = candidates.V6FastCandidate(trace[0], trace[1])
    standby_steps = 0
    max_cont_diff = 0.0
    disc_mismatches = 0
    for i, (obs, _, _) in enumerate(trace[2]):
        expected = ref.get_action(obs)
        actual = fast.get_action(obs)
        if fast._standby_all_off:
            standby_steps += 1
            if not _identical(actual, expected):
                raise ValueError(f"Standby action mismatch at step {i}")
        cdiff = float(np.max(np.abs(np.asarray(actual["continuous_action"]) - np.asarray(expected["continuous_action"]))))
        max_cont_diff = max(max_cont_diff, cdiff)
        if not np.array_equal(actual["discrete_action"], expected["discrete_action"]):
            disc_mismatches += 1
    return dict(variants=variants, pools=[dict(p) for p in pools if p["user_api"] == "blas"],
                standby_action_steps=standby_steps, standby_bit_identical=True,
                all_steps_max_cont_diff=max_cont_diff, all_steps_disc_mismatches=disc_mismatches,
                zones=40, seed=900, weather="denver_2", warmup=24, measured=288,
                passes=3, interleaved=True)


def _friday_config(source, target):
    content = source.read_text()
    found = re.search(r"^start_timestamp = '([^']+)'", content, flags=re.M)
    if not found:
        raise ValueError(f"Missing start_timestamp in {source}")
    start = datetime.fromisoformat(found.group(1))
    days = (4 - start.weekday()) % 7
    if days == 0:
        days = 7
    friday = start + timedelta(days=days)
    replacement = f"start_timestamp = '{friday:%Y-%m-%d} 00:00'"
    target.write_text(content[:found.start()] + replacement + content[found.end():])


def timing_85(candidates):
    import numpy as np
    from smart_buildings import evaluate as ev
    from experiments import diag_v3_worker as diag
    from experiments.run_v4_ablations_colab import check_action

    source = diag.TRAIN / "building_train_2/denver_8"
    if not source.is_dir():
        raise FileNotFoundError(source)
    names = list(candidates.VARIANTS)
    result = {}
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp) / "denver_8"
        shutil.copytree(source, folder)
        _friday_config(folder / "config.gin", folder / "config.gin.tmp")
        (folder / "config.gin.tmp").replace(folder / "config.gin")
        for name in names:
            random.seed(0)
            np.random.seed(0)
            env = ev.load_hybrid_environment(folder / "config.gin")
            env.metrics_path = None
            env._occupancy_normalization_constant = 125.
            meta, spec = ev.create_building_meta_data(env, folder), env.action_spec()
            policy = candidates.VARIANTS[name](meta, spec)
            if (policy.n_zones, policy.num_ahus) != (85, 9):
                raise ValueError(f"Expected 85 zones and 9 AHUs, found {policy.n_zones}/{policy.num_ahus}")
            obs, _ = env.reset()
            policy_ms, step_ms = [], []
            wall_start = time.perf_counter()
            captured_occ_obs = []
            for i in range(600):
                begin = time.perf_counter_ns()
                action = policy.get_action(obs)
                policy_ms.append((time.perf_counter_ns()-begin)/1e6)
                if name == candidates.V6FastCandidate.name and 72 <= i < 200:
                    captured_occ_obs.append(obs.copy())
                check_action(action, spec)
                begin = time.perf_counter_ns()
                obs, reward, done, truncated, _ = env.step(ev.validate_action(action, spec))
                step_ms.append((time.perf_counter_ns()-begin)/1e6)
                if not np.isfinite(reward) or not np.isfinite(obs).all() or done or truncated:
                    raise ValueError(f"Invalid 85-zone step {name}/{i}")
            wall = time.perf_counter()-wall_start
            measured = policy_ms[24:]
            measured_step = step_ms[24:]
            entry = dict(get_action=_action_stats(measured),
                         env_step=_action_stats(measured_step),
                         measured_steps=len(measured), warmup_steps=24,
                         episode_wall_seconds=float(wall),
                         combined_measured_seconds=float(sum(measured_step)/1000+
                                                          sum(measured)/1000))
            if captured_occ_obs:
                import cProfile, io, pstats
                p_prof = candidates.VARIANTS[name](meta, spec)
                prof = cProfile.Profile()
                prof.enable()
                for o in captured_occ_obs:
                    p_prof.get_action(o)
                prof.disable()
                buf = io.StringIO()
                pstats.Stats(prof, stream=buf).sort_stats("tottime").print_stats(20)
                entry["cprofile_tottime_top20"] = buf.getvalue()
            result[name] = entry
    return dict(variants=result, zones=85, ahus=9, building="building_train_2/denver_8",
                weather="denver_8", warmup=24, measured=576, total_steps=600,
                start_weekday="Friday 00:00", days_spanned=2.0833333333333335)


def run(mode, output):
    prepare_threads(mode)
    # NumPy is deliberately initialized before V6FastCandidate in preimport mode.
    import numpy as np
    before = thread_info()
    from experiments import v6_fast_candidates as candidates
    ensure_colab()
    after = thread_info()
    if not after or any(p["num_threads"] != 1 for p in after):
        raise RuntimeError(f"The policy import did not cap BLAS pools: {after}")
    diff = neural_difference(candidates)
    if diff >= 1e-6:
        raise ValueError(f"Neural runtime difference {diff} exceeds 1e-6")
    receipt = dict(runtime="Google Colab CPU", mode=mode, numpy=np.__version__, python=sys.version,
                   blas_before=before, blas_after=after, neural_predict_max_abs_diff=diff,
                   v6_original_policy_sha256=__import__("hashlib").sha256(
                       (ROOT/"experiments/v6_orig_snapshot.py").read_bytes()).hexdigest(),
                   weights_sha256=__import__("hashlib").sha256(
                       (ROOT/"results/v6_gpu_train/v6_weights.json").read_bytes()).hexdigest())
    receipt["timing_40"] = timing_40(candidates)
    receipt["timing_85"] = timing_85(candidates)
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n")
    print(json.dumps(receipt, indent=2, sort_keys=True), flush=True)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit("usage: v6_fast_benchmark.py {single|preimport} output.json")
    run(sys.argv[1], sys.argv[2])
