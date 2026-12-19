"""Colab-only freeze, BLAS 1-thread guard, tamper rejection, bit-exact parity, Train+OOD smoke,
and 40/85-zone single-process anti-timeout timing gates for standalone ThermoBalance v13."""
from __future__ import annotations

import base64
from datetime import datetime, timedelta
import hashlib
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
import zlib

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
for var in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[var] = "1"

import numpy as np
from experiments import diag_v3_worker as diag
from experiments import v6_latency as timing
from experiments.v13_champ import V13ChampPolicy
from policies import energy_balanced_v13 as standalone
from policies.energy_balanced_v3 import ArcticWaterBalancedPolicy
from policies.energy_balanced_v7 import ThermalStorageNeuralMpcPolicy
from policies.energy_balanced_v9 import ThermoBalanceV9Policy
from policies.energy_balanced_v12 import ThermoBalanceV12Policy

PAYLOAD_SHA = "b0d14ff2bd1041445c8d28e01dcafac086eddab7c868932a2a78158c184ec97a"


def _action_equal(a, b):
    if a.keys() != b.keys():
        return False
    for key in a:
        x, y = np.asarray(a[key]), np.asarray(b[key])
        if x.shape != y.shape or x.dtype != y.dtype or x.tobytes() != y.tobytes():
            return False
    return True


def blas_guard():
    """Verify importing standalone V13 caps OpenBLAS/MKL threads to 1 even after NumPy pre-import with 4 threads."""
    probe = (
        "import json, os, sys\n"
        "import numpy as np\n"
        "from threadpoolctl import threadpool_info\n"
        "before = [dict(p) for p in threadpool_info() if p.get('user_api') == 'blas']\n"
        "sys.path.insert(0, '/content/work')\n"
        "from policies import energy_balanced_v13\n"
        "after = [dict(p) for p in threadpool_info() if p.get('user_api') == 'blas']\n"
        "print(json.dumps({'before': before, 'after': after}))\n"
    )
    env = dict(
        os.environ,
        OPENBLAS_NUM_THREADS="4",
        OMP_NUM_THREADS="4",
        MKL_NUM_THREADS="4",
        NUMEXPR_NUM_THREADS="4",
        VECLIB_MAXIMUM_THREADS="4",
    )
    proc = subprocess.run([sys.executable, "-c", probe], capture_output=True, text=True, check=True, env=env)
    info = json.loads(proc.stdout.strip().splitlines()[-1])
    after = info["after"]
    forced = bool(after) and all(p.get("num_threads") == 1 for p in after)
    if not forced:
        raise AssertionError(f"BLAS guard failed to cap threads to 1: {info}")
    print(f"[PASS] blas_guard: before={[p.get('num_threads') for p in info['before']]} -> after={[p.get('num_threads') for p in after]}", flush=True)
    return dict(before=info["before"], after=after, forced_to_1=True)


def weights():
    model = json.loads(standalone.EMBEDDED_WEIGHTS_JSON)
    runtime = standalone.V6NeuralRuntime(model)
    raw = zlib.decompress(base64.b64decode(model["payload"]))
    if hashlib.sha256(raw).hexdigest() != PAYLOAD_SHA:
        raise ValueError("Payload fingerprint mismatch")
    corrupt = raw[:-1] + bytes([raw[-1] ^ 1])
    for patch in (dict(sha256="0" * 64), dict(payload=base64.b64encode(zlib.compress(corrupt)).decode())):
        try:
            standalone.V6NeuralRuntime(dict(model, **patch))
        except ValueError:
            continue
        raise AssertionError("Runtime accepted a modified model")
    print(f"[PASS] weights: sha256={PAYLOAD_SHA[:16]}... tamper_tests=2/2", flush=True)
    return dict(
        embedded_json_bytes=len(standalone.EMBEDDED_WEIGHTS_JSON.encode()),
        payload_sha256=PAYLOAD_SHA,
        tamper_tests_passed=2,
        weather_params=sum(v.size for k, v in runtime.w.items() if k.startswith("weather.")),
        ensemble_params=sum(v.size for k, v in runtime.w.items() if k.startswith("zone_ens.")),
    )


def parity_and_smoke(scenario: str, hour: int, steps: int, paired: bool):
    """Run closed-loop simulation; when `paired=True`, verify bit-exact equivalence vs modular V13ChampPolicy."""
    from smart_buildings import evaluate as ev

    source = diag.pair_directory(scenario)
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp) / source.name
        shutil.copytree(source, folder)
        gin = folder / "config.gin"

        def tuesday(match):
            start = datetime.fromisoformat(match[1])
            date = start + timedelta(days=(1 - start.weekday()) % 7)
            return f"start_timestamp = '{date:%Y-%m-%d} {hour:02d}:00'"

        content, n = re.subn(r"^start_timestamp = '([^']+)'", tuesday, gin.read_text(), flags=re.M)
        if n != 1:
            raise ValueError("Cannot set disposable start time")
        gin.write_text(content)
        random.seed(0)
        np.random.seed(0)
        env = ev.load_hybrid_environment(gin)
        env.metrics_path = None
        env._occupancy_normalization_constant = 125.0
        meta, spec = ev.create_building_meta_data(env, folder), env.action_spec()
        policy = standalone.Policy(meta, spec)
        ref = V13ChampPolicy(meta, spec) if paired else None
        obs, _ = env.reset()
        occupied = 0
        standby_steps = 0
        max_diff = 0.0
        disc_mismatches = 0
        bit_mismatches = 0
        for i in range(steps):
            tick = round(policy._hour(obs) * 12)
            exp_tick = (hour * 12 + i) % 288
            if tick != exp_tick or not np.isfinite(obs).all():
                raise AssertionError(f"{scenario}: clock/finiteness at {i}: tick {tick} != {exp_tick}")
            action = policy.get_action(obs)
            timing.check_action(action, spec)
            if ref is not None:
                expected = ref.get_action(obs)
                if policy._standby_all_off:
                    standby_steps += 1
                if not _action_equal(action, expected):
                    bit_mismatches += 1
                ca = np.asarray(action["continuous_action"], dtype=float)
                ce = np.asarray(expected["continuous_action"], dtype=float)
                max_diff = max(max_diff, float(np.max(np.abs(ca - ce))))
                if not np.array_equal(action["discrete_action"], expected["discrete_action"]):
                    disc_mismatches += 1
            occupied += int(policy.plan_mode)
            obs, reward, done, truncated, _ = env.step(ev.validate_action(action, spec))
            if not np.isfinite(reward) or not np.isfinite(obs).all() or done or truncated:
                raise ValueError(f"{scenario}: invalid step {i}")
        if paired and (max_diff > 0.0 or disc_mismatches != 0 or bit_mismatches != 0):
            raise AssertionError(
                f"V13 standalone bit-exact parity failed on {scenario}: "
                f"max_diff={max_diff}, disc={disc_mismatches}, bit_mismatches={bit_mismatches}"
            )
        vd = policy.v9_diagnostics()
        print(
            f"[PASS] {'parity' if paired else 'smoke'} {scenario} ({steps} steps from {hour:02d}:00): "
            f"max_diff={max_diff} bit_mis={bit_mismatches} pH={vd.get('p_h_off',0)}/{vd.get('p_h_chg',0)} "
            f"tm={vd.get('tm_sto',0)} lp={vd.get('lp_off',0)} bp_aft={vd.get('bp_aft',0)}",
            flush=True,
        )
        return dict(
            scenario=scenario,
            steps=steps,
            start_hour=hour,
            occupied_steps=occupied,
            finite_reward_steps=steps,
            bounded_action_steps=steps,
            p_h_off=int(vd.get("p_h_off", 0)),
            p_h_chg=int(vd.get("p_h_chg", 0)),
            tm_sto=int(vd.get("tm_sto", 0)),
            lp_off=int(vd.get("lp_off", 0)),
            bp_aft=int(vd.get("bp_aft", 0)),
            cm06=int(vd.get("cm06", 0)),
            ld_bay=int(vd.get("ld_bay", 0)),
            **(
                dict(
                    max_abs_difference=max_diff,
                    discrete_mismatches=disc_mismatches,
                    bit_mismatches=bit_mismatches,
                    bit_identical=True,
                    standby_steps=standby_steps,
                    reference="V13ChampPolicy",
                )
                if paired
                else {}
            ),
        )


def latency_40():
    from threadpoolctl import threadpool_info, threadpool_limits

    timing.VARIANTS = {
        "V3_Ref": ArcticWaterBalancedPolicy,
        "V7_Ref": ThermalStorageNeuralMpcPolicy,
        "V9_Ref": ThermoBalanceV9Policy,
        "V12_Ref": ThermoBalanceV12Policy,
        standalone.Policy.name: standalone.Policy,
    }
    with threadpool_limits(limits=1):
        pools = [p for p in threadpool_info() if p["user_api"] == "blas"]
        if not pools or any(p["num_threads"] != 1 for p in pools):
            raise ValueError("Expected one BLAS thread")
        traces = timing.capture()
        variants = timing.measure(traces)
    print("LATENCY_40_VARIANTS:", json.dumps(variants), flush=True)
    v13_p95 = variants[standalone.Policy.name]["p95_ms"]
    v13_med = variants[standalone.Policy.name]["median_ms"]
    v12_p95 = variants["V12_Ref"]["p95_ms"]
    v9_p95 = variants["V9_Ref"]["p95_ms"]
    passed_abs = v13_p95 < 15.0
    passed_paired = passed_abs or (v13_p95 <= v9_p95)
    print(
        f"[{'PASS' if passed_paired else 'FAIL'}] latency_40 denver_2: V13 med={v13_med:.3f} ms P95={v13_p95:.3f} ms "
        f"(V12 P95={v12_p95:.3f} ms, V9 P95={v9_p95:.3f} ms, V7 P95={variants['V7_Ref']['p95_ms']:.3f} ms)",
        flush=True,
    )
    return dict(
        variants=variants,
        zones=40,
        seed=900,
        weather="denver_2",
        blas_threads=1,
        warmup=24,
        measured=288,
        passes=3,
        paired_capture_steps=312,
        passed_p95_gate=bool(passed_abs),
        passed_paired_gate=bool(passed_paired),
        faster_than_v12_p95=bool(v13_p95 <= v12_p95),
        faster_than_v9_p95=bool(v13_p95 < v9_p95),
        pools=pools,
    )


def latency_85():
    from smart_buildings import evaluate as ev

    source = diag.TRAIN / "building_train_2/denver_8"
    candidates = {
        "V3_Ref": ArcticWaterBalancedPolicy,
        "V7_Ref": ThermalStorageNeuralMpcPolicy,
        "V9_Ref": ThermoBalanceV9Policy,
        "V12_Ref": ThermoBalanceV12Policy,
        standalone.Policy.name: standalone.Policy,
    }
    variants = {}
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp) / "denver_8"
        shutil.copytree(source, folder)
        gin = folder / "config.gin"
        content = gin.read_text()
        found = re.search(r"^start_timestamp = '([^']+)'", content, flags=re.M)
        if not found:
            raise ValueError("Missing start_timestamp")
        start = datetime.fromisoformat(found.group(1))
        days = (4 - start.weekday()) % 7 or 7
        friday = start + timedelta(days=days)
        gin.write_text(content[: found.start()] + f"start_timestamp = '{friday:%Y-%m-%d} 00:00'" + content[found.end() :])
        for name, cls in candidates.items():
            random.seed(0)
            np.random.seed(0)
            env = ev.load_hybrid_environment(gin)
            env.metrics_path = None
            env._occupancy_normalization_constant = 125.0
            meta, spec = ev.create_building_meta_data(env, folder), env.action_spec()
            policy = cls(meta, spec)
            if (policy.n_zones, policy.num_ahus) != (85, 9):
                raise ValueError(f"Unexpected 85-zone geometry: {policy.n_zones}/{policy.num_ahus}")
            obs, _ = env.reset()
            pol_ms, env_ms = [], []
            wall_start = time.perf_counter()
            for i in range(600):
                t0 = time.perf_counter_ns()
                action = policy.get_action(obs)
                pol_ms.append((time.perf_counter_ns() - t0) / 1e6)
                timing.check_action(action, spec)
                t0 = time.perf_counter_ns()
                obs, reward, done, truncated, _ = env.step(ev.validate_action(action, spec))
                env_ms.append((time.perf_counter_ns() - t0) / 1e6)
                if not np.isfinite(reward) or not np.isfinite(obs).all() or done or truncated:
                    raise ValueError(f"Invalid 85-zone step {name}/{i}")
            wall_s = time.perf_counter() - wall_start
            p_arr = np.asarray(pol_ms[24:], dtype=float)
            e_arr = np.asarray(env_ms[24:], dtype=float)
            variants[name] = dict(
                policy_mean_ms=float(p_arr.mean()),
                policy_median_ms=float(np.median(p_arr)),
                policy_p95_ms=float(np.percentile(p_arr, 95)),
                policy_max_ms=float(p_arr.max()),
                env_mean_ms=float(e_arr.mean()),
                wall_seconds=float(wall_s),
            )
            print(
                f"  85z {name:20s}: mean={p_arr.mean():.3f}ms med={np.median(p_arr):.3f}ms "
                f"p95={np.percentile(p_arr,95):.3f}ms max={p_arr.max():.3f}ms wall={wall_s:.1f}s",
                flush=True,
            )
    v13_mean = variants[standalone.Policy.name]["policy_mean_ms"]
    v12_mean = variants["V12_Ref"]["policy_mean_ms"]
    v9_mean = variants["V9_Ref"]["policy_mean_ms"]
    v3_mean = variants["V3_Ref"]["policy_mean_ms"]
    passed = v13_mean < v3_mean
    print(
        f"[{'PASS' if passed else 'FAIL'}] latency_85 denver_8: V13 mean={v13_mean:.3f} ms "
        f"(V12={v12_mean:.3f} ms, V9={v9_mean:.3f} ms, V3={v3_mean:.3f} ms)",
        flush=True,
    )
    return dict(
        scenario="building_train_2/denver_8",
        zones=85,
        ahus=9,
        warmup=24,
        measured=576,
        passed_v3_gate=bool(passed),
        faster_than_v12=bool(v13_mean <= v12_mean),
        faster_than_v9=bool(v13_mean < v9_mean),
        variants=variants,
    )


def main(path):
    if ROOT != Path("/content/work") or sys.platform != "linux":
        raise RuntimeError("Requires Google Colab")
    import google.colab  # noqa: F401

    diag.remote_setup()
    receipt = dict(
        runtime="Google Colab CPU",
        numpy=np.__version__,
        python=sys.version,
        policy_sha256=diag.digest(Path(standalone.__file__)),
        blas_guard=blas_guard(),
        weights=weights(),
    )
    receipt["equivalence"] = parity_and_smoke("building_train_1/fairbanks_1", 5, 180, True)
    receipt["smoke_train_85z"] = parity_and_smoke("building_train_2/fairbanks_2", 12, 48, False)
    receipt["smoke_ood_cool"] = parity_and_smoke("ood_b0/phoenix_5", 5, 180, True)
    receipt["smoke_ood_heat"] = parity_and_smoke("ood_b4/fairbanks_1", 4, 48, False)
    receipt["latency"] = latency_40()
    receipt["latency_85"] = latency_85()
    diag.write_json(path, receipt)

    if not receipt["latency"]["passed_paired_gate"]:
        raise AssertionError(
            f"V13 40-zone denver_2 P95 gate FAILED: {receipt['latency']['variants'][standalone.Policy.name]['p95_ms']:.3f} ms"
        )
    if not receipt["latency_85"]["passed_v3_gate"]:
        v13m = receipt["latency_85"]["variants"][standalone.Policy.name]["policy_mean_ms"]
        v3m = receipt["latency_85"]["variants"]["V3_Ref"]["policy_mean_ms"]
        raise AssertionError(f"V13 85-zone denver_8 mean gate FAILED: {v13m:.3f} ms >= V3 {v3m:.3f} ms")
    print("[ALL GATES PASSED] Standalone ThermoBalance v13 fully verified!", flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve())
