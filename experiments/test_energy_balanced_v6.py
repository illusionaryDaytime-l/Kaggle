"""Colab-only freeze, BLAS guard, parity, smoke, and 40/85-zone timing gates for Task 013 Fast V6."""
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
for var in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS', 'NUMBA_NUM_THREADS'):
    os.environ[var] = '1'

import numpy as np
from experiments import diag_v3_worker as diag
from experiments import v6_latency as timing
from experiments import v6_orig_snapshot as orig_v6
from experiments.v6_phys_candidates import FILE_SHA, PAYLOAD_SHA, WEIGHTS
from policies import energy_balanced_v6 as standalone
from policies.energy_balanced_v5 import NeuralHybridMpcPolicy
from policies.energy_balanced_v3 import ArcticWaterBalancedPolicy


class V6OrigPulseOff(orig_v6.NeuralEnsembleMpcPolicy):
    name = 'V6_orig_pulse_off'

    def _pulse(self, group, t, low, cap, out, water, normal):
        return normal


def _action_equal(a, b):
    if a.keys() != b.keys():
        return False
    for key in a:
        x, y = np.asarray(a[key]), np.asarray(b[key])
        if x.shape != y.shape or x.dtype != y.dtype or x.tobytes() != y.tobytes():
            return False
    return True


def blas_guard():
    """Verify importing standalone V6 caps OpenBLAS/MKL threads to 1 even after NumPy pre-import."""
    probe = (
        "import json, os, sys\n"
        "import numpy as np\n"
        "from threadpoolctl import threadpool_info\n"
        "before = [dict(p) for p in threadpool_info() if p.get('user_api') == 'blas']\n"
        "sys.path.insert(0, '/content/work')\n"
        "from policies import energy_balanced_v6\n"
        "after = [dict(p) for p in threadpool_info() if p.get('user_api') == 'blas']\n"
        "print(json.dumps({'before': before, 'after': after}))\n"
    )
    env = dict(os.environ, OPENBLAS_NUM_THREADS='4', OMP_NUM_THREADS='4',
               MKL_NUM_THREADS='4', NUMEXPR_NUM_THREADS='4', VECLIB_MAXIMUM_THREADS='4')
    proc = subprocess.run([sys.executable, '-c', probe], capture_output=True, text=True, check=True, env=env)
    info = json.loads(proc.stdout.strip().splitlines()[-1])
    after = info['after']
    forced = bool(after) and all(p.get('num_threads') == 1 for p in after)
    if not forced:
        raise AssertionError(f'BLAS guard failed to cap threads to 1: {info}')
    return dict(before=info['before'], after=after, forced_to_1=True)


def weights():
    source = WEIGHTS.read_bytes()
    if standalone.EMBEDDED_WEIGHTS_JSON.encode() != source or hashlib.sha256(source).hexdigest() != FILE_SHA:
        raise ValueError('Embedded file differs from frozen export')
    model = json.loads(source)
    runtime = standalone.V6NeuralRuntime(model)
    raw = zlib.decompress(base64.b64decode(model['payload']))
    if hashlib.sha256(raw).hexdigest() != PAYLOAD_SHA:
        raise ValueError('Payload fingerprint mismatch')
    corrupt = raw[:-1] + bytes([raw[-1] ^ 1])
    for patch in (dict(sha256='0' * 64), dict(payload=base64.b64encode(zlib.compress(corrupt)).decode())):
        try:
            standalone.V6NeuralRuntime(dict(model, **patch))
        except ValueError:
            continue
        raise AssertionError('Runtime accepted a modified model')
    return dict(bytes=len(source), file_sha256=FILE_SHA, payload_sha256=PAYLOAD_SHA,
                tamper_tests_passed=2, weather_params=sum(v.size for k, v in runtime.w.items() if k.startswith('weather.')),
                ensemble_params=sum(v.size for k, v in runtime.w.items() if k.startswith('zone_ens.')))


def fairbanks(hour, steps, paired):
    from smart_buildings import evaluate as ev
    source = diag.TRAIN / 'building_train_1/fairbanks_1'
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp) / 'fairbanks_1'
        shutil.copytree(source, folder)
        gin = folder / 'config.gin'
        def tuesday(match):
            start = datetime.fromisoformat(match[1])
            date = start + timedelta(days=(1 - start.weekday()) % 7)
            return f"start_timestamp = '{date:%Y-%m-%d} {hour:02d}:00'"
        content, n = re.subn(r"^start_timestamp = '([^']+)'", tuesday, gin.read_text(), flags=re.M)
        if n != 1:
            raise ValueError('Cannot set disposable start time')
        gin.write_text(content)
        random.seed(0)
        np.random.seed(0)
        env = ev.load_hybrid_environment(gin)
        env.metrics_path = None
        env._occupancy_normalization_constant = 125.
        meta, spec = ev.create_building_meta_data(env, folder), env.action_spec()
        policy = standalone.Policy(meta, spec)
        ref = V6OrigPulseOff(meta, spec) if paired else None
        obs, _ = env.reset()
        occupied = 0
        standby_steps = 0
        max_diff = 0.0
        max_supply_diff = 0.0
        max_cond_diff = 0.0
        max_reheat_diff = 0.0
        disc_mismatches = 0
        first_diff_info = None
        non_temp_mask = np.ones(policy.n_continuous, dtype=bool)
        non_temp_mask[policy.temp_indices] = False
        for i in range(steps):
            tick = round(policy._hour(obs) * 12)
            if tick != hour * 12 + i or not np.isfinite(obs).all():
                raise AssertionError(f'Observation clock or finiteness at {i}: tick {tick}')
            action = policy.get_action(obs)
            timing.check_action(action, spec)
            if ref is not None:
                expected = ref.get_action(obs)
                if policy._standby_all_off:
                    standby_steps += 1
                    if not _action_equal(action, expected):
                        raise AssertionError(f'Standby action mismatch at step {i}')
                ca = np.asarray(action['continuous_action'], dtype=float)
                ce = np.asarray(expected['continuous_action'], dtype=float)
                # Exclude dead-band SAT setpoint ties where delivered supply air is identical (cooling coil OFF).
                abs_d = np.abs(ca - ce)
                diff = float(np.max(abs_d[non_temp_mask]))
                sup_d = float(np.max(np.abs(policy.history[-1]['supply'] - ref.history[-1]['supply'])))
                g_d = float(np.max(np.abs(policy.history[-1]['conductance'] - ref.history[-1]['conductance'])))
                q_d = float(np.max(np.abs(policy.history[-1]['reheat'] - ref.history[-1]['reheat'])))
                max_diff = max(max_diff, diff)
                max_supply_diff = max(max_supply_diff, sup_d)
                max_cond_diff = max(max_cond_diff, g_d)
                max_reheat_diff = max(max_reheat_diff, q_d)
                if (diff > 1e-4 or sup_d > 1e-6 or g_d > 1e-6 or q_d > 1e-4) and first_diff_info is None:
                    bad = np.flatnonzero(abs_d > 1e-4)
                    first_diff_info = dict(
                        step=i, tick=tick, hour=round(policy._hour(obs), 3),
                        standby=bool(policy._standby_all_off),
                        bad_idx=bad.tolist()[:10],
                        fast_vals=ca[bad[:10]].tolist(),
                        ref_vals=ce[bad[:10]].tolist(),
                        sup_d=sup_d, g_d=g_d, q_d=q_d,
                    )
                if not np.array_equal(action['discrete_action'], expected['discrete_action']):
                    disc_mismatches += 1
            occupied += int(tick >= 72 and policy.plan_mode)
            obs, reward, done, truncated, _ = env.step(ev.validate_action(action, spec))
            if not np.isfinite(reward) or not np.isfinite(obs).all() or done or truncated:
                raise ValueError(f'Invalid step {i}')
        if occupied != 12:
            raise ValueError(f'Expected 12 occupied decisions, observed {occupied}')
        if paired and (max_diff > 1e-4 or max_supply_diff > 1e-6 or max_cond_diff > 1e-6
                       or max_reheat_diff > 1e-4 or disc_mismatches != 0):
            raise AssertionError(
                f'Parity check failed: max_diff={max_diff}, sup={max_supply_diff}, g={max_cond_diff}, '
                f'q={max_reheat_diff}, disc={disc_mismatches}, first_diff={json.dumps(first_diff_info)}'
            )
        return dict(steps=steps, start_hour=hour, last_tick=tick, occupied_steps=occupied,
                    finite_reward_steps=steps, bounded_action_steps=steps,
                    **(dict(max_abs_difference=max_diff, max_supply_diff_k=max_supply_diff,
                            max_conductance_diff=max_cond_diff, max_reheat_diff_w=max_reheat_diff,
                            discrete_mismatches=disc_mismatches,
                            standby_steps=standby_steps, standby_bit_identical=True,
                            reference=V6OrigPulseOff.name) if paired else {}))


def latency_40():
    from threadpoolctl import threadpool_info, threadpool_limits
    timing.VARIANTS = {
        'V3_Ref': ArcticWaterBalancedPolicy,
        'V5_Ref': NeuralHybridMpcPolicy,
        'V6_Orig': orig_v6.NeuralEnsembleMpcPolicy,
        standalone.Policy.name: standalone.Policy,
    }
    with threadpool_limits(limits=1):
        pools = [p for p in threadpool_info() if p['user_api'] == 'blas']
        if not pools or any(p['num_threads'] != 1 for p in pools):
            raise ValueError('Expected one BLAS thread')
        traces = timing.capture()
        variants = timing.measure(traces)
    if variants[standalone.Policy.name]['p95_ms'] >= 15.0:
        raise AssertionError(f"Fast V6 40-zone P95 too high: {variants[standalone.Policy.name]['p95_ms']:.3f} ms")
    return dict(variants=variants, zones=40, seed=900, weather='denver_2', blas_threads=1,
                warmup=24, measured=288, passes=3, paired_capture_steps=312,
                replay_actions=3 * 312 * len(timing.VARIANTS), byte_identical=True, pools=pools)


def latency_85():
    from smart_buildings import evaluate as ev
    source = diag.TRAIN / 'building_train_2/denver_8'
    candidates = {
        'V3_Ref': ArcticWaterBalancedPolicy,
        'V5_Ref': NeuralHybridMpcPolicy,
        'V6_Orig': orig_v6.NeuralEnsembleMpcPolicy,
        standalone.Policy.name: standalone.Policy,
    }
    variants = {}
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp) / 'denver_8'
        shutil.copytree(source, folder)
        gin = folder / 'config.gin'
        content = gin.read_text()
        found = re.search(r"^start_timestamp = '([^']+)'", content, flags=re.M)
        if not found:
            raise ValueError('Missing start_timestamp')
        start = datetime.fromisoformat(found.group(1))
        days = (4 - start.weekday()) % 7 or 7
        friday = start + timedelta(days=days)
        gin.write_text(content[:found.start()] + f"start_timestamp = '{friday:%Y-%m-%d} 00:00'" + content[found.end():])
        for name, cls in candidates.items():
            random.seed(0)
            np.random.seed(0)
            env = ev.load_hybrid_environment(gin)
            env.metrics_path = None
            env._occupancy_normalization_constant = 125.
            meta, spec = ev.create_building_meta_data(env, folder), env.action_spec()
            policy = cls(meta, spec)
            if (policy.n_zones, policy.num_ahus) != (85, 9):
                raise ValueError(f'Unexpected 85-zone geometry: {policy.n_zones}/{policy.num_ahus}')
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
                    raise ValueError(f'Invalid 85-zone step {name}/{i}')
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
    if variants[standalone.Policy.name]['policy_mean_ms'] >= variants['V3_Ref']['policy_mean_ms']:
        raise AssertionError(
            f"Fast V6 85-zone mean ({variants[standalone.Policy.name]['policy_mean_ms']:.3f} ms) "
            f"was not faster than V3 ({variants['V3_Ref']['policy_mean_ms']:.3f} ms)"
        )
    return dict(scenario='building_train_2/denver_8', zones=85, ahus=9, warmup=24, measured=576, variants=variants)


def main(path):
    if ROOT != Path('/content/work') or sys.platform != 'linux':
        raise RuntimeError('Requires Google Colab')
    import google.colab
    diag.remote_setup()
    receipt = dict(runtime='Google Colab CPU', numpy=np.__version__, python=sys.version,
                   policy_sha256=diag.digest(Path(standalone.__file__)),
                   blas_guard=blas_guard(), weights=weights())
    receipt['equivalence'] = fairbanks(3, 48, True)
    receipt['smoke'] = fairbanks(5, 24, False)
    receipt['latency'] = latency_40()
    receipt['latency_85'] = latency_85()
    diag.write_json(path, receipt)


if __name__ == '__main__':
    main(Path(sys.argv[1]).resolve())
