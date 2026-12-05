"""Colab-only freeze, smoke and single-thread timing gates for Task 012."""
from __future__ import annotations

import base64
from collections import deque
from datetime import datetime, timedelta
import hashlib
import json
import os
from pathlib import Path
import random
import re
import shutil
import sys
import tempfile
import zlib

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
for var in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS', 'NUMBA_NUM_THREADS'):
    os.environ[var] = '1'

import numpy as np
from experiments import diag_v3_worker as diag
from experiments import v6_latency as timing
from experiments.v6_phys_candidates import V6_D3_PhysShadow_k4 as Winner, FILE_SHA, PAYLOAD_SHA, WEIGHTS
from policies import energy_balanced_v6 as standalone
from policies.energy_balanced_v5 import NeuralHybridMpcPolicy


def identical(a, b, field):
    """Compare complete typed values, including both signed zero and dictionary keys."""
    if isinstance(a, dict):
        if a.keys() != b.keys():
            raise AssertionError(field + ' keys')
        for key in a:
            identical(a[key], b[key], f'{field}.{key}')
    elif isinstance(a, (deque, tuple, list)):
        if len(a) != len(b):
            raise AssertionError(field + ' length')
        for i, (x, y) in enumerate(zip(a, b)):
            identical(x, y, f'{field}[{i}]')
    elif a is None or isinstance(a, str):
        if a != b:
            raise AssertionError(field)
    else:
        x, y = np.asarray(a), np.asarray(b)
        if (x.shape != y.shape or x.dtype != y.dtype or not np.isfinite(x).all()
                or x.tobytes() != y.tobytes()):
            raise AssertionError(f'{field}: {x.shape} vs {y.shape}, {x.dtype} vs {y.dtype}, '
                                 f'max difference {np.max(np.abs(x.astype(float) - y.astype(float)))}')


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
                tamper_tests_passed=2, weather_params=sum(v.size for k,v in runtime.w.items() if k.startswith('weather.')),
                ensemble_params=sum(v.size for k,v in runtime.w.items() if k.startswith('zone_ens.')))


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
        ref = Winner(meta, spec) if paired else None
        obs, _ = env.reset()
        occupied = 0
        for i in range(steps):
            tick = round(policy._hour(obs) * 12)
            if tick != hour * 12 + i or not np.isfinite(obs).all():
                raise AssertionError(f'Observation clock or finiteness at {i}: tick {tick}')
            action = policy.get_action(obs)
            timing.check_action(action, spec)
            if ref is not None:
                identical(action, ref.get_action(obs), f'action/{i}')
                identical(policy.history, ref.history, f'history/{i}')
                identical(policy.experiment_diagnostics(), ref.experiment_diagnostics(), f'diagnostics/{i}')
                for field in ('neural_prefit', 'prefit_std', 'prefit_err', 'off_prediction', 'off_std',
                              'forecast', 'ref_drift', 'arx_drift', '_base_band_low', '_base_band_high'):
                    identical(getattr(policy, field), getattr(ref, field), f'{field}/{i}')
            occupied += int(tick >= 72 and policy.plan_mode)
            obs, reward, done, truncated, _ = env.step(ev.validate_action(action, spec))
            if not np.isfinite(reward) or not np.isfinite(obs).all() or done or truncated:
                raise ValueError(f'Invalid step {i}')
        if occupied != 12:
            raise ValueError(f'Expected 12 occupied decisions, observed {occupied}')
        return dict(steps=steps, start_hour=hour, last_tick=tick, occupied_steps=occupied,
                    finite_reward_steps=steps, bounded_action_steps=steps,
                    **(dict(max_abs_difference=0.0, byte_identical=True) if paired else {}))


def latency():
    from threadpoolctl import threadpool_info, threadpool_limits
    timing.VARIANTS = {'V5_Ref': NeuralHybridMpcPolicy, Winner.name: Winner, standalone.Policy.name: standalone.Policy}
    with threadpool_limits(limits=1):
        pools = [p for p in threadpool_info() if p['user_api'] == 'blas']
        if not pools or any(p['num_threads'] != 1 for p in pools):
            raise ValueError('Expected one BLAS thread')
        traces = timing.capture()
        frozen, reference = traces[standalone.Policy.name], traces[Winner.name]
        if frozen[3] != reference[3] or len(frozen[2]) != 312 or len(reference[2]) != 312:
            raise AssertionError('Timing trace mismatch')
        for i, ((a, digest_a, _), (b, digest_b, _)) in enumerate(zip(frozen[2], reference[2])):
            identical(a, b, f'timing observation/{i}')
            if digest_a != digest_b:
                raise AssertionError(f'Timing action mismatch at {i}')
        variants = timing.measure(traces)
    return dict(variants=variants, zones=40, seed=900, weather='denver_2', blas_threads=1,
                warmup=24, measured=288, passes=3, paired_capture_steps=312, replay_actions=3*312*3,
                byte_identical=True, pools=pools)


def main(path):
    if ROOT != Path('/content/work') or sys.platform != 'linux':
        raise RuntimeError('Requires Google Colab')
    import google.colab
    diag.remote_setup()
    receipt = dict(runtime='Google Colab CPU', numpy=np.__version__, python=sys.version,
                   policy_sha256=diag.digest(Path(standalone.__file__)), weights=weights())
    receipt['equivalence'] = fairbanks(3, 48, True)
    receipt['smoke'] = fairbanks(5, 24, False)
    receipt['latency'] = latency()
    diag.write_json(path, receipt)


if __name__ == '__main__':
    main(Path(sys.argv[1]).resolve())
