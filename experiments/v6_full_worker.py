"""Single-rollout measurements for the 30-day V6 verification on Colab CPUs."""
from __future__ import annotations

from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import math
import multiprocessing
import os
from pathlib import Path
import random
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
for variable in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMBA_NUM_THREADS'):
    os.environ[variable] = '1'

import numpy as np

from experiments import diag_v3_worker as diag
from policies.energy_balanced_v6 import NeuralEnsembleMpcPolicy, WEIGHTS_SHA256
from experiments.v5_full_worker import ForecastErrors, input_hashes

MODELS = ('ref', 'arx', 'dual_slab', 'neural')
WINDOWS = ('overall', 'morning_0500_0700', 'on_to_off')
POLICY = ROOT/'policies/energy_balanced_v6.py'
SPEC = ROOT/'results/v3_diagnostic/ood10_spec.json'
SCORES = ('total_score', 'comfort_score', 'energy_score', 'carbon_score')


def sources():
    files = (
        'policies/energy_balanced_v6.py', 'experiments/v6_full_worker.py', 'experiments/test_energy_balanced_v6.py',
        'experiments/diag_v3_worker.py', 'experiments/v5_full_worker.py', 'starter-kit/smart_buildings/training_set.yaml',
        'results/v3_diagnostic/ood10_spec.json', 'results/v6_gpu_train/v6_weights.json',
        'policies/energy_balanced_v5.py', 'policies/energy_balanced_v4.py', 'policies/energy_balanced_v3.py',
        'experiments/v6_phys_candidates.py', 'experiments/v6_candidates.py', 'experiments/v6_models.py',
        'experiments/v5_models.py', 'experiments/v6_latency.py', 'experiments/v6_dagger_worker.py',
        'experiments/v5_corpus_worker.py', 'experiments/run_v4_ablations_colab.py',
        'experiments/v4_ablation_candidates.py', 'experiments/run_v5_pipeline_colab.py', 'colab_tools/run_colab_eval.py',
        'experiments/v6_orig_snapshot.py', 'experiments/v6_fast_candidates.py',
        'experiments/v6_fast_benchmark.py',
    )
    return {name: diag.digest(ROOT/name) for name in files}


def require_colab():
    if ROOT != Path('/content/work') or sys.platform != 'linux':
        raise RuntimeError('Requires Google Colab')
    import google.colab
    diag.remote_setup()


SPEC_SHA = '8928831337cd69741402c92b01a396e3264e55e1266b2087e107376cbed1774b'


def audit(plan):
    require_colab()
    import yaml
    if sources() != plan['sha256'] or diag.digest(SPEC) != SPEC_SHA:
        raise ValueError('Frozen deployment or OOD specification mismatch')
    train = yaml.safe_load((diag.KIT/'smart_buildings/training_set.yaml').read_text())['scenarios']
    train_keys = {p['building']+'/'+p['weather'] for p in train}
    ood_keys = {p['building']+'/'+p['weather'] for p in json.loads(SPEC.read_text())['pairs']}
    expected = plan['inputs']
    if len(train_keys) != 30 or len(ood_keys) != 10 or set(expected) != train_keys | ood_keys:
        raise ValueError('Incomplete audit manifest')
    hashes = {}
    for key in sorted(expected):
        folder = diag.pair_directory(key) if key in ood_keys else diag.TRAIN/key
        hashes[key] = input_hashes(folder, diag.KIT)
        if hashes[key] != expected[key]:
            raise ValueError(f'{key}: VM input fingerprint mismatch')
    return dict(session=plan['session'], inputs=hashes, sha256=sources(), spec_sha256=SPEC_SHA)


def episode(key, folder, kit, steps=diag.STEPS):
    require_colab()
    from smart_buildings import evaluate as ev

    started = time.monotonic()
    random.seed(0)
    np.random.seed(0)
    env = ev.load_hybrid_environment(folder/'config.gin')
    env.metrics_path = None
    env._occupancy_normalization_constant = 125.
    spec = env.action_spec()
    meta = ev.create_building_meta_data(env, folder)
    policy = ev.initialize_policy(NeuralEnsembleMpcPolicy, meta, spec)
    obs, _ = env.reset()
    sim, fn = env.building.simulator, env.reward_function
    if (fn.productivity_weight, fn.energy_cost_weight, fn.carbon_emission_weight,
        fn._min_productivity_personhour_usd, fn._productivity_deviation_ref, sim.time_step_sec) != (.6,.2,.2,0.,5.,300):
        raise ValueError('Unexpected reward or simulation timestep')
    plant = diag.Plant(sim)
    comfort = diag.Comfort(sim.hvac.schedule.comfort_temp_window)
    forecasts = ForecastErrors(policy)
    sums = Counter()
    max_meter_error = max_reward_error = 0.
    for i in range(steps):
        ts = sim.current_timestamp
        local = sim.hvac.schedule._localize_or_convert_timezone(ts)
        minute = local.hour*60 + local.minute
        before = sim.building.get_zone_average_temps()
        outside = sim._weather_controller.get_current_temp(ts)
        forecasts.before_action(policy, obs)
        raw = policy.get_action(obs)
        if raw.keys() != spec.keys() or any(not bounds.contains(raw[k]) for k, bounds in spec.items()):
            raise ValueError(f'{key} step {i}: invalid action')
        forecasts.after_action(policy, minute)
        plant.start()
        # Differences of cumulative meters give an independent reconciliation of
        # the amounts actually added by Plant.record. It also checks each raw interval.
        prior = [plant.sums[m+'_reward_loss'] for m in diag.METERS]
        start_step = time.perf_counter()
        obs, reward, done, truncated, _ = env.step(ev.validate_action(raw, spec))
        sums['env_seconds'] += time.perf_counter()-start_step
        info, rr = env.get_reward_info_and_response()
        c = -.6*rr.normalized_productivity_regret
        energy, carbon = .2*rr.normalized_energy_cost, .2*rr.normalized_carbon_emission
        total = -float(reward)
        if not all(math.isfinite(x) and x >= 0. for x in (total, c, energy, carbon)):
            raise ValueError(f'{key} step {i}: invalid loss')
        max_reward_error = max(max_reward_error, abs(total-(c+energy+carbon)), abs(reward-rr.agent_reward_value))
        if max_reward_error >= 1e-6:
            raise ValueError(f'{key} step {i}: reward reconciliation {max_reward_error}')
        n_on = plant.record(fn, info, before, outside, energy+carbon)
        attributed = sum(plant.sums[m+'_reward_loss'] - p for m,p in zip(diag.METERS, prior))
        max_meter_error = max(max_meter_error, abs(attributed-energy-carbon))
        if max_meter_error >= 1e-6:
            raise ValueError(f'{key} step {i}: meter reconciliation {max_meter_error}')
        graded = sim.hvac.schedule._localize_or_convert_timezone(sim.current_timestamp)
        comfort.record(local, graded, sim.hvac.is_comfort_mode(sim.current_timestamp), info,
                       reward, c, energy+carbon, n_on, before)
        comfort.daily[local.date()][diag.bucket(minute)].update(energy_loss=energy, carbon_loss=carbon)
        sums.update(dict(zip(SCORES, (total, c, energy, carbon))))
        sums.update(occupancy=rr.total_occupancy,
                    zone_temp=np.mean([v.zone_air_temperature for v in plant.hvac.vavs.values()]))
        if (done or truncated) and i+1 != steps:
            raise ValueError(f'{key} terminated at {i+1}')
        if (i+1) % 1440 == 0:
            print(key, i+1, flush=True)
    meters, ctrl = plant.result(steps)
    details, buckets, _, _, holidays = comfort.result(steps)
    for b in buckets.values():
        b.update(energy_loss=0., carbon_loss=0.)
    for day, slots in comfort.daily.items():
        for slot, value in slots.items():
            b = buckets['weekend_or_holiday' if day.isoformat() in holidays else slot]
            for field in ('energy_loss', 'carbon_loss'):
                b[field] += value[field]
    observer = forecasts.result()
    overall = observer['overall']
    if overall['zone_samples'] != policy.arx_error_count:
        raise ValueError('ARX pre-fit sample count mismatch')
    diag.close(overall['arx_abs_k'], policy.arx_error_sum, 'ARX pre-fit replay')
    ctrl.update({m+'_mae_k': overall[m+'_mae_k'] for m in MODELS})
    ctrl['ahu_on_frac_all'] = ctrl['on_ahu_steps']/(steps*policy.num_ahus)
    scores = {k: sums[k]/steps for k in SCORES}
    elapsed = time.monotonic()-started
    diagnostics = policy.experiment_diagnostics()
    summary = dict(policy=policy.name, total_reward=-sums['total_score'], total_steps=steps,
                   avg_reward=-scores['total_score'], avg_zone_temp=sums['zone_temp']/steps,
                   avg_occupancy=sums['occupancy']/steps, productivity_weight=.6, energy_weight=.2, carbon_weight=.2,
                   total_normalized_productivity_regret=-sums['comfort_score']/.6,
                   total_normalized_energy_cost=sums['energy_score']/.2,
                   total_normalized_carbon_emission=sums['carbon_score']/.2,
                   seconds_per_step=sums['env_seconds']/steps, num_ahus=policy.num_ahus,
                   n_discrete_action=policy.n_discrete, n_continuous_action=policy.n_continuous,
                   num_zone_temp_features=policy.n_zones, wall_seconds=elapsed, experiment_diagnostics=diagnostics)
    return dict(scenario=key, steps=steps, finite_reward_steps=steps, score=scores, official=summary,
                comfort=details, subsystems=meters, control=ctrl, observer=observer, time_of_day=buckets,
                bounded_action_steps=steps, max_reward_error=max_reward_error, max_meter_error=max_meter_error,
                policy_diagnostics=diagnostics, weights_payload_sha256=WEIGHTS_SHA256,
                nonworking_dates=holidays, sha256=sources(), input_sha256=input_hashes(folder, kit))


def run_job(key, expected):
    require_colab()
    folder = (diag.OOD if key.startswith('ood_') else diag.TRAIN)/key
    if input_hashes(folder, diag.KIT) != expected:
        raise ValueError(f'{key}: input fingerprint mismatch')
    return episode(key, folder, diag.KIT)


def worker(plan_path):
    directory = plan_path.parent
    try:
        plan = json.loads(plan_path.read_text())
        require_colab()
        receipt = json.loads((directory/'audit.json').read_text())
        gate = json.loads((directory/'gate.json').read_text())
        if (receipt['inputs'] != plan['inputs'] or receipt['sha256'] != sources() or
                gate['policy_sha256'] != diag.digest(POLICY) or not gate['latency']['byte_identical'] or
                not gate['blas_guard']['forced_to_1'] or
                gate['equivalence']['max_abs_difference'] > 1e-4 or
                not gate['equivalence']['standby_bit_identical']):
            raise ValueError('Missing verified audit or gate')
        if sources() != plan['sha256']:
            raise ValueError('Deployment fingerprint mismatch')
        tasks = plan['tasks']
        with ProcessPoolExecutor(max_workers=min(len(tasks), len(os.sched_getaffinity(0))),
                                 mp_context=multiprocessing.get_context('spawn')) as pool:
            futures = {pool.submit(run_job, key, expected): key for key, expected in tasks.items()}
            for future in as_completed(futures):
                key = futures[future]
                diag.write_json(directory/(key.replace('/', '__')+'.json'), future.result())
                print('CHECKPOINT', key, flush=True)
        diag.write_json(directory/'status.json', {'done': len(tasks)})
    except BaseException:
        diag.write_json(directory/'status.json', {'error': traceback.format_exc()})
        raise


if __name__ == '__main__':
    plan_path = Path(sys.argv[2]).resolve()
    if sys.argv[1] == 'audit':
        diag.write_json(plan_path.with_name('audit.json'), audit(json.loads(plan_path.read_text())))
    elif sys.argv[1] == 'run':
        worker(plan_path)
    else:
        raise ValueError('Unknown command')
