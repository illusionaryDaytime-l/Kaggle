"""Single-rollout measurements for the 30-day V5 verification on Colab CPUs."""
from __future__ import annotations

from collections import Counter, deque
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import math
import multiprocessing
import os
from pathlib import Path
import random
import re
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
for variable in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMBA_NUM_THREADS'):
    os.environ[variable] = '1'

import numpy as np

from experiments import diag_v3_worker as diag
from policies.energy_balanced_v5 import NeuralHybridMpcPolicy, ObservedWaterCoastPolicy, WEIGHTS_SHA256

MODELS = ('ref', 'arx', 'dual_slab', 'neural')
WINDOWS = ('overall', 'morning_0500_0700', 'on_to_off')
POLICY = ROOT/'policies/energy_balanced_v5.py'
SPEC = ROOT/'results/v3_diagnostic/ood10_spec.json'
SCORES = ('total_score', 'comfort_score', 'energy_score', 'carbon_score')


def sources():
    paths = (POLICY, SPEC, Path(__file__), Path(diag.__file__), ROOT/'starter-kit/smart_buildings/training_set.yaml')
    return {str(p.relative_to(ROOT)): diag.digest(p) for p in paths}


def input_hashes(folder, kit):
    config = folder/'config.gin'
    csv = re.search(r"^weather_csv_path = '([^']+)'", config.read_text(), re.M)[1]
    return {**{k: diag.digest(folder/k) for k in ('config.gin', 'floor_plan.npy', 'zone_map.npy')},
            'weather_csv': diag.digest(kit/csv)}


def reference_prediction(ref, old, applied):
    features = ref._features(old, applied['outside'], applied['mode'], applied['slow'])
    drift = np.einsum('ij,ij->i', ref.theta[:, :5], features) + ref.residual
    gain = ref.theta[:, 5]/1000.
    return (old + drift + gain*(applied['conductance']*applied['supply'] + applied['reheat'])) / (
        1. + gain*applied['conductance'])


class ForecastErrors:
    """Score delayed predictions before learning. A separate 48-step EMA reference
    learns on the same V5 actions and temperatures, providing a single-slab comparator.
    """
    def __init__(self, policy):
        self.ref = ObservedWaterCoastPolicy(policy.metadata, policy.action_spec, policy.parameters)
        self.minutes = deque(maxlen=3)
        self.sums = {window: Counter() for window in WINDOWS}

    def before_action(self, policy, obs):
        observed = policy._zone_temperatures(np.asarray(obs, dtype=float).reshape(-1))
        old = policy.previous_observed
        if len(policy.history) >= 2:
            applied = policy.history[-2]
            previous = policy.history[-3] if len(policy.history) >= 3 else None
            previous_power = (previous['conductance']*(previous['supply']-old)+previous['reheat']
                              if previous else np.zeros_like(old))
            features = policy._arx_features(old, applied['outside'], applied['mode'],
                                            policy.arx_previous_delta, previous_power)
            theta = policy.arx_theta
            multiplier = 1. + theta[:, 1]/20.
            drift = np.einsum('ij,ij->i', theta[:, :5], features) + policy.arx_residual
            gain = theta[:, 5]/1000.
            arx = (multiplier*old + drift + gain*(applied['conductance']*applied['supply']+applied['reheat'])) / (
                multiplier + gain*applied['conductance'])
            # The previous decision cached the unclipped ZoneResidualNet temperature for
            # history[-2]. The just-arrived zone observation is its one-step target.
            if policy.neural_prefit is None:
                raise ValueError('Missing delayed ZoneResidualNet forecast')
            predictions = (reference_prediction(self.ref, old, self.ref.history[-2]), arx,
                           reference_prediction(policy.reference_observer, old, applied), policy.neural_prefit)
            errors = np.abs(np.stack(predictions)-observed)
            if not np.isfinite(errors).all():
                raise ValueError('Nonfinite pre-fit forecast')
            valid = np.abs(observed-old) <= 8.
            on_to_off = ((previous['conductance'] > 0) & (applied['conductance'] == 0)
                         if previous else np.zeros_like(valid))
            for window, selected in zip(WINDOWS, (valid, valid & (300 <= self.minutes[-2] < 420),
                                                  valid & on_to_off)):
                record = self.sums[window]
                record['zone_samples'] += int(selected.sum())
                for name, error in zip(MODELS, errors):
                    record[name+'_abs_k'] += float(error[selected].sum())
        self.ref.previous_observed = old
        if self.ref.slow_temperature is None:
            self.ref.slow_temperature = observed.copy()
        self.ref._learn(observed)

    def after_action(self, policy, minute):
        self.ref.history.append(dict(policy.history[-1], slow=self.ref.slow_temperature.copy()))
        self.ref.slow_temperature += (policy.current_air-self.ref.slow_temperature)/48.
        self.minutes.append(minute)

    def result(self):
        for record in self.sums.values():
            for name in MODELS:
                record.setdefault(name+'_abs_k', 0.)
                record[name+'_mae_k'] = diag.ratio(record[name+'_abs_k'], record['zone_samples'])
        return self.sums


def episode(key, folder, kit, steps=diag.STEPS):
    from smart_buildings import evaluate as ev

    started = time.monotonic()
    random.seed(0)
    np.random.seed(0)
    env = ev.load_hybrid_environment(folder/'config.gin')
    env.metrics_path = None
    env._occupancy_normalization_constant = 125.
    spec = env.action_spec()
    meta = ev.create_building_meta_data(env, folder)
    policy = ev.initialize_policy(NeuralHybridMpcPolicy, meta, spec)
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
    diag.remote_setup()
    folder = diag.pair_directory(key) if key.startswith('ood_') else diag.TRAIN/key
    if input_hashes(folder, diag.KIT) != expected:
        raise ValueError(f'{key}: input fingerprint mismatch')
    return episode(key, folder, diag.KIT)


def worker(plan_path):
    directory = plan_path.parent
    try:
        plan = json.loads(plan_path.read_text())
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
    worker(Path(sys.argv[1]))
