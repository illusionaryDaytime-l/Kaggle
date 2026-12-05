"""Collect action-clock snapshots from frozen V5 on the isolated Task 008 geometries."""
from __future__ import annotations

import argparse
from collections import defaultdict
from hashlib import sha256
import json
import os
from pathlib import Path
import random
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments import v5_corpus_worker as old
from experiments.v5_models import observer_frame, schedule_meta, weather_features, zone_features
from policies.energy_balanced_v5 import NeuralHybridMpcPolicy

OFFICIAL = ('building_train_1/fairbanks_1', 'building_train_2/fairbanks_2',
            'building_train_4/singapore_3', 'building_train_2/denver_8')
CALIBRATION = (*OFFICIAL, 'building_train_7/singapore_6', 'building_train_8/phoenix_4')
EPISODES = (*old.EPISODES[:20], *OFFICIAL)
LEGACY = ROOT / 'results/v5_gpu_train/corpus'
OUT = ROOT / 'results/v6_gpu_train'
DAGGER = OUT / 'corpus'
OFFICIAL_SEEDS = {'building_train_1': 0, 'building_train_2': 1, 'building_train_4': 3001,
                  'building_train_7': 8, 'building_train_8': 9008}


def filename(key):
    return key.replace('/', '__') + '.npz'


def split(key):
    if key not in (*EPISODES, *old.EPISODES):
        raise ValueError(f'Unknown corpus episode {key}')
    return 'val' if key.split('/')[0] in ('proc_b8', 'proc_b9') else 'train'


def approved_seed(key, specs, calibration=False):
    approved = CALIBRATION if calibration else (*EPISODES, *old.EPISODES)
    if key not in approved:
        raise ValueError(f'Unapproved scenario {key}')
    building, strip = key.split('/')
    if strip not in old.ALLOWED or strip in old.FORBIDDEN:
        raise ValueError(f'Forbidden strip {strip}')
    if building in specs:
        rec = specs[building]
        seed = rec['seed']
        if rec['config']['seed'] != seed or rec['config']['name'] != building or seed < 701:
            raise ValueError(f'Invalid procedural geometry {building}')
    else:
        seed = OFFICIAL_SEEDS[building]
    if seed in old.BANNED_SEEDS:
        raise ValueError(f'Forbidden seed {seed}')
    return seed


def audit():
    old.audit()
    specs = json.loads((LEGACY / 'buildings.json').read_text())
    for key in (*old.EPISODES, *EPISODES):
        approved_seed(key, specs)
    for key in CALIBRATION:
        approved_seed(key, specs, calibration=True)
    train, val = [{approved_seed(k, specs) for k in (*old.EPISODES, *EPISODES) if split(k) == s}
                  for s in ('train', 'val')]
    if train & val or len(set(EPISODES)) != 24:
        raise ValueError('Invalid training/validation partition')
    return specs


def collect(key, dest, steps=2880):
    import yaml
    from smart_buildings import evaluate as ev
    specs = audit()
    if key not in EPISODES:
        raise ValueError(key)
    seed = approved_seed(key, specs)
    building = key.split('/')[0]
    if building in OFFICIAL_SEEDS:
        if yaml.safe_load((old.KIT/'smart_buildings/buildings'/f'{building}.yaml').read_text())['seed'] != seed:
            raise ValueError('Official seed mismatch')
        folder = old.KIT / 'smart_buildings/training_scenarios' / key
    else:
        folder = old.scenario(key, specs, dest)
    random.seed(701)
    np.random.seed(701)
    env = ev.load_hybrid_environment(folder/'config.gin')
    env.metrics_path = None
    env._occupancy_normalization_constant = 125.
    spec = env.action_spec()
    p = ev.initialize_policy(NeuralHybridMpcPolicy, ev.create_building_meta_data(env, folder), spec)
    obs, _ = env.reset()
    rows = defaultdict(list)
    meta = None
    for step in range(steps):
        obs = np.asarray(obs).reshape(-1)
        t = p._zone_temperatures(obs)
        cmd = p.history[-1] if p.history else None
        prev = p.history[-2] if len(p.history) >= 2 else None
        prior_t = p.previous_observed
        action = p.get_action(obs)
        if step >= 2:
            rows['T_next_true'].append(t.astype('f4'))
        if 0 < step < steps-1:
            frame = observer_frame(p, t, cmd, prev, t-prior_t, meta)
            for k, v in frame.items():
                rows[k].append(np.array(v, dtype='f4', copy=True))
        meta = dict(p.step_meta)
        hour = meta['hour']
        meta.update(weather_x=weather_features(p.weather_history, hour), forecast=p.forecast,
                    is_weekend=float(p.weekend), occ_ratio=meta['occ_total']/max(1., p.max_obs_occ),
                    morning_zero_steps=p.morning_zero_steps, ce=.16 if p.weekend else p._ELEC_PRICE_USD_KWH[int(hour)],
                    ke=p._ELEC_CARBON_KG_KWH[int(hour)], gr=p._gas_to_elec_ratio(hour))
        if not all(v.contains(action[k]) for k, v in spec.items()):
            raise ValueError(f'Invalid action at {key}/{step}')
        obs, reward, done, truncated, _ = env.step(ev.validate_action(action, spec))
        if not np.isfinite(reward) or (step+1 < steps and (done or truncated)):
            raise ValueError(f'Invalid simulator transition at {key}/{step}')
        info, rr = env.get_reward_info_and_response()
        meta.update(old.reward_fields(info, env.reward_function, p.zone_ids))
        meta.update(occ_frac=rr.total_occupancy/max(1,p.n_zones), native_loss=-float(reward))
    data = {k: np.stack(v) for k, v in rows.items()}
    n = steps-2
    if any(len(v) != n or not np.isfinite(v).all() for v in data.values()):
        raise ValueError(f'Invalid snapshots for {key}')
    target = np.full_like(data['T_old'], np.nan)
    target[:-5] = data['T_next_true'][5:]
    data['T_true_6'] = target
    d = {k: v[:, None] if v.ndim == 1 else v for k, v in data.items()}
    x = zone_features(d, data['forecast'])
    data['zone_x'] = np.concatenate([x, *(np.broadcast_to(v, x.shape[:-1])[...,None] for v in
                                      ((d['water_k']-330)/20, d['occ_ratio']))], axis=-1)
    data.update(ahu_idx=p.zone_ahu.astype('i4'), comfort_band=p.comfort_band, key=key, split=split(key),
                steps=steps, seed=seed, policy_sha256=sha256((ROOT/'policies/energy_balanced_v5.py').read_bytes()).hexdigest(),
                config_sha256=sha256((folder/'config.gin').read_bytes()).hexdigest())
    dest.mkdir(parents=True, exist_ok=True)
    old.save_npz(dest/filename(key), data)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('key', choices=EPISODES)
    parser.add_argument('dest', type=Path)
    args = parser.parse_args()
    dest = args.dest.resolve()
    os.chdir(old.KIT)
    collect(args.key, dest)
