"""Collect V5 snapshots on a CPU worker. No evaluation manifest is an input."""
from __future__ import annotations

import argparse
from collections import defaultdict, deque
import hashlib
import json
import os
from pathlib import Path
import random
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
KIT = ROOT/'starter-kit'
sys.path[:0] = [str(ROOT), str(KIT)]
from experiments.v5_models import HORIZONS, observer_frame, schedule_meta, weather_features
from policies.energy_balanced_v4 import FlowSlabMpcPolicy

ALLOWED = {f'{city}_{n}' for city, numbers in {
    'atlanta':'1235678', 'denver':'2345678', 'fairbanks':'1245678',
    'minneapolis':'345678', 'phoenix':'1234568', 'singapore':'134678'}.items() for n in numbers}
FORBIDDEN = set('minneapolis_1 minneapolis_2 fairbanks_3 phoenix_7 denver_1 atlanta_4 singapore_2 singapore_5'.split())
VAL = set('atlanta_7 denver_4 fairbanks_6 minneapolis_7 minneapolis_8 phoenix_2 singapore_6 singapore_7'.split())
TRAIN = ALLOWED - VAL
PAIRS = [('fairbanks_1','phoenix_5'), ('singapore_3','minneapolis_3'), ('denver_2','fairbanks_8'),
         ('atlanta_2','phoenix_4'), ('fairbanks_4','singapore_1'), ('minneapolis_6','denver_8'),
         ('phoenix_6','atlanta_1'), ('fairbanks_7','singapore_8'),
         ('minneapolis_7','phoenix_2'), ('fairbanks_6','atlanta_7')]
OFFICIAL = ['building_train_1/fairbanks_1','building_train_4/denver_2']
EPISODES = [f'proc_b{i}/{w}' for i, ws in enumerate(PAIRS) for w in ws] + OFFICIAL
BANNED_SEEDS = {509,511,512,513,520}


def split(key):
    if key not in EPISODES:
        raise ValueError(f'Unapproved episode {key}')
    building, weather = key.split('/')
    val = building in ('proc_b8','proc_b9')
    if weather not in (VAL if val else TRAIN):
        raise ValueError(f'Invalid split {key}')
    return 'val' if val else 'train'


def audit():
    assert len(TRAIN)==32 and len(VAL)==8 and not ALLOWED & FORBIDDEN
    assert len(set(EPISODES))==22 and sum(split(k)=='val' for k in EPISODES)==4


def save_npz(path, data):
    temp = path.with_suffix('.part')
    with temp.open('wb') as stream:
        np.savez_compressed(stream, **data)
    temp.replace(path)


def weather(dest):
    import pandas as pd
    import yaml
    folder = KIT/'smart_buildings/weather'
    for strip in sorted(ALLOWED):
        cfg = yaml.safe_load((folder/(strip+'.yaml')).read_text())
        start = pd.Timestamp(cfg['start_timestamp'], tz='UTC')
        city = strip.split('_')[0]
        assert cfg['weather_csv']==f'csv/{city}.csv'
        table = pd.read_csv(folder/cfg['weather_csv'], usecols=['Time','TempF'])
        times = pd.to_datetime(table.Time,format='%Y%m%d-%H%M',utc=True)
        end = start + pd.Timedelta(days=30)
        take = (times>=start)&(times<=end)
        seconds = (times[take]-start).dt.total_seconds().to_numpy()
        ticks = np.arange(8640)*300
        assert seconds[0]==0 and seconds[-1]>=ticks[-1] and np.all(np.diff(seconds)>0)
        temp = (np.interp(ticks,seconds,table.TempF[take])-32)*5/9+273.15
        x = np.stack([weather_features(temp[max(0,i-288):i+1],(start.hour+i/12)%24)
                      for i in range(len(temp)-max(HORIZONS))])
        y = np.stack([temp[h:h+len(x)]-temp[:len(x)] for h in HORIZONS],axis=-1)
        save_npz(dest/f'weather_{strip}.npz',dict(x=x,y=y.astype('f4'),strip=strip))


def buildings():
    from smart_buildings import run_floor_generator as fg
    from smart_buildings.smart_control.utils import scenario_generator as sg
    materials = fg.draw_materials(random.Random(701),10)
    available = []
    for seed in range(701,1201):
        cfg = fg.build_config(seed,f'candidate_{seed}','composite')
        sc = sg.scenario_config_from_dict(cfg)
        random.seed(seed)
        np.random.seed(seed)
        gen = sg._create_floor_plan_generator(sc.floor_plan)
        gen.generate()
        grid = gen.export_zone_map()
        if grid.size>450000:
            continue
        try:
            sg._check_generated_zone_areas(gen,sg.CONTROL_VOLUME_CM,seed)
        except ValueError:
            continue
        zones = gen.get_num_rooms()
        ahus = max(sc.ahu.num_ahus,sg.required_ahus(zones,sc.ahu.max_zones_per_ahu))
        area = np.count_nonzero(grid==0)*(sg.CONTROL_VOLUME_CM/100)**2
        available.append((seed,int(grid.size),float(area/ahus),zones,ahus))
        if len(available)>=12 and max(rec[2] for rec in available)>=2350:
            break
    if len(available)<10:
        raise ValueError('Insufficient eligible geometries')
    # Evenly span the observed floor-area per AHU distribution including both tails.
    ordered = sorted(available,key=lambda r:r[2])
    selected = [ordered[j] for j in np.linspace(0,len(ordered)-1,10).round().astype(int)]
    random.Random(701).shuffle(selected)
    result = {}
    for i,(seed,cvs,area,zones,ahus) in enumerate(selected):
        name = f'proc_b{i}'
        result[name] = dict(config=fg.build_config(seed,name,'composite',materials[i]),
                            seed=seed,cvs=cvs,area_per_ahu=area,zones=zones,ahus=ahus)
    return result


class Exploration(FlowSlabMpcPolicy):
    def _band(self, obs, t):
        lo, hi, mode = super()._band(obs,t)
        self.base_low, self.base_high = lo.copy(), hi.copy()
        hour = self._hour(obs)
        if self.explore:
            if 2<=hour<6 and self._hours_until_next_weekday_start(obs,hour)<=4:
                lead = 1-self.shift/60
                f = np.clip(1-(6-hour)/lead,0,1)**.5
                if hour < 6-lead:
                    lo, hi, _ = self._standby_band(mode)
                elif hour < 6-1/12:
                    lo = np.minimum(self.comfort_band[0],t+np.maximum(self.comfort_band[0]-t,0)*f)
                    hi = np.maximum(self.comfort_band[1],t-np.maximum(t-self.comfort_band[1],0)*f)
            if mode:
                lo, hi = self._ordered_band(lo+self.offset,hi+self.offset)
        return lo,hi,mode

    def _choose_ahu(self, group, t, free, low, high, cap, outside, water):
        if self.explore and self.probe==self.zone_ahu[group[0]] and np.all((t[group]>low[group]-.05)&(t[group]<high[group]+.05)):
            return self._off(group,outside)
        return super()._choose_ahu(group,t,free,low,high,cap,outside,water)


def scenario(key, specs, dest):
    import yaml
    from smart_buildings.smart_control.utils import scenario_generator as sg
    split(key)
    building, strip = key.split('/')
    if key in OFFICIAL:
        return KIT/'smart_buildings/training_scenarios'/key
    cfg = specs[building]['config']
    assert cfg['name']==building and cfg['seed']>=701 and cfg['seed'] not in BANNED_SEEDS
    folder = dest/'geometry'/building/strip
    folder.mkdir(parents=True,exist_ok=True)
    source = folder/'building.yaml'
    source.write_text(yaml.safe_dump(cfg))
    sc = sg.load_scenario_from_parts(str(source),strip,str(dest/'geometry'))
    path = Path(sg.generate_scenario_from_config(sc)['output_dir'])
    assert np.load(path/'zone_map.npy',mmap_mode='r').size==specs[building]['cvs']<=450000
    return path


def reward_fields(info, fn, zone_ids):
    from smart_buildings.smart_control.utils.conversion_utils import proto_to_pandas_timestamp
    start,end = (proto_to_pandas_timestamp(getattr(info,k)) for k in ('start_timestamp','end_timestamp'))
    rows = info.zone_reward_infos
    records = [rows[z.replace('VAV_','room_')] for z in zone_ids]
    e = fn._electricity_energy_cost
    unit = 3600000/(end-start).total_seconds()
    return dict(people=np.array([z.average_occupancy for z in records],dtype='f4'),
                grade_lo=records[0].heating_setpoint_temperature,grade_hi=records[0].cooling_setpoint_temperature,
                grade_ce=e.cost(start,end,1.)*unit,grade_ke=e.carbon(start,end,1.)*unit)


def replay_reward_labels(folder):
    """Replay the simulator's exogenous occupancy calls with its own seeded process.

    The zone-order and interval-order of each caller matter for the shared RNG.
    No thermal trajectory or control signal is needed for these labels.
    """
    import pandas as pd
    from smart_buildings import evaluate as ev
    env = ev.load_hybrid_environment(folder/'config.gin')
    env.metrics_path = None
    policy = FlowSlabMpcPolicy(ev.create_building_meta_data(env,folder),env.action_spec())
    env.reset()
    building = env.building
    sim,occ = building.simulator,building._occupancy
    step = pd.Timedelta(seconds=300)
    people_order = [k for k in sim.building.room_dict if k not in ('exterior_space','interior_wall')]
    rows = defaultdict(list)
    for i in range(2878):
        ts = sim.current_timestamp
        if sim._occupancy is not None and sim._occupant_sensible_heat_w>0:
            for key in people_order:
                occ.average_zone_occupancy(key,ts,ts+step)
        sim._current_timestamp += step
        _ = building.num_occupants
        info = building.reward_info
        for k,v in reward_fields(info,env.reward_function,policy.zone_ids).items():
            rows[k].append(v)
    return {k:np.asarray(v,dtype='f4') for k,v in rows.items()}


def collect(key, specs, dest, steps=2880):
    import yaml
    from smart_buildings import evaluate as ev
    folder = scenario(key,specs,dest)
    rng = np.random.default_rng(701+EPISODES.index(key))
    random.seed(701)
    np.random.seed(701)
    env = ev.load_hybrid_environment(folder/'config.gin')
    env.metrics_path = None
    env._occupancy_normalization_constant = 125.
    spec = env.action_spec()
    p = ev.initialize_policy(Exploration,ev.create_building_meta_data(env,folder),spec)
    obs,_ = env.reset()
    history = deque(maxlen=289)
    rows = defaultdict(list)
    shadow = p.parameters['comfort_cost']
    last_meta = None
    for i in range(steps):
        local = env.building.simulator.current_timestamp
        if i==0 or local.date()!=date:
            date = local.date()
            p.explore = (date.toordinal()+EPISODES.index(key))%2==0
            p.shift = rng.integers(-18,10)*5
            p.offset = rng.normal(0,.25,p.n_zones)
            p.parameters['comfort_cost'] = shadow*(rng.uniform(.15,1.5) if p.explore else 1.)
        p.probe = rng.integers(p.num_ahus) if rng.random()<.07 else -1
        obs = np.asarray(obs).reshape(-1)
        t = p._zone_temperatures(obs)
        if i>=2:
            rows['T_next_true'].append(t.astype('f4'))
        # After V4 learns the observation, its parameters are causal for the
        # still-unobserved transition under history[-1]. Snapshot before next fit.
        previous = p.history[-1] if p.history else None
        before = p.history[-2] if len(p.history)>=2 else None
        old = p.previous_observed
        meta = schedule_meta(p,obs)
        history.append(p._temperature(obs,p.outside_obs[0],'outside_air_temperature_sensor',290.))
        meta['weather_x'] = weather_features(history,meta['hour'])
        action = p.get_action(obs)
        if i and i<steps-1:
            state = observer_frame(p,t,previous,before,t-old,last_meta)
            for name,value in state.items():
                rows[name].append(np.array(value,dtype='f4',copy=True))
        meta.update(base_low=p.base_low,base_high=p.base_high, is_weekend=float(p.weekend),
                    is_workday=float(p._hours_until_next_weekday_start(obs,2.)==4.),
                    occ_ratio=meta['occ_total']/max(p.max_obs_occ,1), morning_zero_steps=p.morning_zero_steps,
                    ce=.16 if p.weekend else p._ELEC_PRICE_USD_KWH[int(meta['hour'])],
                    ke=p._ELEC_CARBON_KG_KWH[int(meta['hour'])], gr=p._gas_to_elec_ratio(meta['hour']),
                    explored=float(p.explore),base_water=float(p.held_water_target or 310.))
        if not all(b.contains(action[k]) for k,b in spec.items()):
            raise ValueError(f'Invalid action {key} {i}')
        obs,reward,done,truncated,_ = env.step(ev.validate_action(action,spec))
        info,rr = env.get_reward_info_and_response()
        if not np.isfinite(reward) or (i+1<steps and (done or truncated)):
            raise ValueError(f'Invalid step {key} {i}')
        meta.update(reward_fields(info,env.reward_function,p.zone_ids))
        meta['occ_frac'] = rr.total_occupancy/max(p.n_zones,1)
        last_meta = meta
    data = {k:np.stack(v) for k,v in rows.items()}
    n = steps-2
    assert all(len(v)==n and np.isfinite(v).all() for v in data.values())
    for h in (6,12):
        target = np.full_like(data['T_old'],np.nan)
        target[:n-h+1] = data['T_next_true'][h-1:]
        data[f'T_true_{h}'] = target
    for tag,hour,length in [('morning',2,78),('daytime',6,156)]:
        data[tag+'_starts'] = np.flatnonzero((data['hour']==hour)&(np.arange(n)+length<=n))
    building = key.split('/')[0]
    seed = specs[building]['seed'] if building in specs else yaml.safe_load((KIT/'smart_buildings/buildings'/(building+'.yaml')).read_text())['seed']
    assert seed not in BANNED_SEEDS
    data.update(ahu_idx=p.zone_ahu.astype('i4'),comfort_band=p.comfort_band,key=key,split=split(key),
                seed=seed,steps=steps,config_sha256=hashlib.sha256((folder/'config.gin').read_bytes()).hexdigest())
    save_npz(dest/(key.replace('/','__')+'.npz'),data)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('action',choices=('weather','buildings','collect'))
    parser.add_argument('dest',type=Path)
    parser.add_argument('key',nargs='?')
    args = parser.parse_args()
    audit()
    dest = args.dest.resolve()
    dest.mkdir(parents=True,exist_ok=True)
    os.chdir(KIT)
    if args.action=='weather':
        weather(dest)
    elif args.action=='buildings':
        (dest/'buildings.json').write_text(json.dumps(buildings(),indent=2))
    else:
        collect(args.key,json.loads((dest/'buildings.json').read_text()),dest)


if __name__=='__main__':
    main()
