"""Task 009 paired evaluator, local diagnostics and Colab orchestration."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import chdir, contextmanager
import hashlib
import json
import os
from pathlib import Path
import random
import signal
import sys
import tempfile
import time
import uuid
import zipfile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments import v5_corpus_worker as corpus
from experiments import run_v5_pipeline_colab as pipeline

TRAIN = ROOT / 'results/v5_gpu_train'
DATA = TRAIN / 'corpus'
OUT = ROOT / 'results/v5_v2_ablations'
METRICS = TRAIN / 'advisor_v2_metrics.json'
WEIGHTS = TRAIN / 'v5_weights_v2.json'
SELF = 'experiments/run_v5_v2_ablate_colab.py'
TRAINER = 'experiments/v5_v2_train_gpu.py'
CANDIDATES = 'experiments/v5_v2_candidates.py'


def native_diagnostics():
    """Replay the first unperturbed occupied weekday of each official corpus episode."""
    from smart_buildings import evaluate as ev
    rows = []
    for key in corpus.OFFICIAL:
        with np.load(DATA/(key.replace('/', '__')+'.npz')) as d:
            explored, hours = d['explored'], d['hour']
            temperatures, occupancy = d['T_old'], d['occ_frac']
            start = next(int(i) for i in d['morning_starts'] if not explored[i:i+204].any()
                         and occupancy[i+48:i+204].max() > 0)
        folder = corpus.KIT/'smart_buildings/training_scenarios'/key
        random.seed(701)
        np.random.seed(701)
        rng = np.random.default_rng(701+corpus.EPISODES.index(key))
        with chdir(corpus.KIT):
            env = ev.load_hybrid_environment(folder/'config.gin')
            env.metrics_path = None
            env._occupancy_normalization_constant = 125.
            spec = env.action_spec()
            policy = ev.initialize_policy(corpus.Exploration, ev.create_building_meta_data(env,folder), spec)
            obs, _ = env.reset()
            shadow = policy.parameters['comfort_cost']
            date = None
            losses, state_errors = [], []
            for i in range(start+204):
                local = env.building.simulator.current_timestamp
                if local.date() != date:
                    date = local.date()
                    policy.explore = (date.toordinal()+corpus.EPISODES.index(key))%2 == 0
                    policy.shift = rng.integers(-18,10)*5
                    policy.offset = rng.normal(0,.25,policy.n_zones)
                    policy.parameters['comfort_cost'] = shadow*(rng.uniform(.15,1.5) if policy.explore else 1.)
                policy.probe = rng.integers(policy.num_ahus) if rng.random()<.07 else -1
                obs = np.asarray(obs).reshape(-1)
                if i >= start:
                    assert not policy.explore and abs(hours[i]-policy._hour(obs))<1e-4
                action = policy.get_action(obs)
                obs, reward, *_ = env.step(ev.validate_action(action,spec))
                if i >= start:
                    state_errors.append(float(abs(policy._zone_temperatures(np.asarray(obs).ravel())-temperatures[i]).max()))
                    losses.append(-float(reward))
        for kind, offset, length in [('morning',0,120),('daytime',48,156)]:
            rows.append(dict(key=key, kind=kind, start=start+offset, steps=length,
                             actual_v4=float(np.mean(losses[offset:offset+length])),
                             max_replay_state_difference_k=max(state_errors[offset:offset+length])))
    return rows


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def torch_python():
    import importlib.util
    if importlib.util.find_spec('torch'):
        return sys.executable
    sibling = Path(sys.executable).resolve().parents[2]/'pytorch/bin/python'
    if sibling.is_file():
        return str(sibling)
    return os.environ['TORCH_PYTHON']


@contextmanager
def machines(count,gpu=False):
    """Release every owned allocation, including partially successful CLI calls."""
    OUT.mkdir(parents=True,exist_ok=True)
    accounting = OUT/'compute.json'
    active,attempts = [],[]
    rec = dict(kind='GPU' if gpu else 'high-memory CPU',usage_before=pipeline.cli('usage'),machines=attempts)
    alloc_started = time.time()
    try:
        for _ in range(count):
            for accelerator in (('L4','T4') if gpu else ('CPU',)):
                name = 'sb009_'+uuid.uuid4().hex[:9]
                info = dict(name=name,accelerator=accelerator,requested_at=time.time())
                attempts.append(info)
                try:
                    info['allocation'] = pipeline.cli('new','-s',name,*(['--gpu',accelerator] if gpu else ['--high-mem']))
                except Exception as exc:
                    info['error'] = type(exc).__name__
                    if f'[{name}]' in pipeline.retry(lambda:pipeline.cli('sessions')):
                        pipeline.retry(lambda:pipeline.cli('stop','-s',name))
                    if accelerator=='L4':
                        continue
                    if not gpu and active:
                        break
                    raise
                info['allocated_at'] = time.time()
                active.append(name)
                print('Allocated',name,accelerator,flush=True)
                break
            if name not in active and not gpu:
                break
        yield active
    finally:
        errors = []
        for info in attempts:
            name = info['name']
            try:
                if f'[{name}]' in pipeline.retry(lambda:pipeline.cli('sessions')):
                    info['stop'] = pipeline.retry(lambda:pipeline.cli('stop','-s',name))
                    info['stopped_at'] = time.time()
            except Exception as exc:
                errors.append(f'{name}: {type(exc).__name__}')
        rec.update(sessions=pipeline.retry(lambda:pipeline.cli('sessions')),errors=errors,
                   wall_seconds=time.time()-alloc_started,usage_after=pipeline.retry(lambda:pipeline.cli('usage')))
        records = json.loads(accounting.read_text()) if accounting.exists() else []
        pipeline.atomic_json(accounting,[*records,rec])
        print(rec['sessions'],flush=True)
        if errors or 'No active sessions found on server.' not in rec['sessions']:
            raise RuntimeError(f'Shutdown verification failed: {rec}')


def train_colab(prepared=None,native=None):
    import subprocess
    with tempfile.TemporaryDirectory() as tmp:
        temp = Path(tmp)
        if prepared is None:
            prepared = temp/'windows'
            subprocess.run([torch_python(),'-B',TRAINER,'prepare',str(prepared)],cwd=ROOT,check=True)
        if native is None:
            native = temp/'native.json'
            native.write_text(json.dumps(native_diagnostics()))
        extra = [(prepared/(k.replace('/','__')+'.npz'),'windows/'+k.replace('/','__')+'.npz') for k in corpus.EPISODES]
        extra.append((native,'native.json'))
        files = [TRAINER,'experiments/v5_train_gpu.py',*pipeline.CPU_FILES,'results/v5_gpu_train/v5_weights.json']
        with machines(1,gpu=True) as (name,):
            pipeline.deploy(name,files,extra,sim=False)
            pipeline.launch(name,pipeline.driver(
                "run('experiments/v5_v2_train_gpu.py','train',p/'windows','--native',p/'native.json','--out',out)"))
            pipeline.monitor(name,[METRICS.name,WEIGHTS.name],TRAIN)


def preflight(path=WEIGHTS):
    import py_compile
    import re
    import subprocess
    from datetime import datetime,timedelta
    import yaml
    from smart_buildings import evaluate as ev,run_floor_generator as fg
    from smart_buildings.smart_control.utils import scenario_generator as sg
    from experiments.v5_v2_candidates import VARIANTS, NeuralRuntime
    from experiments.v5_models import V5NeuralRuntime
    from experiments.run_v4_ablations_colab import check_action
    weights = json.loads(path.read_text())
    runtime,original = NeuralRuntime(weights),V5NeuralRuntime(weights)
    result = {}
    rng = np.random.default_rng(703)
    ids = np.repeat([0,2,5],[7,11,22])
    ax = rng.normal(size=(len(ids),32)).astype('f4')
    wx = rng.normal(size=(32,22)).astype('f4')
    x = (runtime.w['mean']+runtime.w['std']*rng.normal(size=(6,len(ids),36))).astype('f4')
    numerical = [abs(runtime.weather(wx)-original.weather(wx)).max()]
    numerical.extend(abs(a-b).max() for a,b in zip(runtime.advisor(ax,ids),original.advisor(ax,ids)))
    timings = []
    for group in np.unique(ids):
        batch = np.ascontiguousarray(x[:,ids==group])
        target = np.stack([original.dynamics(frame,np.zeros(len(frame),int))[:,0] for frame in batch])
        numerical.append(abs(runtime.dynamics_group(batch)-target).max())
        for _ in range(100):
            start = time.perf_counter_ns()
            runtime.dynamics_group(batch)
            timings.append((time.perf_counter_ns()-start)/1e6)
    numerical.append(abs(runtime.dynamics(x[0],ids)-original.dynamics(x[0],ids)).max())
    torch_parity = json.loads(subprocess.check_output([torch_python(),'-B',TRAINER,'parity',str(path)],cwd=ROOT,text=True))
    result.update(torch_parity=torch_parity,optimized_numpy_error=float(max(numerical)),
                  six_candidate_group_ms=float(np.median(timings)),group_sizes=[7,11,22],latency={})
    if max(numerical)+max(torch_parity.values())>=5e-4 or np.median(timings)>=.25:
        raise ValueError(result)
    with tempfile.TemporaryDirectory() as tmp,chdir(corpus.KIT):
        for file in (SELF,TRAINER,CANDIDATES):
            py_compile.compile(str(ROOT/file),cfile=str(Path(tmp)/(Path(file).stem+'.pyc')),doraise=True)
        source = Path(tmp)/'building.yaml'
        source.write_text(yaml.safe_dump(fg.build_config(900,'latency_40','composite')))
        res = sg.generate_scenario_from_config(sg.load_scenario_from_parts(str(source),'denver_2',tmp))
        folder = Path(res['output_dir'])
        gin = folder/'config.gin'
        def monday(match):
            start = datetime.fromisoformat(match[1])+timedelta(days=1,hours=-5)
            return f"start_timestamp = '{start:%Y-%m-%d %H:%M}'"
        gin.write_text(re.sub(r"start_timestamp = '([^']+)'",monday,gin.read_text(),count=1))
        for name,cls in VARIANTS.items():
            random.seed(0)
            np.random.seed(0)
            env = ev.load_hybrid_environment(gin)
            env.metrics_path = None
            spec = env.action_spec()
            p = cls(ev.create_building_meta_data(env,folder),spec,weights=weights)
            assert p.n_zones==40
            obs,_ = env.reset()
            elapsed,hours = [],[]
            for i in range(312):
                h = p._hour(obs)
                start = time.perf_counter_ns()
                action = p.get_action(obs)
                duration = (time.perf_counter_ns()-start)/1e6
                check_action(action,spec)
                if i>=24:
                    elapsed.append(duration)
                    hours.append(h)
                obs,reward,done,trunc,_ = env.step(ev.validate_action(action,spec))
                if not np.isfinite(reward) or done or trunc:
                    raise ValueError((name,i,reward))
                np.testing.assert_array_equal(p.theta[:,5],p.reference_observer.theta[:,5])
                np.testing.assert_array_equal(p.model_error,p.reference_prefit_error)
            day = (np.array(hours)>=6)&(np.array(hours)<19)
            stat = dict(median_ms=float(np.median(elapsed)),p95_ms=float(np.percentile(elapsed,95)),
                        occupied_median_ms=float(np.median(np.array(elapsed)[day])))
            result['latency'][name] = stat
            print(name,stat,flush=True)
    for name,stat in result['latency'].items():
        if stat['median_ms'] >= (3.5 if VARIANTS[name].__dict__.get('top_k',False) else 4.):
            raise ValueError(f'Latency target missed for {name}: {stat}')
    result.update(warmup_steps=24,measured_steps=288,weight_sha256=sha(path),numpy=np.__version__)
    return result


def paired_episode(name,key,folder,steps=4032):
    from collections import Counter,deque
    import math
    import random
    import numpy as np
    from smart_buildings import evaluate as ev
    from experiments import diag_v3_worker as diag
    from experiments.v4_full_worker import input_hashes
    from experiments.v5_v2_candidates import VARIANTS,WEIGHTS
    from experiments.v5_models import V5NeuralRuntime,observer_frame,schedule_meta,weather_features,zone_features
    from experiments.run_v4_ablations_colab import check_action,SCORES
    np.random.seed(0)
    random.seed(0)
    env = ev.load_hybrid_environment(folder/'config.gin')
    env.metrics_path = None
    env._occupancy_normalization_constant = 125.
    spec = env.action_spec()
    p = ev.initialize_policy(VARIANTS[name],ev.create_building_meta_data(env,folder),spec)
    obs,_ = env.reset()
    sim,fn = env.building.simulator,env.reward_function
    if (sim.time_step_sec,fn.productivity_weight,fn.energy_cost_weight,fn.carbon_emission_weight,
        fn._productivity_deviation_ref)!=(300,.6,.2,.2,5.):
        raise ValueError('Unexpected simulator or reward')
    plant = diag.Plant(sim)
    scores,slices = Counter(),Counter()
    observer = {label:Counter() for label in ('overall','morning','on_to_off')}
    net = V5NeuralRuntime(json.loads(WEIGHTS.read_text()))
    history = deque(maxlen=289)
    metadata = deque(maxlen=3)
    forecasts = deque(maxlen=3)
    worst = reward_error = meter_error = 0.
    start = time.monotonic()
    for i in range(steps):
        obs = np.asarray(obs).reshape(-1)
        if not np.isfinite(obs).all():
            raise ValueError(f"Nonfinite observation at {key} step {i}")
        t = p._zone_temperatures(obs)
        meta = schedule_meta(p,obs)
        hour = meta['hour']
        if len(p.history)>=2:
            command = p.history[-2]
            prev = p.history[-3] if len(p.history)>2 else None
            frame = observer_frame(p,p.previous_observed,command,prev,p.arx_previous_delta,metadata[-2])
            x = zone_features(frame,forecasts[-2])
            neural = frame['T_old']+net.dynamics(x,p.zone_ahu)[:,0]
            valid = np.abs(t-frame['T_old'])<=8
            err = np.stack([frame['ref_pred'],frame['arx_pred'],neural])-t
            if not np.isfinite(err).all():
                raise ValueError('Nonfinite held-back prediction')
            for sl,mask in [('overall',valid),('morning',valid&(5<=metadata[-2]['hour']<7)),
                            ('on_to_off',valid&(x[:,18]>0))]:
                rec = observer[sl]
                rec['zone_samples'] += int(mask.sum())
                for label,arr in zip(('dual_slab','arx','neural'),err):
                    rec[label] += float(np.abs(arr[mask]).sum())
        history.append(p._temperature(obs,p.outside_obs[0],'outside_air_temperature_sensor',290.))
        forecasts.append(net.weather(weather_features(history,hour)))
        metadata.append(meta)
        before = sim.building.get_zone_average_temps()
        outside = sim._weather_controller.get_current_temp(sim.current_timestamp)
        raw = p.get_action(obs)
        check_action(raw,spec)
        plant.start()
        prior = [plant.sums[k+'_reward_loss'] for k in diag.METERS]
        obs,reward,done,trunc,_ = env.step(ev.validate_action(raw,spec))
        info,rr = env.get_reward_info_and_response()
        vals = (-float(reward),-.6*rr.normalized_productivity_regret,.2*rr.normalized_energy_cost,.2*rr.normalized_carbon_emission)
        if not all(math.isfinite(v) and v>=0 for v in vals):
            raise ValueError('Invalid graded step')
        total,comfort,energy,carbon = vals
        reward_error = max(reward_error,abs(total-comfort-energy-carbon),abs(reward-rr.agent_reward_value))
        plant.record(fn,info,before,outside,energy+carbon)
        meters = sum(plant.sums[k+'_reward_loss']-v for k,v in zip(diag.METERS,prior))
        meter_error = max(meter_error,abs(meters-energy-carbon))
        if reward_error>=1e-6 or meter_error>=1e-6 or (i<steps-1 and (done or trunc)):
            raise ValueError(f'Invalid paired rollout {key} step {i}')
        scores.update(dict(zip(SCORES,vals)))
        tick = round(hour*12)
        for label,first,last in [('02:00–04:55',24,59),('05:00–05:50',60,70),('05:55',71,71),
                                 ('06:00–06:55',72,83),('07:00–18:55',84,227)]:
            if first<=tick<=last:
                slices[label] += total
        for z in info.zone_reward_infos.values():
            if z.average_occupancy>0:
                worst = max(worst,z.heating_setpoint_temperature-z.zone_air_temperature,
                            z.zone_air_temperature-z.cooling_setpoint_temperature)
    if observer['overall']['zone_samples']!=p.arx_error_count:
        raise ValueError('Pre-fit sample count differs from the live ARX observer')
    diag.close(observer['overall']['arx'],p.arx_error_sum,'online ARX error sum',1e-5)
    meters,_ = plant.result(steps)
    return dict(scenario=key,variant=name,steps=steps,finite_reward_steps=steps,bounded_action_steps=steps,wall_seconds=time.monotonic()-start,
                **{k:v/steps for k,v in scores.items()},**{k:meters[m+'_reward_loss'] for k,m in
                    zip(('fan','chiller','pump','gas'),diag.METERS)},simultaneous_reheat_kwh=meters['simultaneous_reheat_kwh'],
                worst_dev_k=worst,tod={k:v/steps for k,v in slices.items()},observer=observer,
                input_sha256=input_hashes(folder,ROOT/'starter-kit'),max_reward_error=reward_error,max_meter_error=meter_error)



def references():
    from experiments import run_v4_ablations_colab as panel
    from experiments.v4_full_worker import input_hashes
    previous = json.loads((TRAIN/'ablation_checkpoint.json').read_text())
    if previous['sha256']!=pipeline.fingerprint():
        raise ValueError('Task 008 evaluator or archived model fingerprint changed')
    rows = json.loads((TRAIN/'ablation_summary.json').read_text())['rows']
    if previous['rows']!=rows:
        raise ValueError('Task 008 summary and checkpoint disagree')
    v4 = {r['scenario']:r for r in rows if r['variant']=='V4_Ref'}
    v3_archive = json.loads((panel.OUT/'stage1_checkpoint.json').read_text())
    if v3_archive['sha256']!=panel.fingerprints():
        raise ValueError('Archived V3 provenance changed')
    v3 = {r['scenario']:dict(r,variant='V3') for r in v3_archive['rows'] if r['variant']=='B0_V3'}
    spec = json.loads(panel.SPEC.read_text())
    for key in panel.PANEL:
        if key in panel.TRAIN:
            expected = input_hashes(corpus.KIT/'smart_buildings/training_scenarios'/key,corpus.KIT)
        else:
            pair = next(p for p in spec['pairs'] if p['building']+'/'+p['weather']==key)
            expected = dict(pair['file_sha256'],weather_csv=pair['weather_csv_sha256'])
        if expected!=v4[key]['input_sha256']:
            raise ValueError(f'Archived V4 scenario inputs changed for {key}')
        assert v4[key]['steps']==v3[key]['steps']==4032
    return panel,v3,v4


def eval_job(name,key):
    from experiments import diag_v3_worker as diag
    from experiments import run_v4_ablations_colab as panel
    from experiments.v5_v2_candidates import VARIANTS
    if name not in VARIANTS or key not in panel.PANEL:
        raise ValueError((name,key))
    diag.remote_setup()
    folder = paired_folder(key)
    row = paired_episode(name,key,folder)
    pipeline.atomic_json(ROOT/'output'/row_file(name,key),row)


def paired_folder(key):
    import fcntl
    from experiments import diag_v3_worker as diag
    from experiments.v4_full_worker import input_hashes
    lock = ROOT/(key.replace('/','__')+'.lock')
    with lock.open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX)
        marker = lock.with_suffix('.ready')
        if marker.exists():
            folder = Path(marker.read_text())
        else:
            folder = diag.pair_directory(key)
            marker.write_text(str(folder))
    expected = json.loads((ROOT/'reference_hashes.json').read_text())[key]
    if input_hashes(folder,diag.KIT)!=expected:
        raise ValueError(f'Paired simulator inputs mismatch for {key}')
    return folder


def v3_worst(cohort):
    """Certify the missing 14-day V3 maximum using same-input 30-day upper bounds."""
    from smart_buildings import evaluate as ev
    from policies.energy_balanced_v3 import ArcticWaterBalancedPolicy
    from experiments import diag_v3_worker as diag
    from experiments.run_v4_ablations_colab import check_action
    diag.remote_setup()
    upper_bounds = json.loads((ROOT/'v3_upper.json').read_text())[cohort]
    records = []
    worst = 0.
    for key,upper in sorted(upper_bounds.items(),key=lambda row:-row[1]):
        if upper<=worst:
            break
        random.seed(0)
        np.random.seed(0)
        folder = paired_folder(key)
        env = ev.load_hybrid_environment(folder/'config.gin')
        env.metrics_path = None
        env._occupancy_normalization_constant = 125.
        spec = env.action_spec()
        p = ev.initialize_policy(ArcticWaterBalancedPolicy,ev.create_building_meta_data(env,folder),spec)
        obs,_ = env.reset()
        score = peak = 0.
        for i in range(4032):
            raw = p.get_action(obs)
            check_action(raw,spec)
            obs,reward,done,trunc,_ = env.step(ev.validate_action(raw,spec))
            assert np.isfinite(reward) and not ((done or trunc) and i<4031)
            score -= float(reward)
            info,_ = env.get_reward_info_and_response()
            for z in info.zone_reward_infos.values():
                if z.average_occupancy>0:
                    peak = max(peak,z.heating_setpoint_temperature-z.zone_air_temperature,
                               z.zone_air_temperature-z.cooling_setpoint_temperature)
            if peak>=upper:
                break
        worst = max(worst,peak)
        records.append(dict(scenario=key,steps=i+1,max_dev_k=peak,archived_30day_upper_k=upper,
                            mean_loss=score/(i+1)))
    pipeline.atomic_json(ROOT/'output'/('worst_'+cohort+'.json'),dict(worst_k=worst,archive_bounds=upper_bounds,probes=records))


def row_file(name,key):
    return name+'__'+key.replace('/','__')+'.json'


def validate_row(row,expected):
    if not (row['steps']==row['bounded_action_steps']==row['finite_reward_steps']==4032
            and row['max_reward_error']<1e-6 and row['max_meter_error']<1e-6
            and row['input_sha256']==expected):
        raise ValueError(f"Row verification failed for {row['variant']} {row['scenario']}")
    json.dumps(row,allow_nan=False)


def ablate():
    from threading import Lock
    from experiments.v5_v2_candidates import VARIANTS
    panel,v3,v4 = references()
    files = list(dict.fromkeys([*pipeline.EVAL_FILES,SELF,CANDIDATES,str(WEIGHTS.relative_to(ROOT))]))
    fingerprints = {f:sha(ROOT/f) for f in files}
    inputs = {k:v['input_sha256'] for k,v in v4.items()}
    metrics = json.loads(METRICS.read_text())
    if metrics['export_payload_sha256']!=json.loads(WEIGHTS.read_text())['sha256']:
        raise ValueError('Export differs from selected checkpoint')
    checkpoint = OUT/'checkpoint.json'
    saved = json.loads(checkpoint.read_text()) if checkpoint.exists() else dict(sha256=fingerprints,
        archived_summary_sha256=sha(TRAIN/'ablation_summary.json'),scenario_sha256=inputs,rows=[])
    if (saved['sha256']!=fingerprints or saved['scenario_sha256']!=inputs or
        saved['archived_summary_sha256']!=sha(TRAIN/'ablation_summary.json')):
        raise ValueError('Ablation checkpoint provenance mismatch')
    if 'preflight' not in saved:
        saved['preflight'] = preflight()
        pipeline.atomic_json(checkpoint,saved)
    complete = set()
    jobs = [(name,key) for key in panel.PANEL for name in VARIANTS]
    for row in saved['rows']:
        pair = row['variant'],row['scenario']
        if pair in complete or pair not in jobs:
            raise ValueError(pair)
        validate_row(row,inputs[pair[1]])
        complete.add(pair)
    missing = [pair for pair in jobs if pair not in complete]
    lock = Lock()
    if missing or len(saved.get('v3_worst',{}))<2:
        with tempfile.TemporaryDirectory() as tmp, machines(min(3,max(1,len(missing)))) as names:
            dest = Path(tmp)
            hashes = dest/'reference_hashes.json'
            hashes.write_text(json.dumps(inputs))
            upper_path = dest/'v3_upper.json'
            upper = {}
            for cohort,file in [('Train-6','train8'),('OOD-4','ood10')]:
                archive = json.loads((ROOT/f'results/v3_diagnostic/{file}_diagnostics.json').read_text())
                selected = [r for r in archive['scenarios'] if r['scenario'] in panel.COHORTS[cohort]]
                assert all(r['policy_sha256']==sha(ROOT/'policies/energy_balanced_v3.py') and r['steps']==8640 for r in selected)
                upper[cohort] = {r['scenario']:r['comfort']['max_occupied_zone_dev_k'] for r in selected}
                assert set(upper[cohort])==set(panel.COHORTS[cohort])
            upper_path.write_text(json.dumps(upper))
            probes = [k for k in upper if k not in saved.get('v3_worst',{})]
            # Run the most expensive geometries first and spread the top-six policies
            # across machines. Prior wall times are independent of candidate outcomes.
            partitions = [[] for _ in names]
            loads = [0.]*len(names)
            def estimate(job):
                variant,key = job
                return v3[key]['wall_seconds']*saved['preflight']['latency'][variant]['median_ms']
            for job in sorted(missing,key=estimate,reverse=True):
                host = min(range(len(names)),key=loads.__getitem__)
                partitions[host].append(job)
                loads[host] += estimate(job)
            def worker(i,name):
                assigned = probes[i::len(names)]
                tasks = partitions[i]
                pipeline.deploy(name,files,[(hashes,hashes.name),(upper_path,upper_path.name)])
                body = f"""
(p/'ood10_spec.json').symlink_to(p/'results/v3_diagnostic/ood10_spec.json')
def evaluate(pair):
    run({SELF!r},'eval-worker',*pair)
with ThreadPoolExecutor(min(12,len(os.sched_getaffinity(0)))) as pool:
    probes = [pool.submit(run,{SELF!r},'v3-worst',cohort) for cohort in {assigned!r}]
    list(pool.map(evaluate,{tasks!r}))
    for probe in probes:
        probe.result()
"""
                pipeline.launch(name,pipeline.driver(body))
                def save(file):
                    row = json.loads((dest/file).read_text())
                    if file.startswith('worst_'):
                        cohort = file[6:-5]
                        assert cohort in assigned and row['archive_bounds']==upper[cohort]
                        for probe in row['probes']:
                            if probe['steps']==4032:
                                assert abs(v3[probe['scenario']]['total_score']-probe['mean_loss'])<1e-7
                        with lock:
                            saved.setdefault('v3_worst',{})[cohort] = row
                            pipeline.atomic_json(checkpoint,saved)
                        return
                    pair = row['variant'],row['scenario']
                    if pair not in tasks or row_file(*pair)!=file:
                        raise ValueError(file)
                    validate_row(row,inputs[pair[1]])
                    with lock:
                        if pair not in complete:
                            saved['rows'].append(row)
                            complete.add(pair)
                            pipeline.atomic_json(checkpoint,saved)
                files_out = [row_file(*j) for j in tasks]+['worst_'+k+'.json' for k in assigned]
                pipeline.monitor(name,files_out,dest,save)
            pipeline.distribute(names,worker)
    if complete!=set(jobs):
        raise ValueError('Incomplete pairing')
    final = sorted(saved['rows'],key=lambda r:(r['variant'],r['scenario']))
    summary = dict(steps_per_episode=4032,new_episodes=len(final),new_steps=4032*len(final),
                   rows=[*v3.values(),*v4.values(),*final],preflight=saved['preflight'],v3_worst=saved['v3_worst'])
    pipeline.atomic_json(OUT/'summary.json',summary)
    report()


def report():
    from experiments.v5_v2_candidates import VARIANTS
    panel,v3,v4 = references()
    summary = json.loads((OUT/'summary.json').read_text())
    metrics = json.loads(METRICS.read_text())
    accounting = json.loads((OUT/'compute.json').read_text())
    pre = summary['preflight']
    records = {(r['variant'],r['scenario']):r for r in summary['rows']}
    assert len(records)==110 and len(summary['rows'])==110
    names = ['V3','V4_Ref',*VARIANTS]
    totals = (*panel.SCORES,'fan','chiller','pump','gas')
    result = {}
    for cohort,keys in panel.COHORTS.items():
        table = {}
        base3,base4 = (np.mean([base[k]['total_score'] for k in keys]) for base in (v3,v4))
        for name in names:
            rows = [records[name,k] for k in keys]
            m = {field:float(np.mean([r[field] for r in rows])) for field in totals}
            delta = np.array([r['total_score']-v4[r['scenario']]['total_score'] for r in rows])
            m.update(delta_v4_pct=100*(m['total_score']/base4-1),delta_v3_pct=100*(m['total_score']/base3-1),
                     wtl=[int((delta<-1e-10).sum()),int((abs(delta)<=1e-10).sum()),int((delta>1e-10).sum())],
                     simultaneous_reheat_kwh=sum(r['simultaneous_reheat_kwh'] for r in rows))
            if name=='V3':
                peaks = summary['v3_worst']
                m['worst_dev_k'] = peaks[cohort]['worst_k'] if cohort in peaks else max(p['worst_k'] for p in peaks.values())
            else:
                m['worst_dev_k'] = max(r['worst_dev_k'] for r in rows)
                m['time_delta_v4'] = {sl:float(np.mean([r['tod'][sl]-v4[r['scenario']]['tod'][sl] for r in rows]))
                                      for sl in rows[0]['tod']}
                m['observer_mae'] = {}
                for sl in rows[0]['observer']:
                    n = sum(r['observer'][sl]['zone_samples'] for r in rows)
                    m['observer_mae'][sl] = {k:sum(r['observer'][sl][k] for r in rows)/n if n else None
                                            for k in ('dual_slab','arx','neural')}
                    m['observer_mae'][sl]['zone_samples'] = n
            table[name] = m
        result[cohort] = table
    pipeline.atomic_json(OUT/'comparison.json',result)
    lines = ['# Task 009 paired V5 evaluation','']
    def heading(s):
        lines.extend(['','## '+s,''])
    def table(columns,rows):
        lines.extend(['','| '+' | '.join(columns)+' |','| '+' | '.join(['---']*len(columns))+' |'])
        lines.extend('| '+' | '.join(map(str,r))+' |' for r in rows)
        lines.append('')
    def short(name):
        return name.split('_',2)[1] if name in VARIANTS else name
    def pct(value):
        return f'{value:+.3f}%'
    train,ood,combined = (result[c] for c in panel.COHORTS)
    lead = min(VARIANTS,key=lambda v:train[v]['total_score'])
    promoted = train[lead]['delta_v4_pct']<0 and ood[lead]['delta_v4_pct']<0
    conclusion = (f'Advance {lead} to standalone 30-Train and 10-OOD verification.' if promoted
                  else 'Retain frozen V4 for deployment.')
    lines.append(f"{conclusion} The Train-6 leader, {lead}, changed mean loss by {pct(train[lead]['delta_v4_pct'])} "
                 f"on Train-6, {pct(ood[lead]['delta_v4_pct'])} on OOD-4 and {pct(combined[lead]['delta_v4_pct'])} on Combined-10.")
    lines.append('The freeze decision ranks candidates on Train-6 and checks the leading candidate on OOD-4. '
                 'The four OOD scenarios have now been evaluated. They are part of the proposed ten-scenario verification.')
    heading('Paired simulator losses')
    lines.append('Each scenario contributes 4,032 five-minute actions and receives equal weight. Lower loss is better. '
                 'Fan, chiller, pump and gas are contributions to energy plus carbon loss. SimRh sums simultaneous-reheat '
                 'kWh across the cohort. Worst K is the largest excursion of an occupied zone. W/T/L uses a 1e-10 loss tolerance.')
    for c,vs in result.items():
        lines.extend(['','### '+c,''])
        table(['Variant','Total','Δ vs V4','Δ vs V3','Comfort','Energy','Carbon','Fan','Chiller','Pump','Gas','SimRh kWh','Worst K','W/T/L vs V4'],
              [[short(n),f"{m['total_score']:.8f}",pct(m['delta_v4_pct']),pct(m['delta_v3_pct']),
                *[f'{m[k]:.8f}' for k in totals[1:]],f"{m['simultaneous_reheat_kwh']:.2f}",
                f"{m['worst_dev_k']:.4f}",'/'.join(map(str,m['wtl']))] for n,m in vs.items()])
    heading('Time-of-day paired loss changes')
    lines.append('Each cell divides the change in the indicated action-clock window by all 4,032 episode steps.')
    slices = ['02:00–04:55','05:00–05:50','05:55','06:00–06:55','07:00–18:55']
    table(['Cohort','Variant',*slices],[[c,short(v),*[f"{vs[v]['time_delta_v4'][s]:+.8f}" for s in slices]]
                                        for c,vs in result.items() for v in VARIANTS])
    heading('Paired scenarios for the leading variants')
    winners = sorted([v for v in VARIANTS if combined[v]['delta_v4_pct']<0],key=lambda v:combined[v]['total_score'])[:3]
    if len(winners)<3:
        lines.append(f'{len(winners)} candidates reduced Combined-10 mean loss. The table also shows the closest remaining candidates.')
        winners = sorted(VARIANTS,key=lambda v:combined[v]['total_score'])[:3]
    table(['Scenario','V3','V4',*[col for v in winners for col in (short(v),'Δ vs V4')]],
          [[k,f"{v3[k]['total_score']:.8f}",f"{v4[k]['total_score']:.8f}",
            *[value for v in winners for value in (f"{records[v,k]['total_score']:.8f}",
                pct(100*(records[v,k]['total_score']/v4[k]['total_score']-1)))]] for k in panel.PANEL])
    heading('Closed-loop causal observer MAE')
    lines.append('Absolute errors are pooled across valid zone observations before fitting. Temperatures are in K. '
                 'Each observer is scored on the same executed commands within each variant.')
    table(['Cohort','Variant','Slice','Zone-steps','Dual-Slab','ARX','Neural'],
          [[c,short(v),s,m['zone_samples'],*[f'{m[k]:.6f}' if m[k] is not None else '—' for k in ('dual_slab','arx','neural')]]
           for c,vs in result.items() for v in names[1:] for s,m in vs[v]['observer_mae'].items()])
    heading('Local inference and export checks')
    lines.append(f"Forty zones and four AHUs on the seed-900 composite building. Each policy drove its own simulator "
                 f"for 24 warm-up and 288 timed steps. Six simultaneous candidate predictions took {pre['six_candidate_group_ms']:.4f} ms "
                 f"per AHU (median). The largest local PyTorch / base NumPy error was {max(pre['torch_parity'].values()):.3g}. "
                 f"The optimized NumPy path differed from base NumPy by at most {pre['optimized_numpy_error']:.3g}.")
    table(['Variant','Median ms','Occupied median ms','P95 ms'],
          [[v,*[f'{s[k]:.3f}' for k in ('median_ms','occupied_median_ms','p95_ms')]] for v,s in pre['latency'].items()])
    heading('Advisor training and calibration')
    counts = {split:{k:sum(e['windows'][k] for e in metrics['input_episodes'] if e['split']==split)
                     for k in metrics['lengths']} for split in ('train','val')}
    lines.append(f"Training used {counts['train']['morning']} morning and {counts['train']['daytime']} daytime windows in "
                 f"18 episodes. The four held-out proc_b8/proc_b9 episodes supplied {counts['val']['morning']} morning and "
                 f"{counts['val']['daytime']} daytime windows. Each window is confined to one episode, with 120 or 156 steps. "
                 f"Only the advisor received gradients. All weather, zone and normalization arrays matched the Task 008 export exactly.")
    table(['Validation window','V4 surrogate','Epoch 0',f"Epoch {metrics['best_epoch']}"],
          [[k,*[f'{metrics[s][k]:.9f}' for s in ('baseline','epoch_zero','best')]] for k in metrics['best']])
    d = metrics['native_diagnostics']
    table(['Fixed training-building window','Start index','Simulator V4','Task 008 surrogate','V2 surrogate','Δ absolute gap'],
          [[r['key']+' '+r['kind'],r['start'],f"{r['actual_v4']:.7f}",f"{r['task008']:.7f}",f"{r['v2']:.7f}",
            f"{r['v2_absolute_gap']-r['task008_absolute_gap']:+.7f}"] for r in d['rows']])
    lines.append(f"The four-window mean absolute gap changed from {d['mean_absolute_gap']['task008']:.6f} to "
                 f"{d['mean_absolute_gap']['v2']:.6f}. Both morning gaps decreased and both daytime gaps increased. "
                 "The diagnostic replays the first unperturbed occupied weekday in each official training episode. "
                 "Both surrogates use identical windows, initial states and an 80 W evaluation temperature. "
                 "Frozen initial observer coefficients and a compact differentiable operating grid remain approximations. "
                 f"The maximum replay-to-corpus state difference was {max(r['max_replay_state_difference_k'] for r in d['rows']):.5f} K.")
    heading('Compute, pairing and shutdown')
    final_sessions = pipeline.retry(lambda:pipeline.cli('sessions'))
    if 'No active sessions found on server.' not in final_sessions:
        raise RuntimeError(final_sessions)
    table(['Stage','VM','Accelerator','Allocated minutes','Allocation outcome'],
          [[a['kind'],vm['name'],vm['accelerator'],f"{(vm['stopped_at']-vm['allocated_at'])/60:.2f}" if 'stopped_at' in vm else '—',
            'released' if 'stopped_at' in vm else 'allocation unsuccessful'] for a in accounting for vm in a['machines']])
    for a in accounting:
        lines.append(f"- {a['kind']} stage took {a['wall_seconds']/60:.2f} wall minutes. "
                     f"{a['usage_before'].splitlines()[0]} before. {a['usage_after'].splitlines()[0]} after.")
    new_rows = [r for r in summary['rows'] if r['variant'] in VARIANTS]
    lines.extend(['',f"All 90 new episodes passed bounded-action, finite-step and scenario input SHA-256 checks. "
                  f"Across {summary['new_steps']:,} steps, maximum reward error was {max(r['max_reward_error'] for r in new_rows):.3g} "
                  f"and maximum meter error was {max(r['max_meter_error'] for r in new_rows):.3g}. "
                  "The archived Task 008 V4 rows matched the checkpoint, evaluator and native input hashes. "
                  "V3 loss and meter values come from the archived 14-day paired records. For V3 worst K, "
                  "dedicated frozen-policy prefix replays used the archived 30-day maxima as upper bounds.",
                  '',f'Final Colab query returned `{final_sessions}`.'])
    (OUT/'report.md').write_text('\n'.join(lines)+'\n')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('stage',choices=('all','train','ablate','preflight','report','eval-worker','v3-worst'))
    parser.add_argument('args',nargs='*')
    args = parser.parse_args()
    signal.signal(signal.SIGTERM,lambda *_:sys.exit(143))
    if args.stage=='eval-worker':
        return eval_job(*args.args)
    if args.stage=='v3-worst':
        return v3_worst(*args.args)
    OUT.mkdir(parents=True,exist_ok=True)
    if args.stage=='train' or (args.stage=='all' and not (METRICS.exists() and WEIGHTS.exists())):
        train_colab()
    if args.stage in ('all','ablate'):
        ablate()
    elif args.stage=='preflight':
        print(json.dumps(preflight(),indent=2))
    elif args.stage=='report':
        report()


if __name__=='__main__':
    main()
