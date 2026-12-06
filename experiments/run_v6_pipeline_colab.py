"""Orchestrate isolated collection, training, calibration and paired evaluation."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from hashlib import sha256
import json
from pathlib import Path
import os
import random
import re
import subprocess
import tempfile
import zipfile
from threading import Lock

import numpy as np
import signal
import sys
import time
import uuid

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments import run_v5_pipeline_colab as remote
from experiments import v6_dagger_worker as data

OUT = data.OUT
SELF = 'experiments/run_v6_pipeline_colab.py'
COLLECT_FILES = [*remote.CPU_FILES, 'policies/energy_balanced_v5.py', 'experiments/v6_dagger_worker.py',
                 'results/v5_gpu_train/corpus/buildings.json']


@contextmanager
def machines(count, gpu=False):
    attempts, active = [], []
    record = dict(kind='GPU' if gpu else 'high-memory CPU', machines=attempts,
                  usage_before=remote.cli('usage'), started=time.time())
    try:
        for _ in range(count):
            for accelerator in (('L4','T4') if gpu else ('CPU',)):
                name = 'sb011_' + uuid.uuid4().hex[:9]
                item = dict(name=name, accelerator=accelerator)
                attempts.append(item)
                try:
                    remote.cli('new', '-s', name, *(['--gpu', accelerator] if gpu else ['--high-mem']))
                except Exception as exc:
                    item['allocation_error'] = str(exc)[-600:]
                    if f'[{name}]' in remote.retry(lambda: remote.cli('sessions')):
                        remote.retry(lambda: remote.cli('stop', '-s', name))
                    if accelerator == 'L4':
                        continue
                    if active and not gpu:
                        break
                    raise
                item['allocated_at'] = time.time()
                active.append(name)
                print('Allocated', name, accelerator, flush=True)
                break
            if name not in active:
                break
        yield active
    finally:
        errors = []
        for item in attempts:
            name = item['name']
            try:
                if f'[{name}]' in remote.retry(lambda: remote.cli('sessions')):
                    item['stop'] = remote.retry(lambda: remote.cli('stop', '-s', name))
                    item['stopped_at'] = time.time()
            except Exception as exc:
                errors.append(str(exc))
        record.update(sessions=remote.retry(lambda: remote.cli('sessions')), errors=errors,
                      elapsed_seconds=time.time()-record['started'], usage_after=remote.retry(lambda: remote.cli('usage')))
        path = OUT/'compute.json'
        remote.atomic_json(path, [*(json.loads(path.read_text()) if path.exists() else []), record])
        print(record['sessions'], flush=True)
        if errors or 'No active sessions found on server.' not in record['sessions']:
            raise RuntimeError('Shutdown verification failed')


def launch(host,body):
    """An interrupted acknowledgement may arrive after the process already started."""
    source = remote.driver(body)
    code = f"""
from pathlib import Path
import fcntl, os, subprocess, sys
p=Path('/content/work')
with (p/'launch.lock').open('w') as lock:
    fcntl.flock(lock,fcntl.LOCK_EX)
    marker=p/'driver.pid'
    if not marker.exists():
        (p/'driver.py').write_text({source!r})
        with (p/'driver.log').open('w') as log:
            proc=subprocess.Popen([sys.executable,'-u','driver.py'],cwd=p,stdout=log,stderr=subprocess.STDOUT,
                start_new_session=True,env=dict(os.environ,OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',
                OPENBLAS_NUM_THREADS='1',PYTHONHASHSEED='0',PYTHONPATH=str(p)))
        marker.write_text(str(proc.pid))
    print('Worker PID',marker.read_text())
"""
    remote.retry(lambda:remote.remote(host,code,timeout=40))


def collect():
    data.audit()
    data.DAGGER.mkdir(parents=True, exist_ok=True)
    pending = [k for k in data.EPISODES if not (data.DAGGER/data.filename(k)).exists()]
    if not pending:
        return
    def runner(i, name):
        keys = pending[i::len(names)]
        remote.deploy(name, COLLECT_FILES)
        body = f"""
def collect_one(key):
    run('experiments/v6_dagger_worker.py',key,out)
with ThreadPoolExecutor(5) as pool:
    list(pool.map(collect_one,{keys!r}))
"""
        launch(name,body)
        remote.monitor(name, [data.filename(k) for k in keys], data.DAGGER)
    with machines(min(3,len(pending))) as names:
        remote.distribute(names, runner)


GPU_FILES = [*COLLECT_FILES,'experiments/v5_train_gpu.py','experiments/v5_v2_train_gpu.py',
             'experiments/v6_train_gpu.py','experiments/v6_models.py','results/v5_gpu_train/v5_weights_v2.json',
             *(f'starter-kit/smart_buildings/weather/{k}.yaml' for k in sorted(data.old.ALLOWED))]
SIM_FILES = [*COLLECT_FILES, SELF, 'experiments/v6_models.py','experiments/v6_candidates.py',
             'experiments/run_v5_pipeline_colab.py','experiments/run_v5_v2_ablate_colab.py',
             'experiments/run_v4_ablations_colab.py','experiments/v4_ablation_candidates.py',
             'experiments/diag_v3_worker.py','experiments/v4_full_worker.py',
             'policies/energy_balanced_v3.py','colab_tools/run_colab_eval.py','results/v6_gpu_train/v6_weights.json']
SPEC = 'results/v3_diagnostic/ood10_spec.json'
SPEC_SHA = '8928831337cd69741402c92b01a396e3264e55e1266b2087e107376cbed1774b'


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def train():
    from experiments.v6_models import V6NeuralRuntime
    specs = data.audit()
    files = []
    frozen = json.loads((data.LEGACY.parent/'training_checkpoints/inputs.json').read_text())
    for source,keys in ((data.LEGACY,data.old.EPISODES),(data.DAGGER,data.EPISODES)):
        for key in keys:
            path = source/data.filename(key)
            with np.load(path,allow_pickle=False) as d:
                if (d['key'].item(),d['split'].item(),int(d['seed']),int(d['steps'])) != (
                        key,data.split(key),data.approved_seed(key,specs),2880):
                    raise ValueError(f'Unexpected {source.name} metadata {key}')
            files.append(path)
            if source==data.LEGACY:
                files.append(source/('labels_'+path.name))
    identity = {str(f.relative_to(ROOT)):digest(f) for f in [*files,*(ROOT/f for f in GPU_FILES)]}
    for file,d in identity.items():
        if file.startswith('results/v5_gpu_train/corpus/') and frozen[file]!=d:
            raise ValueError(f'Archived training input changed {file}')
    marker = OUT/'training_inputs.json'
    if marker.exists() and json.loads(marker.read_text())!=identity:
        raise ValueError('Training inputs changed since collection')
    remote.atomic_json(marker,identity)
    def verify():
        w = json.loads((OUT/'v6_weights.json').read_text())
        V6NeuralRuntime(w)
        m = json.loads((OUT/'training_metrics.json').read_text())
        if (digest(OUT/'v6_weights.json')!=m['file_sha256'] or m['payload_sha256']!=w['sha256']
            or max(m['parity'].values())>=5e-4 or (OUT/'v6_weights.json').stat().st_size>=300000):
            raise ValueError('Invalid GPU export')
    if (OUT/'training_metrics.json').exists() and (OUT/'v6_weights.json').exists():
        verify()
        return
    with tempfile.TemporaryDirectory() as tmp:
        packs = []
        # Split incompressible archives to bound each Colab API request.
        for i,path in enumerate(files):
            with path.open('rb') as stream:
                chunks = []
                while chunk := stream.read(5*1024**2):
                    part = Path(tmp)/f'p{i:03d}_{len(chunks):03d}'
                    part.write_bytes(chunk)
                    chunks.append(part)
                packs.append((str(path.relative_to(ROOT)),chunks))
        with machines(1,gpu=True) as (name,):
            stages = ['zone_801.pt','zone_802.pt','zone_803.pt','advisor_pre.pt','advisor_day.pt']
            cache = OUT/'checkpoints'
            cache.mkdir(exist_ok=True)
            remote.deploy(name,GPU_FILES,[(cache/f,'output/'+f) for f in stages if (cache/f).exists()],sim=False)
            chunks = [f for _,parts in packs for f in parts]
            def upload(f):
                remote.retry(lambda:remote.cli('upload','-s',name,f,remote.WORK+'/'+f.name,timeout=100))
            with ThreadPoolExecutor(7) as pool:
                list(pool.map(upload,chunks))
            layout = [(dest,[f.name for f in parts],identity[dest]) for dest,parts in packs]
            body = f"""
import hashlib
for dest,chunks,digest in {layout!r}:
    path=p/dest
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('wb') as stream:
        for part in chunks:
            stream.write((p/part).read_bytes())
            (p/part).unlink()
    if hashlib.sha256(path.read_bytes()).hexdigest()!=digest:
        raise ValueError('GPU input hash mismatch '+dest)
run('experiments/v6_train_gpu.py',out)
"""
            launch(name,body)
            def keep(file):
                if file in stages:
                    (OUT/file).replace(cache/file)
            remote.monitor(name,[*stages,'training_metrics.json','v6_weights.json'],OUT,keep)
    verify()


def grid():
    from experiments.v6_candidates import NOMINAL
    return [dict(NOMINAL,**delta) for delta in ({},{'prestart_scale':.85},{'prestart_scale':1.15},
        {'day_scale':0.},{'day_scale':.5},{'calib_margin_weight':0.},{'calib_margin_weight':.75},
        {'topk_trigger_mode':'simrh_morning_only'})]


def calibration_episode(name,key,folder):
    from smart_buildings import evaluate as ev
    from experiments.v6_candidates import V6_C6_FullCombo
    from experiments.run_v4_ablations_colab import check_action
    from experiments.v4_full_worker import input_hashes
    idx = int(name.removeprefix('grid'))
    random.seed(0)
    np.random.seed(0)
    env = ev.load_hybrid_environment(folder/'config.gin')
    env.metrics_path = None
    env._occupancy_normalization_constant = 125.
    spec = env.action_spec()
    policy = V6_C6_FullCombo(ev.create_building_meta_data(env,folder),spec,config=grid()[idx])
    obs,_ = env.reset()
    total = 0.
    for step in range(4032):
        action = policy.get_action(obs)
        check_action(action,spec)
        obs,reward,done,truncated,_ = env.step(ev.validate_action(action,spec))
        if not np.isfinite(reward) or (step!=4031 and (done or truncated)):
            raise ValueError(f'Invalid calibration step {name} {key} {step}')
        total -= float(reward)
    return dict(variant=name,scenario=key,total_score=total/4032,steps=4032,finite_reward_steps=4032,
                bounded_action_steps=4032,input_sha256=input_hashes(folder,data.old.KIT))


def paired_episode(name,key,folder,steps=4032):
    from collections import Counter,deque
    import math
    import random
    import numpy as np
    from smart_buildings import evaluate as ev
    from experiments import diag_v3_worker as diag
    from experiments.v4_full_worker import input_hashes
    from experiments.v6_candidates import VARIANTS,WEIGHTS
    from experiments.v6_models import V6NeuralRuntime,features38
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
    from policies.energy_balanced_v5 import EMBEDDED_WEIGHTS_JSON
    net = V5NeuralRuntime(json.loads(EMBEDDED_WEIGHTS_JSON))
    ensemble = V6NeuralRuntime(json.loads(WEIGHTS.read_text()))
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
            ex = features38(x,metadata[-2]['water_k'],metadata[-2]['occ_ratio'])
            ensemble_t = frame['T_old']+ensemble.dynamics(ex,p.zone_ahu)[:,0]
            valid = np.abs(t-frame['T_old'])<=8
            err = np.stack([frame['ref_pred'],frame['arx_pred'],neural,ensemble_t])-t
            if not np.isfinite(err).all():
                raise ValueError('Nonfinite held-back prediction')
            for sl,mask in [('overall',valid),('morning',valid&(5<=metadata[-2]['hour']<7)),
                            ('on_to_off',valid&(x[:,18]>0))]:
                rec = observer[sl]
                rec['zone_samples'] += int(mask.sum())
                for label,arr in zip(('dual_slab','arx','v5_single','v6_ensemble'),err):
                    rec[label] += float(np.abs(arr[mask]).sum())
        history.append(p._temperature(obs,p.outside_obs[0],'outside_air_temperature_sensor',290.))
        forecasts.append(net.weather(weather_features(history,hour)))
        metadata.append(meta)
        before = sim.building.get_zone_average_temps()
        outside = sim._weather_controller.get_current_temp(sim.current_timestamp)
        raw = p.get_action(obs)
        meta['occ_ratio'] = meta['occ_total']/max(1,p.max_obs_occ)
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



def worker(stage,name,key):
    from experiments import diag_v3_worker as diag
    from experiments import run_v5_v2_ablate_colab as previous
    from experiments.v6_candidates import VARIANTS
    diag.remote_setup()
    if stage=='calibration':
        import yaml
        specs = data.audit()
        seed = data.approved_seed(key,specs,calibration=True)
        building = key.split('/')[0]
        if name not in [f'grid{i}' for i in range(len(grid()))] or yaml.safe_load(
                (data.old.KIT/'smart_buildings/buildings'/f'{building}.yaml').read_text())['seed']!=seed:
            raise ValueError('Calibration input mismatch')
        row = calibration_episode(name,key,data.old.KIT/'smart_buildings/training_scenarios'/key)
    else:
        from experiments import run_v4_ablations_colab as panel
        if name not in VARIANTS or key not in panel.PANEL or digest(ROOT/SPEC)!=SPEC_SHA:
            raise ValueError('Invalid final panel')
        row = paired_episode(name,key,previous.paired_folder(key))
    remote.atomic_json(ROOT/'output'/previous.row_file(name,key),row)


def run_panel(stage):
    from experiments import run_v5_v2_ablate_colab as previous
    from experiments.v6_candidates import VARIANTS
    from experiments.v4_full_worker import input_hashes
    files = SIM_FILES.copy()
    if stage=='calibration':
        keys = data.CALIBRATION
        names = [f'grid{i}' for i in range(len(grid()))]
        inputs = {k:input_hashes(data.old.KIT/'smart_buildings/training_scenarios'/k,data.old.KIT) for k in keys}
    else:
        if digest(ROOT/SPEC)!=SPEC_SHA:
            raise ValueError('Frozen OOD manifest digest mismatch')
        panel,v3,v4 = previous.references()
        keys,names = panel.PANEL,list(VARIANTS)
        inputs = {k:v4[k]['input_sha256'] for k in keys}
        files.extend((SPEC,'results/v6_gpu_train/calibration.json'))
    expected = [(n,k) for k in keys for n in names]
    fingerprint = {f:digest(ROOT/f) for f in files}
    checkpoint = OUT/(stage+'_checkpoint.json')
    saved = json.loads(checkpoint.read_text()) if checkpoint.exists() else dict(sha256=fingerprint,inputs=inputs,rows=[])
    if saved['sha256']!=fingerprint or saved['inputs']!=inputs:
        raise ValueError(f'{stage} checkpoint input mismatch')
    seen = set()
    def validate(row):
        pair = row['variant'],row['scenario']
        if pair not in expected or pair in seen or row['input_sha256']!=inputs[pair[1]] or not np.isfinite(row['total_score']):
            raise ValueError(f'Invalid {stage} row {pair}')
        if not row['steps']==row['bounded_action_steps']==row['finite_reward_steps']==4032:
            raise ValueError(f'Invalid step counts {pair}')
        if stage=='ablation':
            previous.validate_row(row,inputs[pair[1]])
        seen.add(pair)
    for row in saved['rows']:
        validate(row)
    pending = [pair for pair in expected if pair not in seen]
    if pending:
        lock = Lock()
        with tempfile.TemporaryDirectory() as tmp, machines(min(len(pending),3)) as hosts:
            dest = Path(tmp)
            hashes = dest/'reference_hashes.json'
            hashes.write_text(json.dumps(inputs))
            def execute(i,host):
                tasks = pending[i::len(hosts)]
                remote.deploy(host,files,[(hashes,hashes.name)])
                link = "(p/'ood10_spec.json').symlink_to(p/'results/v3_diagnostic/ood10_spec.json')" if stage=='ablation' else ''
                body = f"""
{link}
def one(pair):
    run({SELF!r},'worker',{stage!r},*pair)
with ThreadPoolExecutor(min(10,len(os.sched_getaffinity(0)))) as pool:
    list(pool.map(one,{tasks!r}))
"""
                launch(host,body)
                def save(file):
                    row = json.loads((dest/file).read_text())
                    if previous.row_file(row['variant'],row['scenario'])!=file:
                        raise ValueError(file)
                    with lock:
                        validate(row)
                        saved['rows'].append(row)
                        remote.atomic_json(checkpoint,saved)
                remote.monitor(host,[previous.row_file(*pair) for pair in tasks],dest,save)
            remote.distribute(hosts,execute)
    if seen!=set(expected):
        raise ValueError(f'Incomplete {stage}')
    if stage=='calibration':
        table = [dict(configuration=c,mean_loss=float(np.mean([r['total_score'] for r in saved['rows'] if r['variant']==f'grid{i}'])),
                      scenarios={r['scenario']:r['total_score'] for r in saved['rows'] if r['variant']==f'grid{i}'})
                 for i,c in enumerate(grid())]
        best = min(table,key=lambda r:r['mean_loss'])
        result = dict(best=best['configuration'],mean_loss=best['mean_loss'],table=table,scenarios=list(keys),steps=4032)
        remote.atomic_json(OUT/'calibration.json',result)
        metrics = json.loads((OUT/'training_metrics.json').read_text())
        remote.atomic_json(OUT/'training_metrics.json',dict(metrics,closed_loop_calibration=result))
    else:
        rows = sorted(saved['rows'],key=lambda r:(r['variant'],r['scenario']))
        remote.atomic_json(OUT/'ablation_summary.json',dict(rows=[*v3.values(),*v4.values(),*rows],
            steps_per_episode=4032,new_steps=90*4032,new_episodes=len(rows),inputs=inputs,ood_spec_sha256=SPEC_SHA))
def latency(weights=None,names=None):
    from contextlib import chdir
    from datetime import datetime,timedelta
    import yaml
    from smart_buildings import evaluate as ev,run_floor_generator as fg
    from smart_buildings.smart_control.utils import scenario_generator as sg
    from experiments.v6_candidates import VARIANTS
    from experiments.run_v4_ablations_colab import check_action
    rows = {}
    with tempfile.TemporaryDirectory() as tmp,chdir(data.old.KIT):
        source = Path(tmp)/'building.yaml'
        source.write_text(yaml.safe_dump(fg.build_config(900,'latency_40','composite')))
        folder = Path(sg.generate_scenario_from_config(sg.load_scenario_from_parts(str(source),'denver_2',tmp))['output_dir'])
        gin = folder/'config.gin'
        def monday(match):
            start = datetime.fromisoformat(match[1])+timedelta(days=1,hours=-5)
            return f"start_timestamp = '{start:%Y-%m-%d %H:%M}'"
        gin.write_text(re.sub(r"start_timestamp = '([^']+)'",monday,gin.read_text(),count=1))
        for name in names or VARIANTS:
            random.seed(0)
            np.random.seed(0)
            env = ev.load_hybrid_environment(gin)
            env.metrics_path = None
            spec = env.action_spec()
            opts = dict(weights=weights,config={}) if weights is not None else {}
            policy = VARIANTS[name](ev.create_building_meta_data(env,folder),spec,**opts)
            if policy.n_zones!=40:
                raise ValueError('Unexpected timing geometry')
            obs,_ = env.reset()
            elapsed,hours = [],[]
            for i in range(312):
                h = policy._hour(obs)
                t = time.perf_counter_ns()
                action = policy.get_action(obs)
                duration = (time.perf_counter_ns()-t)*1e-6
                check_action(action,spec)
                if i>=24:
                    elapsed.append(duration)
                    hours.append(h)
                obs,r,done,truncated,_ = env.step(ev.validate_action(action,spec))
                if not np.isfinite(r) or done or truncated:
                    raise ValueError('Invalid timing rollout')
            mask = (np.array(hours)>=6)&(np.array(hours)<19)
            rows[name] = dict(median_ms=float(np.median(elapsed)),p95_ms=float(np.percentile(elapsed,95)),
                              occupied_median_ms=float(np.median(np.array(elapsed)[mask])))
            print(name,rows[name],flush=True)
    return dict(variants=rows,zones=40,warmup=24,steps=288,seed=900,strip='denver_2',numpy=np.__version__)


def report():
    from experiments import run_v5_v2_ablate_colab as previous
    from experiments.v6_candidates import VARIANTS
    panel,_,_ = previous.references()
    summary = json.loads((OUT/'ablation_summary.json').read_text())
    training = json.loads((OUT/'training_metrics.json').read_text())
    timing = json.loads((OUT/'latency.json').read_text())
    accounts = json.loads((OUT/'compute.json').read_text())
    records = {(r['variant'],r['scenario']):r for r in summary['rows']}
    names = ['V3','V4_Ref',*VARIANTS]
    if set(records)!={(n,k) for n in names for k in panel.PANEL}:
        raise ValueError('Incomplete final pairing')
    v3_worst = json.loads((previous.OUT/'summary.json').read_text())['v3_worst']
    fields = (*panel.SCORES,'fan','chiller','pump','gas')
    comparison = {}
    for cohort,keys in panel.COHORTS.items():
        table = {}
        for name in names:
            rows = [records[name,k] for k in keys]
            m = {f:float(np.mean([r[f] for r in rows])) for f in fields}
            for base in ('V3','V4_Ref','V5_Ref'):
                ref = [records[base,k]['total_score'] for k in keys]
                m['delta_pct_'+base] = 100*(m['total_score']/np.mean(ref)-1)
            d = np.array([r['total_score']-records['V5_Ref',r['scenario']]['total_score'] for r in rows])
            m.update(wtl=[int((d<-1e-10).sum()),int((abs(d)<=1e-10).sum()),int((d>1e-10).sum())],
                     simultaneous_reheat_kwh=sum(r['simultaneous_reheat_kwh'] for r in rows))
            if name=='V3':
                m['worst_dev_k'] = v3_worst[cohort]['worst_k'] if cohort in v3_worst else max(r['worst_k'] for r in v3_worst.values())
            else:
                m['worst_dev_k'] = max(r['worst_dev_k'] for r in rows)
                m['time_delta'] = {s:float(np.mean([r['tod'][s]-records['V5_Ref',r['scenario']]['tod'][s] for r in rows]))
                                   for s in records['V5_Ref',keys[0]]['tod']}
            if name in VARIANTS:
                m['observer_mae_k'] = {}
                for sl in rows[0]['observer']:
                    n = sum(r['observer'][sl]['zone_samples'] for r in rows)
                    m['observer_mae_k'][sl] = {f:sum(r['observer'][sl][f] for r in rows)/n for f in
                                               ('dual_slab','arx','v5_single','v6_ensemble')}
            table[name] = m
        comparison[cohort] = table
    remote.atomic_json(OUT/'ablation_comparison.json',comparison)
    top = sorted((k for k in VARIANTS if k!='V5_Ref'),key=lambda k:comparison['Train-6'][k]['total_score'])[:3]
    eligible = [k for k in VARIANTS if k!='V5_Ref' and timing['variants'][k]['median_ms']<4]
    train_pick = min(eligible,key=lambda k:comparison['Train-6'][k]['total_score']) if eligible else None
    winner = train_pick if train_pick and all(comparison[c][train_pick]['delta_pct_V5_Ref']<0
                                              for c in ('Train-6','OOD-4')) else None
    lines = ['# Task 011 · V6 DAgger and paired ablation','']
    def section(title):
        lines.extend(['','## '+title,''])
    def table(cols,rows):
        lines.extend(['| '+' | '.join(cols)+' |','| '+' | '.join(['---']*len(cols))+' |'])
        for r in rows:
            lines.append('| '+' | '.join(map(str,r))+' |')
    if winner:
        lines.append(f"Recommend {winner} for standalone freeze and full verification. Paired mean loss changed by "
                     f"{comparison['Train-6'][winner]['delta_pct_V5_Ref']:+.3f}% on Train-6 and "
                     f"{comparison['OOD-4'][winner]['delta_pct_V5_Ref']:+.3f}% on OOD-4. "
                     "Train-6 mean loss and the local latency gate determined the candidate. "
                     "OOD-4 provided the paired generalization check.")
    else:
        lines.append(f'Retain frozen V5. The training-selected configuration ({train_pick}) did not pass both paired cohort gates.' if train_pick else 'Retain frozen V5. Every configuration missed the local latency gate.')
    section('Corpus isolation')
    manifest = training['episodes']
    for split in ('train','val'):
        subset = [m for m in manifest if m['split']==split]
        seeds = sorted({m['seed'] for m in subset})
        strips = sorted({m['key'].split('/')[1] for m in subset})
        if set(seeds)&data.old.BANNED_SEEDS or set(strips)&data.old.FORBIDDEN:
            raise ValueError('Corpus leakage')
        lines.extend([f"{split.capitalize()} used {len(subset)} episodes with seeds {seeds} and strips {', '.join(strips)}.",''])
    lines.append(f"Calibration used six official scenarios. Training and calibration seed overlap with the five frozen seeds "
                 f"was empty, as was strip overlap with the eight excluded strips. The frozen panel digest was `{SPEC_SHA}`.")
    section('Training and native simulator checks')
    lines.append(f"The three thermal members contain {training['parameter_count']:,} parameters. The {training['weight_json_bytes']:,}-byte "
                 f"export has SHA-256 `{training['file_sha256']}`. Maximum PyTorch versus NumPy error was {max(training['parity'].values()):.3g}.")
    lines.append('')
    table(['Held-out slice','Zones × steps','Dual-slab K','ARX K','V5 single K','V6 ensemble K'],
          [(sl,v['zone_samples'],*(f"{v[k]:.6f}" for k in ('dual_slab','arx','v5_single','prediction'))) for sl,v in training['validation_mae_k'].items()])
    for k in ('pre','day'):
        h = training['heads'][k]
        checks = [r for r in training['native_checks'] if r['head']==k]
        lines.extend(['',f"{k.capitalize()} used {h['train_windows']} training and {h['validation_windows']} validation windows of {h['steps']} steps. "
                      f"Epoch {h['best_epoch']} minimized validation loss. Across {len(checks)} occupied V5 diagnostic windows, native mean loss "
                      f"was {np.mean([r['native_v5'] for r in checks]):.6f}, surrogate mean loss was "
                      f"{np.mean([r['surrogate_v5'] for r in checks]):.6f}, and mean absolute window gap was {np.mean([abs(r['gap']) for r in checks]):.6f}."])
    section('Closed-loop calibration')
    cal = training['closed_loop_calibration']
    table(['Prestart scale','Day scale','Calibration weight','Top-K trigger','Six-scenario loss'],
          [(*r['configuration'].values(),f"{r['mean_loss']:.9f}") for r in cal['table']])
    lines.extend(['',f"Selected settings were `{json.dumps(cal['best'])}`. Three calibration scenarios recur in Train-6."])
    for cohort,vs in comparison.items():
        section(cohort)
        lines.extend(['Scores and subsystem contributions are mean losses per step. SimRh is total simultaneous reheat across scenarios.',''])
        table(['Policy','Total','Δ V5 %','Δ V4 %','Δ V3 %','Comfort','Energy','Carbon','Fan','Chiller','Pump','Gas','SimRh kWh','Worst K','W/T/L vs V5'],
              [(n,f"{m['total_score']:.9f}",*(f"{m['delta_pct_'+b]:+.3f}" for b in ('V5_Ref','V4_Ref','V3')),
                *(f'{m[f]:.7f}' for f in fields[1:]),f"{m['simultaneous_reheat_kwh']:.1f}",f"{m['worst_dev_k']:.3f}",
                '/'.join(map(str,m['wtl']))) for n,m in vs.items()])
    section('Paired time-of-day loss change against fresh V5')
    slots = ['02:00–04:55','05:00–05:50','05:55','06:00–06:55','07:00–18:55']
    lines.extend(['Each window contribution uses all 4,032 episode steps as its denominator.',''])
    table(['Cohort','Variant',*slots],[(c,n,*(f"{v[n]['time_delta'][s]:+.8f}" for s in slots)) for c,v in comparison.items()
                                      for n in VARIANTS if n!='V5_Ref'])
    section('Individual scenarios for the three lowest Train-6 losses')
    table(['Scenario','V5 mean loss',*(f'{n} (Δ %)' for n in top)],
          [(k,f"{records['V5_Ref',k]['total_score']:.9f}",*(f"{records[n,k]['total_score']:.9f} ({100*(records[n,k]['total_score']/records['V5_Ref',k]['total_score']-1):+.3f}%)"
            for n in top)) for k in panel.PANEL])
    section('Pre-fit observer error on the paired trajectories')
    table(['Cohort','Controller','Slice','Dual-slab K','ARX K','V5 single K','V6 ensemble K'],
          [(c,n,s,*(f'{v:.6f}' for v in errors.values())) for c in ('Train-6','OOD-4') for n in VARIANTS
           for s,errors in comparison[c][n]['observer_mae_k'].items()])
    section('Local 40-zone inference')
    table(['Policy','Median ms','P95 ms','Occupied median ms'],[(n,*(f'{m[k]:.3f}' for k in ('median_ms','p95_ms','occupied_median_ms')))
             for n,m in timing['variants'].items()])
    section('Compute and reconciliation')
    rows = [r for r in summary['rows'] if r['variant'] in VARIANTS]
    lines.extend([f"All {sum(r['steps'] for r in rows):,} paired steps passed finite reward and action bounds checks. "
                  f"Maximum reward and meter discrepancies were {max(r['max_reward_error'] for r in rows):.3g} and "
                  f"{max(r['max_meter_error'] for r in rows):.3g}.",''])
    def balance(s):
        return float(re.search(r'Current balance:\s*([\d.]+)',s)[1])
    table(['Stage allocation','VMs','Elapsed minutes','Balance change (CU)'],
          [(r['kind'],sum('allocated_at' in m for m in r['machines']),f"{r['elapsed_seconds']/60:.1f}",
            f"{balance(r['usage_before'])-balance(r['usage_after']):.2f}") for r in accounts])
    sessions = remote.retry(lambda:remote.cli('sessions'))
    if 'No active sessions found on server.' not in sessions:
        raise ValueError('Final shutdown verification failed')
    lines.extend(['','Final Colab query returned `No active sessions found on server.`.'])
    (OUT/'report.md').write_text('\n'.join(lines)+'\n')
    task = ROOT/'.codex-tasks/011-v6-dagger-ensemble-gpu-and-ablate-colab-summary.md'
    task.write_text('\n'.join([lines[0],'',lines[2],'', 'The experiment collected 24 on-policy episodes, reused 22 V4 episodes, '
        'calibrated eight configurations in 48 official training runs and evaluated nine policies in 90 paired episodes.','',
        '[Full report and paired tables](../results/v6_gpu_train/report.md)','','## File inventory','',
        '- `experiments/v6_dagger_worker.py` collects frozen V5 trajectories and enforces corpus admission.',
        '- `experiments/v6_models.py` implements training models, differentiable rollout and NumPy deployment.',
        '- `experiments/v6_train_gpu.py` fits the ensemble and both advisors and verifies the export.',
        '- `experiments/v6_candidates.py` implements the eight candidate controllers.',
        '- `experiments/run_v6_pipeline_colab.py` orchestrates collection, GPU training, calibration, paired scoring and reporting.',
        '- `results/v6_gpu_train/corpus/*.npz` contains one 10-day native trajectory for each of the 24 building/weather pairs.',
        '- `results/v6_gpu_train/checkpoints/*.pt` stores three selected thermal members and two advisor checkpoints.',
        '- `results/v6_gpu_train/training_inputs.json`, `training_metrics.json` and `v6_weights.json` record provenance, metrics and deployable weights.',
        '- `results/v6_gpu_train/calibration_checkpoint.json` and `calibration.json` hold the 48 calibration results and training-selected parameters.',
        '- `results/v6_gpu_train/ablation_checkpoint.json`, `ablation_summary.json` and `ablation_comparison.json` hold paired results and aggregate comparisons.',
        '- `results/v6_gpu_train/latency.json`, `compute.json` and `report.md` contain timing, allocation/shutdown records and the final analysis.','']))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('stage',nargs='?',default='all',choices=('all','collect','train','calibration','ablation','latency','report','worker'))
    parser.add_argument('job',nargs='*')
    args = parser.parse_args()
    if args.stage=='worker':
        return worker(*args.job)
    OUT.mkdir(parents=True,exist_ok=True)
    signal.signal(signal.SIGTERM,lambda *_:sys.exit(143))
    for stage,fn in [('collect',collect),('train',train),('calibration',lambda:run_panel('calibration')),
                     ('latency',lambda:remote.atomic_json(OUT/'latency.json',latency())),
                     ('ablation',lambda:run_panel('ablation')),('report',report)]:
        if args.stage in ('all',stage):
            fn()


if __name__=='__main__':
    main()
