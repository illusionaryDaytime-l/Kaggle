"""Run one stage, or the complete V5 experiment. Each VM is owned by a finally block."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import uuid
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from experiments import v5_corpus_worker as corpus
from colab_tools.run_colab_eval import bootstrap_remote

OUT = ROOT/'results/v5_gpu_train'
DATA = OUT/'corpus'
HERE = Path(__file__).resolve().parent
WORK = '/content/work'
COLAB = os.environ.get('COLAB_BIN') or shutil.which('colab') or str(Path(sys.executable).with_name('colab'))
CPU_FILES = ['policies/energy_balanced_v4.py','experiments/v5_models.py','experiments/v5_corpus_worker.py']
GPU_FILES = ['experiments/v5_train_gpu.py',*CPU_FILES,
             *(f'starter-kit/smart_buildings/weather/{strip}.yaml' for strip in sorted(corpus.ALLOWED))]
EVAL_FILES = [*CPU_FILES,'experiments/v5_candidates.py','experiments/run_v5_pipeline_colab.py',
              'experiments/diag_v3_worker.py','experiments/run_v4_ablations_colab.py',
              'experiments/v4_full_worker.py','experiments/v4_ablation_candidates.py',
              'policies/energy_balanced_v3.py','colab_tools/run_colab_eval.py',
              'results/v5_gpu_train/v5_weights.json','results/v3_diagnostic/ood10_spec.json']


def cli(*args, code=None, timeout=240):
    run = subprocess.run([COLAB,*map(str,args)],input=code,text=True,capture_output=True,timeout=timeout)
    if run.returncode:
        raise RuntimeError((run.stdout+run.stderr)[-3000:])
    return (run.stdout+run.stderr).strip()


def retry(fn):
    for i in range(4):
        try:
            return fn()
        except (RuntimeError,subprocess.SubprocessError,OSError) as exc:
            print(str(exc)[-450:],flush=True)
            if i==3:
                raise
            time.sleep(2+i)


def atomic_json(path, value):
    temp = path.with_suffix('.part')
    temp.write_text(json.dumps(value,indent=2,allow_nan=False))
    temp.replace(path)


@contextmanager
def machines(count,gpu=False):
    attempted = []
    active = []
    try:
        for i in range(count):
            for accelerator in (('L4','T4') if gpu else (None,)):
                name = 'sb_v5_'+uuid.uuid4().hex[:9]
                attempted.append(name)
                try:
                    print(cli('new','-s',name,*(['--gpu',accelerator] if gpu else ['--high-mem'])),flush=True)
                except (RuntimeError,subprocess.TimeoutExpired) as exc:
                    print(f'Allocation {accelerator or "CPU"} failed: {exc}',flush=True)
                    if accelerator!='L4':
                        raise
                    if f'[{name}]' in retry(lambda:cli('sessions')):
                        retry(lambda:cli('stop','-s',name))
                    continue
                active.append(name)
                break
        yield active
    finally:
        errors = []
        for name in attempted:
            try:
                if f'[{name}]' in retry(lambda:cli('sessions')):
                    print(retry(lambda:cli('stop','-s',name)),flush=True)
            except Exception as exc:
                errors.append(str(exc))
        sessions = retry(lambda:cli('sessions'))
        print(sessions,flush=True)
        record = dict(sessions=sessions,attempted=attempted,errors=errors)
        path = OUT/'sessions.json'
        previous = json.loads(path.read_text()) if path.is_file() else {}
        history = previous.get('history',[previous] if previous else [])
        atomic_json(path,dict(record,history=[*history,record]))
        if errors or 'No active sessions found on server.' not in sessions:
            raise RuntimeError(f'Colab shutdown needs attention: {errors}, {sessions}')


def remote(name,code,timeout=120):
    return cli('exec','-s',name,'--timeout',str(timeout),code=code,timeout=timeout+60)


def upload(name,path,dest):
    retry(lambda:cli('upload','-s',name,path,dest,timeout=900))


def fetch(name,file,path):
    temp = path.with_suffix('.download')
    retry(lambda:cli('download','-s',name,WORK+'/output/'+file,temp,timeout=900))
    temp.replace(path)


def deploy(name,files,extra=None,sim=True):
    if sim:
        retry(lambda:bootstrap_remote(COLAB,name))
    with tempfile.TemporaryDirectory() as tmp:
        archive = Path(tmp)/'code.zip'
        with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
            for file in files:
                z.write(ROOT/file,file)
            for path,file in (extra or []):
                z.write(path,file)
        upload(name,archive,'/content/v5.zip')
    retry(lambda:remote(name,"import zipfile, pathlib\np=pathlib.Path('/content/work'); p.mkdir(exist_ok=True)\nzipfile.ZipFile('/content/v5.zip').extractall(p)\n(p/'output').mkdir(exist_ok=True)\nprint('ready')"))


def launch(name,source):
    code = f"""
import sys, subprocess, os
from pathlib import Path
p=Path('{WORK}')
(p/'driver.py').write_text({source!r})
with (p/'driver.log').open('w') as log:
    proc=subprocess.Popen([sys.executable,'-u','driver.py'],cwd=p,stdout=log,stderr=subprocess.STDOUT,
        start_new_session=True,env=dict(os.environ,OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',PYTHONHASHSEED='0',PYTHONPATH=str(p)))
(p/'driver.pid').write_text(str(proc.pid))
print('launched')
"""
    remote(name,code)


def monitor(name, files, dest, on_file=None):
    pending = set(files)
    while pending:
        names = set(retry(lambda:cli('ls','-s',name,WORK+'/output')).splitlines())
        for file in sorted(names & pending):
            fetch(name,file,dest/file)
            if on_file:
                on_file(file)
            pending.remove(file)
            print(name,file,'saved;',len(pending),'remaining',flush=True)
        if 'FAILED' in names:
            raise RuntimeError(retry(lambda:remote(name,"from pathlib import Path; print(Path('/content/work/driver.log').read_text()[-2600:])")))
        if pending:
            time.sleep(12)


def driver(body):
    return """import os, sys, traceback, subprocess, zipfile, shutil
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
p=Path('/content/work')
out=p/'output'
def run(*args):
    subprocess.run([sys.executable,'-u',*map(str,args)],check=True)
try:
"""+'\n'.join('    '+line for line in body.splitlines())+"""
except BaseException:
    traceback.print_exc()
    (out/'FAILED').touch()
    raise
"""


def distribute(names,fn):
    with ThreadPoolExecutor(len(names)) as pool:
        tasks = [pool.submit(fn,i,n) for i,n in enumerate(names)]
        for future in as_completed(tasks):
            future.result()


def corpus_stage():
    DATA.mkdir(parents=True,exist_ok=True)
    missing = [k for k in corpus.EPISODES if not (DATA/(k.replace('/','__')+'.npz')).exists()]
    weather_pending = not all((DATA/f'weather_{w}.npz').is_file() for w in corpus.ALLOWED)
    if not missing and not weather_pending and (DATA/'buildings.json').is_file():
        return
    def worker(i,name):
        keys = missing[i::len(names)]
        extra = [(DATA/'buildings.json','output/buildings.json')] if (DATA/'buildings.json').exists() else []
        deploy(name,CPU_FILES,extra)
        body = f"""
worker='experiments/v5_corpus_worker.py'
if not (out/'buildings.json').exists():
    run(worker,'buildings',p/'geometry_spec')
    shutil.copyfile(p/'geometry_spec/buildings.json',out/'buildings.tmp')
    (out/'buildings.tmp').replace(out/'buildings.json')
def episode(key):
    run(worker,'collect',out,key)
def weather():
    run(worker,'weather',p/'weather')
    with zipfile.ZipFile(out/'weather.part','w') as z:
        for path in (p/'weather').glob('*.npz'):
            z.write(path,path.name)
    (out/'weather.part').replace(out/'weather.zip')
with ThreadPoolExecutor(5) as pool:
    jobs = [pool.submit(episode,k) for k in {keys!r}]
    if {i==0 and weather_pending!r}:
        jobs.append(pool.submit(weather))
    for job in jobs:
        job.result()
"""
        launch(name,driver(body))
        files = [k.replace('/','__')+'.npz' for k in keys]
        if i==0:
            files.append('buildings.json')
            if weather_pending:
                files.append('weather.zip')
        monitor(name,files,DATA)
    with machines(min(3,max(1,len(missing)))) as names:
        distribute(names,worker)
    if weather_pending:
        with zipfile.ZipFile(DATA/'weather.zip') as z:
            assert set(z.namelist())=={f'weather_{w}.npz' for w in corpus.ALLOWED}
            z.extractall(DATA)
        (DATA/'weather.zip').unlink()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('stage',nargs='?',default='all',choices=('all','corpus','train','ablate','report'))
    args = parser.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    corpus.audit()
    signal.signal(signal.SIGTERM,lambda *_:sys.exit(143))
    if args.stage in ('corpus','all'):
        corpus_stage()
    if args.stage in ('train','all'):
        train_stage()
    if args.stage in ('ablate','all'):
        ablation_stage()
    if args.stage in ('report','all'):
        report()


def train_stage():
    files = [DATA/'buildings.json',*(DATA/f'weather_{w}.npz' for w in sorted(corpus.ALLOWED))]
    for key in corpus.EPISODES:
        path = DATA/(key.replace('/','__')+'.npz')
        import numpy as np
        with np.load(path,allow_pickle=False) as f:
            if 'people' not in f.files:
                files.append(path.with_name('labels_'+path.name))
        files.append(path)
    if any(not p.is_file() for p in files):
        raise ValueError('Incomplete allowlisted corpus')
    cache = OUT/'training_checkpoints'
    cache.mkdir(exist_ok=True)
    identity = {str(f.relative_to(ROOT)):hashlib.sha256(f.read_bytes()).hexdigest()
                for f in [*(ROOT/f for f in GPU_FILES),*files]}
    manifest = cache/'inputs.json'
    if manifest.exists() and json.loads(manifest.read_text())!=identity:
        raise ValueError('Training checkpoint provenance differs from current corpus or code')
    weights_path,metrics_path = OUT/'v5_weights.json',OUT/'training_metrics.json'
    if manifest.exists() and weights_path.exists() and metrics_path.exists():
        from experiments.v5_models import V5NeuralRuntime
        weights = json.loads(weights_path.read_text())
        metrics = json.loads(metrics_path.read_text())
        V5NeuralRuntime(weights)
        if (metrics['weight_sha256']==weights['sha256'] and metrics['advisor']['improves_both']
            and max(metrics['parity_max_absolute_error'].values())<.002 and weights_path.stat().st_size<250000):
            export_policy()
            return
        raise ValueError('Completed model artifacts failed their export gates')
    atomic_json(manifest,identity)
    with machines(1,gpu=True) as names:
        name, = names
        deploy(name,GPU_FILES,[(f,'output/'+f.name) for f in cache.glob('*_stage.pt')],sim=False)
        # Each upload is bounded in size and retried independently.
        with tempfile.TemporaryDirectory() as tmp:
            packs = []
            for i in range(0,len(files),5):
                path = Path(tmp)/f'corpus_{i}.zip'
                with zipfile.ZipFile(path,'w') as z:
                    for f in files[i:i+5]:
                        z.write(f,'corpus/'+f.name)
                packs.append(path)
            with ThreadPoolExecutor(3) as pool:
                list(pool.map(lambda p:upload(name,p,WORK+'/'+p.name),packs))
        launch(name,driver("""
for path in sorted(p.glob('corpus_*.zip')):
    with zipfile.ZipFile(path) as z:
        z.extractall(p)
run('experiments/v5_train_gpu.py',p/'corpus',out)
"""))
        def stage_file(file):
            if file.endswith('.pt'):
                (OUT/file).replace(cache/file)
        monitor(name,['weather_stage.pt','zone_stage.pt','advisor_stage.pt','training_metrics.json','v5_weights.json'],OUT,stage_file)
    export_policy()


def export_policy():
    """Produce a self-contained policy with the prespecified full advisor."""
    import ast
    models = (HERE/'v5_models.py').read_text()
    candidate = (HERE/'v5_candidates.py').read_text()
    parts = [(ROOT/'policies/energy_balanced_v4.py').read_text()]
    # Keep only the NumPy runtime declarations, preserving their source and docstrings.
    for node in ast.parse(models).body:
        if isinstance(node,(ast.Import,ast.Assign,ast.FunctionDef,ast.ClassDef)) and getattr(node,'name','') not in (
                'encode_weights','_torch_models','__getattr__','DiffHvacRollout'):
            parts.append(ast.get_source_segment(models,node))
    parts.append('EMBEDDED_WEIGHTS = '+repr(json.loads((OUT/'v5_weights.json').read_text())))
    for node in ast.parse(candidate).body:
        if isinstance(node,ast.ClassDef):
            src = ast.get_source_segment(candidate,node).replace('json.loads(WEIGHTS.read_text())','EMBEDDED_WEIGHTS')
            parts.append(src)
    parts.append('Policy = V5_A4_Full')
    (ROOT/'policies/energy_balanced_v5.py').write_text('\n\n'.join(parts)+'\n')


def latency(weights=None):
    import platform
    import re
    from contextlib import chdir
    from datetime import datetime,timedelta
    import numpy as np
    import yaml
    from smart_buildings import evaluate as ev,run_floor_generator as fg
    from smart_buildings.smart_control.utils import scenario_generator as sg
    from experiments.v5_candidates import V5_A4_Full
    traces = []
    hours = []
    with tempfile.TemporaryDirectory() as tmp,chdir(corpus.KIT):
        source = Path(tmp)/'building.yaml'
        source.write_text(yaml.safe_dump(fg.build_config(900,'latency_40','composite')))
        result = sg.generate_scenario_from_config(sg.load_scenario_from_parts(str(source),'denver_2',tmp))
        folder = Path(result['output_dir'])
        path = folder/'config.gin'
        def monday(match):
            start = datetime.fromisoformat(match[1])+timedelta(days=1,hours=-5)
            return f"start_timestamp = '{start:%Y-%m-%d %H:%M}'"
        path.write_text(re.sub(r"start_timestamp = '([^']+)'",monday,path.read_text(),count=1))
        env = ev.load_hybrid_environment(path)
        env.metrics_path = None
        spec = env.action_spec()
        meta = ev.create_building_meta_data(env,folder)
        if weights is None:
            from policies.energy_balanced_v5 import Policy
            policy = Policy(meta,spec)
            reference = V5_A4_Full(meta,spec)
        else:
            policy = V5_A4_Full(meta,spec,weights=weights)
        assert policy.n_zones==40
        obs,_ = env.reset()
        for i in range(312):
            hour = policy._hour(obs)
            start = time.perf_counter_ns()
            action = policy.get_action(obs)
            elapsed = (time.perf_counter_ns()-start)/1e6
            if weights is None and i<24:
                expected = reference.get_action(obs)
                for kind in spec:
                    np.testing.assert_array_equal(action[kind],expected[kind])
            if i>=24:
                traces.append(elapsed)
                hours.append(hour)
            assert all(b.contains(action[k]) for k,b in spec.items())
            obs,*_ = env.step(ev.validate_action(action,spec))
    occupied = (np.asarray(hours)>=6)&(np.asarray(hours)<19)
    return dict(median_ms=float(np.median(traces)),p95_ms=float(np.percentile(traces,95)),
                occupied_median_ms=float(np.median(np.asarray(traces)[occupied])),
                warmup_steps=24,timed_steps=len(traces),zones=40,ahus=policy.num_ahus,seed=900,
                strip='denver_2',machine=platform.machine(),numpy=np.__version__)


def eval_spec():
    from experiments import run_v4_ablations_colab as previous
    from experiments.v5_candidates import VARIANTS
    return previous,VARIANTS


def fingerprint():
    return {f:hashlib.sha256((ROOT/f).read_bytes()).hexdigest() for f in EVAL_FILES}


def paired_episode(name,key,folder,steps=4032):
    from collections import Counter,deque
    import math
    import random
    import numpy as np
    from smart_buildings import evaluate as ev
    from experiments import diag_v3_worker as diag
    from experiments.v4_full_worker import input_hashes
    from experiments.v5_candidates import VARIANTS,WEIGHTS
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
    for i in range(steps):
        obs = np.asarray(obs).reshape(-1)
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
    return dict(scenario=key,variant=name,steps=steps,finite_reward_steps=steps,
                **{k:v/steps for k,v in scores.items()},**{k:meters[m+'_reward_loss'] for k,m in
                    zip(('fan','chiller','pump','gas'),diag.METERS)},simultaneous_reheat_kwh=meters['simultaneous_reheat_kwh'],
                worst_dev_k=worst,tod={k:v/steps for k,v in slices.items()},observer=observer,
                input_sha256=input_hashes(folder,ROOT/'starter-kit'),max_reward_error=reward_error,max_meter_error=meter_error)


def eval_job(name,key):
    import fcntl
    from experiments import diag_v3_worker as diag
    previous,variants = eval_spec()
    if name not in variants or key not in previous.PANEL:
        raise ValueError('Unknown evaluation job')
    diag.remote_setup()
    if diag.digest(previous.SPEC)!='8928831337cd69741402c92b01a396e3264e55e1266b2087e107376cbed1774b':
        raise ValueError('Frozen OOD manifest changed')
    # Serialize the first reconstruction and never rewrite a geometry once a
    # sibling evaluator may be loading it. Verify native inputs in every row.
    lock = ROOT/(key.replace('/','__')+'.lock')
    with lock.open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX)
        marker = lock.with_suffix('.ready')
        if not marker.exists():
            folder = diag.pair_directory(key)
            marker.write_text(str(folder))
        else:
            folder = Path(marker.read_text())
    row = paired_episode(name,key,folder)
    atomic_json(ROOT/'output'/(name+'__'+key.replace('/','__')+'.json'),row)


def ablation_stage():
    from threading import Lock
    prev,variants = eval_spec()
    sha = fingerprint()
    checkpoint = OUT/'ablation_checkpoint.json'
    saved = json.loads(checkpoint.read_text()) if checkpoint.exists() else dict(sha256=sha,rows=[])
    if saved['sha256']!=sha:
        raise RuntimeError('Ablation checkpoint belongs to different code or weights')
    rows = saved['rows']
    complete = {(r['variant'],r['scenario']) for r in rows}
    jobs = [(v,k) for k in prev.PANEL for v in variants if (v,k) not in complete]
    lock = Lock()
    if jobs:
        with tempfile.TemporaryDirectory() as tmp,machines(min(3,len(jobs))) as names:
            dest = Path(tmp)
            def worker(i,name):
                tasks = jobs[i::len(names)]
                deploy(name,EVAL_FILES)
                body = f"""
from concurrent.futures import ThreadPoolExecutor
(p/'ood10_spec.json').symlink_to(p/'results/v3_diagnostic/ood10_spec.json')
def task(pair):
    run('experiments/run_v5_pipeline_colab.py','eval-worker',*pair)
with ThreadPoolExecutor(min(12,len(os.sched_getaffinity(0)))) as pool:
    list(pool.map(task,{tasks!r}))
"""
                launch(name,driver(body))
                def save(file):
                    row = json.loads((dest/file).read_text())
                    if (row['variant'],row['scenario']) not in tasks or row['steps']!=4032 or row['finite_reward_steps']!=4032:
                        raise ValueError(file)
                    with lock:
                        rows.append(row)
                        atomic_json(checkpoint,saved)
                monitor(name,[v+'__'+k.replace('/','__')+'.json' for v,k in tasks],dest,save)
            distribute(names,worker)
    if len(rows)!=60 or len({(r['variant'],r['scenario']) for r in rows})!=60:
        raise ValueError('Incomplete pairing')
    for k in prev.PANEL:
        assert len({json.dumps(r['input_sha256'],sort_keys=True) for r in rows if r['scenario']==k})==1
    atomic_json(OUT/'ablation_summary.json',dict(steps=4032,rows=rows))
    compare(rows)


def compare(rows):
    import numpy as np
    prev,variants = eval_spec()
    old = json.loads((prev.OUT/'stage1_checkpoint.json').read_text())
    if old['sha256']!=prev.fingerprints():
        raise ValueError('Archived V3 paired baseline fingerprints have changed')
    v3 = {r['scenario']:r for r in old['rows'] if r['variant']=='B0_V3'}
    assert set(v3)==set(prev.PANEL) and all(r['steps']==4032 for r in v3.values())
    ref = {r['scenario']:r for r in rows if r['variant']=='V4_Ref'}
    result = {}
    for label,keys in prev.COHORTS.items():
        cohort = {}
        for v in variants:
            subset = [r for r in rows if r['variant']==v and r['scenario'] in keys]
            assert len(subset)==len(keys)
            d = np.array([r['total_score']-ref[r['scenario']]['total_score'] for r in subset])
            metrics = {k:float(np.mean([r[k] for r in subset])) for k in
                       (*prev.SCORES,'fan','chiller','pump','gas')}
            metrics.update(delta_v4=float(d.mean()),delta_v3=float(np.mean([r['total_score']-v3[r['scenario']]['total_score'] for r in subset])),
                           wtl=[int((d < -1e-10).sum()),int((abs(d)<=1e-10).sum()),int((d>1e-10).sum())],
                           simultaneous_reheat_kwh=sum(r['simultaneous_reheat_kwh'] for r in subset),
                           worst_dev_k=max(r['worst_dev_k'] for r in subset))
            metrics['time_delta_v4'] = {k:float(np.mean([r['tod'][k]-ref[r['scenario']]['tod'][k] for r in subset])) for k in subset[0]['tod']}
            metrics['observer_mae'] = {}
            for sl in subset[0]['observer']:
                count = sum(r['observer'][sl]['zone_samples'] for r in subset)
                metrics['observer_mae'][sl] = {m:sum(r['observer'][sl][m] for r in subset)/count if count else None for m in ('dual_slab','arx','neural')}
            cohort[v] = metrics
        result[label] = cohort
    atomic_json(OUT/'ablation_comparison.json',result)


def report():
    import numpy as np
    import yaml
    from datetime import datetime,timedelta
    prev,variants = eval_spec()
    metrics = json.loads((OUT/'training_metrics.json').read_text())
    comparison = json.loads((OUT/'ablation_comparison.json').read_text())
    rows = json.loads((OUT/'ablation_summary.json').read_text())['rows']
    recorded = json.loads((OUT/'ablation_checkpoint.json').read_text())
    if recorded['sha256']!=fingerprint() or len(rows)!=60:
        raise ValueError('Evaluation provenance or pairing mismatch')
    sessions = retry(lambda:cli('sessions'))
    assert 'No active sessions found on server.' in sessions
    timing = latency()
    metrics['local_latency'] = timing
    write_metrics = OUT/'training_metrics.json'
    atomic_json(write_metrics,metrics)
    assert timing['median_ms']<3, timing
    dataset = metrics['dataset']
    episodes = dataset['episodes']
    weather,zone,advisor = (metrics[k] for k in ('weather','zone','advisor'))
    geometry = dataset['buildings']
    checked_intervals = 0
    def interval(strip):
        spec = yaml.safe_load((corpus.KIT/'smart_buildings/weather'/(strip+'.yaml')).read_text())
        start = datetime.fromisoformat(str(spec['start_timestamp']))
        return start,start+timedelta(days=30)
    for allowed in corpus.ALLOWED:
        for forbidden in corpus.FORBIDDEN:
            if allowed.split('_')[0]==forbidden.split('_')[0]:
                a,b = interval(allowed)
                c,d = interval(forbidden)
                assert b<=c or d<=a
                checked_intervals+=1
    out = []
    def heading(title):
        out.extend(['','## '+title,''])
    def table(columns,data):
        out.extend(['','| '+' | '.join(columns)+' |','| '+' | '.join(['---']*len(columns))+' |'])
        out.extend('| '+' | '.join(map(str,row))+' |' for row in data)
        out.append('')
    out.append('# V5 GPU training and paired 14-day evaluation')
    heading('Corpus and isolation')
    out.append(f"The 22 episodes contain {sum(e['steps'] for e in episodes):,} simulator steps and "
               f"{sum(e['samples'] for e in episodes):,} delayed, labeled snapshots. The first and last "
               "observer boundaries carry no valid next label. Every episode stays inside a single split.")
    table(['Split','Building','Seed','CVs','m²/AHU','Weather','Morning / daytime windows','Explored steps'],
          [(r['split'],r['key'].split('/')[0],r['seed'],geometry.get(r['key'].split('/')[0],{}).get('cvs','official'),
            round(geometry[r['key'].split('/')[0]]['area_per_ahu']) if r['key'].split('/')[0] in geometry else 'official',
            r['key'].split('/')[1],f"{r['windows']['morning']} / {r['windows']['daytime']}",r['exploration_steps']) for r in episodes])
    for label,ws in [('Weather training',corpus.TRAIN),('Weather validation',corpus.VAL),('Excluded weather',corpus.FORBIDDEN)]:
        out.append(f"**{label} ({len(ws)})**  "+', '.join(sorted(ws))+'.\n')
    out.append(f"The split audit checked {checked_intervals} same-city allowed/excluded 30-day interval pairs. "
               "Their timestamp intersections are empty. Weather features clamp history to the start of each strip. "
               "All six forecast labels end inside that strip. The 40 strips contribute 8,568 labeled examples each.")
    out.append("The excluded procedural seeds are 509, 511, 512, 513 and 520. The two official training seeds and all ten "
               "procedural seeds passed the exclusion check. The generator drew six independently stratified material columns. "
               "The GPU received only the explicitly listed corpus files. The evaluator first reads the frozen OOD specification "
               "after checkpoint selection. The deployment uses the prespecified full advisor.")
    heading('GPU training and export')
    out.append(f"PyTorch {metrics['torch_version']} trained on {metrics['gpu']} with seed {metrics['seed']}. "
               "The specified layer widths give the following measured parameter counts. We evaluated fp32 arithmetic on "
               "parameters projected to the float16 grid before checkpoint selection.")
    table(['Network','Parameters','Best epoch'],[(k,metrics['parameters'][k],m['best_epoch']) for k,m in
                                                [('weather',weather),('zone',zone),('advisor',advisor)]])
    table(['Horizon','Persistence MAE (K)','Weather net MAE (K)'],
          [(h,f'{b:.4f}',f'{a:.4f}') for h,b,a in zip(('15 m','30 m','1 h','2 h','4 h','6 h'),
          weather['validation']['persistence'],weather['validation']['mae'])])
    table(['Held-out transition slice','Zone samples','Dual-slab MAE (K)','ARX MAE (K)','Neural MAE (K)'],
          [(k,v['zone_samples'],*(f'{v[m]:.5f}' for m in ('dual_slab','arx','neural'))) for k,v in zone['validation'].items()])
    best = advisor['curve'][advisor['best_epoch']]
    table(['Surrogate checkpoint','Train regret','Validation regret'],
          [('V4 nominal on compact grid',*(f'{x:.8f}' for x in advisor['baseline'])),
           ('Zero-initialized advisor',*(f"{advisor['curve'][0][k]:.8f}" for k in ('train_regret','val_regret'))),
           (f"Epoch {advisor['best_epoch']}",f"{best['train_regret']:.8f}",f"{best['val_regret']:.8f}")])
    out.append('The baseline uses the same differentiable, compact AHU grid, thermal observer and nominal target logic as '
               'advisor training. It approximates frozen V4. The fresh V4 rows below measure the complete policy in the official '
               'simulator. Validation includes every eligible held-out window. The fixed training diagnostic covers all training '
               'buildings. The loss uses the grader’s per-zone occupancy weights, graded setpoints and interval tariffs.')
    out.append(f"The JSON export occupies {metrics['weight_json_bytes']:,} bytes. Maximum absolute forward differences "
               f"were {metrics['parity_max_absolute_error']}. The decoded payload SHA-256 is `{metrics['weight_sha256']}`.")
    out.append(f"The standalone full policy took {timing['median_ms']:.3f} ms median and {timing['p95_ms']:.3f} ms p95 "
               f"per get_action on a {timing['zones']}-zone, {timing['ahus']}-AHU building. Occupied-hours median was "
               f"{timing['occupied_median_ms']:.3f} ms. Timing covered a full day after {timing['warmup_steps']} warmup steps.")
    heading('Paired official simulator results')
    out.append('Scores are mean loss per step. Negative deltas improve on the reference. Each scenario supplies 4,032 '
               'steps per variant. Simultaneous reheat is summed across scenarios in kWh. Fan, chiller, pump and gas '
               'are their contributions to energy plus carbon loss. Worst deviation is the maximum occupied-zone excursion.')
    for title,vs in comparison.items():
        out.extend(['','### '+title,''])
        table(['Variant','Total','Δ V4','Δ V3','Comfort','Energy','Carbon','Fan','Chiller','Pump','Gas','SimRh kWh','Worst K','W/T/L'],
              [(v,*(f"{m[k]:.8f}" for k in ('total_score','delta_v4','delta_v3','comfort_score','energy_score','carbon_score','fan','chiller','pump','gas')),
                f"{m['simultaneous_reheat_kwh']:.1f}",f"{m['worst_dev_k']:.2f}",'/'.join(map(str,m['wtl']))) for v,m in vs.items()])
    heading('Time-of-day contributions')
    out.append('Each cell is the paired change in the indicated clock window, divided by all episode steps. The 05:55 '
               'arrival action is shown separately. Hour boundaries use the action clock.')
    table(['Cohort','Variant','02:00–04:55','05:00–05:50','02:00–05:50','05:55','06:00–06:55','07:00–18:55'],
          [(title,v,*(f'{x:+.8f}' for x in (d['02:00–04:55'],d['05:00–05:50'],d['02:00–04:55']+d['05:00–05:50'],
                    d['05:55'],d['06:00–06:55'],d['07:00–18:55'])))
           for title,vs in comparison.items() for v,m in vs.items() if v!='V4_Ref' for d in [m['time_delta_v4']]])
    heading('Closed-loop pre-fit observer errors')
    table(['Cohort','Variant','Slice','Dual-slab K','ARX K','Neural K'],
          [(title,v,sl,*(f'{vals[k]:.5f}' for k in ('dual_slab','arx','neural')))
           for title in ('Train-6','OOD-4') for v,m in comparison[title].items()
           for sl,vals in m['observer_mae'].items()])
    heading('Individual scenarios for the two leading Train-6 variants')
    top = sorted((v for v in variants if v!='V4_Ref'),key=lambda v:comparison['Train-6'][v]['total_score'])[:2]
    base = {(r['variant'],r['scenario']):r for r in rows}
    old = {r['scenario']:r for r in json.loads((prev.OUT/'stage1_checkpoint.json').read_text())['rows'] if r['variant']=='B0_V3'}
    table(['Scenario','V3','Fresh V4',top[0],'Δ V4',top[1],'Δ V4'],
          [(k,f"{old[k]['total_score']:.8f}",f"{base['V4_Ref',k]['total_score']:.8f}",
            *(f'{value:.8f}' for v in top for value in (base[v,k]['total_score'],
                base[v,k]['total_score']-base['V4_Ref',k]['total_score']))) for k in prev.PANEL])
    table(['Scenario','Variant','Comfort','Energy','Carbon','SimRh kWh','Worst occupied K'],
          [(k,v,*(f"{base[v,k][m]:.8f}" for m in ('comfort_score','energy_score','carbon_score')),
            f"{base[v,k]['simultaneous_reheat_kwh']:.1f}",f"{base[v,k]['worst_dev_k']:.2f}")
           for k in prev.PANEL for v in top])
    heading('Integrity and shutdown')
    out.append(f"All {sum(r['finite_reward_steps'] for r in rows):,} paired rollout steps passed finite action, bounds "
               f"and reward checks. Maximum reward discrepancy was {max(r['max_reward_error'] for r in rows):.3g}. "
               f"Maximum meter discrepancy was {max(r['max_meter_error'] for r in rows):.3g}. Six variants shared one "
               "set of verified input hashes per scenario. Frozen OOD specification SHA-256 "
               "`8928831337cd69741402c92b01a396e3264e55e1266b2087e107376cbed1774b`.")
    out.append('An independent 602-step meter replay on building_train_1/fairbanks_1 checked the training '
               'score formula against the native grader. Maximum absolute component discrepancies were '
               '1.50e-10 for comfort, 2.97e-9 for cost and 5.44e-9 for carbon. The gas term used the native '
               'monthly price, and the neural controller saw only public time-of-day and episode-local observations.')
    out.append('Final Colab session query returned `'+sessions+'`.')
    (OUT/'report.md').write_text('\n'.join(out)+'\n')
    full = comparison['Combined-10']['V5_A4_Full']
    ref = comparison['Combined-10']['V4_Ref']
    summary = f"""# Task 008 · V5 GPU training and paired ablation

All 22 corpus episodes, 40 disjoint weather strips, three GPU-trained networks and 60 paired 4,032-step simulator episodes completed.

| Combined-10 | Mean regret | Δ against fresh V4 | W/T/L |
| --- | --- | --- | --- |
| Fresh V4 | {ref['total_score']:.8f} | 0 | 0/10/0 |
| V5 full | {full['total_score']:.8f} | {full['delta_v4']:+.8f} | {'/'.join(map(str,full['wtl']))} |

The {metrics['gpu']} checkpoint exports to {metrics['weight_json_bytes']:,} JSON bytes. The standalone full policy took {timing['median_ms']:.3f} ms per step at the median on 40 zones. The two procedural validation buildings determined the training checkpoints. The exact layer widths take precedence over the approximate parameter counts. The evaluation panel is reserved for final reporting.

The five scripts in `experiments/` implement collection, training, deployment, paired evaluation and orchestration. `policies/energy_balanced_v5.py` embeds the full policy. `results/v5_gpu_train/` contains the corpus, model checkpoints, weights, measured training and ablation results, report and shutdown record.

Final Colab session query returned `{sessions}`. [Full report](../results/v5_gpu_train/report.md).
"""
    (ROOT/'.codex-tasks/008-v5-gpu-train-and-ablate-colab-summary.md').write_text(summary)


if __name__=='__main__':
    if sys.argv[1:2]==['eval-worker']:
        eval_job(*sys.argv[2:])
    else:
        main()
