"""Run or resume the frozen 40-episode evaluation; verify locally with --verify."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
from threading import Event
import time
import uuid
import zipfile

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from colab_tools import run_colab_eval as colab
from experiments import diag_v3_worker as diag, v4_full_worker as worker

KIT = ROOT/'starter-kit'
OUT = ROOT/'results/energy_balanced_v4_full'
OOD = ROOT/'results/energy_balanced_v4_ood10'
POLICY = worker.FlowSlabMpcPolicy.name
REMOTE = '/content/work/v4_full'
COLAB = '/opt/homebrew/Caskroom/miniconda/base/envs/smart-buildings/bin/colab'


def read(path):
    return json.loads(path.read_text())


def inputs():
    train = yaml.safe_load((KIT/'smart_buildings/training_set.yaml').read_text())['scenarios']
    train = [p['building']+'/'+p['weather'] for p in train]
    spec = read(worker.SPEC)
    paths = {k: worker.input_hashes(KIT/'smart_buildings/training_scenarios'/k, KIT) for k in train}
    if len(paths) != 30 or set(paths) != set(read(KIT/'baseline_returns.json')):
        raise ValueError('Training manifest and official scorer differ')
    if len(spec['pairs']) != 10 or spec['steps'] != diag.STEPS:
        raise ValueError('Unexpected OOD manifest')
    for p in spec['pairs']:
        paths[p['building']+'/'+p['weather']] = {**p['file_sha256'], 'weather_csv': p['weather_csv_sha256']}
    if len(paths) != 40:
        raise ValueError('Duplicate scenario')
    return paths


def destination(key):
    return (OOD if key.startswith('ood_') else OUT)/key/POLICY


def validate(row, key, hashes, sha):
    steps = diag.STEPS
    official, scores = row['official'], row['score']
    if (row['scenario'], row['steps'], row['finite_reward_steps'], official['total_steps'], official['policy'],
        row['sha256'], row['input_sha256']) != (key, steps, steps, steps, POLICY, sha, hashes):
        raise ValueError(f'{key}: incomplete or stale rollout')
    diag.close(-official['total_reward']/steps, scores['total_score'], key, 1e-12)
    diag.close(scores['total_score'], sum(scores[k] for k in worker.SCORES[1:]), key)
    if not 0 <= row['max_meter_error'] < 1e-6:
        raise ValueError(f'{key}: per-step meter mismatch')
    diag.close(sum(row['subsystems'][m+'_reward_loss'] for m in diag.METERS),
               scores['energy_score']+scores['carbon_score'], key)
    for field, expected in (('step_count', 1.), ('total_loss', scores['total_score']),
                            ('energy_loss', scores['energy_score']), ('carbon_loss', scores['carbon_score']),
                            ('comfort_loss', scores['comfort_score'])):
        diag.close(sum(b[field] for b in row['time_of_day'].values())/steps, expected, field)
    diag.close(row['observer']['overall']['arx_mae_k'], row['v4_diagnostics']['arx_prefit_mean_absolute_error_k'], key)
    for window, error in row['observer'].items():
        count = error['zone_samples']
        if count < 0 or (window == 'overall' and count == 0):
            raise ValueError(f'{key}: invalid observer count for {window}')
        for model in worker.MODELS:
            expected = diag.ratio(error[model+'_abs_k'], count)
            if expected is None:
                if error[model+'_mae_k'] is not None:
                    raise ValueError(f'{key}: unexpected MAE on an empty slice')
            else:
                diag.close(error[model+'_mae_k'], expected, window, 1e-12)


def save(row, key, hashes, sha):
    validate(row, key, hashes, sha)
    folder = destination(key)
    diag.write_json(folder/'summary.json', row['official'])
    if key.startswith('building_'):
        # The scorer defaults to "transfer". Both CLI forms read the same bytes.
        alias = folder.with_name('transfer')
        if not alias.exists():
            alias.symlink_to(POLICY, target_is_directory=True)
    diag.write_json(folder/'diagnostics.json', {k: v for k,v in row.items() if k != 'official'})


def existing(key, hashes, sha):
    folder = destination(key)
    if not (folder/'diagnostics.json').exists():
        return False
    row = read(folder/'diagnostics.json')
    row['official'] = read(folder/'summary.json')
    validate(row, key, hashes, sha)
    return True


def cli(*args, code=None, timeout=150):
    p = subprocess.run([COLAB, *map(str,args)], input=code, text=True, capture_output=True, timeout=timeout)
    if p.returncode:
        raise RuntimeError((p.stdout+p.stderr)[-2400:])
    return (p.stdout+p.stderr).strip()


def retry(fn):
    for attempt in range(5):
        try:
            return fn()
        except (RuntimeError, OSError, subprocess.SubprocessError, json.JSONDecodeError) as exc:
            if attempt == 4:
                raise
            print('Retrying transport', str(exc)[-250:], flush=True)
            time.sleep(3+attempt)


def stop(name):
    if f'[{name}]' in retry(lambda: cli('sessions')):
        print(retry(lambda: cli('stop','-s',name)), flush=True)


def account():
    return {k: retry(lambda: cli(k)) for k in ('sessions','usage')}


def batches(keys, count):
    weights = {r['scenario']: r['wall_seconds'] for r in read(ROOT/'results/energy_balanced_v3_full/meta.json')['scenarios']}
    weights.update({r['scenario']: r['wall_seconds'] for r in read(worker.SPEC.with_name('ood10_diagnostics.json'))['scenarios']})
    groups, loads = [[] for _ in range(count)], [0.]*count
    cap = (len(keys)+count-1)//count
    for key in sorted(keys, key=weights.get, reverse=True):
        idx = min((i for i in range(count) if len(groups[i])<cap), key=loads.__getitem__)
        loads[idx] += weights[key]
        groups[idx].append(key)
    return groups


def deploy_and_monitor(session, tasks, sha, cancelled):
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        plan = {'tasks': tasks, 'sha256': sha}
        archive = tmp/'v4.zip'
        with zipfile.ZipFile(archive, 'w', zipfile.ZIP_DEFLATED) as bundle:
            for path in (worker.POLICY, worker.SPEC, Path(worker.__file__), Path(diag.__file__)):
                bundle.write(path, path.relative_to(ROOT))
            bundle.writestr('v4_full/plan.json', json.dumps(plan))
        retry(lambda: colab.bootstrap_remote(COLAB, session))
        retry(lambda: cli('upload', '-s', session, archive, '/content/work/v4.zip'))
        launch = """
import os, subprocess, sys, zipfile
from pathlib import Path
p = Path('/content/work')
with zipfile.ZipFile(p/'v4.zip') as bundle:
    bundle.extractall(p)
spec = p/'ood10_spec.json'
if not spec.exists():
    spec.symlink_to(p/'results/v3_diagnostic/ood10_spec.json')
stage = p/'v4_full'
if not (stage/'pid').exists():
    with (stage/'worker.log').open('w') as log:
        job = subprocess.Popen([sys.executable,'-u',str(p/'experiments/v4_full_worker.py'),str(stage/'plan.json')],
                               stdout=log, stderr=subprocess.STDOUT,start_new_session=True,
                               env=dict(os.environ, PYTHONHASHSEED='0'))
    (stage/'pid').write_text(str(job.pid))
print('LAUNCHED')
"""
        def start():
            if 'LAUNCHED' not in cli('exec','-s',session,'--timeout','40',code=launch,timeout=65):
                raise RuntimeError(f'{session}: missing launch acknowledgement')
        retry(start)
        print(session, 'launched', len(tasks), 'episodes', flush=True)
        pending = set(tasks)
        def download(filename):
            dest = tmp/filename
            def fetch():
                cli('download','-s',session,REMOTE+'/'+filename,dest)
                return read(dest)
            return retry(fetch)
        while not cancelled.is_set():
            names = set(retry(lambda: cli('ls','-s',session,REMOTE)).splitlines())
            for key in sorted(pending.copy()):
                file = key.replace('/', '__')+'.json'
                if file in names:
                    save(download(file), key, tasks[key], sha)
                    pending.remove(key)
                    print(session, 'saved', key, 'remaining', len(pending), flush=True)
            if 'status.json' in names:
                status = download('status.json')
                if status != {'done': len(tasks)} or pending:
                    raise RuntimeError(f'{session}: {status}, pending {pending}')
                break
            cancelled.wait(25)


def run():
    pairs, sha = inputs(), worker.sources()
    pending = [key for key in pairs if not existing(key, pairs[key], sha)]
    if not pending:
        return
    accounting = OUT/'colab_accounting.json'
    before = account()
    print(before, flush=True)
    names, attempted, failures = [], [], []
    started = time.monotonic()
    cancelled = Event()
    run_id = uuid.uuid4().hex[:6]
    try:
        for i in range(min(4,len(pending))):
            name = f'sb_freeze_{run_id}_{i+1}'
            attempted.append(name)
            try:
                print(cli('new','-s',name,'--high-mem',timeout=180), flush=True)
            except RuntimeError as exc:
                if len(names) < 3:
                    raise
                print('Fourth assignment unavailable:', exc, flush=True)
                break
            names.append(name)
        groups = batches(pending, len(names))
        with ThreadPoolExecutor(max_workers=len(names)) as pool:
            futures = {pool.submit(deploy_and_monitor,n,{k:pairs[k] for k in group},sha,cancelled): n
                       for n,group in zip(names,groups)}
            try:
                for completed in as_completed(futures):
                    name = futures[completed]
                    try:
                        completed.result()
                    except (RuntimeError, ValueError, OSError, subprocess.SubprocessError) as exc:
                        failures.append(f'{name}: {exc}')
                    finally:
                        stop(name)
                if failures:
                    raise RuntimeError('Resume the unfinished scenarios with the same command.\n' + '\n'.join(failures))
            finally:
                cancelled.set()
    finally:
        try:
            for name in attempted:
                try:
                    stop(name)
                except (RuntimeError, subprocess.SubprocessError) as exc:
                    print('Cleanup retry required', name, exc, flush=True)
        finally:
            after = account()
            for name in attempted:
                if f'[{name}]' in after['sessions']:
                    stop(name)
                    after = account()
            history = read(accounting) if accounting.exists() else []
            history.append(dict(before=before, after=after, sessions=names, elapsed_seconds=time.monotonic()-started))
            diag.write_json(accounting, history)
            print(after, flush=True)
            if 'No active sessions found on server.' not in after['sessions']:
                raise RuntimeError(f'Colab shutdown verification: {after}')


def verify():
    pairs, sha = inputs(), worker.sources()
    for key, hashes in pairs.items():
        if not existing(key, hashes, sha):
            raise ValueError('Missing '+key)
    for base in (OUT, OOD):
        rows = []
        for key in pairs:
            folder = destination(key)
            if base in folder.parents:
                s = read(folder/'summary.json')
                rows.append(dict(scenario=key, policy_name=POLICY, total_steps=s['total_steps'],
                                 total_reward=s['total_reward'], mean_abs_reward=-s['avg_reward'],
                                 wall_seconds=s['wall_seconds']))
        diag.write_json(base/'meta.json', dict(policy_name=POLICY, policy_class='FlowSlabMpcPolicy',
                        steps=diag.STEPS, num_scenarios=len(rows), mean_abs_reward=sum(
                        r['mean_abs_reward'] for r in rows)/len(rows), sha256=sha, scenarios=rows))
    subprocess.run([sys.executable,str(KIT/'score_leaderboard.py'),str(OUT),'--expect','30'],check=True)


if __name__ == '__main__':
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument('--verify', action='store_true')
    options = args.parse_args()
    def interrupt(*_):
        raise KeyboardInterrupt('termination requested')
    signal.signal(signal.SIGTERM, interrupt)
    if not options.verify:
        run()
    verify()
