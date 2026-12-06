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
import time
import uuid
import zipfile


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments import diag_v3_worker as diag, v6_full_worker as worker
from experiments.run_v5_full_eval_colab import bootstrap
from experiments.run_v4_full_eval_colab import account, batches, cli, inputs, read, retry, stop

KIT = ROOT/'starter-kit'
OUT = ROOT/'results/energy_balanced_v6_full'
OOD = ROOT/'results/energy_balanced_v6_ood10'
POLICY = worker.NeuralEnsembleMpcPolicy.name
REMOTE = '/content/work/v6_full'
VERIFICATION = ROOT/'results/energy_balanced_v6_verification'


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
    if row['bounded_action_steps'] != steps or row['weights_payload_sha256'] != worker.WEIGHTS_SHA256:
        raise ValueError(f'{key}: action count or weights mismatch')
    if not 0 <= row['max_reward_error'] < 1e-6 or not 0 <= row['max_meter_error'] < 1e-6:
        raise ValueError(f'{key}: per-step reward or meter mismatch')
    diag.close(sum(row['subsystems'][m+'_reward_loss'] for m in diag.METERS),
               scores['energy_score']+scores['carbon_score'], key)
    for field, expected in (('step_count', 1.), ('total_loss', scores['total_score']),
                            ('energy_loss', scores['energy_score']), ('carbon_loss', scores['carbon_score']),
                            ('comfort_loss', scores['comfort_score'])):
        diag.close(sum(b[field] for b in row['time_of_day'].values())/steps, expected, field)
    diag.close(row['observer']['overall']['arx_mae_k'], row['policy_diagnostics']['arx_prefit_mean_absolute_error_k'], key)
    if set(row['observer']) != set(worker.WINDOWS) or set(row['time_of_day']) != set(diag.BUCKETS):
        raise ValueError(f'{key}: incomplete diagnostic windows')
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


def frozen_inputs():
    pairs, sha = inputs(), worker.sources()
    if sha['results/v3_diagnostic/ood10_spec.json'] != worker.SPEC_SHA:
        raise ValueError('OOD manifest digest mismatch')
    historical = read(ROOT/'results/v6_phys_ablation/provenance.json')['files']
    for path in sha.keys() & historical.keys():
        if sha[path] != historical[path]:
            raise ValueError('Task 011b source mismatch: '+path)
    for key, expected in pairs.items():
        suffix = 'ood10' if key.startswith('ood_') else 'full'
        for version in ('v4', 'v5'):
            base = f'energy_balanced_{version}'
            archive = ROOT/'results'/f'{base}_{suffix}'/key/base/'diagnostics.json'
            if read(archive)['input_sha256'] != expected:
                raise ValueError(f'{key}: {version} input mismatch')
    return pairs, sha


def deploy(session, pairs, tasks, sha):
    retry(lambda: bootstrap(session))
    with tempfile.TemporaryDirectory() as tmp:
        archive = Path(tmp)/'v6.zip'
        with zipfile.ZipFile(archive, 'w', zipfile.ZIP_DEFLATED) as bundle:
            for path in sha:
                if not path.startswith('starter-kit/'):
                    bundle.write(ROOT/path, path)
            bundle.writestr('v6_full/plan.json', json.dumps(dict(
                session=session, inputs=pairs, tasks=tasks, sha256=sha)))
        retry(lambda: cli('upload', '-s', session, archive, '/content/v6.zip'))
    setup = """
from pathlib import Path
import zipfile
p = Path('/content/work')
with zipfile.ZipFile('/content/v6.zip') as z:
    z.extractall(p)
spec = p/'ood10_spec.json'
if not spec.exists():
    spec.symlink_to(p/'results/v3_diagnostic/ood10_spec.json')
print('READY')
"""
    if 'READY' not in retry(lambda: cli('exec','-s',session,code=setup)):
        raise RuntimeError('Deployment failed '+session)


def fetch(session, name):
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp)/name
        def retrieve():
            cli('download','-s',session,f'{REMOTE}/{name}',path)
            return read(path)
        return retry(retrieve)


def phase(session, label, argv, checkpoint=None):
    """Start once, poll atomic process exit and recover completed scenario files."""
    launch = f"""
import subprocess, sys, os
from pathlib import Path
p = Path('/content/work')
stage = p/'v6_full'
pid = stage/{(label+'.pid')!r}
if not pid.exists():
    import shlex
    cmd = shlex.join([sys.executable, '-Bu', *{argv!r}])
    command = cmd + '; echo $? > {REMOTE}/{label}.tmp && mv {REMOTE}/{label}.tmp {REMOTE}/{label}.exit'
    with (stage/{(label+'.log')!r}).open('w') as log:
        proc = subprocess.Popen(['bash','-c',command],cwd=p,stdout=log,stderr=subprocess.STDOUT,
            env=dict(os.environ, PYTHONHASHSEED='0', PYTHONDONTWRITEBYTECODE='1'),start_new_session=True)
    pid.write_text(str(proc.pid))
print('LAUNCHED')
"""
    if 'LAUNCHED' not in retry(lambda: cli('exec','-s',session,code=launch)):
        raise RuntimeError('Launch failed '+session)
    print(session, label, 'launched', flush=True)
    deadline = time.monotonic() + (4*3600 if label == 'rollout' else 900)
    while time.monotonic() < deadline:
        names = set(retry(lambda: cli('ls','-s',session,REMOTE)).splitlines())
        if checkpoint:
            checkpoint(names)
        if label+'.exit' in names:
            if fetch(session,label+'.exit') != 0:
                log = f"from pathlib import Path; print(Path('{REMOTE}/{label}.log').read_text()[-5500:])"
                raise RuntimeError(f'{session} {label}\n'+retry(lambda: cli('exec','-s',session,code=log)))
            return
        time.sleep(15 if label == 'rollout' else 5)
    raise TimeoutError(f'{session} {label} timeout')


def audit(session, pairs, tasks, sha):
    deploy(session, pairs, tasks, sha)
    phase(session, 'audit', ['experiments/v6_full_worker.py','audit',REMOTE+'/plan.json'])
    receipt = fetch(session,'audit.json')
    if receipt != dict(session=session, inputs=pairs, sha256=sha, spec_sha256=worker.SPEC_SHA):
        raise ValueError(session+' audit receipt mismatch')
    diag.write_json(VERIFICATION/(session+'_audit.json'),receipt)


def tests(session, sha):
    phase(session, 'preflight', ['experiments/test_energy_balanced_v6.py',REMOTE+'/tests.json'])
    gate = fetch(session,'tests.json')
    eq, smoke, timing, timing85 = (gate[k] for k in ('equivalence','smoke','latency','latency_85'))
    if (gate['policy_sha256'] != sha['policies/energy_balanced_v6.py']
            or gate['weights']['tamper_tests_passed'] != 2
            or not gate['blas_guard']['forced_to_1']
            or eq['steps'] != 48 or eq['max_abs_difference'] > 1e-4 or not eq['standby_bit_identical']
            or smoke['finite_reward_steps'] != 24 or smoke['bounded_action_steps'] != 24
            or not timing['byte_identical'] or timing['measured']*timing['passes'] != 864
            or timing85['variants'][POLICY]['policy_mean_ms'] >= timing85['variants']['V3_Ref']['policy_mean_ms']):
        raise ValueError('Pre-rollout gate failed')
    gate.update(session=session, sha256=sha)
    diag.write_json(VERIFICATION/'colab_tests.json',gate)
    print('Colab gates passed', eq, timing['variants'], timing85['variants'], flush=True)


def rollout(session, tasks, sha):
    retry(lambda: cli('upload','-s',session,VERIFICATION/'colab_tests.json',REMOTE+'/gate.json'))
    pending = set(tasks)
    def checkpoint(names):
        for key in sorted(pending.copy()):
            filename = key.replace('/','__')+'.json'
            if filename in names:
                save(fetch(session,filename), key, tasks[key], sha)
                pending.remove(key)
                print(session,'saved',key,'remaining',len(pending),flush=True)
    phase(session,'rollout',['experiments/v6_full_worker.py','run',REMOTE+'/plan.json'],checkpoint)
    checkpoint(set(retry(lambda: cli('ls','-s',session,REMOTE)).splitlines()))
    if pending or fetch(session,'status.json') != dict(done=len(tasks)):
        raise ValueError(f'{session} missing {pending}')


def run():
    pairs, sha = frozen_inputs()
    pending = [k for k in pairs if not existing(k,pairs[k],sha)]
    if not pending:
        return
    before, started = account(), time.monotonic()
    if 'No active sessions found on server.' not in before['sessions']:
        raise RuntimeError('Colab has pre-existing sessions: '+before['sessions'])
    attempted = []
    prefix = 'sb013_'+uuid.uuid4().hex[:6]
    groups = batches(pending,min(3,len(pending)))
    def own(i):
        name = f'{prefix}_{i+1}'
        attempted.append(name)
        # CLI 0.8 uses CPU by default and spells the highmem variant --high-mem.
        print(cli('new','-s',name,'--high-mem',timeout=180),flush=True)
        return name
    def shard(i, name, prepared=False):
        tasks = {k:pairs[k] for k in groups[i]}
        try:
            if not prepared:
                audit(name,pairs,tasks,sha)
            rollout(name,tasks,sha)
        finally:
            stop(name)
    ledger = VERIFICATION/'colab_accounting.json'
    try:
        first = own(0)
        audit(first,pairs,{k:pairs[k] for k in groups[0]},sha)
        tests(first,sha)
        with ThreadPoolExecutor(max_workers=len(groups)) as pool:
            futures = [pool.submit(shard,0,first,True)]
            for i in range(1,len(groups)):
                futures.append(pool.submit(shard,i,own(i)))
            for future in as_completed(futures):
                future.result()
    finally:
        try:
            for name in attempted:
                try:
                    stop(name)
                except (RuntimeError, subprocess.SubprocessError) as exc:
                    print('Shutdown retry',name,exc,flush=True)
        finally:
            after = account()
            for name in attempted:
                if f'[{name}]' in after['sessions']:
                    stop(name)
                    after = account()
            history = read(ledger) if ledger.exists() else []
            history.append(dict(before=before, after=after, sessions=attempted, elapsed_seconds=time.monotonic()-started))
            diag.write_json(ledger,history)
            print(after,flush=True)
            if ('No active sessions found on server.' not in after['sessions']
                    or 'Active assignments: 0' not in after['usage']):
                raise RuntimeError('Unable to confirm clean shutdown')


def verify():
    pairs, sha = frozen_inputs()
    for key, expected in pairs.items():
        if not existing(key, expected, sha):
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
        diag.write_json(base/'meta.json',dict(policy_name=POLICY, policy_class='NeuralEnsembleMpcPolicy',
            steps=diag.STEPS, num_scenarios=len(rows), mean_abs_reward=sum(r['mean_abs_reward'] for r in rows)/len(rows),
            sha256=sha, scenarios=rows))
    score = subprocess.run([sys.executable,'-B',str(KIT/'score_leaderboard.py'),str(OUT),'--expect','30'],
                           capture_output=True, text=True, check=True).stdout
    (VERIFICATION/'leaderboard.txt').write_text(score)
    print(score, end='')
    from experiments.v6_full_report import build
    if not build():
        raise ValueError('V6 did not beat all three baselines in both cohorts')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--verify', action='store_true')
    opts = parser.parse_args()
    def interrupt(*_):
        raise KeyboardInterrupt('Termination requested')
    signal.signal(signal.SIGTERM,interrupt)
    if not opts.verify:
        run()
    verify()
