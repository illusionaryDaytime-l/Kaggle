"""Run the paired 14-day V4 study. Use --smoke or --verify for local verification."""
from __future__ import annotations

import argparse
import ast
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from contextlib import contextmanager
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import random
import shutil
import signal
import sys
import subprocess
import tempfile
import time

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path[:0] = [str(ROOT), str(HERE)]
for var in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS', 'NUMBA_NUM_THREADS'):
    os.environ[var] = '1'

import diag_v3_worker as diag
import v4_ablation_candidates as candidates

STEPS = 4032
TRAIN = [diag.TRAIN_KEYS[i] for i in (0, 2, 3, 5, 6, 7)]
OOD = [diag.OOD_KEYS[i] for i in (0, 1, 5, 8)]
PANEL = TRAIN + OOD
S1 = ['B0_V3', *candidates.ISOLATED]
S2 = ['C1_CleanCombo', 'C2_FullBestCombo']
COHORTS = {'Train-6': TRAIN, 'OOD-4': OOD, 'Combined-10': PANEL}
SCORES = ('total_score', 'comfort_score', 'energy_score', 'carbon_score')
METRICS = (*SCORES, 'fan', 'chiller', 'pump', 'gas', 'simultaneous_reheat_kwh', 'ahu_on_frac_occupied', 'wall_seconds')
OUT = ROOT/'results/v4_ablations'
SPEC = ROOT/'results/v3_diagnostic/ood10_spec.json'
NAMES = [f'sb_v4a{i}' for i in (1, 2, 3)]
REMOTE = Path('/content/work')
TOL = 1e-10


def read(path):
    return json.loads(Path(path).read_text())


def fingerprints():
    return {p.name: diag.digest(p) for p in (Path(__file__), HERE/'v4_ablation_candidates.py',
            HERE/'diag_v3_worker.py', ROOT/'policies/energy_balanced_v3.py', SPEC)}


def check_action(raw, spec):
    import numpy as np
    if set(raw) != set(spec):
        raise ValueError('Incorrect action keys')
    for key, bounds in spec.items():
        a = np.asarray(raw[key])
        if (a.shape != tuple(bounds.shape) or a.dtype != bounds.dtype or not np.isfinite(a).all()
                or not bounds.contains(a)):
            raise ValueError(f'Invalid {key} action')


def episode(name, key, folder, combos, steps=STEPS, smoke=False):
    import numpy as np
    from smart_buildings import evaluate as ev

    started = time.monotonic()
    random.seed(0)
    np.random.seed(0)
    env = ev.load_hybrid_environment(folder/'config.gin')
    env.metrics_path = None
    env._occupancy_normalization_constant = 125.
    meta = ev.create_building_meta_data(env, folder)
    spec = env.action_spec()
    policy = candidates.candidate_class(name, combos)(meta, spec)
    obs, _ = env.reset()
    sim, fn = env.building.simulator, env.reward_function
    if (sim.time_step_sec, fn.productivity_weight, fn.energy_cost_weight, fn.carbon_emission_weight,
        fn._productivity_deviation_ref) != (300, .6, .2, .2, 5.):
        raise ValueError('Reward or timestep differs from frozen diagnostic')
    plant = diag.Plant(sim)
    sums = Counter()
    for i in range(steps):
        before = sim.building.get_zone_average_temps()
        outside = sim._weather_controller.get_current_temp(sim.current_timestamp)
        raw = policy.get_action(obs)
        check_action(raw, spec)
        plant.start()
        obs, reward, done, truncated, _ = env.step(ev.validate_action(raw, spec))
        info, response = env.get_reward_info_and_response()
        c, e, k = (.6*abs(response.normalized_productivity_regret), .2*response.normalized_energy_cost,
                   .2*response.normalized_carbon_emission)
        diag.close(abs(float(reward)), c+e+k, 'reward decomposition')
        diag.close(float(reward), response.agent_reward_value, 'reward reread')
        plant.record(fn, info, before, outside, e+k)
        sums.update(dict(zip(SCORES, (abs(float(reward)), c, e, k))))
        if (done or truncated) and i+1 < steps:
            raise ValueError(f'{key} stopped at {i+1}')
    meters, ctrl = plant.result(steps)
    if smoke and 'M2' in getattr(policy, 'modules', ()):
        g = policy.groups[0]
        trail = policy._predict_multistep_off(g, policy.current_air, outside, policy.plan_mode, 12)
        if not (trail.shape == (12, len(g)) and np.all(np.isfinite(trail))
                and np.allclose(policy.neighbor_weights.sum(axis=1), 1)):
            raise ValueError('Invalid graph or one-hour forecast')
    row = dict(variant=name, scenario=key, steps=steps, finite_reward_steps=steps,
               wall_seconds=round(time.monotonic()-started, 3),
               ahu_on_frac_occupied=ctrl['ahu_on_frac_occupied'], occupied_ahu_steps=ctrl['occupied_ahu_steps'],
               simultaneous_reheat_kwh=meters['simultaneous_reheat_kwh'],
               activity=dict(getattr(policy, 'activity', {})), tuning=candidates.combo_settings(name, combos) if combos else {}, modules=sorted(getattr(policy, 'modules', ())))
    row.update({s: sums[s]/steps for s in SCORES})
    row.update({label: meters[m+'_reward_loss'] for label, m in zip(('fan','chiller','pump','gas'), diag.METERS)})
    return row


def smoke_test():
    allowed = {'__future__', 'collections', 'math', 're', 'numpy', 'policies.energy_balanced_v3'}
    tree = ast.parse((HERE/'v4_ablation_candidates.py').read_text())
    imports = {alias.name for n in ast.walk(tree) if isinstance(n, ast.Import) for alias in n.names}
    imports.update(n.module for n in ast.walk(tree) if isinstance(n, ast.ImportFrom))
    if imports - allowed:
        raise ValueError(f'Unexpected policy imports: {imports - allowed}')
    old = Path.cwd()
    with tempfile.TemporaryDirectory() as tmp:
        kit = Path(tmp)/'starter-kit'
        shutil.copytree(ROOT/'starter-kit', kit, ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
        os.environ['NUMBA_CACHE_DIR'] = str(Path(tmp)/'numba')
        try:
            os.chdir(kit)
            sys.path.insert(0, str(kit))
            folder = kit/'smart_buildings/training_scenarios'/TRAIN[0]
            # Each real simulated episode spans 05:00-06:55 on a workday in the same strip.
            import datetime as dt
            import re
            config = folder/'config.gin'
            def workday(match):
                day = dt.datetime.fromisoformat(match[1])
                day += dt.timedelta(days=(1-day.weekday()) % 7)
                return "start_timestamp = '" + day.replace(hour=5).strftime('%Y-%m-%d %H:%M') + "'"
            config.write_text(re.sub(r"start_timestamp = '([^']+)'", workday, config.read_text(), count=1))
            for name in S1+S2:
                row = episode(name, TRAIN[0], folder, {}, steps=24, smoke=True)
                print(f'{name}: {row["steps"]} finite bounded action/reward steps', flush=True)
        finally:
            os.chdir(old)
    print('Policy imports:', ', '.join(sorted(imports)), flush=True)


def run_job(task, folders, combos):
    diag.remote_setup()
    name, key = task
    row = episode(name, key, Path(folders[key]), combos)
    row['sha256'] = fingerprints()
    return row


def worker(plan_path):
    import traceback
    plan = read(plan_path)
    target = Path(plan_path).parent
    try:
        diag.remote_setup()
        if fingerprints() != plan['sha256']:
            raise ValueError('Deployed code or frozen specification changed')
        tasks, combos = plan['tasks'], plan['combinations']
        # Materialize each pair serially once per VM/stage before parallel readers.
        folders = {k: str(diag.pair_directory(k)) for k in sorted({t[1] for t in tasks})}
        cpus = len(os.sched_getaffinity(0))
        with ProcessPoolExecutor(max_workers=min(cpus, len(tasks)),
                                 mp_context=mp.get_context('spawn')) as pool:
            futures = {pool.submit(run_job, task, folders, combos): task for task in tasks}
            rows = []
            for future in as_completed(futures):
                rows.append(future.result())
                diag.write_json(target/'progress.json', rows)
                print('Completed', *futures[future], flush=True)
        diag.write_json(target/'status.json', {'done': len(rows)})
    except BaseException:
        diag.write_json(target/'status.json', {'error': traceback.format_exc()})
        raise


def validate(row, name, key, sha, combos):
    if (row['variant'], row['scenario'], row['steps'], row['finite_reward_steps']) != (name, key, STEPS, STEPS):
        raise ValueError(f'Incomplete or mislabelled {name}/{key}')
    expected = candidates.candidate_class(name, combos)
    if row['sha256'] != sha or row['modules'] != sorted(getattr(expected, 'modules', ())) or row['tuning'] != (candidates.combo_settings(name, combos) if combos else {}):
        raise ValueError(f'Stale policy/spec for {name}/{key}')
    if not all(math.isfinite(row[s]) and row[s] >= 0 for s in METRICS):
        raise ValueError(f'Invalid metric for {name}/{key}')
    if not 0 <= row['ahu_on_frac_occupied'] <= 1 or row['occupied_ahu_steps'] <= 0:
        raise ValueError('Invalid occupied-AHU denominator')
    diag.close(row['total_score'], sum(row[s] for s in SCORES[1:]), key)
    diag.close(row['energy_score']+row['carbon_score'], sum(row[s] for s in ('fan','chiller','pump','gas')), key)


def summarize(rows, variants):
    summary = {}
    for name in variants:
        summary[name] = {}
        for cohort, keys in COHORTS.items():
            values = {s: sum(rows[name, k][s] for k in keys)/len(keys) for s in METRICS}
            baseline = sum(rows['B0_V3', k]['total_score'] for k in keys)/len(keys)
            diffs = [rows[name,k]['total_score']-rows['B0_V3',k]['total_score'] for k in keys]
            values['delta_pct'] = 100*(values['total_score']/baseline-1.)
            values['wins'], values['losses'] = sum(d < -TOL for d in diffs), sum(d > TOL for d in diffs)
            values['ties'] = len(keys)-values['wins']-values['losses']
            summary[name][cohort] = values
    return summary


def choose(stage):
    def eligible(name):
        d = [stage[name][c]['delta_pct'] for c in ('Train-6','OOD-4')]
        return max(d) <= 1e-8 and min(d) < -1e-8
    winners = [n for n in S1[1:] if eligible(n)]
    pulse = 'M4b_PulseCoast'
    clean = [n for n in winners if n != pulse]
    full = [n for n in winners if n != 'M4a_MultiP_EconOff' or pulse not in winners]
    return dict(zip(S2, (clean, full)))


def verify_stage(rows, variants, combos, sha):
    for name in variants:
        for key in PANEL:
            validate(rows[name, key], name, key, sha, combos)
    return summarize(rows, variants)


def row_list(rows, variants):
    return [rows[n,k] for n in variants for k in PANEL]


@contextmanager
def sessions(transport, accounting):
    def state():
        return {k: transport.command(k) for k in ('sessions','usage')}
    archive = OUT/'colab_accounting.json'
    if archive.exists():
        prior = read(archive)
        accounting['previous_attempts'] = [*prior.pop('previous_attempts', []), prior]
    accounting['before'] = state()
    print(accounting['before'], flush=True)
    started = time.monotonic()
    try:
        if 'No active sessions' not in accounting['before']['sessions']:
            raise RuntimeError('The three named VMs require a fresh account session list')
        for name in NAMES:
            print(transport.command('new', '-s', name, '--high-mem'), flush=True)
        yield
    finally:
        errors = []
        for name in NAMES:
            try:
                transport.stop(name)
            except RuntimeError as err:
                errors.append(str(err))
        accounting['after'] = state()
        accounting['elapsed_seconds'] = round(time.monotonic()-started, 2)
        diag.write_json(OUT/'colab_accounting.json', accounting)
        print(accounting['after'], flush=True)
        if ('No active sessions' not in accounting['after']['sessions']
                or 'Active assignments: 0' not in accounting['after']['usage']):
            raise RuntimeError(f'Colab cleanup incomplete: {errors}, {accounting["after"]}')


def cli(transport, *args, code=None, timeout=60):
    result = subprocess.run([transport.colab.find_colab_bin(), *map(str, args)], input=code,
                            capture_output=True, text=True, timeout=timeout)
    if result.returncode:
        raise RuntimeError((result.stdout+result.stderr)[-1500:])
    return result.stdout


def retry(fn, label, attempts=4):
    for i in range(attempts):
        try:
            return fn()
        except (RuntimeError, subprocess.SubprocessError, OSError, ValueError) as error:
            if i+1 == attempts:
                raise
            print(f'{label} connection retry {i+1}: {str(error)[-160:]}', flush=True)
            time.sleep(3)


def execute(transport, session, code):
    # Bound websocket connection setup as well as kernel execution. The CLI's
    # own timeout applies after the websocket handshake.
    return cli(transport, 'exec', '-s', session, '--timeout', '40', code=code, timeout=55)


def deploy(transport, session):
    import zipfile
    transport.colab.bootstrap_remote(transport.colab.find_colab_bin(), session)
    with tempfile.TemporaryDirectory() as tmp:
        bundle = Path(tmp)/'v4.zip'
        with zipfile.ZipFile(bundle, 'w', zipfile.ZIP_DEFLATED) as archive:
            for local in (Path(__file__), HERE/'v4_ablation_candidates.py', HERE/'diag_v3_worker.py',
                          ROOT/'policies/energy_balanced_v3.py', SPEC):
                archive.write(local, local.relative_to(ROOT))
        retry(lambda: cli(transport, 'upload', '-s', session, bundle, REMOTE/'v4.zip'), session)
    code = """
import pathlib, zipfile
p = pathlib.Path('/content/work')
with zipfile.ZipFile(p/'v4.zip') as archive:
    archive.extractall(p)
spec = p/'ood10_spec.json'
if not spec.exists():
    spec.symlink_to(p/'results/v3_diagnostic/ood10_spec.json')
for i in (1,2):
    (p/f'ablation-stage{i}').mkdir(exist_ok=True)
print('READY')
"""
    retry(lambda: execute(transport, session, code), session)
    print(f'{session} deployed', flush=True)


def assign(tasks):
    # Largest archived diagnostic time first, balanced across the same three workers.
    seconds = {}
    for f in ('train8_diagnostics.json','ood10_diagnostics.json'):
        data = read(SPEC.parent/f)
        seconds.update({r['scenario']: r['wall_seconds'] for r in data['scenarios']})
    loads, batches = [0.]*3, [[], [], []]
    for name, key in sorted(tasks, key=lambda task: -seconds[task[1]]):
        vm = loads.index(min(loads))
        batches[vm].append((name, key))
        loads[vm] += seconds[key]
    return batches


def parallel(fn, args):
    with ThreadPoolExecutor(max_workers=len(args)) as pool:
        return list(pool.map(fn, args))


def run_stage(transport, variants, combos, rows, sha, stage):
    checkpoint = OUT/f'stage{stage}_checkpoint.json'
    if checkpoint.exists():
        cached = read(checkpoint)
        if cached['sha256'] == sha and cached['combinations'] == combos:
            for row in cached['rows']:
                n, k = row['variant'], row['scenario']
                validate(row, n, k, sha, combos)
                rows[n,k] = row
    tasks = [(n,k) for n in variants for k in PANEL if (n,k) not in rows]
    if not tasks:
        return verify_stage(rows, variants, combos, sha)
    batches = assign(tasks)
    remote_dir = REMOTE/f'ablation-stage{stage}'
    with tempfile.TemporaryDirectory() as tmp:
        def launch(pair):
            session, batch = pair
            if not batch:
                return
            path = Path(tmp)/f'{session}.json'
            diag.write_json(path, dict(tasks=batch, combinations=combos, sha256=sha))
            retry(lambda: cli(transport, 'upload', '-s', session, path, remote_dir/'plan.json'), session)
            code = f"""
import os, subprocess, sys
from pathlib import Path
stage = Path({str(remote_dir)!r})
if not (stage/'pid').exists():
    with (stage/'worker.log').open('w') as log:
        process = subprocess.Popen([sys.executable, '-u', '/content/work/experiments/run_v4_ablations_colab.py',
            '--worker', str(stage/'plan.json')], stdout=log, stderr=subprocess.STDOUT, start_new_session=True,
            env=dict(os.environ, PYTHONHASHSEED='0'))
    (stage/'pid').write_text(str(process.pid))
print('LAUNCHED')
"""
            def start():
                files = cli(transport, 'ls', '-s', session, remote_dir).splitlines()
                if 'pid' not in files:
                    if 'LAUNCHED' not in execute(transport, session, code):
                        raise RuntimeError(f'{session}: launch unacknowledged')
            retry(start, session, attempts=6)
            print(f'{session} launched {len(batch)} episodes', flush=True)
        parallel(launch, list(zip(NAMES, batches)))
        pending = {n for n,b in zip(NAMES,batches) if b}
        counts = Counter()
        def status(session):
            def fetch():
                files = cli(transport, 'ls', '-s', session, remote_dir).splitlines()
                def get(file, default):
                    if file not in files:
                        return default
                    dest = Path(tmp)/(session+'-'+file)
                    cli(transport, 'download', '-s', session, remote_dir/file, dest)
                    return read(dest)
                return session, (get('status.json', {}), get('progress.json', []))
            return retry(fetch, session)
        while pending:
            for session, (state, received) in parallel(status, sorted(pending)):
                for row in received:
                    name, key = row['variant'], row['scenario']
                    if (name, key) not in batches[NAMES.index(session)]:
                        raise ValueError(f'Unexpected row: {name}/{key}')
                    validate(row, name, key, sha, combos)
                    rows[name,key] = row
                if len(received) > counts[session]:
                    counts[session] = len(received)
                    done = [rows[n,k] for n in variants for k in PANEL if (n,k) in rows]
                    diag.write_json(checkpoint, dict(sha256=sha, combinations=combos, rows=done))
                    print(f'Stage {stage}: {len(done)}/{len(variants)*len(PANEL)} complete', flush=True)
                if 'error' in state:
                    raise RuntimeError(f'{session}: {state["error"]}')
                if 'done' in state:
                    if len(received) != state['done'] or len(received) != len(batches[NAMES.index(session)]):
                        raise ValueError(f'Incomplete stage on {session}')
                    pending.remove(session)
            if pending:
                time.sleep(40)
    return verify_stage(rows, variants, combos, sha)


def table(headers, rows):
    return '\n'.join(['| '+' | '.join(headers)+' |', '|'+'|'.join(['---']*len(headers))+'|',
                     *['| '+' | '.join(str(x) for x in row)+' |' for row in rows]])


def report(rows, stages, combos, accounting):
    s1, s2 = stages
    best = min(S2, key=lambda name: s2[name]['Combined-10']['total_score'])
    lines = ['# V4 controller ablations', 'Lower is better. All deltas use the paired 4,032-step V3 baseline. '
             'Scores and meter contributions are mean loss per five-minute step. Each scenario has equal weight within its cohort.']
    for i, stage in enumerate(stages, 1):
        lines.append(f'## Stage {i}')
        for cohort in COHORTS:
            lines.append(f'### {cohort}')
            body = []
            for name, values in stage.items():
                v = values[cohort]
                body.append([name, *[f'{v[k]:.8f}' for k in SCORES], f'{v["delta_pct"]:+.4f}%',
                             *[f'{v[k]:.8f}' for k in ('fan','chiller','pump','gas')],
                             f'{v["simultaneous_reheat_kwh"]:.2f}', f'{v["ahu_on_frac_occupied"]:.3f}',
                             f'{v["wins"]}/{v["ties"]}/{v["losses"]}'])
            lines.append(table(['Variant','Total','Comfort','Energy','Carbon','Δ vs V3','Fan','Chiller','Pump','Gas',
                                'Concurrent reheat kWh/episode','Occupied AHU on fraction','W/T/L'], body))
    lines += ['## Paired scenarios', f'{best} has the lowest combined mean among the Stage 2 variants.']
    paired = []
    for key in PANEL:
        base, result = (rows[name,key]['total_score'] for name in ('B0_V3',best))
        d = result-base
        paired.append([key, f'{base:.8f}', f'{result:.8f}', f'{100*d/base:+.3f}%',
                       'win' if d < -TOL else 'loss' if d > TOL else 'tie'])
    lines.append(table(['Scenario','B0_V3',best,'Change','Result'], paired))
    lines.append('## Module decisions')
    tuning = {'M1': 'separate tariff, return-air and vacancy effects',
              'M2': 'compare delayed OFF residuals by zone before changing the slab blend',
              'M3': 'separate extreme-cold readiness from mild-day deferral',
              'M4a': 'split true-band OFF selection from pressure and valve caps',
              'M4b': 'compare qualified pulse starts with the M4a parent and inspect aborted coasts',
              'M5': 'compare credited free cooling with subsequent chiller and reheat losses',
              'M6': 'split taper, terminal comfort price and explicit coast thresholds'}
    combined_pass = all(s2[best][c]['delta_pct'] < -1e-8 for c in ('Train-6','OOD-4'))
    for name in S1[1:]:
        t, o = [s1[name][c]['delta_pct'] for c in ('Train-6','OOD-4')]
        included = name in combos[best] or (name.startswith('M4a') and 'M4b_PulseCoast' in combos[best])
        if max(t,o) < -1e-8 and included and combined_pass:
            decision = 'Include for architectural review'
        elif max(t,o) >= -1e-8 and min(t,o) >= -1e-8:
            decision = 'Drop from promotion'
        else:
            decision = 'Tune and retest before promotion'
        lines.append(f'- **{name}**. {decision}. Train {t:+.4f}%, OOD {o:+.4f}%. '
                     f'Next test can {tuning[name.split("_")[0]]}.')
    for name, members in combos.items():
        lines.append(f'- **{name}** uses {", ".join(members) or "V3 control only"}.')
    if combos[S2[0]] == combos[S2[1]]:
        lines.append('Both combinations selected the same eligible membership. The predeclared C2 parameter change was ' + str(candidates.combo_settings(S2[1], combos)) + '.')
    lines += ['## Verification and limits',
              f'{len(rows)} complete episodes, {len(rows)*STEPS:,} finite rewards, zero failed episodes. '
              'Every interval reconciled reward, reward components and meters. Each worker regenerated OOD inputs '
              'using the frozen SHA-256 checks. The action space was checked before every environment step.',
              'The four frozen OOD scenarios participate in module selection. Results describe this fixed panel. '
              'Module interactions and performance on additional buildings require separate evaluation. '
              'The controller uses the V3 reference gas price and hour-dependent electricity factors. The simulator bills monthly gas prices and holiday tariffs, which are not exposed in the policy clock. Reported scores and meter attribution use its actual tariff.',
              '### Colab after cleanup', '```text\n'+accounting['after']['sessions']+'\n'+accounting['after']['usage']+'\n```']
    (OUT/'report.md').write_text('\n\n'.join(lines)+'\n')


def verify():
    sha = fingerprints()
    first, combined = read(OUT/'stage1_summary.json'), read(OUT/'comparison.json')
    rows = {(r['variant'],r['scenario']): r for r in combined['rows']}
    if len(rows) != 100 or len(combined['rows']) != 100 or len(first['rows']) != 80:
        raise ValueError('Expected exactly 80 isolated and 20 combination episodes')
    s1 = verify_stage(rows, S1, {}, sha)
    combos = choose(s1)
    s2 = verify_stage(rows, S2, combos, sha)
    if (first['rows'] != row_list(rows, S1) or first['summary'] != s1
            or combined['stage1'] != s1 or combined['stage2'] != s2 or combined['combinations'] != combos):
        raise ValueError('Saved comparison does not reconcile with paired rows')
    accounting = read(OUT/'colab_accounting.json')
    if 'No active sessions' not in accounting['after']['sessions'] or 'Active assignments: 0' not in accounting['after']['usage']:
        raise ValueError('Missing verified shutdown')
    report(rows, (s1, s2), combos, accounting)
    print('Verified 100/100 episodes, 403200 finite rewards, 0 errors.', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--smoke', action='store_true')
    group.add_argument('--worker', type=Path)
    group.add_argument('--verify', action='store_true')
    args = parser.parse_args()
    if args.smoke:
        return smoke_test()
    if args.worker:
        return worker(args.worker)
    if args.verify:
        return verify()

    import run_diag_v3_colab as transport
    OUT.mkdir(parents=True, exist_ok=True)
    sha = fingerprints()
    rows, accounting = {}, {'sessions': NAMES}
    def terminate(*_):
        raise KeyboardInterrupt('termination requested')
    signal.signal(signal.SIGTERM, terminate)
    with sessions(transport, accounting):
        parallel(lambda name: deploy(transport, name), NAMES)
        s1 = run_stage(transport, S1, {}, rows, sha, 1)
        combos = choose(s1)
        diag.write_json(OUT/'stage1_summary.json', dict(steps=STEPS, summary=s1, rows=row_list(rows,S1), combinations=combos))
        print('Stage 1:', json.dumps({n: [v[c]['delta_pct'] for c in COHORTS] for n,v in s1.items()}),
              'Stage 2 membership:', combos, flush=True)
        s2 = run_stage(transport, S2, combos, rows, sha, 2)
        diag.write_json(OUT/'comparison.json', dict(steps=STEPS, stage1=s1, stage2=s2, combinations=combos,
                                                    rows=row_list(rows, S1+S2)))
    verify()
    for stage in (1,2):
        (OUT/f'stage{stage}_checkpoint.json').unlink(missing_ok=True)


if __name__ == '__main__':
    main()
