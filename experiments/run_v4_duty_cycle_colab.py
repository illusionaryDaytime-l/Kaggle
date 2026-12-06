"""Evaluate the paired pulse/coast panel on three high-memory Colab CPU sessions."""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import contextmanager
import datetime as dt
import hashlib
import inspect
import itertools
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import py_compile
import random
import re
import shutil
import signal
import sys
import tempfile
import time
import traceback
import zipfile

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path[:0] = [str(ROOT), str(HERE)]
import run_v4_ablations_colab as old
import run_v4_refined_colab as refined
from run_v4_ablations_colab import (COHORTS, OOD, PANEL, REMOTE, SCORES, SPEC, STEPS, TOL,
                                    TRAIN, check_action, cli, diag, execute, parallel, read, retry, table)
from v4_duty_cycle_candidates import VARIANTS

REFS = ('B0_V3', 'V4_C1_Safe')
COMP = ROOT/'results/v4_refined/comparison.json'
COMP_SHA = '61df816bd53664cbf59eaa11400be3b8d90515de4af8d7c6972478bdfe4801ab'
BUNDLE = (*refined.BUNDLE, Path(__file__), HERE/'v4_duty_cycle_candidates.py')
OUT = ROOT/'results/v4_duty_cycle'
CHECKPOINT = OUT/'checkpoint.json'
TASK_SUMMARY = ROOT/'.codex-tasks/006-v4-duty-cycle-ablations-colab-summary.md'
SESSIONS = [f'sb_duty{i}' for i in (1, 2, 3)]
STAGE = REMOTE/'duty'
DUTY = ('duty_off_steps', 'duty_heat_pulse_steps', 'duty_cool_pulse_steps')
EXTRA = ('vent_heat_kwh', 'vent_cool_kwh', 'worst_occupied_dev_k')
METERS = ('fan', 'chiller', 'pump', 'gas')
METRICS = (*SCORES, *METERS, 'simultaneous_reheat_kwh', 'ahu_on_frac_occupied', *EXTRA)
COMBO = {'V4_C1_Safe': ['R1a_FlowEcon_V3Comf', 'R2b_DualSlabOnly']}


def fingerprints():
    # Keep presentation/transport edits independent of the resumable numerical experiment.
    measurement = '\n'.join(inspect.getsource(f) for f in (episode, policy_class, run_job, worker))
    return {**refined.fingerprints(), 'v4_duty_cycle_candidates.py': diag.digest(BUNDLE[-1]),
            'measurement': hashlib.sha256(measurement.encode()).hexdigest()}


def references():
    if diag.digest(COMP) != COMP_SHA:
        raise ValueError('Task 005 comparison SHA-256 mismatch')
    all_refs = refined.load_references()
    data = read(COMP)
    if (data['steps'] != STEPS or data['archive_sha256'] != refined.ARCHIVE_SHA
            or data['combinations'][REFS[1]] != COMBO[REFS[1]]
            or data['references'] != refined.summarize(all_refs, refined.REFERENCES)):
        raise ValueError('Task 004/005 reference mismatch')
    rows = {(n,k): r for (n,k),r in all_refs.items() if n == REFS[0]}
    sha = refined.fingerprints()
    for r in data['rows']:
        n, k = r['variant'], r['scenario']
        if n == REFS[1]:
            refined.validate(r, n, k, sha, COMBO)
            if (n,k) in rows:
                raise ValueError(f'Duplicate archived row {n}/{k}')
            rows[n,k] = r
    if set(rows) != set(itertools.product(REFS, PANEL)):
        raise ValueError('Incomplete reference coverage')
    if refined.summarize(rows, [REFS[1]])[REFS[1]] != data['stage2'][REFS[1]]:
        raise ValueError('Archived C1 cohort means differ')
    return rows


def policy_class(name):
    if name == REFS[0]:
        return old.candidates.candidate_class(name)
    if name == REFS[1]:
        return refined.candidates.candidate_class(name, COMBO)
    return VARIANTS[name]


def episode(name, key, folder, steps):
    import numpy as np
    from smart_buildings import evaluate as ev

    random.seed(0)
    np.random.seed(0)
    started = time.monotonic()
    env = ev.load_hybrid_environment(folder/'config.gin')
    env.metrics_path = None
    env._occupancy_normalization_constant = 125.
    meta = ev.create_building_meta_data(env, folder)
    spec = env.action_spec()
    policy = policy_class(name)(meta, spec)
    obs, _ = env.reset()
    sim, fn = env.building.simulator, env.reward_function
    if (sim.time_step_sec, fn.productivity_weight, fn.energy_cost_weight, fn.carbon_emission_weight,
        fn._productivity_deviation_ref) != (300, .6, .2, .2, 5.):
        raise ValueError('Reward or timestep differs from the archive')
    plant = diag.Plant(sim)
    sums = Counter()
    worst = 0.
    residuals = Counter()
    # The reference Plant calls diag.close on independently metered loss each interval.
    # Each episode runs in a separate process or sequentially in local smoke.
    original_close = diag.close
    def reconcile(a, b, label):
        original_close(a, b, label)
        error = abs(a-b)
        if error >= 1e-6:
            raise ValueError(f'{label} residual {error}')
        residuals[label] = max(residuals[label], error)

    diag.close = reconcile
    try:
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
            reconcile(abs(float(reward)), c+e+k, 'reward decomposition')
            reconcile(float(reward), response.agent_reward_value, 'reward reread')
            plant.record(fn, info, before, outside, e+k)
            for z in info.zone_reward_infos.values():
                if z.average_occupancy > 0:
                    worst = max(worst, z.heating_setpoint_temperature-z.zone_air_temperature,
                                z.zone_air_temperature-z.cooling_setpoint_temperature)
            sums.update(dict(zip(SCORES, (abs(float(reward)), c, e, k))))
            if (done or truncated) and i+1 < steps:
                raise ValueError(f'{key} stopped at step {i+1}')
    finally:
        diag.close = original_close
    meters, ctrl = plant.result(steps)
    row = dict(variant=name, scenario=key, steps=steps, finite_reward_steps=steps,
               bounded_action_steps=steps, wall_seconds=round(time.monotonic()-started, 3),
               max_abs_residual=dict(residuals), worst_occupied_dev_k=worst,
               vent_heat_kwh=meters['ventilation_heat_loss_kwh'], vent_cool_kwh=meters['ventilation_cool_load_kwh'],
               simultaneous_reheat_kwh=meters['simultaneous_reheat_kwh'],
               ahu_on_frac_occupied=ctrl['ahu_on_frac_occupied'], occupied_ahu_steps=ctrl['occupied_ahu_steps'],
               activity=dict(getattr(policy, 'activity', {})))
    row.update({s: sums[s]/steps for s in SCORES})
    row.update({s: meters[m+'_reward_loss'] for s, m in zip(METERS, diag.METERS)})
    return row


def smoke():
    with tempfile.TemporaryDirectory() as tmp:
        for f in BUNDLE[-2:]:
            py_compile.compile(str(f), cfile=str(Path(tmp)/(f.stem+'.pyc')), doraise=True)
        references()
        kit = Path(tmp)/'starter-kit'
        shutil.copytree(ROOT/'starter-kit', kit, ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
        os.environ['NUMBA_CACHE_DIR'] = str(Path(tmp)/'numba')
        previous = Path.cwd()
        rows = []
        try:
            os.chdir(kit)
            sys.path.insert(0, str(kit))
            for key in [TRAIN[0], TRAIN[2]]:
                config = kit/'smart_buildings/training_scenarios'/key/'config.gin'
                def workday(match):
                    day = dt.datetime.fromisoformat(match[1])
                    day += dt.timedelta(days=(1-day.weekday()) % 7)
                    return "start_timestamp = '" + day.replace(hour=10, minute=0).strftime('%Y-%m-%d %H:%M') + "'"
                config.write_text(re.sub(r"start_timestamp = '([^']+)'", workday, config.read_text(), count=1))
            for i, name in enumerate(VARIANTS):
                key = TRAIN[2] if i in (2,4,6) else TRAIN[0]
                folder = kit/'smart_buildings/training_scenarios'/key
                r = episode(name, key, folder, 24)
                counts = [r['activity'][s] for s in DUTY]
                if (i == 0 and any(counts)) or (i > 0 and not any(counts)):
                    raise ValueError(f'Unexpected smoke activity for {name}: {counts}')
                print(name, '24 bounded/reconciled steps', counts, flush=True)
                rows.append(r)
        finally:
            os.chdir(previous)
            sys.path.remove(str(kit))
    return rows


def run_job(task, folder):
    diag.remote_setup()
    return episode(*task, Path(folder), STEPS)


def worker(plan_path):
    target = plan_path.parent
    try:
        plan = read(plan_path)
        diag.remote_setup()
        if fingerprints() != plan['sha256'] or diag.digest(Path(__file__)) != plan['runner_sha256']:
            raise ValueError('Local/Colab deployment mismatch')
        tasks = plan['tasks']
        folders = {k: str(diag.pair_directory(k)) for k in sorted({k for _,k in tasks})}
        with ProcessPoolExecutor(max_workers=min(len(os.sched_getaffinity(0)), len(tasks)),
                                 mp_context=mp.get_context('spawn')) as pool:
            jobs = {pool.submit(run_job, t, folders[t[1]]): i for i,t in enumerate(tasks)}
            for future in as_completed(jobs):
                row = future.result()
                diag.write_json(target/f"row-{jobs[future]}.json", row)
                print('Finished', row['variant'], row['scenario'], flush=True)
        diag.write_json(target/'status.json', {'done': len(tasks)})
    except BaseException:
        diag.write_json(target/'status.json', {'error': traceback.format_exc()})
        raise


def validate(row, key, refs):
    n, k = key
    if ((row['variant'], row['scenario']) != key or k not in PANEL
            or any(row[s] != STEPS for s in ('steps', 'finite_reward_steps', 'bounded_action_steps'))
            or row['occupied_ahu_steps'] <= 0 or not 0 <= row['ahu_on_frac_occupied'] <= 1):
        raise ValueError(f'Incomplete episode {key}')
    if (not all(math.isfinite(row[s]) and row[s] >= 0. for s in METRICS)
            or set(row['max_abs_residual']) != {'reward decomposition', 'reward reread', 'meter attribution'}
            or not all(0. <= v < 1e-6 for v in row['max_abs_residual'].values())):
        raise ValueError(f'Invalid measurements {key}')
    diag.close(sum(row[s] for s in SCORES[1:]), row['total_score'], k)
    diag.close(sum(row[s] for s in METERS), row['energy_score']+row['carbon_score'], k)
    if n in REFS:
        for field in (*SCORES, *METERS, 'simultaneous_reheat_kwh', 'ahu_on_frac_occupied', 'occupied_ahu_steps'):
            diag.close(row[field], refs[key][field], f'Baseline replay {key}/{field}', 1e-10)
    else:
        cls = VARIANTS[n]
        activity = row['activity']
        if (not all(type(activity[s]) == int and activity[s] >= 0 for s in (*DUTY,'duty_off_zone_steps'))
                or (not cls.enable_heat_duty and activity[DUTY[1]])
                or (not cls.enable_cool_duty and activity[DUTY[2]])
                or (not (cls.enable_heat_duty or cls.enable_cool_duty) and activity[DUTY[0]])):
            raise ValueError(f'Invalid duty counters {key}')


def state(transport):
    return {k: retry(lambda: transport.command(k), k) for k in ('sessions', 'usage')}


def idle(account):
    return ('No active sessions' in account['sessions'] and 'Usage rate: 0.00/hr' in account['usage']
            and 'Active assignments: 0' in account['usage'])


@contextmanager
def sessions(transport, names, checkpoint):
    before = state(transport)
    if any(f'[{n}]' in before['sessions'] for n in names):
        raise RuntimeError('One of the requested session names already exists')
    attempt = {'before': before, 'requested': names, 'started_utc': dt.datetime.now(dt.timezone.utc).isoformat()}
    checkpoint['colab'].append(attempt)
    diag.write_json(CHECKPOINT, checkpoint)
    try:
        for n in names:
            print(transport.command('new', '-s', n, '--high-mem'), flush=True)
        yield
    finally:
        errors = []
        for n in names:
            try:
                transport.stop(n)
            except Exception as exc:
                errors.append(str(exc))
        for _ in range(8):
            after = state(transport)
            if idle(after):
                break
            for n in names:
                if f'[{n}]' in after['sessions']:
                    transport.stop(n)
            time.sleep(4)
        attempt.update(after=after, ended_utc=dt.datetime.now(dt.timezone.utc).isoformat(), stop_errors=errors)
        diag.write_json(CHECKPOINT, checkpoint)
        print(after, flush=True)
        if not idle(after):
            raise RuntimeError(f'Colab shutdown verification failed: {after}')


def deploy(transport, session, tasks, sha):
    transport.colab.bootstrap_remote(transport.colab.find_colab_bin(), session)
    with tempfile.TemporaryDirectory() as tmp:
        bundle = Path(tmp)/'duty.zip'
        with zipfile.ZipFile(bundle, 'w', zipfile.ZIP_DEFLATED) as archive:
            for local in BUNDLE:
                archive.write(local, local.relative_to(ROOT))
            archive.writestr('duty/plan.json', json.dumps(dict(tasks=tasks, sha256=sha,
                                                               runner_sha256=diag.digest(Path(__file__)))))
        retry(lambda: cli(transport, 'upload', '-s', session, bundle, REMOTE/'duty.zip'), session)
    code = """
import os, sys, subprocess, zipfile
from pathlib import Path
p = Path('/content/work')
with zipfile.ZipFile(p/'duty.zip') as z:
    z.extractall(p)
spec = p/'ood10_spec.json'
if not spec.exists():
    spec.symlink_to(p/'results/v3_diagnostic/ood10_spec.json')
stage = p/'duty'
if not (stage/'pid').exists():
    with (stage/'worker.log').open('w') as log:
        proc = subprocess.Popen([sys.executable, '-u', str(p/'experiments/run_v4_duty_cycle_colab.py'),
                    '--worker', str(stage/'plan.json')], stdout=log, stderr=subprocess.STDOUT,
                    start_new_session=True, env=dict(os.environ, PYTHONHASHSEED='0'))
    (stage/'pid').write_text(str(proc.pid))
print('LAUNCHED')
"""
    def launch():
        if 'LAUNCHED' not in execute(transport, session, code):
            raise RuntimeError('Missing launch acknowledgement')
    retry(launch, session, attempts=6)
    print(session, 'launched', len(tasks), 'episodes', flush=True)


def run_batches(transport, batches, checkpoint, refs):
    active = [(s,b) for s,b in zip(SESSIONS, batches) if b]
    seen = {s:set() for s,b in active}
    with sessions(transport, [s for s,b in active], checkpoint), tempfile.TemporaryDirectory() as tmp:
        parallel(lambda arg: deploy(transport, *arg, checkpoint['sha256']), active)
        while active:
            def fetch(pair):
                s, batch = pair
                def receive():
                    files = set(cli(transport, 'ls', '-s', s, STAGE).splitlines())
                    def get(f):
                        dest = Path(tmp)/(s+'-'+f)
                        cli(transport, 'download', '-s', s, STAGE/f, dest)
                        return read(dest)
                    rows = []
                    for i,task in enumerate(batch):
                        fname = f'row-{i}.json'
                        if i not in seen[s] and fname in files:
                            row = get(fname)
                            validate(row, task, refs)
                            rows.append((i,row))
                    return rows, get('status.json') if 'status.json' in files else {}
                return retry(receive, s)
            states = parallel(fetch, active)
            pending = []
            for (s,batch), (received,status) in zip(active, states):
                for i,row in received:
                    seen[s].add(i)
                    checkpoint['rows'].append(row)
                if received:
                    diag.write_json(CHECKPOINT, checkpoint)
                    print(len(checkpoint['rows']), 'episodes checkpointed', flush=True)
                if 'error' in status:
                    raise RuntimeError(f"{s}: {status['error']}")
                if 'done' in status and len(seen[s]) == status['done'] == len(batch):
                    continue
                pending.append((s,batch))
            active = pending
            if active:
                time.sleep(25)


def get_checkpoint():
    sha = fingerprints()
    if CHECKPOINT.exists():
        checkpoint = read(CHECKPOINT)
        if checkpoint['sha256'] != sha:
            raise ValueError('Checkpoint belongs to a different experiment')
        return checkpoint
    return dict(sha256=sha, steps=STEPS, panel=PANEL, smoke=[], colab=[], rows=[])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--smoke', action='store_true')
    group.add_argument('--worker', type=Path)
    group.add_argument('--verify', action='store_true')
    parser.add_argument('--reference-diagnostics', action='store_true',
                        help='Additionally replay both references to fill the three missing diagnostics.')
    args = parser.parse_args()
    if args.worker:
        return worker(args.worker)
    refs = references()
    checkpoint = get_checkpoint()
    if args.smoke or not (args.verify or checkpoint['smoke']):
        checkpoint['smoke'] = smoke()
        diag.write_json(CHECKPOINT, checkpoint)
    if args.smoke:
        return
    if [r['variant'] for r in checkpoint['smoke']] != list(VARIANTS):
        raise ValueError('Missing local preflight')
    planned = list(itertools.product(VARIANTS, PANEL))
    if args.reference_diagnostics:
        planned += list(itertools.product(REFS, PANEL))
    done = set()
    for r in checkpoint['rows']:
        key = (r['variant'], r['scenario'])
        if key in done:
            raise ValueError(f'Duplicate result {key}')
        validate(r, key, refs)
        done.add(key)
    pending = [k for k in planned if k not in done]
    if pending:
        if args.verify:
            raise ValueError(f'Missing {len(pending)} requested rows')
        import run_diag_v3_colab as transport
        def terminate(*_):
            raise KeyboardInterrupt('Termination requested')
        signal.signal(signal.SIGTERM, terminate)
        run_batches(transport, old.assign(pending), checkpoint, refs)
    if not checkpoint['colab'] or not idle(checkpoint['colab'][-1]['after']):
        raise ValueError('No verified Colab shutdown')
    finish(checkpoint, refs, verify_saved=args.verify)


def difference(value, base):
    return None if value is None or base is None else value-base


def paired_summary(rows):
    result, paired = {}, []
    for n in (*REFS, *VARIANTS):
        result[n] = {}
        for k in PANEL:
            r = rows[n,k]
            p = dict(variant=n, scenario=k)
            for ref in REFS:
                base = rows[ref,k]
                diff = {s:difference(r.get(s), base.get(s)) for s in METRICS}
                diff['total_pct'] = 100*diff['total_score']/base['total_score']
                p[ref] = diff
            paired.append(p)
        for c, keys in COHORTS.items():
            values = {}
            for s in METRICS:
                v = [rows[n,k].get(s) for k in keys]
                if any(x is None for x in v):
                    values[s] = None
                elif s == 'worst_occupied_dev_k':
                    values[s] = max(v)
                else:
                    values[s] = sum(v)/len(v)
            for ref, label in zip(REFS, ('v3','c1')):
                base = sum(rows[ref,k]['total_score'] for k in keys)/len(keys)
                values['delta_pct_'+label] = 100*(values['total_score']/base-1.)
            diff = [rows[n,k]['total_score']-rows[REFS[0],k]['total_score'] for k in keys]
            wins, losses = sum(x < -TOL for x in diff), sum(x > TOL for x in diff)
            values['wtl'] = [wins,len(keys)-wins-losses,losses]
            values['activity'] = {s:sum(rows[n,k]['activity'].get(s,0) for k in keys) for s in DUTY}
            result[n][c] = values
    return result, paired


def fmt(x, pattern='.5f'):
    return 'n/a' if x is None else format(x, pattern)


def report(summary, rows, paired, checkpoint, recommendation, ranking):
    def pct(n, c, ref='v3'):
        return summary[n][c]['delta_pct_'+ref]
    def totals(n):
        return ' / '.join(f"{summary[n][c]['total_score']:.9f}" for c in COHORTS)
    def triplet(n, ref):
        return ' / '.join(f"{pct(n,c,ref):+.3f}%" for c in COHORTS)
    base, c1 = REFS
    names = [*REFS, *VARIANTS]
    d0,d1,d2,*both = VARIANTS
    both_ranking = [n for n in ranking if n in both]
    best_both = both_ranking[0]
    C = 'Combined-10'
    scores = summary[recommendation]
    measured = sum(r['variant'] in REFS for r in checkpoint['rows'])
    aggregate = lambda n: summary[n][C]
    by_pair = {(r['variant'],r['scenario']):r for r in paired}
    clean = aggregate(d0)
    body = ['# V4 synchronous deadband duty-cycling',
            f'**{recommendation} is the configuration recommended for full 30-train and 10-OOD verification.** '
            f'Its Train-6, OOD-4 and Combined-10 mean losses were {totals(recommendation)}. '
            f'Changes against V3 were {triplet(recommendation,"v3")} and against C1 were {triplet(recommendation,"c1")}.',
            'Each scenario covers 4,032 consecutive five-minute intervals. Cohort scores are unweighted means of '
            'scenario means. Lower loss wins. Δ% uses the ratio of cohort means. W/T/L compares individual '
            'scenario totals with V3 at an absolute tolerance of 1e-10. Fan, chiller, pump and gas divide the '
            'energy-plus-carbon score into additive meter contributions.',
            'Ventilation heat and cool are positive and negative parts of the measured outdoor-air thermal load, '
            'integrated over the full episode in kWh thermal. SimRh is delivered reheat during AHU intervals with '
            'both cooling electricity and reheat above 10 W. These three quantities are means of episode totals. '
            'AHU on is the mean scenario fraction of occupied AHU intervals commanded on. Worst deviation is the '
            'largest excursion beyond the graded band across all occupied zone intervals in the cohort. Duty counters '
            'sum AHU decisions in scheduled comfort mode. Actual occupancy determines the AHU-on denominator.',
            ('Missing 14-day reference diagnostics were measured on Colab in replays and checked against each archived score and meter.'
             if measured == 20 else
             'The archived 14-day references omit ventilation heat, ventilation cool and worst occupied deviation. '
             'Cells requiring a missing reference measurement are marked n/a. D0 supplies same-panel physical deltas for the duty policies.')]
    for c in COHORTS:
        body += [f'## {c}', table(['Policy','Total','Δ V3 %','Δ C1 %','Comfort','Energy','Carbon','W/T/L'],
                                  [[n,fmt(r['total_score'],'.9f'),fmt(r['delta_pct_v3'],'+.4f'),
                                    fmt(r['delta_pct_c1'],'+.4f'),*[fmt(r[s],'.8f') for s in SCORES[1:]],
                                    '/'.join(map(str,r['wtl']))] for n in names for r in [summary[n][c]]]),
                 table(['Policy','Fan','Chiller','Pump','Gas','Vent heat kWh','Vent cool kWh','SimRh kWh',
                        'AHU on %','Worst dev K','Coast / heat pulse / cool pulse'],
                       [[n,*[fmt(r[s],'.8f') for s in METERS],*[fmt(r[s],'.2f') for s in EXTRA[:2]],
                         fmt(r['simultaneous_reheat_kwh'],'.2f'),fmt(100*r['ahu_on_frac_occupied'],'.2f'),
                         fmt(r[EXTRA[2]],'.3f'), ' / '.join(str(r['activity'][s]) for s in DUTY)]
                        for n in names for r in [summary[n][c]]])]
    body += ['## Paired scenarios',
             'Rows are differences from archived V3 except AHU on and worst deviation, which are absolute. '
             'The last two columns compare ventilation with D0. Tables cover both isolated variants, the clean base, '
             'the three lowest-loss variants overall and the three lowest-loss dual-direction variants.']
    for n in dict.fromkeys([d0,d1,d2,*ranking[:3],*both_ranking[:3]]):
        lines = []
        for k in PANEL:
            r, delta = rows[n,k], by_pair[n,k][base]
            lines.append([k,fmt(delta['total_pct'],'+.4f'),*[fmt(delta[s],'+.8f') for s in ('comfort_score',*METERS)],
                          *[fmt(delta[s],'+.2f') for s in (*EXTRA[:2],'simultaneous_reheat_kwh')],
                          fmt(100*r['ahu_on_frac_occupied'],'.2f'),fmt(r[EXTRA[2]],'.3f'),
                          *[fmt(r[s]-rows[d0,k][s],'+.2f') for s in EXTRA[:2]]])
        body += [f'### {n}',table(['Scenario','Δ Total %','Δ Comfort','Δ Fan','Δ Chiller','Δ Pump','Δ Gas',
                                  'Δ Vent heat kWh','Δ Vent cool kWh','Δ SimRh kWh','AHU on %','Worst dev K',
                                  'Δ Vent heat vs D0','Δ Vent cool vs D0'], lines)]
    body += ['## Physical interpretation',
             f'**Reduced-pressure guard.** C1 recorded {aggregate(c1)["simultaneous_reheat_kwh"]:.2f} SimRh kWh '
             f'per episode. D0 recorded {clean["simultaneous_reheat_kwh"]:.2f} kWh, with a {pct(d0,C,"c1"):+.4f}% '
             'change in mean total. The guard penalizes overlap in reduced-pressure candidates. Full-pressure '
             'mixed-load service remains available.',
             table(['Target scenario','C1 SimRh kWh','D0 SimRh kWh','Δ SimRh kWh','Δ Total vs C1 %'],
                   [[k,fmt(rows[c1,k]['simultaneous_reheat_kwh'],'.2f'),
                     fmt(rows[d0,k]['simultaneous_reheat_kwh'],'.2f'),
                     fmt(by_pair[d0,k][c1]['simultaneous_reheat_kwh'],'+.2f'),
                     fmt(by_pair[d0,k][c1]['total_pct'],'+.4f')] for k in (TRAIN[1],TRAIN[5])]),
             table(['Policy change from D0','Δ Train total %','Δ OOD total %','Δ Comfort','Δ Fan','Δ Chiller','Δ Pump',
                    'Δ Gas','Δ Vent heat kWh','Δ Vent cool kWh','Δ AHU on pp'],
                   [[n,*[fmt(100*(summary[n][c]['total_score']/summary[d0][c]['total_score']-1),'+.3f')
                         for c in ('Train-6','OOD-4')],
                     *[fmt(r[s]-clean[s],'+.8f') for s in ('comfort_score',*METERS)],
                     *[fmt(r[s]-clean[s],'+.1f') for s in EXTRA[:2]],
                     fmt(100*(r['ahu_on_frac_occupied']-clean['ahu_on_frac_occupied']),'+.2f')]
                    for n in list(VARIANTS)[1:] for r in [aggregate(n)]])]
    for n in (d1,d2,best_both):
        r = aggregate(n)
        best, worst = sorted(PANEL,key=lambda k:by_pair[n,k][base]['total_pct'])[::len(PANEL)-1]
        largest = max(('comfort_score',*METERS),key=lambda s:abs(r[s]-clean[s]))
        body.append(f'**{n}.** Occupied AHU on-time was {r["ahu_on_frac_occupied"]*100:.2f}% '
                    f'({clean["ahu_on_frac_occupied"]*100:.2f}% for D0). Ventilation heat changed by '
                    f'{r[EXTRA[0]]-clean[EXTRA[0]]:+,.1f} kWh and ventilation cool by '
                    f'{r[EXTRA[1]]-clean[EXTRA[1]]:+,.1f} kWh per episode. The largest absolute contribution '
                    f'to the score change from D0 was {largest.replace("_score","")} at {r[largest]-clean[largest]:+.8f}. '
                    f'Against V3 the largest improvement or smallest loss was {best} '
                    f'({by_pair[n,best][base]["total_pct"]:+.3f}%), and the opposite end was {worst} '
                    f'({by_pair[n,worst][base]["total_pct"]:+.3f}%).')
    losses = [k for k in PANEL if by_pair[recommendation,k][base]['total_score'] > TOL]
    body += [f'**Selection.** {recommendation} minimizes Combined-10 loss among the tested policies and archived '
             'references that match or improve both V3 cohort means. The best dual-direction policy was '
             f'{best_both} ({triplet(best_both,"v3")} vs V3). '
             f'The recommended policy regressed against V3 on {len(losses)} scenarios'
             + (' ('+', '.join(losses)+').' if losses else '.') +
             ' The panel includes the four OOD scenarios used for selection. The larger verification panel will '
             'test how well these changes carry over to additional episodes.',
             'The pulse pressure and valve settings determine a one-step achievable target. The inherited candidate search '
             'can select higher pressure to meet the original comfort bounds. D5 can extend a charge once for buffer '
             'alone. An unsafe forecast may still require subsequent wake steps. D2 uses reheat over the retained AHU '
             'action history for its direction gate. The duty-enabled tank-drain rule uses all comfort-mode intervals, '
             'including coasts.']
    rows_new = [r for r in checkpoint['rows'] if r['variant'] in VARIANTS]
    residuals = {s:max(r['max_abs_residual'][s] for r in rows_new) for s in rows_new[0]['max_abs_residual']}
    body += ['## Verification',
             f'Both new Python sources passed py_compile. Each of the eight policies passed a 24-step simulator '
             f'smoke test. All 80 Colab candidate episodes passed action bounds and finite reward checks at every '
             f'one of {len(rows_new)*STEPS:,} intervals. Maximum absolute residuals were '
             + ', '.join(f'{k} {v:.3g}' for k,v in residuals.items())+'.',
             f'The original 20 score rows are authoritative. Task 004 summary SHA-256 is '
             f'`{refined.ARCHIVE_SHA}`. Task 005 comparison SHA-256 is `{COMP_SHA}`. '
             'The policy, runner, helper and OOD specification digests match the archives. Task 004 did not save '
             'individual training-file digests. The training inputs match Task 005’s per-file manifest on the '
             'host and the Colab workers. Each OOD reconstruction matched frozen config, floor, zone map and weather hashes.',
             'The installed CLI calls its quota command `colab usage`. Each provisioning attempt ran inside a '
             'cleanup handler. The following readings come from the account before provisioning and after shutdown.']
    for i,a in enumerate(checkpoint['colab'],1):
        for label in ('before','after'):
            if label in a:
                body.append(f'### Attempt {i}, {label}\n\n```text\n'+a[label]['sessions']+'\n'+a[label]['usage']+'\n```')
    (OUT/'report.md').write_text('\n\n'.join(body)+'\n')
    short = ['# Task 006 summary',
             f'**Recommended for 30-train + 10-OOD verification: {recommendation}.**',
             table(['Cohort','V3','C1','Recommended','Δ V3 %','Δ C1 %','W/T/L'],
                   [[c,fmt(summary[base][c]['total_score'],'.9f'),fmt(summary[c1][c]['total_score'],'.9f'),
                     fmt(scores[c]['total_score'],'.9f'),fmt(pct(recommendation,c),'+.4f'),
                     fmt(pct(recommendation,c,'c1'),'+.4f'),'/'.join(map(str,scores[c]['wtl']))] for c in COHORTS]),
             f'Best dual-direction policy: {best_both}, {totals(best_both)} (Train / OOD / combined). '
             f'Combined occupied AHU on-time was {100*aggregate(best_both)["ahu_on_frac_occupied"]:.2f}% '
             f'and the worst occupied deviation was {aggregate(best_both)[EXTRA[2]]:.3f} K. '
             f'D0/C1 simultaneous reheat averaged {clean["simultaneous_reheat_kwh"]:.2f}/'
             f'{aggregate(c1)["simultaneous_reheat_kwh"]:.2f} kWh.',
             f'py_compile passed for both sources. Smoke: 8 × 24 steps. Colab: 80 × 4,032 = 322,560 finite, '
             f'bounded and reconciled intervals. Additional diagnostic replays: {measured}. '
             + ', '.join(f'{k} max error {v:.3g}' for k,v in residuals.items())+'.',
             ('Three omitted reference diagnostics are unavailable on the archived 14-day panel.'
              if not measured else 'Diagnostic replays matched the archived reference scores and meters.'),
             'Final Colab shutdown verified.\n\n```text\n'+checkpoint['colab'][-1]['after']['sessions']+'\n'
             +checkpoint['colab'][-1]['after']['usage']+'\n```',
             '## Files',
             '- `experiments/v4_duty_cycle_candidates.py` implements D0–D7.\n'
             '- `experiments/run_v4_duty_cycle_colab.py` runs and verifies the study.\n'
             '- `results/v4_duty_cycle/checkpoint.json` retains smoke, individual Colab measurements, input hashes and quota logs.\n'
             '- `results/v4_duty_cycle/summary.json` contains cohort aggregates and selection.\n'
             '- `results/v4_duty_cycle/comparison.json` contains paired rows and differences from both references.\n'
             '- `results/v4_duty_cycle/report.md` contains tables, physical interpretation and verification.\n'
             '- `.codex-tasks/006-v4-duty-cycle-ablations-colab-summary.md` contains this task summary.']
    TASK_SUMMARY.write_text('\n\n'.join(short)+'\n')


def finish(checkpoint, refs, verify_saved=False):
    rows = {k:dict(v, **dict.fromkeys(EXTRA), source='archived') for k,v in refs.items()}
    for r in checkpoint['rows']:
        key = (r['variant'],r['scenario'])
        validate(r,key,refs)
        if key in refs:
            rows[key].update({s:r[s] for s in EXTRA}, diagnostics_source='validated_colab_replay')
        else:
            rows[key] = r
    if set(rows) != set(itertools.product((*REFS,*VARIANTS),PANEL)):
        raise ValueError('Incomplete paired comparison')
    summary, paired = paired_summary(rows)
    ranking = sorted(VARIANTS,key=lambda n:summary[n]['Combined-10']['total_score'])
    acceptable = [n for n in (*REFS,*VARIANTS) if all(summary[n][c]['delta_pct_v3'] <= 0
                                                       for c in ('Train-6','OOD-4'))]
    winner = min(acceptable,key=lambda n:summary[n]['Combined-10']['total_score'])
    outputs = {'summary.json': dict(steps=STEPS, cohorts=COHORTS, summary=summary,
                    combined_ranking=ranking, recommended=winner, colab=checkpoint['colab']),
               'comparison.json': dict(steps=STEPS, sha256=checkpoint['sha256'],
                    reference_archives={str(refined.ARCHIVE.relative_to(ROOT)):refined.ARCHIVE_SHA,
                                        str(COMP.relative_to(ROOT)):COMP_SHA},
                    rows=[rows[n,k] for n in (*REFS,*VARIANTS) for k in PANEL], paired=paired)}
    for filename, expected in outputs.items():
        if verify_saved:
            if read(OUT/filename) != expected:
                raise ValueError(f'{filename} differs from the checked episode records')
        else:
            diag.write_json(OUT/filename, expected)
    report(summary, rows, paired, checkpoint, winner, ranking)
    print('Verified 80 candidate episodes and 20 archived references. Recommended:', winner, flush=True)


if __name__ == '__main__':
    main()
