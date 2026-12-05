"""Run 70 isolated and 30 combined 4,032-step episodes on three warm Colab CPUs."""
from __future__ import annotations

import argparse
import ast
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import contextmanager
import datetime as dt
import itertools
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import random
import re
import shutil
import signal
import sys
import tempfile
import time
import zipfile

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path[:0] = [str(ROOT), str(HERE)]
import run_v4_ablations_colab as old
import diag_v3_worker as diag
import v4_refined_candidates as candidates

from run_v4_ablations_colab import (
    COHORTS, METRICS, OOD, PANEL, REMOTE, SCORES, SPEC, STEPS, TOL, TRAIN,
    assign, check_action, cli, execute, parallel, read, retry, row_list, table,
)

OUT = ROOT/'results/v4_refined'
ARCHIVE = ROOT/'results/v4_ablations/stage1_summary.json'
ARCHIVE_SHA = 'f8f3eec35600b08ab86ab1f3e1b0569952f8bd8bd092de674db3a627d1e10678'
REFERENCES = ['B0_V3', 'M4a_MultiP_EconOff']
S1, S2 = list(candidates.ISOLATED), list(candidates.COMBINATIONS)
NAMES = [f'sb_refined{i}' for i in (1, 2, 3)]
BUNDLE = (Path(__file__), HERE/'v4_refined_candidates.py', HERE/'run_v4_ablations_colab.py',
          HERE/'v4_ablation_candidates.py', HERE/'diag_v3_worker.py',
          ROOT/'policies/energy_balanced_v3.py', SPEC, ARCHIVE)


def fingerprints():
    sha = {p.name: diag.digest(p) for p in BUNDLE}
    # Task 004 did not store individual training file hashes. Pin the inputs on
    # the submitting host and require the deployed starter-kit to match.
    kit = ROOT/'starter-kit'
    for key in TRAIN:
        folder = kit/'smart_buildings/training_scenarios'/key
        config = folder/'config.gin'
        csv = re.search(r"^weather_csv_path = '([^']+)'", config.read_text(), re.M)[1]
        for path in (config, folder/'zone_map.npy', folder/'floor_plan.npy', kit/csv):
            sha[str(path.relative_to(kit))] = diag.digest(path)
    return sha


def load_references():
    if diag.digest(ARCHIVE) != ARCHIVE_SHA:
        raise ValueError('Task 004 archive SHA-256 mismatch')
    data = read(ARCHIVE)
    pairs = {p['building']+'/'+p['weather'] for p in read(SPEC)['pairs']}
    if data['steps'] != STEPS or not set(OOD) <= pairs:
        raise ValueError('Frozen horizon or OOD panel mismatch')
    saved = [r for r in data['rows'] if r['variant'] in REFERENCES]
    rows = {(r['variant'], r['scenario']): r for r in saved}
    if len(saved) != 20 or set(rows) != set(itertools.product(REFERENCES, PANEL)):
        raise ValueError('Frozen references require two complete copies of the same panel')
    sha = old.fingerprints()
    for (n, k), r in rows.items():
        old.validate(r, n, k, sha, {})
    if old.summarize(rows, REFERENCES) != {n: data['summary'][n] for n in REFERENCES}:
        raise ValueError('Archived cohort means differ from paired references')
    return rows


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
    if smoke:
        if 'R2a' in policy.modules and not np.allclose(policy.neighbor_weights.sum(axis=1), 1.):
            raise ValueError('Wall matrix has invalid row sums')
        if 'R2b' in policy.modules and not np.all((policy.slab_alpha >= 0.) & (policy.slab_alpha <= 1.)):
            raise ValueError('Dual-slab blend outside bounds')
    row = dict(variant=name, scenario=key, steps=steps, finite_reward_steps=steps,
               wall_seconds=round(time.monotonic()-started, 3),
               ahu_on_frac_occupied=ctrl['ahu_on_frac_occupied'], occupied_ahu_steps=ctrl['occupied_ahu_steps'],
               simultaneous_reheat_kwh=meters['simultaneous_reheat_kwh'],
               activity=dict(policy.activity), modules=sorted(policy.modules))
    row.update({s: sums[s]/steps for s in SCORES})
    row.update({label: meters[m+'_reward_loss'] for label, m in zip(('fan','chiller','pump','gas'), diag.METERS)})
    return row


def smoke_test():
    tree = ast.parse((HERE/'v4_refined_candidates.py').read_text())
    imports = {a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names}
    imports.update(n.module for n in ast.walk(tree) if isinstance(n, ast.ImportFrom))
    allowed = {'__future__', 'collections', 'numpy', 'math', 'policies.energy_balanced_v3',
               'experiments.v4_ablation_candidates'}
    if imports - allowed:
        raise ValueError(f'Unexpected policy imports {imports - allowed}')
    load_references()
    # Exercise all switches together as well as every isolated policy.
    a, b, graph, slab, pulse, econ, pre = S1
    combos = dict(zip(S2, ([a, graph], [b, slab, pre], [a, graph, slab, pulse, econ, pre])))
    prior = Path.cwd()
    rows = []
    with tempfile.TemporaryDirectory() as tmp:
        kit = Path(tmp)/'starter-kit'
        shutil.copytree(ROOT/'starter-kit', kit, ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
        os.environ['NUMBA_CACHE_DIR'] = str(Path(tmp)/'numba')
        try:
            os.chdir(kit)
            sys.path.insert(0, str(kit))
            folder = kit/'smart_buildings/training_scenarios'/TRAIN[0]
            config = folder/'config.gin'
            def workday(match):
                day = dt.datetime.fromisoformat(match[1])
                day += dt.timedelta(days=(1-day.weekday()) % 7)
                return "start_timestamp = '" + day.replace(hour=5).strftime('%Y-%m-%d %H:%M') + "'"
            config.write_text(re.sub(r"start_timestamp = '([^']+)'", workday, config.read_text(), count=1))
            for name in S1+S2:
                row = episode(name, TRAIN[0], folder, combos, steps=24, smoke=True)
                rows.append(row)
                print(f'{name}: 24 bounded actions and reconciled rewards', flush=True)
        finally:
            os.chdir(prior)
            sys.path.remove(str(kit))
    diag.write_json(OUT/'smoke.json', dict(sha256=fingerprints(), combinations=combos, rows=rows))


def summarize(rows, variants):
    stage = old.summarize(rows, variants)
    for n in variants:
        for cohort, keys in COHORTS.items():
            counts = Counter()
            for k in keys:
                counts.update(rows[n, k]['activity'])
            stage[n][cohort]['activity'] = dict(counts)
    return stage


def choose(stage):
    a, b, graph, slab, pulse, econ, pre = S1
    def delta(n, cohort='Combined-10'):
        return stage[n][cohort]['delta_pct']

    first, second = sorted((a, b), key=lambda n: (delta(n), max(delta(n, 'Train-6'), delta(n, 'OOD-4'))))
    clean = [n for n in (graph, slab, econ) if delta(n) < 0.
             and max(delta(n, 'Train-6'), delta(n, 'OOD-4')) <= .05]
    c1 = [first, *clean]
    if min(delta(pre), delta(pre, 'OOD-4')) < 0.:
        c2 = [*c1, pre]
    else:
        alternatives = [[r, *s] for r in (first, second) for size in range(len(clean)+1)
                        for s in itertools.combinations(clean, size) if [r, *s] != c1]
        c2 = min(alternatives, key=lambda members: sum(delta(n) for n in members))
    if delta(pulse) < 0.:
        c3 = [*c1, *([pre] if pre in c2 else []), pulse]
    else:
        c3 = [a, graph, econ, pre]
        if set(c3) == set(c2):
            # C2 already tests the explicit interaction. Change only comfort pricing on C3.
            c3 = [b, graph, econ, pre]
    return dict(zip(S2, (c1, c2, c3)))


def validate(row, name, key, sha, combos):
    if (row['variant'], row['scenario'], row['steps'], row['finite_reward_steps']) != (name, key, STEPS, STEPS):
        raise ValueError(f'Incomplete episode {name}/{key}')
    if row['sha256'] != sha or row['modules'] != sorted(candidates.candidate_class(name, combos).modules):
        raise ValueError(f'Stale code, module selection or input for {name}/{key}')
    if (not all(math.isfinite(row[s]) and row[s] >= 0 for s in METRICS)
            or not 0 <= row['ahu_on_frac_occupied'] <= 1 or row['occupied_ahu_steps'] <= 0
            or any(type(v) != int or v < 0 for v in row['activity'].values())):
        raise ValueError(f'Invalid metrics for {name}/{key}')
    diag.close(row['total_score'], sum(row[s] for s in SCORES[1:]), key)
    diag.close(row['energy_score']+row['carbon_score'], sum(row[s] for s in ('fan','chiller','pump','gas')), key)


def verify_stage(rows, variants, combos, sha):
    for name, key in itertools.product(variants, PANEL):
        validate(rows[name, key], name, key, sha, combos)
    return summarize(rows, variants)


def run_job(task, folders, combos, sha):
    diag.remote_setup()
    name, key = task
    row = episode(name, key, Path(folders[key]), combos)
    row['sha256'] = sha
    return row


def worker(plan_path):
    import traceback
    target = plan_path.parent
    try:
        plan = read(plan_path)
        diag.remote_setup()
        sha = fingerprints()
        if sha != plan['sha256']:
            raise ValueError('Deployment fingerprint mismatch')
        tasks, combos = plan['tasks'], plan['combinations']
        folders = {k: str(diag.pair_directory(k)) for k in sorted({t[1] for t in tasks})}
        with ProcessPoolExecutor(max_workers=min(len(os.sched_getaffinity(0)), len(tasks)),
                                 mp_context=mp.get_context('spawn')) as pool:
            futures = {pool.submit(run_job, task, folders, combos, sha): task for task in tasks}
            rows = []
            for future in as_completed(futures):
                rows.append(future.result())
                diag.write_json(target/'progress.json', rows)
                print('Completed', *futures[future], flush=True)
        diag.write_json(target/'status.json', {'done': len(rows)})
    except BaseException:
        diag.write_json(target/'status.json', {'error': traceback.format_exc()})
        raise


@contextmanager
def sessions(transport, accounting):
    def state():
        return {k: retry(lambda: transport.command(k), k) for k in ('sessions', 'usage')}
    archive = OUT/'colab_accounting.json'
    if archive.exists():
        prior = read(archive)
        accounting['previous_attempts'] = [*prior.pop('previous_attempts', []), prior]
    accounting['before'] = state()
    print(accounting['before'], flush=True)
    started = time.monotonic()
    try:
        for name in NAMES:
            print(transport.command('new', '-s', name, '--high-mem'), flush=True)
        yield
    finally:
        errors = []
        current = retry(lambda: transport.command('sessions'), 'session list')
        named = re.findall(r'^\s*\[([^]]+)\]', current, re.M)
        for name in dict.fromkeys([*NAMES, *(n for n in named if n != 'colab')]):
            try:
                transport.stop(name)
            except RuntimeError as exc:
                errors.append(str(exc))
        accounting['after'] = state()
        accounting['elapsed_seconds'] = round(time.monotonic()-started, 2)
        diag.write_json(archive, accounting)
        print(accounting['after'], flush=True)
        if ('No active sessions' not in accounting['after']['sessions']
                or 'Active assignments: 0' not in accounting['after']['usage']):
            raise RuntimeError(f'Colab shutdown incomplete {errors} {accounting["after"]}')


def deploy(transport, session):
    transport.colab.bootstrap_remote(transport.colab.find_colab_bin(), session)
    with tempfile.TemporaryDirectory() as tmp:
        bundle = Path(tmp)/'refined.zip'
        with zipfile.ZipFile(bundle, 'w', zipfile.ZIP_DEFLATED) as archive:
            for local in BUNDLE:
                archive.write(local, local.relative_to(ROOT))
        retry(lambda: cli(transport, 'upload', '-s', session, bundle, REMOTE/'refined.zip'), session)
    code = """
from pathlib import Path
from zipfile import ZipFile
p = Path('/content/work')
with ZipFile(p/'refined.zip') as z:
    z.extractall(p)
spec = p/'ood10_spec.json'
if not spec.exists():
    spec.symlink_to(p/'results/v3_diagnostic/ood10_spec.json')
for i in (1,2):
    (p/f'refined-stage{i}').mkdir(exist_ok=True)
print('READY')
"""
    retry(lambda: execute(transport, session, code), session)
    print(f'{session} deployed', flush=True)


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
    remote_dir = REMOTE/f'refined-stage{stage}'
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
        process = subprocess.Popen([sys.executable, '-u', '/content/work/experiments/run_v4_refined_colab.py',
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


def rank_results(stage):
    def both(n):
        return all(stage[n][c]['delta_pct'] < 0 for c in ('Train-6', 'OOD-4'))
    names = [*S1, *S2, REFERENCES[1]]
    safe = [n for n in names if both(n) and stage[n]['Combined-10']['losses'] == 0]
    improving = [n for n in names if both(n)]
    def best(options):
        return min(options, key=lambda n: (stage[n]['Combined-10']['total_score'],
                   len(stage[n]['Combined-10']['activity']), names.index(n))) if options else None
    return best(safe), best(improving)


def report(rows, stages, combos, accounting):
    summary = {**stages[0], **stages[1]}
    safe, fastest = rank_results(summary)
    winner = safe or fastest or 'B0_V3'
    lines = ['# Refined V4 paired ablations',
             'Each scenario contributes its mean loss over 4,032 five-minute intervals, with equal weight '
             'within a cohort. Lower scores are better. Fan, chiller, pump and gas are contributions to '
             'energy plus carbon loss. SimRh is simultaneous chiller/reheat kWh per episode. AHU on is the '
             'mean scenario percentage of occupied AHU intervals with the fan commanded on. W/T/L counts '
             'paired scenario wins, ties and losses at an absolute tolerance of 1e-10. Activity counts are sums.']
    for i, stage in enumerate(stages, 1):
        lines.append(f'## Stage {i}')
        for cohort in COHORTS:
            lines.append(f'### {cohort}')
            body = []
            for n, v in {**{r: summary[r] for r in REFERENCES}, **stage}.items():
                s = v[cohort]
                body.append([n, f'{s["total_score"]:.10f}', f'{s["delta_pct"]:+.8f}%',
                             *[f'{s[k]:.8f}' for k in (*SCORES[1:], 'fan', 'chiller', 'pump', 'gas')],
                             f'{s["simultaneous_reheat_kwh"]:.3f}', f'{100*s["ahu_on_frac_occupied"]:.3f}',
                             f'{s["wins"]}/{s["ties"]}/{s["losses"]}',
                             ', '.join(f'{k}={v}' for k, v in s['activity'].items()) or '—'])
            lines.append(table(['Variant','Total','Δ vs V3','Comfort','Energy','Carbon','Fan','Chiller',
                                'Pump','Gas','SimRh','AHU on %','W/T/L','Activity'], body))
    lines.append('## Stage 2 membership')
    for n, members in combos.items():
        lines.append(f'- **{n}** uses {", ".join(members)}. Its airflow policy includes M4a.')
    lines.append('C1 selects the lower Combined-10 R1 loss and each eligible observer or free-cooling '
                 'module. When R7 qualifies, C2 adds it. Otherwise C2 ranks the remaining clean '
                 'memberships by the sum of isolated Combined-10 changes. C3 adds pulse when its isolated '
                 'Combined-10 loss improves on V3, and otherwise tests the specified four-module interaction.')
    lines.append('## Architectural verdict')
    if safe:
        ms = rows[safe, PANEL[0]]['modules']
        lines.append(f'{safe} is the lowest Combined-10 loss among tested configurations that improve both '
                     f'cohorts with zero scenario losses. Its module set is {", ".join(ms)}. '
                     'This is the panel-qualified architecture for the full 30-train and 10-OOD evaluation.')
    else:
        lines.append('No tested configuration improved both cohorts with zero scenario losses. Retain V3 pending broader evaluation.')
    if fastest:
        v = summary[fastest]
        lines.append(f'{fastest} has the lowest Combined-10 loss among configurations improving both cohorts. '
                     f'Train {v["Train-6"]["delta_pct"]:+.6f}%, OOD {v["OOD-4"]["delta_pct"]:+.6f}%, '
                     f'Combined {v["Combined-10"]["delta_pct"]:+.6f}% with {v["Combined-10"]["losses"]} losses.')
    lines.extend(['The same four OOD scenarios informed selection and evaluation. These are measured effects '
                  'on this fixed panel. Independent scenario evidence is needed for a statistical or generalization claim.',
                  '## Paired scenarios and subsystem changes',
                  'Changes in the component columns are absolute mean loss per interval. SimRh changes are kWh per episode. '
                  'AHU on changes are percentage points.'])
    for n in dict.fromkeys([winner, *([fastest] if fastest else []), *S1, *S2, REFERENCES[1]]):
        lines.append(f'### {n}')
        body = []
        for key in PANEL:
            b, r = rows[REFERENCES[0], key], rows[n, key]
            d = r['total_score']-b['total_score']
            body.append([key, f'{b["total_score"]:.10f}', f'{r["total_score"]:.10f}',
                         f'{100*d/b["total_score"]:+.7f}%', 'W' if d < -TOL else 'L' if d > TOL else 'T',
                         *[f'{r[k]-b[k]:+.8f}' for k in (*SCORES[1:], 'fan', 'chiller', 'pump', 'gas')],
                         f'{r["simultaneous_reheat_kwh"]-b["simultaneous_reheat_kwh"]:+.3f}',
                         f'{100*(r["ahu_on_frac_occupied"]-b["ahu_on_frac_occupied"]):+.3f}',
                         ', '.join(f'{k}={v}' for k, v in r['activity'].items()) or '—'])
        lines.append(table(['Scenario','B0_V3','Candidate','Δ vs V3','Result','Δ comfort','Δ energy','Δ carbon',
                            'Δ fan','Δ chiller','Δ pump','Δ gas','Δ SimRh','Δ AHU on','Activity'], body))
    lines.extend(['## Verification', 'The new episodes contain 403,200 finite, bounded action/reward steps. Every '
                  'step reconciled its reward and meter contributions using the Task 004 checks. '
                  'The ten archived V3 and ten M4a episodes were reused. Their policy, runner, helper, worker '
                  'and OOD specification hashes match. Training input hashes were checked from local to remote. '
                  'Task 004 archived the training scenario identities without per-file training digests. '
                  f'Task 004 archive SHA-256 is `{ARCHIVE_SHA}`. All ten policies passed 24 local steps.',
                  'The controller’s tariff model uses V3 gas constants and R1 applies the weekend electricity rate. '
                  'The simulator’s reward function supplies the actual billed rates for reconciliation.',
                  '### Colab after shutdown',
                  '\x60\x60\x60text\n'+accounting['after']['sessions']+'\n'+accounting['after']['usage']+'\n\x60\x60\x60'])
    (OUT/'report.md').write_text('\n\n'.join(lines)+'\n')


def check_smoke(sha):
    saved = read(OUT/'smoke.json')
    if saved['sha256'] != sha or [r['variant'] for r in saved['rows']] != S1+S2:
        raise ValueError('Local smoke manifest mismatch')
    for row in saved['rows']:
        if (row['steps'], row['finite_reward_steps']) != (24, 24):
            raise ValueError('Incomplete smoke test')
        if row['modules'] != sorted(candidates.candidate_class(row['variant'], saved['combinations']).modules):
            raise ValueError('Incorrect smoke policy')


def verify():
    import py_compile
    with tempfile.TemporaryDirectory() as tmp:
        for source in BUNDLE[:2]:
            py_compile.compile(str(source), cfile=str(Path(tmp)/(source.stem+'.pyc')), doraise=True)
    sha = fingerprints()
    check_smoke(sha)
    rows = load_references()
    first, full = read(OUT/'stage1_summary.json'), read(OUT/'comparison.json')
    if (len(full['rows']) != 100 or full['steps'] != STEPS or first['steps'] != STEPS
            or full['archive_sha256'] != ARCHIVE_SHA or first['archive_sha256'] != ARCHIVE_SHA):
        raise ValueError('Incorrect episode count, horizon or baseline archive')
    for row in full['rows']:
        key = row['variant'], row['scenario']
        if key in rows:
            raise ValueError(f'Duplicate episode {key}')
        rows[key] = row
    s1 = verify_stage(rows, S1, {}, sha)
    refs = summarize(rows, REFERENCES)
    combos = choose(s1)
    s2 = verify_stage(rows, S2, combos, sha)
    if (first['rows'] != row_list(rows, S1) or first['stage1'] != s1 or first['combinations'] != combos
            or full['stage1'] != s1 or full['stage2'] != s2 or full['combinations'] != combos
            or full['references'] != refs or first['references'] != refs):
        raise ValueError('Saved results differ from paired episodes')
    accounting = read(OUT/'colab_accounting.json')
    if 'No active sessions' not in accounting['after']['sessions'] or 'Active assignments: 0' not in accounting['after']['usage']:
        raise ValueError('Missing verified shutdown')
    report(rows, ({**refs, **s1}, s2), combos, accounting)
    print('py_compile OK; smoke 10 x 24; 100/100 new episodes; 403200 finite, reconciled steps. '
          'Reused 20 frozen reference episodes. Zero active sessions.', flush=True)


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
    sha = fingerprints()
    rows = load_references()
    if not (OUT/'smoke.json').exists() or read(OUT/'smoke.json')['sha256'] != sha:
        smoke_test()
    check_smoke(sha)
    refs = summarize(rows, REFERENCES)
    def terminate(*_):
        raise KeyboardInterrupt('termination requested')
    signal.signal(signal.SIGTERM, terminate)
    with sessions(transport, {'sessions': NAMES}):
        parallel(lambda name: deploy(transport, name), NAMES)
        s1 = run_stage(transport, S1, {}, rows, sha, 1)
        combos = choose(s1)
        common = dict(steps=STEPS, archive_sha256=ARCHIVE_SHA, references=refs, stage1=s1, combinations=combos)
        diag.write_json(OUT/'stage1_summary.json', dict(**common, rows=row_list(rows, S1)))
        print('Selected combinations:', combos, flush=True)
        s2 = run_stage(transport, S2, combos, rows, sha, 2)
        diag.write_json(OUT/'comparison.json', dict(**common, stage2=s2, rows=row_list(rows, S1+S2)))
    verify()
    for stage in (1, 2):
        (OUT/f'stage{stage}_checkpoint.json').unlink(missing_ok=True)


if __name__ == '__main__':
    main()
