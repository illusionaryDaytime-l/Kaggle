"""Repeat the 40-zone timing gate with interleaved, bit-verified closed-loop traces."""
from __future__ import annotations

from contextlib import chdir
from datetime import datetime, timedelta
from hashlib import sha256
import json
import os
from pathlib import Path
import random
import re
import sys
import tempfile
import time

# Deployment uses small matrices. Set the numerical runtime's thread count
# before importing NumPy, including Apple's Accelerate backend.
for variable in ('VECLIB_MAXIMUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[variable] = '1'

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from experiments import v6_dagger_worker as data
from experiments.v6_candidates import VARIANTS,WEIGHTS
from experiments.run_v4_ablations_colab import check_action
from experiments.run_v5_pipeline_colab import atomic_json


def capture():
    import yaml
    from smart_buildings import evaluate as ev,run_floor_generator as fg
    from smart_buildings.smart_control.utils import scenario_generator as sg
    traces = {}
    with tempfile.TemporaryDirectory() as tmp,chdir(data.old.KIT):
        source = Path(tmp)/'building.yaml'
        source.write_text(yaml.safe_dump(fg.build_config(900,'latency_40','composite')))
        folder = Path(sg.generate_scenario_from_config(
            sg.load_scenario_from_parts(str(source),'denver_2',tmp))['output_dir'])
        gin = folder/'config.gin'
        def monday(m):
            start = datetime.fromisoformat(m[1])+timedelta(days=1,hours=-5)
            return f"start_timestamp = '{start:%Y-%m-%d %H:%M}'"
        gin.write_text(re.sub(r"start_timestamp = '([^']+)'",monday,gin.read_text(),count=1))
        for name,cls in VARIANTS.items():
            random.seed(0)
            np.random.seed(0)
            env = ev.load_hybrid_environment(gin)
            env.metrics_path = None
            meta,spec = ev.create_building_meta_data(env,folder),env.action_spec()
            policy = cls(meta,spec)
            if policy.n_zones!=40:
                raise ValueError('Unexpected timing geometry')
            keys = tuple(sorted(spec))
            rows = []
            obs,_ = env.reset()
            for i in range(312):
                obs = np.asarray(obs).copy()
                hour = policy._hour(obs)
                action = policy.get_action(obs)
                check_action(action,spec)
                rows.append((obs,digest_action(action,keys),hour))
                obs,r,done,trunc,_ = env.step(ev.validate_action(action,spec))
                if not np.isfinite(r) or done or trunc:
                    raise ValueError(f'Invalid timing step {name}/{i}')
            traces[name] = (meta,spec,rows,keys)
    return traces


def digest_action(action,keys):
    return sha256(b''.join(np.asarray(action[k]).tobytes() for k in keys)).digest()


def measure(traces):
    names = list(traces)
    samples = {k:[] for k in names}
    for repeat in range(3):
        policies = {k:VARIANTS[k](traces[k][0],traces[k][1]) for k in names}
        rotation = (names if repeat%2==0 else names[::-1])*2
        for i in range(312):
            first = (i+repeat)%len(names)
            for name in rotation[first:first+len(names)]:
                obs,expected,hour = traces[name][2][i]
                cpu = time.thread_time_ns()
                start = time.perf_counter_ns()
                action = policies[name].get_action(obs)
                elapsed = (time.perf_counter_ns()-start)/1e6
                cpu_ms = (time.thread_time_ns()-cpu)/1e6
                if digest_action(action,traces[name][3])!=expected:
                    raise ValueError(f'Replay action mismatch {name}/{i}')
                if i>=24:
                    samples[name].append((repeat,hour,elapsed,cpu_ms))
    stats = {}
    for name,rows in samples.items():
        repeats,hours,wall,cpu = np.array(rows).T
        stats[name] = dict(median_ms=float(np.median(wall)),p95_ms=float(np.percentile(wall,95)),
                           occupied_median_ms=float(np.median(wall[(hours>=6)&(hours<19)])),
                           thread_median_ms=float(np.median(cpu)),
                           pass_medians_ms=[float(np.median(wall[repeats==i])) for i in range(3)])
    return stats


def document():
    """Record the prespecified interleaved repeat alongside the initial native sweep."""
    p = data.OUT/'report.md'
    task = ROOT/'.codex-tasks/011-v6-dagger-ensemble-gpu-and-ablate-colab-summary.md'
    timing = json.loads((data.OUT/'latency.json').read_text())
    text = p.read_text()
    recommendation = 'for standalone freeze and full verification.'
    scope = 'for freezing into `policies/energy_balanced_v6.py`, followed by full Train-30 and OOD-10 verification before notebook sync.'
    text = text.replace(recommendation,scope)
    # Compare to the frozen manifest only during final reporting.
    from experiments.run_v6_pipeline_colab import SPEC,SPEC_SHA,digest
    if digest(ROOT/SPEC)!=SPEC_SHA:
        raise ValueError('Unexpected evaluation manifest')
    spec = json.loads((ROOT/SPEC).read_text())
    forbidden_seeds = set(spec['selected_seeds'])
    forbidden_pairs = {r['building']+'/'+r['weather'] for r in spec['pairs']}
    metrics_file = data.OUT/'training_metrics.json'
    metrics = json.loads(metrics_file.read_text())
    specs = data.audit()
    audit = {}
    for name,keys in [('train',[e['key'] for e in metrics['episodes'] if e['split']=='train']),
                      ('validation',[e['key'] for e in metrics['episodes'] if e['split']=='val']),
                      ('calibration',list(data.CALIBRATION))]:
        seeds = {data.approved_seed(k,specs,calibration=name=='calibration') for k in keys}
        strips = {k.split('/')[1] for k in keys}
        audit[name] = dict(episodes=len(keys),seeds=sorted(seeds),strips=sorted(strips),
            frozen_seed_overlap=sorted(seeds&forbidden_seeds),frozen_pair_overlap=sorted(set(keys)&forbidden_pairs),
            forbidden_strip_overlap=sorted(strips&data.old.FORBIDDEN))
        if any(audit[name][k] for k in ('frozen_seed_overlap','frozen_pair_overlap','forbidden_strip_overlap')):
            raise ValueError(f'Final leakage audit failed in {name}')
    audit['train_validation_seed_overlap'] = sorted(set(audit['train']['seeds'])&set(audit['validation']['seeds']))
    if audit['train_validation_seed_overlap']:
        raise ValueError('Shared training and validation geometry')
    audit['verified_ood_spec_sha256'] = SPEC_SHA
    metrics['anti_leakage_audit'] = audit
    atomic_json(metrics_file,metrics)
    marker = '## Local 40-zone inference'
    start = text.index(marker)
    end = text.index('## Compute and reconciliation',start)
    over = sum(v['median_ms']>=4 for v in timing['sequential_original']['variants'].values())
    rows = [marker,'',
            f'The initial sequential native sweep had {over} policies at or above 4 ms. The repeat interleaved all nine policies '
            'with one BLAS thread. Each policy replayed its own closed-loop observations in three independent episodes. '
            'All 8,424 action dictionaries matched native execution byte for byte. Each interleaved statistic uses '
            '864 measured calls per policy after 24 warmup steps per replay.','',
            '| Policy | Initial native median ms | Interleaved median ms | Interleaved P95 ms | Occupied median ms |',
            '| --- | --- | --- | --- | --- |']
    for name,v in timing['variants'].items():
        original = timing['sequential_original']['variants'][name]['median_ms']
        rows.append(f"| {name} | {original:.3f} | {v['median_ms']:.3f} | {v['p95_ms']:.3f} | {v['occupied_median_ms']:.3f} |")
    comparison = json.loads((data.OUT/'ablation_comparison.json').read_text())
    summary_rows = json.loads((data.OUT/'ablation_summary.json').read_text())['rows']
    records = {(r['variant'],r['scenario']):r for r in summary_rows}
    by_number = {int(name.split('_')[1][1:]):name for name in VARIANTS if name.startswith('V6_')}
    pre = metrics['heads']['pre']
    pre_note = (f"The prestart head retained the V5 initialization after {len(pre['curve'])-1} training epochs. "
                "C3 versus C1 measures the revised gates with those retained weights." if pre['best_epoch']==0 else
                f"The prestart head selected epoch {pre['best_epoch']}.")
    rows.extend(['','## Component checks','',
        'Percentages use the comparator mean loss. SimRh changes use the cohort sum. '+pre_note,'',
        '| Change | Train-6 loss Δ % | OOD-4 loss Δ % | Train-6 SimRh Δ kWh | OOD-4 SimRh Δ kWh |',
        '| --- | --- | --- | --- | --- |'])
    for child,parent,label in [(1,0,'Ensemble, C1 vs V5'),(2,1,'Calibrated margins, C2 vs C1'),
                               (3,1,'Prestart, C3 vs C1'),(4,3,'Selective Top-K, C4 vs C3'),
                               (5,3,'Daytime and boiler, C5 vs C3'),(7,6,'Training calibration, C7 vs C6')]:
        pairs = [(comparison[c][by_number[child]],comparison[c][by_number[parent] if parent else 'V5_Ref'])
                 for c in ('Train-6','OOD-4')]
        deltas = [100*(c['total_score']/b['total_score']-1) for c,b in pairs]
        simrh = [c['simultaneous_reheat_kwh']-b['simultaneous_reheat_kwh'] for c,b in pairs]
        rows.append(f'| {label} | {deltas[0]:+.4f} | {deltas[1]:+.4f} | {simrh[0]:+.1f} | {simrh[1]:+.1f} |')
    rows.extend(['','### Targeted prestart scenarios','',
                 'The early-window column is the change in 02:00–04:55 total loss divided by all episode steps. '
                 'Singapore_6 also contributed to calibration.','',
                 '| Scenario | C1 loss | C3 loss | C3 vs C1 % | C3 vs C1 early-window loss |',
                 '| --- | --- | --- | --- | --- |'])
    for key in ('building_train_4/singapore_3','ood_b0/phoenix_5','ood_b0/minneapolis_1'):
        c,b = records[by_number[3],key],records[by_number[1],key]
        d = c['tod']['02:00–04:55']-b['tod']['02:00–04:55']
        rows.append(f"| {key} | {b['total_score']:.9f} | {c['total_score']:.9f} | "
                    f"{100*(c['total_score']/b['total_score']-1):+.4f} | {d:+.9f} |")
    output = text[:start]+'\n'.join(rows)+'\n\n'+text[end:]
    output = output.replace('The three thermal members contain', 'The specified layer widths give')
    count = f"{metrics['parameter_count']:,}"
    output = output.replace(count+' parameters.',count+' thermal parameters across the three members.')
    for r in json.loads((data.OUT/'compute.json').read_text()):
        accelerators = [m['accelerator'] for m in r['machines'] if 'allocated_at' in m]
        if r['kind']=='GPU' and accelerators:
            minutes = r['elapsed_seconds']/60
            prefix = f"| GPU | {len(accelerators)} | {minutes:.1f} |"
            output = output.replace(prefix,prefix.replace('GPU',accelerators[0]+' GPU'),1)
    output = output.replace('Final Colab query returned `No active sessions found on server.`.','Final Colab query returned `No active sessions found on server.`')
    p.write_text(output)
    summary = task.read_text().replace(recommendation,scope)
    eligible = [n for n in VARIANTS if n!='V5_Ref' and timing['variants'][n]['median_ms']<4]
    if '## Paired result' not in summary and eligible:
        k = min(eligible,key=lambda n:comparison['Train-6'][n]['total_score'])
        brief = ['## Paired result','',
                 f'| Cohort | Fresh V5 loss | {k} loss | Change vs V5 | W/T/L |',
                 '| --- | --- | --- | --- | --- |']
        for c in ('Train-6','OOD-4','Combined-10'):
            m = comparison[c][k]
            brief.append(f"| {c} | {comparison[c]['V5_Ref']['total_score']:.9f} | {m['total_score']:.9f} | "
                         f"{m['delta_pct_V5_Ref']:+.3f}% | {'/'.join(map(str,m['wtl']))} |")
        brief.extend(['',f"The export occupies {metrics['weight_json_bytes']:,} bytes. The training-selected policy took "
                      f"{timing['variants'][k]['median_ms']:.3f} ms per step in the interleaved benchmark and "
                      f"{timing['sequential_original']['variants'][k]['median_ms']:.3f} ms in the initial native sweep.",
                      '', 'Final shutdown verification returned `No active sessions found on server.`',''])
        summary = summary.replace('## File inventory','\n'.join(brief)+'\n## File inventory')
    task.write_text(summary)
    if 'v6_latency.py' not in summary:
        task.write_text(summary.rstrip()+'\n- `experiments/v6_latency.py` repeats the 40-zone latency gate with '
            'interleaved, byte-verified closed-loop replays. Run it after the Colab pipeline to reproduce the timing table.\n')


def main():
    path = data.OUT/'latency.json'
    previous = json.loads(path.read_text())
    initial = previous.get('sequential_original',previous)
    result = measure(capture())
    atomic_json(path,dict(variants=result,sequential_original=initial,zones=40,warmup=24,steps=288,passes=3,
        measured_steps_per_variant=864,seed=900,strip='denver_2',numpy=np.__version__,blas_threads=1,
        interleaved=True,bit_verified_actions=3*312*len(VARIANTS),
        weight_file_sha256=sha256(WEIGHTS.read_bytes()).hexdigest()))
    for name,m in result.items():
        print(name,m,flush=True)
    if (data.OUT/'ablation_summary.json').is_file():
        from experiments.run_v6_pipeline_colab import report
        report()
        document()


if __name__=='__main__':
    if sys.argv[1:]==['--report-only']:
        document()
    else:
        main()
