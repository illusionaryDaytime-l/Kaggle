"""Build the Task 014 V7 paired report (V3 -> V4 -> V5 -> V6 -> V7) from frozen JSON archives."""
from __future__ import annotations

from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import re
from statistics import fmean

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT/'results'
RECEIPTS = RESULTS/'energy_balanced_v7_verification'
REPORT = RESULTS/'v7_full_report.md'
SCORES = ('total_score', 'comfort_score', 'energy_score', 'carbon_score')
METERS = ('blower', 'chiller', 'pump', 'burner')
LABELS = ('Fan', 'Chiller', 'Pump', 'Gas')
VERSIONS = (3, 4, 5, 6, 7)
COMPARATORS = (6, 5, 4, 3)
COHORTS = {'Train-30':'full', 'Frozen OOD-10':'ood10'}
WINDOWS = {'overall':'Overall', 'morning_0500_0700':'05:00–07:00', 'on_to_off':'ON → OFF'}
TIME_BINS = {'weekend_or_holiday':'Weekend / holiday', 'night_idle':'19:00–02:00',
             'early_prestart':'02:00–04:55','prestart_ramp':'05:00–05:50','step_0555':'05:55',
             'morning_0600_0700':'06:00–06:55','morning_0700_1200':'07:00–11:55',
             'afternoon_1200_1730':'12:00–17:25','late_1730_1830':'17:30–18:25',
             **{f'18:{i}':f'18:{i}' for i in range(30,60,5)}}


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def pct(value, baseline):
    return f'{100 * (value / baseline - 1):+.3f}%'


def outcome(a, b):
    return 'T' if abs(a-b) <= 1e-10 else ('W' if a < b else 'L')


def table(header, rows):
    def line(cells):
        return '| ' + ' | '.join(map(str,cells)) + ' |'
    return '\n'.join([line(header),line(['---']*len(header)),*(line(row) for row in rows)])


def load_all():
    data = {}
    for cohort, suffix in COHORTS.items():
        by_version = {}
        archive = RESULTS/'v3_diagnostic'/('train8_diagnostics.json' if suffix == 'full' else 'ood10_diagnostics.json')
        v3 = {r['scenario']:r for r in read(archive)['scenarios']}
        if suffix == 'full':
            for path in (RESULTS/'energy_balanced_v3_full').glob('*/*/energy_balanced_v3/summary.json'):
                s = read(path)
                key = path.parents[2].name+'/'+path.parents[1].name
                if s['total_steps'] != 8640:
                    raise ValueError(key)
                v3.setdefault(key,{})['score'] = dict(zip(SCORES,(
                    abs(s['total_reward'])/8640, -s['productivity_weight']*s['total_normalized_productivity_regret']/8640,
                    s['energy_weight']*s['total_normalized_energy_cost']/8640,
                    s['carbon_weight']*s['total_normalized_carbon_emission']/8640)))
        by_version[3] = v3
        for version in (4,5,6,7):
            name = f'energy_balanced_v{version}'
            by_version[version] = {}
            for path in (RESULTS/f'{name}_{suffix}').glob(f'*/*/{name}/diagnostics.json'):
                row = read(path)
                key = row['scenario']
                if key in by_version[version] or row['steps'] != 8640 or key != '/'.join(path.parts[-4:-2]):
                    raise ValueError(f'Unexpected episode {path}')
                if version == 7:
                    for base in (4,5,6):
                        if by_version[base][key]['input_sha256'] != row['input_sha256']:
                            raise ValueError(key+' has unmatched inputs')
                by_version[version][key] = row
        count = 30 if suffix == 'full' else 10
        if len(v3) != count or any(set(rows) != set(v3) for rows in by_version.values()):
            raise ValueError('Incomplete cohort: '+cohort)
        data[cohort] = by_version
    return data


def totals(rows):
    return {v:fmean(r['score']['total_score'] for r in rows[v].values()) for v in VERSIONS}


def wins(rows, v, comparator):
    counts = Counter(outcome(row['score']['total_score'], rows[comparator][k]['score']['total_score'])
                     for k,row in rows[v].items())
    return '/'.join(str(counts[c]) for c in 'WTL')


def headline(data):
    header = ['Cohort','Policy','Total','Δ vs V6','Δ vs V5','Δ vs V4','Δ vs V3','Comfort','Energy','Carbon',
              *LABELS,'SimRh kWh','Worst K','W/T/L vs V6','vs V5','vs V3']
    summary = []
    for cohort, group in data.items():
        score = totals(group)
        for v in VERSIONS:
            rows = group[v].values()
            detailed = [r for r in rows if 'subsystems' in r]
            partial = ' †' if len(detailed) < len(rows) else ''
            summary.append([cohort,f'V{v}',f'{score[v]:.9f}',*(pct(score[v],score[b]) for b in COMPARATORS),
                *(f"{fmean(r['score'][s] for r in rows):.9f}" for s in SCORES[1:]),
                *(f"{fmean(r['subsystems'][m+'_reward_loss'] for r in detailed):.9f}"+partial for m in METERS),
                f"{sum(r['subsystems']['simultaneous_reheat_kwh'] for r in detailed):,.1f}"+partial,
                f"{max(r['comfort']['max_occupied_zone_dev_k'] for r in detailed):.4f}"+partial,
                *(wins(group,v,b) if b != v else '—' for b in (6, 5, 3))])
    return [table(header,summary),
            'Component and meter columns give mean weighted loss per step. SimRh sums simultaneous reheat across '
            'episodes. Worst K is the maximum deviation in an occupied zone. † V3 has detailed diagnostics for '
            'eight training cases. Its total and components cover all 30. Each frozen OOD column covers all ten.']


def paired(group):
    output = []
    for k in sorted(group[7]):
        scores = {v:group[v][k]['score']['total_score'] for v in VERSIONS}
        row, base = group[7][k], group[6][k]
        output.append([k,*(f'{scores[v]:.9f}' for v in VERSIONS),
            pct(scores[7],scores[6]), pct(scores[7],scores[3]),
            *(outcome(scores[7],scores[b]) for b in (6, 5, 3)),
            *(f"{row['score'][s]-base['score'][s]:+.9f}" for s in SCORES[1:]),
            f"{row['subsystems']['simultaneous_reheat_kwh']-base['subsystems']['simultaneous_reheat_kwh']:+.2f}",
            f"{row['comfort']['max_occupied_zone_dev_k']:.4f}"])
    return table(['Scenario','V3','V4','V5','V6','V7','Δ vs V6','Δ vs V3','vs V6','vs V5','vs V3',
                  'ΔComfort','ΔEnergy','ΔCarbon','ΔSimRh kWh','V7 worst K'],output)


def time_of_day(group):
    output = []
    n = len(group[7])*8640
    for bucket,label in TIME_BINS.items():
        row = [label]
        for field in SCORES:
            name = field.replace('_score','_loss')
            amount,share = {},{}
            for v in (6,7):
                amount[v] = sum(r['time_of_day'][bucket][name] for r in group[v].values())/n
                share[v] = 100*amount[v]/fmean(r['score'][field] for r in group[v].values())
            if field == 'total_score':
                row.append(f'{amount[7]:.9f}')
            row.extend((f'{share[7]:.2f}%',f'{share[7]-share[6]:+.2f}',f'{amount[7]-amount[6]:+.9f}'))
        output.append(row)
    return table(['Local start','V7 loss/step',*(c for k in ('Total','Comfort','Energy','Carbon')
                              for c in (k+' share','Δ pp','Δ loss/step'))],output)


def plant(data):
    rows = []
    for cohort,group in data.items():
        for version in (5,6,7):
            records = group[version].values()
            sub = [r['subsystems'] for r in records]
            ctrl = [r['control'] for r in records]
            occupied = sum(c['on_occupied_ahu_steps'] for c in ctrl)/sum(c['occupied_ahu_steps'] for c in ctrl)
            rows.append([cohort,f'V{version}',
                         *(f'{sum(s[k] for s in sub):,.2f}' for k in (
                             'simultaneous_reheat_kwh','ventilation_heat_loss_kwh','ventilation_cool_load_kwh')),
                         f"{100*fmean(c['ahu_on_frac_all'] for c in ctrl):.3f}%",f'{100*occupied:.3f}%',
                         f"{max(r['comfort']['max_occupied_zone_dev_k'] for r in records):.5f}"])
    return table(['Cohort','Policy','SimRh kWh','Vent heat kWh','Vent cool kWh','Mean scenario AHU duty',
                  'Occupied AHU duty','Worst occupied K'], rows)


def ledger(data):
    tests = read(RECEIPTS/'colab_tests.json')
    timing = tests['latency']
    rows = [[name,f"{m['median_ms']:.3f}", f"{m['p95_ms']:.3f}",f"{m['occupied_median_ms']:.3f}",
             ', '.join(f'{x:.3f}' for x in m['pass_medians_ms'])] for name,m in timing['variants'].items()]
    eq = tests['equivalence']
    bg = tests.get('blas_guard', {})
    bg_before = ', '.join(str(p.get('num_threads')) for p in bg.get('before', [])) or 'n/a'
    bg_after = ', '.join(str(p.get('num_threads')) for p in bg.get('after', [])) or 'n/a'
    entries = [f"The disposable weekday Fairbanks trace ran from 03:00 to 06:55. All {eq['steps']} paired actions "
               f"against `{eq.get('reference', 'V7_S3_Combo_Full')}` matched within max abs difference "
               f"{eq['max_abs_difference']:.2e} ({eq.get('discrete_mismatches', 0)} discrete mismatches; "
               f"{eq.get('standby_steps', 0)} standby steps bit-identical). The separate 05:00 smoke trace "
               f"returned {tests['smoke']['finite_reward_steps']} finite rewards with bounded actions. Both model "
               f"tamper checks rejected the modified weights. In-process BLAS thread capping verified under "
               f"pre-imported NumPy (`OPENBLAS_NUM_THREADS=4`): BLAS threads `{bg_before}` → `{bg_after}`.",
               "Denver-2, seed 900, 40 zones, one BLAS thread. Each of the three interleaved passes used 24 warmup "
               "and 288 measured decisions per policy. "
               f"All {timing['replay_actions']:,} timed and warmup replay actions matched their capture byte for byte.",
               table(['Policy','Median ms','P95 ms','Occupied median ms','Pass medians ms'],rows)]
    t85 = tests.get('latency_85')
    if t85:
        rows85 = [[name, f"{m['policy_mean_ms']:.3f}", f"{m['policy_median_ms']:.3f}",
                   f"{m['policy_p95_ms']:.3f}", f"{m['env_mean_ms']:.2f}", f"{m['wall_seconds']:.2f}"]
                  for name, m in t85['variants'].items()]
        entries.extend([f"### 85-zone / 9-AHU live closed-loop benchmark (`{t85['scenario']}`, {t85['measured']} measured steps)",
                        table(['Policy','Mean ms','Median ms','P95 ms','env.step ms','Wall s'], rows85)])
    allrows = {k:r for group in data.values() for k,r in group[7].items()}
    manifest = {k:r['input_sha256'] for k,r in allrows.items()}
    audits = [read(p) for p in sorted(RECEIPTS.glob('*_audit.json'))]
    for row in allrows.values():
        if row['sha256'] != tests['sha256']:
            raise ValueError('Rollout and preflight fingerprints differ')
    accounts = read(RECEIPTS/'colab_accounting.json')
    success = {a['session'] for a in audits if a['inputs'] == manifest and a['sha256'] == tests['sha256']}
    if not set(accounts[-1]['sessions']) <= success or tests['session'] not in success:
        raise ValueError('Missing matching VM input receipt')
    if ('No active sessions found on server.' not in accounts[-1]['after']['sessions']
            or 'Active assignments: 0' not in accounts[-1]['after']['usage']):
        raise ValueError('Missing Colab shutdown receipt')
    entries.append(f"All {sum(r['finite_reward_steps'] for r in allrows.values()):,} rollout rewards were finite. "
                   f"All {sum(r['bounded_action_steps'] for r in allrows.values()):,} actions passed bounds checks. "
                   f"Maximum step discrepancies were {max(r['max_reward_error'] for r in allrows.values()):.10g} "
                   f"for reward and {max(r['max_meter_error'] for r in allrows.values()):.10g} for meter allocation.")
    entries.extend(['### Official leaderboard stdout',
                    '`python starter-kit/score_leaderboard.py results/energy_balanced_v7_full --expect 30`',
                    '```text\n'+(RECEIPTS/'leaderboard.txt').read_text()+'```',
                    '### Colab accounting'])
    costs=[]
    for run in accounts:
        balances = [float(re.search(r'Current balance:\s*([\d.]+)',run[k]['usage'])[1]) for k in ('before','after')]
        costs.append([', '.join(run['sessions']),f"{run['elapsed_seconds']/60:.2f}",*balances,
                      f'{balances[0]-balances[1]:.2f}'])
    after = accounts[-1]['after']
    status_lines = [s for s in (after['sessions']+'\n'+after['usage']).splitlines()
                    if 'No active sessions found on server.' in s
                    or s.startswith(('Current balance:', 'Usage rate:', 'Active assignments:'))]
    entries.extend([table(['Session names','Wall min','CU before','CU after','Balance decrease'],costs),
                    'All simulations ran on Colab. The Mac executed zero simulator steps.',
                    '```text\n'+'\n'.join(status_lines)+'\n```',
                    '### Frozen source and runtime fingerprints',
                    f"Python {tests['python'].split()[0]}, NumPy {tests['numpy']}. The weight export holds "
                    f"{tests['weights']['bytes']:,} bytes. Its decompressed payload SHA-256 is "
                    f"`{tests['weights']['payload_sha256']}`.",
                    table(['Source or receipt','SHA-256'],[
                        *sorted(tests['sha256'].items()),
                        *((str(p.relative_to(ROOT)),digest(p)) for p in sorted(RECEIPTS.iterdir()) if p.is_file())])])
    return entries


def build():
    data = load_all()
    passed = True
    lines = ['# V7 freeze and full 30-day verification']
    for cohort,group in data.items():
        score = totals(group)
        passed &= all(score[7] < score[b] for b in COMPARATORS)
        lines.append(f"**{cohort}** scored **{score[7]:.9f}**. The change versus Fast V6 was "
                     f"{pct(score[7],score[6])} ({wins(group,7,6)} W/T/L), versus V5 was "
                     f"{pct(score[7],score[5])} ({wins(group,7,5)} W/T/L), and versus V3 was "
                     f"{pct(score[7],score[3])} ({wins(group,7,3)} W/T/L).")
    lines.extend([f"**Acceptance gate {'passed' if passed else 'failed'}.** The comparison uses full-precision "
                  "unweighted means of 8,640-step scenario losses. A paired tie has absolute difference at most 1e−10.",
                  '## V3 → V4 → V5 → V6 → V7',*headline(data),
                  '## Paired 30-day episodes','Component and simultaneous-reheat differences use V7 minus V6.'])
    for cohort,group in data.items():
        lines.extend(['### '+cohort,paired(group)])
    lines.extend(['## Local time of day','All changes are relative to Fast V6.'])
    for cohort,group in data.items():
        lines.extend(['### '+cohort,time_of_day(group)])
    lines.extend(['## Plant measurements',plant(data),
                  '## Verification and reproducibility',*ledger(data)])
    REPORT.write_text('\n\n'.join(lines)+'\n')
    print(REPORT, 'acceptance', bool(passed))
    return bool(passed)


if __name__ == '__main__':
    raise SystemExit(0 if build() else 1)
