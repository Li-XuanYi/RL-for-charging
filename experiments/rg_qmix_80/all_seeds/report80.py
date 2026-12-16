"""Audit the 80% benchmark and export results, with optional paired comparisons."""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from statistics import fmean, pstdev

import numpy as np


DT, HORIZON, HOLD = 90, 5400, 270
TARGET, BETA = .80, .02
METHODS = ('MBA-RL', 'RG-QMIX')
COLORS = ('#154c79', '#b54b19')
CELLS = ('#0a6c78', '#b54b19', '#725ba6')


def write_table(path, rows):
    with path.open('w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def first_time(values, times):
    return next((float(t) for t,ok in zip(times,values) if ok),None)


def charge_metrics(socs, success, times=None):
    """Include initial state t=0, exclude the post-charge hold even on failure."""
    if times is None:
        times = np.arange(len(socs))*DT
    times, socs = np.asarray(times,float), np.asarray(socs,float)
    if not len(socs) or len(times)!=len(socs) or times[-1]>HORIZON+1e-5:
        raise ValueError('Missing initial state or charge trace longer than 5400 s')
    if (socs.shape!=(len(times),3) or not np.isfinite(socs).all() or
            socs.min() < -1e-7 or socs.max()>1):
        raise ValueError('Expected three finite SOC fractions per state')
    sigma = socs.std(axis=1)
    balanced = sigma <= BETA+1e-10
    charged = socs.min(axis=1) >= TARGET
    joint = balanced & charged
    duration = float(times[-1])
    if success and not joint[-1]:
        raise ValueError('Claimed success contradicts terminal charge state')
    bad = np.flatnonzero(~balanced)
    stable = float(times[bad[-1]+1 if len(bad) else 0]) if balanced[-1] else None
    return dict(
        time_score_s=duration if success else HORIZON,
        imbalance_soc_s=float(np.sum((sigma[:-1]+sigma[1:])*np.diff(times)*.5)),
        success_pct=100 * int(success),
        balance_s=first_time(balanced,times),
        stable_balance_s=stable if success else None,
        sustained_balance_start_s=stable,
        sustained_balance_charging_duration_s=duration-stable if stable is not None else 0.,
        rebalance_loss_count=int(np.sum(balanced[:-1] & ~balanced[1:])),
        t80_s=first_time(charged,times),
        first_joint_s=first_time(joint,times),
        joint_s=duration if success else None,
        recorded_charge_s=duration,
        min_soc_final=float(min(socs[-1])),
        sigma_final=float(sigma[-1]),
    )


def charge_samples(row):
    """Accept native duplicate switch times or one SOC sample per second."""
    n = row['n_charge']
    if 'dense_soc' not in row and 'dense_t' not in row:
        return np.arange(n+1)*DT, np.asarray(row['soc'][:n+1])
    t, s = np.asarray(row['dense_t'],float), np.asarray(row['dense_soc'],float)
    if (not len(t) or t.ndim!=1 or s.shape!=(len(t),3) or not np.isfinite(t).all()
            or not np.isfinite(s).all() or abs(t[0])>1e-5
            or abs(t[-1]-len(row['currents'])*DT)>1e-5
            or np.any(np.diff(t)<-1e-8) or np.any(np.diff(t)>1+1e-5)):
        raise ValueError('Incomplete or invalid 1 Hz SOC trace')
    t = np.where(abs(t-np.rint(t))<1e-5,np.rint(t),t)
    ref = np.arange(len(row['soc']))*DT
    idx = np.searchsorted(t,ref)
    if np.any(t[idx]!=ref) or np.max(abs(s[idx]-row['soc']))>1e-7:
        raise ValueError('SOC mismatch between dense and decision samples')
    if row['safe'] and (s.max()>.95+1e-7 or s.min() < -1e-7):
        raise ValueError('Safety flag contradicts 1 Hz SOC trace')
    end = idx[n]
    if row['success'] and (s[end:].min()<TARGET-1e-7 or s[end:].std(axis=1).max()>BETA+1e-7):
        raise ValueError('Claimed success contradicts 1 Hz hold samples')
    return t[:end+1], s[:end+1]


def audit(row):
    n = row['n_charge']
    soc, currents = row['soc'], row['currents']
    success, safe = row['success'], row['safe']
    if row['method'] not in METHODS or not row['case']:
        raise ValueError('Unknown method or missing case')
    if not isinstance(n, int) or n < 0 or len(soc) != len(currents) + 1:
        raise ValueError('Misaligned state and current traces')
    if not 0 <= len(currents) - n <= HOLD // DT:
        raise ValueError('Bad hold length')
    if not isinstance(safe, bool) or not isinstance(success, bool):
        raise ValueError('The peak safety and success flags must be boolean')
    if any(len(u) != 3 or any(not math.isfinite(a) or not 0 <= a <= 7.5 for a in u)
           for u in currents):
        raise ValueError('Three finite currents in the range 0 to 7.5 A required')
    if safe and any(max(s) > .95 + 1.e-7 for s in soc):
        raise ValueError('Claimed safety contradicts a sampled SOC')
    if any(len(s) != 3 or any(not math.isfinite(v) for v in s) for s in soc[n+1:]):
        raise ValueError('Invalid SOC in zero-current hold')
    if any(abs(a) > 1.e-10 for u in currents[n:] for a in u):
        raise ValueError('Nonzero applied current during hold')
    if success and not (safe and (len(currents) - n) * DT == HOLD and
                        all(min(s) >= TARGET-1e-7 and pstdev(s) <= BETA+1e-7 for s in soc[n:])):
        raise ValueError('Claimed success contradicts safety, 80%, 2% or 270 s hold')
    if any(not math.isfinite(t) or t < 0 for t in row['decision_ms']):
        raise ValueError('Nonfinite or negative decision latency')
    t,s = charge_samples(row)
    return dict(method=row['method'], case=row['case'],
                **charge_metrics(s,success,t), safety_pct=100 * int(safe),
                sample_step_s=1 if 'dense_soc' in row else DT,
                hold_s=(len(currents) - n) * DT, reason=row.get('reason', ''),
                mean_decision_ms=fmean(row['decision_ms']) if row['decision_ms'] else None)


def trace_table(rows):
    out = []
    for row in rows:
        for i, s in enumerate(row['soc']):
            u = row['currents'][i - 1] if i else [None]*3
            phase = 'init' if not i else ('charge' if i <= row['n_charge'] else 'hold')
            out.append(dict(method=row['method'], case=row['case'], t_s=i * DT, phase=phase,
                            soc1=s[0], soc2=s[1], soc3=s[2], sigma=pstdev(s),
                            i1_a=u[0], i2_a=u[1], i3_a=u[2]))
    return out


LABELS = {
    'time_score_s': 'Time score (s)',
    'imbalance_soc_s': 'Accumulated imbalance (SOC fraction s)',
    'success_pct': 'Completed (%)',
    'safety_pct': 'Within limits (%)',
    'balance_s': 'First balance (s)',
    'stable_balance_s': 'Balance retained until completion (s)',
    't80_s': 'All cells at 80% (s)',
    'first_joint_s': 'First joint attainment before hold check (s)',
    'joint_s': 'Joint attainment with successful hold (s)',
    'mean_decision_ms': 'Decision time (ms per step, case means)',
}


def organize(rows):
    if not rows:
        raise ValueError('No evaluation records')
    groups = {}
    for r in rows:
        cases = groups.setdefault(r['method'], {})
        if r['case'] in cases:
            raise ValueError('Duplicate evaluation for a method and case')
        cases[r['case']] = r
    if len(groups) == 2:
        a, b = [groups[k] for k in METHODS]
        if set(a) != set(b):
            raise ValueError('Pairing requires the same evaluation cases')
        if any(('dense_soc' in a[k]) != ('dense_soc' in b[k]) for k in a):
            raise ValueError('Pairing requires the same sampling interval')
        if any(max(abs(v-w) for v,w in zip(a[k]['soc'][0], b[k]['soc'][0])) > 1e-8
               for k in a):
            raise ValueError('Pairing requires the same initial SOC for every case')
    return {method: groups[method] for method in METHODS if method in groups}


def summarize(metrics):
    """Do not compare a fast subset of one method to a different subset of the other."""
    grouped = {r['method']: {} for r in metrics}
    for r in metrics:
        grouped[r['method']][r['case']] = r
    keys = sorted(next(iter(grouped.values())))
    result = []
    for metric in LABELS:
        keep = [k for k in keys if all(g[k][metric] is not None for g in grouped.values())]
        row = dict(metric=metric, n=len(keep), total=len(keys))
        for method in METHODS:
            if method in grouped:
                row[method] = fmean(grouped[method][k][metric] for k in keep) if keep else None
        if len(grouped) == 2:
            base, rg = [row[m] for m in METHODS]
            rate = metric.endswith('_pct')
            row['gain'] = ((rg - base if rate else
                           (100 * (base - rg) / base if base else None)) if keep else None)
            row['unit'] = 'pp' if rate else '%'
        result.append(row)
    return result


def markdown(summary, methods, rows=()):
    paired = len(methods) == 2
    headers = ['Metric', 'Cases', *methods] + (['Gain'] if paired else [])
    lines = ['# ' + ' and '.join(methods) + ' · 80% SOC', '',
             '| ' + ' | '.join(headers) + ' |',
             '|---|' + '---:|' * (len(headers)-1)]
    for r in summary:
        vals = [LABELS[r['metric']], f"{r['n']}/{r['total']}"]
        vals += [f'{r[m]:.2f}' if r[m] is not None else '—' for m in methods]
        if paired:
            vals.append(f"{r['gain']:+.2f} {r['unit']}" if r['gain'] is not None else '—')
        lines.append('| ' + ' | '.join(vals) + ' |')
    lines += ['', 'Each cell must reach 80% with a population SOC standard deviation at or below '
              '0.02 and satisfy the operating limits through a 270 s zero-current hold. '
              'The simulator supplies the peak-limit flag. Failed trials receive 5400 s. '
              'The score and the trapezoidal SOC imbalance integral exclude the hold. '
              'Early failures can shorten the recorded imbalance integral.', '',
              'Event means include only cases reaching the event. A retained balance starts '
              'at the first sample of the last uninterrupted balanced interval of a successful run.']
    if paired:
        lines += ['', 'Both columns use the same paired cases per row. Gains are reductions '
                  'relative to MBA-RL, except that rate changes use percentage points. '
                  'Relative changes from zero are undefined.']
    if rows and all('dense_soc' in r for r in rows):
        lines += ['', 'Event times and the imbalance integral use the 1 Hz SOC traces. '
                  'The charging stop is checked every 90 s.']
    elif rows:
        lines += ['', 'At least one record only has 90 s decision samples. Its event times '
                  'and integral are approximate.']
    archived = [r for r in rows if r.get('original_policy_target')==.9]
    if archived:
        replayed = sum(r['source']=='SPMe replay' for r in archived)
        lines += ['', f'MBA-RL used the logged actions of the original 90% policy. '
                  f'The 80% stop required a new SPMe hold in {replayed} of {len(archived)} cases. '
                  'The remaining holds use the archived samples. MBA-RL was not retrained.']
    return '\n'.join(lines) + '\n'


def figures(out, groups, trains):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10,
                         'text.color': '#172b45', 'axes.labelcolor': '#425569',
                         'xtick.color': '#425569', 'ytick.color': '#425569',
                         'axes.edgecolor': '#adc0cc', 'axes.spines.right': False,
                         'axes.spines.top': False, 'axes.axisbelow': True,
                         'grid.color': '#dce5eb', 'grid.linewidth': .7,
                         'axes.titleweight': 'bold', 'pdf.fonttype': 42})

    def pencil(c, label, ls='-'):
        return Line2D([], [], color=c, lw=2, ls=ls, label=label)

    def save(fig, title, legends, stem, footer):
        fig.text(.025, .974, title, fontsize=16, weight='bold', va='top')
        fig.legend(handles=legends, ncol=len(legends), loc='upper right',
                   bbox_to_anchor=(.988, .975), frameon=False, columnspacing=1.15,
                   handletextpad=.45)
        fig.text(.025, .012, footer, color='#52667b', va='bottom', fontsize=9)
        fig.savefig(out / (stem + '.png'), dpi=200, facecolor='white')
        plt.close(fig)

    if trains:
        fig, ax = plt.subplots(figsize=(11.5, 4.7))
        fig.subplots_adjust(left=.10, right=.97, bottom=.22, top=.82)
        legend = []
        for method, hist in trains.items():
            c = COLORS[METHODS.index(method)]
            x = [r['total_steps'] for r in hist]
            y = [r['return'] for r in hist]
            smooth = [fmean(y[max(0,i-4):i+1]) for i in range(len(y))]
            ax.plot(x, y, lw=1, alpha=.30, color=c, marker='.', markersize=4)
            ax.plot(x, smooth, color=c, lw=2.15, marker='.' if len(y) == 1 else None)
            legend.append(pencil(c, method))
        ax.grid(axis='y')
        ax.set(xlabel='Training environment steps', ylabel='Episode return')
        save(fig, 'Training return', legend, 'training',
             'Light lines show individual episodes. Dark lines show the trailing mean of up to five episodes.')

    keys = sorted(next(iter(groups.values())))
    nc = min(3, len(keys))
    nr = math.ceil(len(keys)/nc)
    height = max(4.4, 2.25*nr + 1.7)
    paired = len(groups) == 2
    ymax_sigma = max(pstdev(s) for g in groups.values() for r in g.values()
                     for s in r['soc'][:r['n_charge']+1])
    for stem, title, ylabel in [('soc', 'Cell charge', 'State of charge (%)'),
                                ('imbalance', 'Cell imbalance', 'SOC standard deviation (percentage points)'),
                                ('currents', 'Applied currents', 'Executed current (A)')]:
        fig, axs = plt.subplots(nr, nc, squeeze=False, sharex=True, sharey=True,
                                figsize=(12.3, height))
        fig.subplots_adjust(left=.085, right=.97, top=1-.93/height,
                            bottom=.92/height, wspace=.15, hspace=.43)
        limits = {'soc': (0, 100), 'currents': (-.25, 7.9),
                  'imbalance': (0, max(3., math.ceil(ymax_sigma * 105)))}
        if stem == 'imbalance':
            legend = [pencil(COLORS[METHODS.index(m)], m) for m in groups]
            legend += [pencil('#536372', '2 pp threshold', ':')]
        else:
            legend = [pencil(c, f'Cell {j+1}') for j,c in enumerate(CELLS)]
            if paired:
                legend += [pencil('#536372', METHODS[0], '--'), pencil('#536372', METHODS[1])]
            else:
                title = next(iter(groups)) + '  /  ' + title
        for i, ax in enumerate(axs.flat):
            if i >= len(keys):
                ax.set_visible(False)
                continue
            key = keys[i]
            ax.grid(axis='y')
            ax.set(ylim=limits[stem], xlim=(-.7, 90.7), xticks=[0, 30, 60, 90])
            ax.tick_params(length=3, labelsize=9)
            if stem in ('soc', 'imbalance'):
                ax.axhline(80 if stem == 'soc' else 2, color='#536372', lw=1.1, ls=':')
            status = []
            for m, cases in groups.items():
                r = cases[key]
                n = r['n_charge']
                if stem != 'currents':
                    t,states = charge_samples(r)
                    t = t/60
                else:
                    t = np.arange(n+1)*DT/60
                if stem == 'imbalance':
                    ax.plot(t, 100*states.std(axis=1), lw=1.85,
                            color=COLORS[METHODS.index(m)], marker='.' if n == 0 else None)
                else:
                    ls = '--' if paired and m == METHODS[0] else '-'
                    for j,c in enumerate(CELLS):
                        if stem == 'soc':
                            ax.plot(t, states[:,j]*100, lw=1.5, color=c, ls=ls,
                                    marker='.' if n == 0 else None)
                        elif n:
                            ax.stairs([u[j] for u in r['currents'][:n]], t, baseline=None,
                                      lw=1.3, color=c, ls=ls)
                status.append(f'{n*DT/60:g} min' if r['success'] else 'Failed')
            ax.set_title(key, loc='left', fontsize=10.5, pad=6, color='#172b45')
            ax.set_title('  /  '.join(status), loc='right', fontsize=9, weight='normal',
                         color='#a23821' if 'Failed' in status else '#296967', pad=6)
        fig.text(.014, .51, ylabel, rotation=90, ha='center', va='center', fontsize=11)
        fig.text(.53, .41/height, 'Charging time (min)', ha='center', fontsize=11)
        prefix = 'Panel status follows MBA-RL / RG-QMIX. ' if paired else ''
        save(fig, title, legend, stem, prefix + 'Panels show the recorded charging interval. '
             'Completion requires every cell at 80%, balance and a 270 s hold.')


def run(run_dir, baseline=None, plots=True):
    rows, trains = [], {}
    dirs = [Path(run_dir)] + ([Path(baseline)] if baseline else [])
    for src in dirs:
        records = json.loads((src / 'evaluation.json').read_text(encoding='utf-8-sig'))
        rows.extend(records)
        training = src / 'training.jsonl'
        if training.exists():
            method_set = {r['method'] for r in records}
            for line in training.read_text(encoding='utf-8-sig').splitlines():
                if not line.strip():
                    continue
                r = json.loads(line)
                method = r.get('method') or (next(iter(method_set)) if len(method_set) == 1 else None)
                if method in method_set:
                    trains.setdefault(method, []).append(r)
    metrics = [audit(r) for r in rows]
    groups = organize(rows)
    summary = summarize(metrics)
    out = Path(run_dir) / 'report'
    out.mkdir(exist_ok=True)
    write_table(out / 'metrics.csv', metrics)
    write_table(out / 'traces.csv', trace_table(rows))
    write_table(out / 'summary.csv', summary)
    if any('dense_soc' in row for row in rows):
        with (out/'dense_traces.csv').open('w',encoding='utf-8',newline='') as f:
            writer = csv.writer(f)
            writer.writerow(['method','case','t_s','phase','soc1','soc2','soc3','sigma'])
            for row in rows:
                if 'dense_soc' not in row:
                    continue
                sig = np.std(row['dense_soc'],axis=1)
                for t,s,d in zip(row['dense_t'],row['dense_soc'],sig):
                    phase = 'charge' if t<=row['n_charge']*DT+1e-5 else 'hold'
                    writer.writerow([row['method'],row['case'],t,phase,*s,d])
    result = markdown(summary, list(groups),rows)
    (out / 'summary.md').write_text(result, encoding='utf-8')
    if plots:
        figures(out, groups, trains)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run_dir', type=Path)
    parser.add_argument('--baseline', type=Path, help='Optional matched MBA-RL run directory')
    parser.add_argument('--no-plots', action='store_true')
    args = parser.parse_args()
    print(run(args.run_dir, args.baseline, not args.no_plots))
