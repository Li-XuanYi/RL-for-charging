"""Rescore logged MBA-RL actions at an 80% target, without retraining the policy."""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import math
import statistics
from pathlib import Path

import numpy as np

from report80 import DT, HOLD, HORIZON, TARGET, BETA, audit, write_table

FIELDS = ('time_s','soc','voltage_V','temperature_K')
ZERO = [0., 0., 0.]


def reached(s):
    return min(s) >= TARGET and statistics.pstdev(s) <= BETA


def first_joint(soc):
    return next((i for i,s in enumerate(soc) if reached(s)), None)


def action_index(amp):
    idx = round(amp * 2)
    if not math.isclose(amp, idx / 2, abs_tol=1.e-8) or not 0 <= idx <= 15:
        raise ValueError(f"Executed current off the 0 to 7.5 A grid: {amp}")
    return idx


def triplet(values):
    if len(values) != 3 or any(not math.isfinite(v) for v in values):
        raise ValueError(f"Invalid three-cell vector: {values}")
    return [float(v) for v in values]


def archive(folder, seed, expected_case):
    """Load the executed currents and the native pre/post-switch samples."""
    case, m = [json.loads((folder / name).read_text(encoding='utf-8-sig'))
               for name in ('case.json','metrics.json')]
    if not (case == expected_case and case['case_id'] == m['case_id'] == folder.name and
            m['method_id'] == 'qmix' and m['seed'] == seed and m['decision_s'] == DT and
            m['test_family'] == 'random_nominal' and m['n_agents'] == 3 and
            m['task_success'] and m['constraints_satisfied'] and
            m['terminal_hold_observed_s'] == HOLD):
        raise ValueError(f'Unexpected source or incomplete original trace in {folder}')
    with (folder/'decisions.csv').open(encoding='utf-8-sig', newline='') as f:
        decisions = list(csv.DictReader(f))
    n = m['decision_count']
    if len(decisions) != n + HOLD//DT or n*DT > HORIZON:
        raise ValueError(f'Unexpected interval count in {folder}')
    currents = []
    for i,d in enumerate(decisions):
        u = triplet(json.loads(d['executed_current_A']))
        for a in u:
            action_index(a)
        if (int(d['decision_index']) != i or abs(float(d['time_s'])-(i+1)*DT)>1e-5
                or abs(float(d['duration_s'])-DT)>1e-5 or d['failure_reason']
                or d['phase'] != ('charge' if i<n else 'hold') or (i>=n and u!=ZERO)):
            raise ValueError(f'Invalid logged interval in {folder} at {i}')
        currents.append(u)
    intervals = [[[] for j in range(3)] for i in decisions]
    with gzip.open(folder/'trajectory.csv.gz','rt',encoding='utf-8-sig',newline='') as f:
        for r in csv.DictReader(f):
            i,j = int(r['decision_index']),int(r['cell'])-1
            if i == -1:
                continue  # initial sample also present as the first pre-switch sample
            if (r['phase'] != decisions[i]['phase'] or
                    abs(float(r['current_A'])-currents[i][j])>1e-8):
                raise ValueError(f'Trajectory/action mismatch in {folder} at {i}')
            intervals[i][j].append([float(r[key]) for key in FIELDS])
    x = np.asarray(intervals)
    if x.shape != (len(decisions),3,DT+2,4) or not np.isfinite(x).all():
        raise ValueError(f'Unexpected trajectory shape or nonfinite values in {folder}')
    expected = np.arange(len(decisions))[:,None,None]*DT + np.r_[0,0:DT+1]
    if (np.max(abs(x[:,:,:,0]-expected))>1e-5 or
            np.max(abs(x[0,:,0,1]-case['initial_soc']))>1e-8 or
            np.max(abs(x[1:,:,0,1:]-x[:-1,:,-1,1:]))>1e-6):
        raise ValueError(f'Invalid sampling grid or discontinuous trajectory in {folder}')
    return case, m, x, currents


def new_hold(case, x, currents):
    """Recreate the electrochemical state from t=0 before switching to zero current."""
    from control import Pack
    pack = Pack(case['plant_vectors'],case['initial_soc'],case['ambient_K'],DT,
                model_options=dict(rtol=1e-7,atol=1e-9,sample_dt_s=1.,
                                   physical_interlock=True,physical_soc_max=.95))
    n = len(currents)
    data = []
    for i,u in enumerate(currents + [ZERO]*(HOLD//DT)):
        result = pack.step(u)
        if result['failure'] or abs(result['interval_duration_s']-DT)>1e-5:
            raise RuntimeError(f"{case['case_id']} interval {i} replay aborted: {result['failure_reason']}")
        data.append([np.column_stack([s[k] for k in FIELDS]) for s in result['stats']])
    data = np.asarray(data)
    err = np.max(abs(data[:n]-x[:n]), axis=(0,1,2))
    # Validate the full prefix, including both sides of each current switch.
    if not np.isfinite(data).all() or np.any(err > [1e-5,1e-7,1e-5,1e-5]):
        raise ValueError(f"{case['case_id']} replay discrepancy (s,SOC,V,K): {err}")
    if first_joint(data[:n,:,-1,1]) != n-1:
        raise ValueError(f"{case['case_id']} replay changes the first 80% stop")
    return data, err[1:].tolist()


def evaluate(folder,seed,expected_case):
    case,m,original,currents = archive(folder,seed,expected_case)
    old_n = m['decision_count']
    idx = first_joint(original[:old_n,:,-1,1])
    if idx is None:
        raise ValueError(f'No 80% joint condition in {folder}')
    n = idx+1
    if n < old_n:
        data, errors = new_hold(case,original,currents[:n])
        source = 'SPMe replay'
    else:
        data, errors = original, [None]*3
        source = 'archived hold'
    z,v,t = [data[:,:,:,k] for k in (1,2,3)]
    safe = bool(v.max()<=4.2+1e-5 and t.max()<=309+1e-5 and
                z.max()<=.95+1e-7 and z.min()>=-1e-7)
    held = bool(z[n:].min() >= TARGET-1e-7 and z[n:].std(axis=1).max()<=BETA+1e-7)
    # SOC is continuous across switches. Retain both sides above for the peak audit.
    dense = np.vstack([z[0,:,0],z[:,:,2:].transpose(0,2,1).reshape(-1,3)])
    row = dict(method='MBA-RL',seed=seed,case=case['case_id'],soc=dense[::DT].tolist(),
               dense_t=list(range(len(dense))),dense_soc=dense.tolist(),
               currents=currents[:n]+[ZERO]*(HOLD//DT),n_charge=n,success=safe and held,
               safe=safe,reason=('limit violation' if not safe else '' if held else 'hold failed'),
               decision_ms=[],source=source,original_policy_target=.9,
               max_voltage_V=float(v.max()),max_temperature_K=float(t.max()),max_soc=float(z.max()))
    metrics = audit(row)
    if n==old_n:
        for key,old_key in [('balance_s','first_balance_sample_s'),
                            ('stable_balance_s','sustained_balance_start_s'),
                            ('imbalance_soc_s','soc_std_integral_soc_s')]:
            if abs(metrics[key]-m[old_key])>1e-6:
                raise ValueError(f'Original metric {old_key} not reproduced in {folder}')
    info = dict(seed=seed,case=case['case_id'],hold_source=source,original_s=old_n*DT,
                stop_s=n*DT,hold_s=HOLD,hold_valid=held,safe=safe,
                max_abs_replay_soc=errors[0],max_abs_replay_V=errors[1],max_abs_replay_K=errors[2],
                max_voltage_V=row['max_voltage_V'],max_temperature_K=row['max_temperature_K'],
                max_soc=row['max_soc'],min_held_soc=float(z[n:].min()),
                max_held_sigma=float(z[n:].std(axis=1).max()),
                decisions_sha256=hashlib.sha256((folder/'decisions.csv').read_bytes()).hexdigest(),
                trajectory_sha256=hashlib.sha256((folder/'trajectory.csv.gz').read_bytes()).hexdigest())
    print(f"{case['case_id']} {source} {n*DT} s, success={row['success']}",flush=True)
    return row,info


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--seed',type=int,choices=[17,27,37,47],required=True)
    seed = p.parse_args().seed
    source = Path('e3/qmix')/f'seed_{seed}'/'test'
    output = Path('multi')/f'mba{seed}'
    cases = json.loads(Path('ref/test_cases.json').read_text(encoding='utf-8-sig'))
    nominal = {c['case_id']:c for c in cases if c['test_family']=='random_nominal'}
    keys = [f'E3_test_{i:03d}' for i in range(12)]
    if sorted(nominal) != keys or TARGET!=.8 or BETA!=.02 or DT!=90 or HOLD!=270:
        raise ValueError('Unexpected evaluation protocol')
    results = [evaluate(source/k,seed,nominal[k]) for k in keys]
    rows,checks = zip(*results)
    rendered = json.dumps(rows,allow_nan=False)
    output.mkdir(parents=True,exist_ok=True)
    write_table(output/'replay_audit.csv.tmp',checks)
    (output/'evaluation.json.tmp').write_text(rendered,encoding='utf-8')
    for name in ['replay_audit.csv','evaluation.json']:
        (output/(name+'.tmp')).replace(output/name)
    print(f"MBA-RL seed {seed}: {sum(r['success'] for r in rows)}/12 completed; "
          f"{sum(r['source']=='SPMe replay' for r in rows)} recomputed holds",flush=True)


if __name__ == '__main__':
    main()
