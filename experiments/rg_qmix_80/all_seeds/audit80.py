"""Replay the 12 RG-QMIX tests with the original 1 Hz SPMe Pack."""
import argparse
import csv
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from report80 import BETA, DT, HOLD, HORIZON, TARGET

ATOL = 1e-6
FIELDS = ('time_s', 'soc', 'voltage_V', 'temperature_K')
TESTS = [f'E3_test_{i:03d}' for i in range(12)]


def array(values, shape):
    arr = np.asarray(values, float)
    if arr.shape != shape or not np.isfinite(arr).all():
        raise ValueError(f'Expected finite array of shape {shape}, got {arr.shape}')
    return arr


def replay(case, row):
    from control import Pack

    steps, n = len(row['currents']), row['n_charge']
    if (type(n) is not int or not 0 <= n <= HORIZON // DT
            or not 0 <= steps - n <= HOLD // DT):
        raise ValueError('Invalid charge/hold length')
    if type(row['safe']) is not bool or type(row['success']) is not bool:
        raise ValueError('Invalid safety or success flag')
    u = array(row['currents'], (steps, 3)) if steps else np.empty((0, 3))
    if (np.any((u < 0) | (u > 7.5)) or np.any(u * 2 != np.rint(u * 2))
            or np.any(u[n:] != 0)):
        raise ValueError('Off-grid applied current or nonzero hold current')
    logged = array(row['soc'], (steps + 1, 3))
    raw = array(row['dense_soc'], (len(row['dense_t']), 3))
    ts = array(row['dense_t'], (len(raw),))
    if np.any(np.diff(ts)<0) or np.any(abs(ts-np.rint(ts))>1e-5):
        raise ValueError('Invalid switch sampling times')
    uniq,idx = np.unique(np.rint(ts).astype(int),return_index=True)
    if len(uniq)!=steps*DT+1 or np.max(abs(raw-raw[idx[np.searchsorted(uniq,np.rint(ts))]]))>ATOL:
        raise ValueError('SOC discontinuity at switch or missing sample')
    times,dense=ts[idx],raw[idx]
    if np.max(abs(times - np.arange(len(times)))) > 1e-5:
        raise ValueError('Missing 1 Hz samples')

    pack = Pack(case['plant_vectors'], case['initial_soc'], case['ambient_K'], DT,
                model_options=dict(rtol=1e-7, atol=1e-9, sample_dt_s=1.,
                                   physical_interlock=True, physical_soc_max=.95))
    initial = array(pack.physical(), (3, 3))
    native = np.empty((steps, 3, DT + 2, 4))
    for i, current in enumerate(u):
        result = pack.step(current.tolist())
        if result['failure'] or abs(result['interval_duration_s'] - DT) > 1e-5:
            raise RuntimeError(f"Replay stopped at interval {i}: {result['failure_reason']}")
        stats = result['stats']
        if not np.array_equal([s['applied_current_A'] for s in stats], current):
            raise ValueError(f'Executed current mismatch at interval {i}')
        native[i] = array([[s[k] for k in FIELDS] for s in stats],
                          (3, len(FIELDS), DT + 2)).transpose(0, 2, 1)
        if np.max(abs(native[i, :, :, 0] - (i * DT + np.r_[0, 0:DT+1]))) > 1e-5:
            raise ValueError(f'Unexpected Pack sampling at interval {i}')

    # Retain both sides of the current switch for all peak and hold checks.
    z, v, t = native[..., 1], native[..., 2], native[..., 3]
    low = z.min(initial=initial[:, 0].min())
    high = z.max(initial=initial[:, 0].max())
    vmax = v.max(initial=initial[:, 1].max())
    tmax = t.max(initial=initial[:, 2].max())
    safe = bool(low >= -1e-7 and high <= .95 + 1e-7 and
                vmax <= 4.2 + 1e-5 and tmax <= 309 + 1e-5)
    soc = np.vstack([initial[:, 0], z[:, :, 2:].transpose(0, 2, 1).reshape(-1, 3)])
    endpoints = soc[::DT]
    per_step = float(abs(endpoints - logged).max())
    per_sec = float(abs(soc - dense).max())
    hold_s = (steps - n) * DT
    hold_min = float(z[n:].min()) if hold_s else None
    hold_std = float(z[n:].std(axis=1).max()) if hold_s else None
    held = hold_s == HOLD and hold_min >= TARGET - 1e-7 and hold_std <= BETA + 1e-7
    reached = np.flatnonzero((endpoints[:n+1].min(axis=1) >= TARGET) &
                             (endpoints[:n+1].std(axis=1) <= BETA))
    first = int(reached[0]) if reached.size else None
    issues = []
    if max(per_step, per_sec) > ATOL:
        issues.append('SOC mismatch')
    if safe != row['safe']:
        issues.append('safety mismatch')
    if (safe and held) != row['success']:
        issues.append('success mismatch')
    if (hold_s or row['success']) and first != n:
        issues.append('first joint stop mismatch')
    return dict(case=case['case_id'], passed=not issues, error=', '.join(issues),
                charge_s=n*DT, first_joint_s=first*DT if first is not None else None,
                hold_s=hold_s, hold_valid=held, safe=safe, success=safe and held,
                max_abs_step_soc=per_step, max_abs_dense_soc=per_sec,
                samples_1hz=len(soc), max_soc=high, max_voltage_V=vmax,
                max_temperature_K=tmax, min_held_soc=hold_min, max_held_sigma=hold_std)


def check(case, row):
    try:
        result = replay(case, row)
    except Exception as exc:
        result = dict(case=case['case_id'], passed=False, error=f'{type(exc).__name__}: {exc}')
    print(result, flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    parser.add_argument('--workers', type=int, default=1)
    args = parser.parse_args()
    data = json.loads((args.run / 'evaluation.json').read_text(encoding='utf-8-sig'))
    cases = Path(__file__).parent / 'ref' / 'test_cases.json'
    cfg = {c['case_id']: c for c in json.loads(cases.read_text(encoding='utf-8-sig'))}
    rows = sorted((r for r in data if r['method'] == 'RG-QMIX'), key=lambda r: r['case'])
    if [r['case'] for r in rows] != TESTS:
        raise ValueError('Expected exactly one RG-QMIX trial per E3_test_000 through E3_test_011')
    configs = [cfg[k] for k in TESTS]
    if args.workers > 1:
        with ProcessPoolExecutor(max_workers=min(args.workers, len(TESTS))) as pool:
            results = list(pool.map(check, configs, rows))
    else:
        results = list(map(check, configs, rows))
    with (args.run / 'audit.csv').open('w', encoding='utf-8', newline='') as fp:
        cols = list(dict.fromkeys(key for row in results for key in row))
        writer = csv.DictWriter(fp, fieldnames=cols)
        writer.writeheader()
        writer.writerows(results)
    count = sum(r['passed'] for r in results)
    print(f'{count}/{len(results)} replay checks passed')
    if count != len(results):
        raise SystemExit(1)


if __name__ == '__main__':
    main()
