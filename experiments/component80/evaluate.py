"""Replay archived three-cell currents. No learner or policy is loaded."""
import argparse
import csv
import json
import os
import statistics
import sys
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

HERE = Path(__file__).resolve().parent
ARCHIVE = HERE.parent / "rg_qmix_80" / "all_seeds"
sys.path[:0] = [str(ARCHIVE), str(ARCHIVE / "ref")]
os.environ["PYBAMM_DISABLE_TELEMETRY"] = "true"
os.environ["OMP_NUM_THREADS"] = os.environ["OPENBLAS_NUM_THREADS"] = "1"
import numpy as np

SEEDS = (7, 17, 27, 37, 47)
CASES = tuple(f"E3_test_{i:03d}" for i in range(12))
METHODS = ("mba_rl", "no_mixer", "no_sharing", "no_balance", "base_qmix")
LIMITS = np.array([.95, 4.2, 309.0])


def load(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def records():
    data = load(HERE / "e4.json")
    assert data["ampere_per_index"] == .5
    rows = data["records"]
    for seed in SEEDS:
        folder = ARCHIVE / ("rg7" if seed == 7 else f"multi/rg{seed}")
        for r in load(folder / "evaluation.json"):
            n = r["n_charge"]
            u = np.array(r["currents"][:n]) * 2
            assert r["method"] == "RG-QMIX" and np.array_equal(u, u.astype(int))
            rows.append(dict(method="mba_rl", seed=seed, case=r["case"], original_steps=n,
                             first80=n, end_soc=r["soc"][n], current_index=u.astype(int).tolist()))
    expected = {(m, s, c) for m in METHODS for s in SEEDS for c in CASES}
    assert len(rows) == len(expected) and {(r["method"], r["seed"], r["case"]) for r in rows} == expected
    return rows


@lru_cache(maxsize=1)
def cells():
    from physics80 import Physics
    return [Physics(i) for i in range(3)]


def reached(soc):
    return bool(soc.min() >= .8 and soc.std() <= .02)


def score(dense, n, stopped):
    """dense contains one 3 x 3 x 91 array per interval, including both switch endpoints."""
    assert len(dense) == n + 3 * int(stopped)
    assert 1 <= n <= 60 and (stopped or n == 60)
    values = np.asarray(dense)
    assert values.shape == (len(dense), 3, 3, 91) and np.isfinite(values).all()
    soc = values[:, :, 0, :]
    assert np.max(np.abs(soc[1:, :, 0] - soc[:-1, :, -1])) < 1e-7
    peaks = values.max(axis=(0, 1, 3))
    safe = bool(np.all(peaks <= LIMITS) and soc.min() >= 0)
    sig = soc.std(axis=1)
    held = bool(stopped and soc[n:].min() >= .80 - 1e-7 and sig[n:].max() <= .02 + 1e-7)
    success = held and safe
    area = float(np.trapz(sig[:n], dx=1., axis=1).sum())
    return dict(time_score_s=90*n if success else 5400, imbalance_soc_s=area, completed=int(success),
                safe=int(safe), charge_s=n*90, hold_s=270*int(stopped), hold_pass=int(held),
                peak_soc=peaks[0], peak_voltage_v=peaks[1], peak_temperature_k=peaks[2],
                terminal_min_soc=soc[n-1, :, -1].min(), terminal_std=sig[n-1, -1])


def replay(r, initial, reference=False):
    if reference:
        from physics80 import base
        plant = [base(i, x) for i, x in enumerate(initial)]
    else:
        plant = cells()
        state = [p.start(x) for p, x in zip(plant, initial)]
    dense = []
    n = len(r["current_index"])
    stop = r["first80"] is not None
    assert n == (r["first80"] if stop else 60)
    for step, action in enumerate(r["current_index"] + [[0, 0, 0]] * (3 if stop else 0), 1):
        assert len(action) == 3 and all(isinstance(k, int) and 0 <= k <= 15 for k in action)
        if reference:
            values = []
            for cell, k in zip(plant, action):
                sol = cell.propose(.5*k, 90.)
                trace = cell.trajectory(sol)
                np.testing.assert_allclose(trace["time_s"], np.arange(91), atol=1e-6, rtol=0)
                values.append(np.stack([trace[name] for name in ("soc","voltage_V","temperature_K")]))
                cell.sol = sol.last_state
            dense.append(np.stack(values))
        else:
            state = [p.advance(s, k) for p, s, k in zip(plant, state, action)]
            if any(s is None for s in state):
                print("Retry with reference solver", r["method"], r["seed"], r["case"], step, flush=True)
                return replay(r, initial, reference=True)
            dense.append(np.stack([s.dense for s in state]))
        if step <= n:
            assert reached(dense[-1][:, 0, -1]) == (stop and step == n)
    err = float(np.max(np.abs(dense[n-1][:, 0, -1] - r["end_soc"])))
    assert err < 1e-7, err
    return dict(method=r["method"], seed=r["seed"], case=r["case"], **score(dense, n, stop),
                original_charge_s=90*r["original_steps"], end_soc_error=err)


def block(task):
    case, group = task
    from physics80 import CELLS, AMBIENT
    assert case["plant_vectors"] == CELLS and case["ambient_K"] == AMBIENT
    result = [replay(r, case["initial_soc"]) for r in group]
    print(case["case_id"], len(result), "replayed", flush=True)
    return result


def save(name, rows):
    with (HERE / name).open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def summarize(rows):
    seeds, summary = [], []
    for method in METHODS:
        subset = [x for x in rows if x["method"] == method]
        means = []
        for seed in SEEDS:
            run = [x for x in subset if x["seed"] == seed]
            assert len(run) == len(CASES) and {x["case"] for x in run} == set(CASES)
            means.append(dict(method=method, seed=seed,
                              imbalance_soc_s=statistics.mean(x["imbalance_soc_s"] for x in run),
                              time_score_s=statistics.mean(x["time_score_s"] for x in run),
                              completed=sum(x["completed"] for x in run), safe=sum(x["safe"] for x in run)))
        seeds.extend(means)
        item = dict(method=method, completed=sum(x["completed"] for x in means),
                    safe=sum(x["safe"] for x in means), total=len(subset))
        for key in ("time_score_s", "imbalance_soc_s"):
            item[key] = statistics.mean(x[key] for x in means)
            item[key + "_sd"] = statistics.stdev(x[key] for x in means)
        summary.append(item)
    return seeds, summary


def export(rows):
    seeds, summary = summarize(rows)
    for row in summary:
        print(row)
    save("cases.csv", rows)
    save("seeds.csv", seeds)
    save("summary.csv", summary)


def main(workers, changed_only, resume):
    inputs = records()
    rows = []
    if changed_only:
        inputs = [r for r in inputs if r["original_steps"] != len(r["current_index"])]
        if resume:
            with (HERE / "replayed.csv").open(encoding="utf-8") as f:
                rows = list(csv.DictReader(f))
            done = {(r["method"], int(r["seed"]), r["case"]) for r in rows}
            inputs = [r for r in inputs if (r["method"], r["seed"], r["case"]) not in done]
    cases = load(ARCHIVE / "ref/test_cases.json")
    jobs = [(c, [r for r in inputs if r["case"] == c["case_id"]]) for c in cases if c["case_id"] in CASES]
    jobs = sorted((j for j in jobs if j[1]),key=lambda j: -len(j[1]))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for group in pool.map(block, jobs):
            rows.extend(group)
            if changed_only:
                save("replayed.csv", rows)
    if changed_only:
        print("Replayed",len(rows),"early stops")
        return
    print("Largest endpoint error", max(x["end_soc_error"] for x in rows))
    for x in rows:
        x["source"] = "SPMe replay"
    export(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", default=2, type=int)
    parser.add_argument("--changed-only", action="store_true")
    parser.add_argument("--resume", action="store_true", help="reuse completed early-stop rows")
    args = parser.parse_args()
    main(args.workers, args.changed_only, args.resume)
