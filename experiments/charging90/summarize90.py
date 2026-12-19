"""Validation, paired statistics and original 90% SOC benchmarks. Standard library only."""
import csv
import math
import statistics as st
import sys
import json
from pathlib import Path
from train90 import HERE, SEEDS, ARMS, SOURCE, TARGET, digest, read, verify_sources

METRICS = ("time_s", "imbalance_soc_s", "completion_pct", "safe_pct")
BASE = "Base QMIX"
FULL, REF = ARMS["full"], ARMS["progress"]
IDS = {f"E3_test_{i:03d}" for i in range(12)}
OUT = HERE / "summary"


def table(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def save(path, rows):
    path.parent.mkdir(exist_ok=True, parents=True)
    tmp = path.with_suffix(".writing")
    with tmp.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def flag(x):
    assert str(x) in {"True", "False"}
    return str(x) == "True"


def archive_row(r, method):
    ok = flag(r['task_success'])
    safe = flag(r['constraints_satisfied'])
    assert r['test_family'] == 'random_nominal' and r['case_id'] in IDS
    assert int(r['n_agents']) == 3 and float(r['decision_s']) == 90
    if ok:
        assert safe and flag(r['terminal_hold_soc_satisfied'])
        assert float(r['terminal_hold_observed_s']) == 270
        end = [float(r['final_charge_soc_'+str(i)]) for i in (1,2,3)]
        assert min(end) >= .9-1e-7 and st.pstdev(end) <= .02+1e-7
    return dict(method=method, seed=int(r['seed']), case=r['case_id'],
                time_s=float(r['charging_time_s']) if ok else 5400,
                imbalance_soc_s=float(r['soc_std_integral_soc_s']),
                completion_pct=int(ok)*100, safe_pct=int(safe)*100)


def original():
    rows = []
    for seed in SEEDS:
        for key in sorted(IDS):
            path = SOURCE / 'e3/qmix' / f'seed_{seed}' / 'test' / key
            r = read(path / 'metrics.json')
            assert r['method_id'] == 'qmix' and int(r['seed']) == seed and r['case_id'] == key
            rows.append(archive_row(r, BASE))
    return rows


def aggregate(rows):
    means, result = [], []
    for name in dict.fromkeys(r["method"] for r in rows):
        sample = [r for r in rows if r["method"] == name]
        seeds = sorted(set(r['seed'] for r in sample))
        assert seeds == list(SEEDS) or seeds == [-1]
        per_run = []
        for s in seeds:
            block = [r for r in sample if r["seed"] == s]
            assert len(block) == 12 and {r["case"] for r in block} == IDS
            per_run.append(dict(method=name, seed=s, **{k:st.mean(x[k] for x in block) for k in METRICS}))
        means.extend(per_run)
        values = dict(method=name, n_runs=len(per_run), n_tests=len(sample))
        for k in METRICS:
            x = [r[k] for r in per_run]
            values[k] = st.mean(x)
            values[k+"_sd"] = st.stdev(x) if len(x)>1 else None
        values["completed"] = sum(x["completion_pct"]==100 for x in sample)
        values["safe"] = sum(x["safe_pct"]==100 for x in sample)
        result.append(values)
    return means, result


def check_run(arm, seed):
    p = HERE / arm / f"seed_{seed}"
    verified = read(p/"verified.json")
    assert verified["weights"] == digest(p/"model.pt")
    assert verified["evaluation"] == digest(p/"evaluation.json")
    assert verified["driver"] == digest(HERE/"train90.py")
    assert verified["target_soc"] == TARGET == .90 and verified["seed"] == seed
    assert verified["progress"] and verified["arm"] == arm and verified["replayed"] == 12
    assert verified["rank_weight"] == (.1 if arm=="full" else 0)
    assert verified["counterfactual_sampling"] == (arm=="full")
    hist = [json.loads(t) for t in (p/"training.jsonl").read_text().splitlines()]
    assert hist[-1]["total_steps"] == sum(r["steps"] for r in hist) == 2500
    assert hist[-1]["updates"] == 50
    pairs = sum(r["counterfactuals"] for r in hist)
    assert (pairs>0)==(arm=="full") and pairs==verified["comparisons"]
    assert any(r.get("rank",0) > 0 for r in hist) == (arm=="full")
    valids = {x["case_id"] for x in read(SOURCE/"ref/validation_cases.json")
              if x["test_family"] == "random_nominal"}
    scores = {}
    for step in read(p/"checkpoints.json"):
        v = read(p/f"val{step}/evaluation.json")
        assert len(v)==4 and {r["case"] for r in v} == valids
        scores[step] = [sum(r["success"] for r in v),sum(r["safe"] for r in v),
                        -st.mean(90*r["n_charge"] if r["success"] else 5400 for r in v)]
    assert len(scores)==3 and max(scores,key=scores.get)==verified["selected"]
    assert {str(k):v for k,v in scores.items()}==read(p/"selection.json")["scores"]
    records = read(p/"evaluation.json")
    audits = table(p/"audit.csv")
    initial = {x["case_id"]:x["initial_soc"] for x in read(SOURCE/"ref/test_cases.json")
               if x["test_family"]=="random_nominal"}
    assert len(audits)==len(records)==12 and {r["case"] for r in records}==IDS
    audit = {r["case"]:r for r in audits}
    rows = []
    for d in sorted(records,key=lambda r:r["case"]):
        key, n = d["case"], d["n_charge"]
        a = audit[key]
        assert flag(a["passed"]) and flag(a["success"])==d["success"] and flag(a["safe"])==d["safe"]
        assert d["method"]==ARMS[arm] and 1<=n<=60 and int(a["charge_s"])==90*n
        assert max(abs(x-y) for x,y in zip(initial[key],d["soc"][0])) < 1e-7
        assert len(d["reference_soc"])==n and max(d["reference_soc"]) <= TARGET+1e-7
        t = n*90
        dense = {}
        for second, obs in zip(d["dense_t"],d["dense_soc"],strict=True):
            j = round(second)
            assert abs(j-second)<1e-6
            if j in dense:
                assert max(abs(x-y) for x,y in zip(obs,dense[j]))<1e-7
            dense[j]=obs
        assert set(dense)==set(range(len(d["currents"])*90+1))
        first = next((i for i in range(0,t+1,90) if min(dense[i])>=.9 and st.pstdev(dense[i])<=.02), None)
        if d["success"]:
            assert first == t and int(a["hold_s"])==270 and flag(a["hold_valid"]) and d["safe"]
        sig = [st.pstdev(dense[j]) for j in range(t+1)]
        area = math.fsum(sig[1:-1]) + (sig[0]+sig[-1])/2
        rows.append(dict(method=ARMS[arm], seed=seed, case=key,
                         time_s=t if d["success"] else 5400, imbalance_soc_s=area,
                         completion_pct=int(d["success"])*100, safe_pct=int(d["safe"])*100))
    train = dict(method=ARMS[arm],seed=seed,decisions=hist[-1]["total_steps"],updates=hist[-1]["updates"],
                 episodes=len(hist), counterfactuals=pairs, train_s=hist[-1]["wall_s"],
                 solver_errors=verified["solver_errors"],selected=verified["selected"],
                 verified_cases=12,weights_sha256=verified["weights"])
    return train, rows


def main():
    verify_sources()
    old = original()
    _, baseline = aggregate(old)
    assert abs(baseline[0]["time_s"]-2701.5)<1e-6
    assert abs(baseline[0]["imbalance_soc_s"]-205.42040051687277)<1e-6
    if sys.argv[1:] == ["--archive"]:
        print(baseline[0])
        return
    runs, rows = [], old.copy()
    for arm in ("progress","full"):
        for seed in SEEDS:
            info, sample = check_run(arm,seed)
            runs.append(info)
            rows.extend(sample)
    means, summary = aggregate(rows)
    assert len(rows)==180 and len(means)==15 and len(runs)==10
    effects = []
    for a,b in ((BASE,REF),(REF,FULL),(BASE,FULL)):
        for k in METRICS[:2]:
            x,y=([r[k] for r in means if r['method']==name] for name in (a,b))
            effects.append(dict(reference=a,method=b,metric=k,reference_mean=st.mean(x),method_mean=st.mean(y),
                                reduction_pct=100*(1-st.mean(y)/st.mean(x)),
                                lower_pairs=sum(i>j for i,j in zip(x,y)),
                                tied_pairs=sum(i==j for i,j in zip(x,y)),
                                higher_pairs=sum(i<j for i,j in zip(x,y))))
    for name, data in (("cases",rows), ("runs",means), ("summary",summary),
                       ("training",runs), ("comparisons",effects)):
        save(OUT/(name+".csv"),data)
    for r in summary:
        print(r["method"], f'{r["time_s"]:.2f} +/- {r["time_s_sd"]:.2f} s',
              f'{r["imbalance_soc_s"]:.2f} +/- {r["imbalance_soc_s_sd"]:.2f} SOC.s',
              f'{r["completed"]}/60')
    report = dict(target_soc=TARGET, new_training_runs=10, new_test_replays=120,
                  original_cases=len(old), solver_errors=sum(x["solver_errors"] for x in runs),
                  sha256={f.name:digest(f) for f in sorted(OUT.glob("*.csv"))})
    (OUT/"checks.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    lines = ["# MBA-RL at 90% SOC", "",
             "Each policy was trained with a 90% SOC target. All three groups used the same 12 test conditions across five independent runs.",
             "Values are means and sample standard deviations across runs. Unsuccessful episodes receive 5400 s. Both metrics exclude the 270 s zero-current hold.",
             "", "## Shared progress reference and counterfactual ranking", "",
             "| Method | Time score (s) | Accumulated SOC imbalance (SOC·s) | Completed | Within limits |",
             "|---|---:|---:|---:|---:|"]
    for r in summary:
        lines.append(f'| {r["method"]} | {r["time_s"]:.2f} ± {r["time_s_sd"]:.2f} | '
                     f'{r["imbalance_soc_s"]:.2f} ± {r["imbalance_soc_s_sd"]:.2f} | '
                     f'{r["completed"]}/60 | {r["safe"]}/60 |')
    lines.extend(["", "## Paired comparisons", "",
                  "Positive percentages indicate lower values for the second method. The count gives the number of paired training runs in which the second method had a lower mean.",
                  "", "| First method | Second method | Change in time score | Lower time | Change in imbalance | Lower imbalance |",
                  "|---|---|---:|---:|---:|---:|"])
    for t, b in zip(effects[::2], effects[1::2]):
        lines.append(f'| {t["reference"]} | {t["method"]} | {t["reduction_pct"]:+.2f}% | '
                     f'{t["lower_pairs"]}/5 | {b["reduction_pct"]:+.2f}% | {b["lower_pairs"]}/5 |')
    lines.extend(["", "Base QMIX comes from the original 90% benchmark. Both new policies were trained from scratch with the shared progress reference. Only full MBA-RL received counterfactual ranking supervision.",
                  "", f'The independent replay checks passed for all 120 new test records. The training logs contain {report["solver_errors"]} solver errors.'])
    (OUT/"report90.md").write_text("\n".join(lines)+"\n", encoding="utf-8")
    print("SUMMARY_READY", flush=True)


if __name__ == "__main__":
    main()
