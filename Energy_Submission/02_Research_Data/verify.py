"""Recalculate the published aggregates and check the data inventory, offline.
Run with Python 3.9 or newer. No installation, training or file writes.
"""
from pathlib import Path
from collections import defaultdict, Counter
from statistics import mean, stdev, pstdev
import csv
import math
import json
import gzip
import hashlib
import sys

ROOT = Path(__file__).resolve().parent
MEAS = "01_Measurements"
FIT = "02_Model_Identification"
CURVES = "03_Trajectories"
BASE = "04_Baselines"
SAFE = "05_Safety"
ABL = "06_Ablation"
ROB = "07_Robustness_Scaling"
SET = "08_Protocols"
FIG = "09_Figures_Tables"

def check(ok, label):
    if not ok:
        raise ValueError(label)

def rows(name):
    f = ROOT / name
    opener = gzip.open if f.suffix == ".gz" else open
    with opener(f, "rt", newline="", encoding="utf-8-sig") as fh:
        return list(csv.DictReader(fh))

def jread(name):
    return json.loads((ROOT / name).read_text(encoding="utf-8-sig"))

def group(xs, *keys):
    out = defaultdict(list)
    for x in xs:
        out[tuple(x[k] for k in keys)].append(x)
    return dict(sorted(out.items()))

def passed(r, name="task_success"):
    check(r[name] in ("True", "False"), "Invalid flag in " + name)
    return r[name] == "True"

def time_score(x, cap=5670):
    return float(x["charging_time_s"]) if passed(x) else cap

def area(r):
    return float(r["soc_std_integral_soc_s"])

def counts(xs):
    n = len(xs)
    n_ok = sum(passed(x) for x in xs)
    n_safe = sum(passed(x, "constraints_satisfied") for x in xs)
    return dict(n=n, successes=n_ok, completion_pct=100*n_ok/n,
                constraints_met=n_safe, constraints_pct=100*n_safe/n)

def mean_sd(z):
    return mean(z), stdev(z) if len(z)>1 else ""

def aggregate(xs, columns):
    seeds, totals = [], []
    for key, data in group(xs, *columns).items():
        ident = dict(zip(columns,key))
        groups = group(data, "seed")
        check(len({len(g) for g in groups.values()})==1, "Unequal test counts " + str(key))
        by_seed = []
        for (seed,), s in groups.items():
            check(len(set(x["case_id"] for x in s)) == len(s), "Duplicate test case")
            by_seed.append(dict(**ident, seed=seed, **counts(s),
                           time_score_s=mean(map(time_score,s)),
                           imbalance_SOC_s=mean(map(area,s)),
                           alternative_5400_s=mean(time_score(x,5400) for x in s)))
        seeds.extend(by_seed)
        line = dict(**ident, trained_seeds=0 if ("-1",) in groups else len(groups), **counts(data))
        for k in ["time_score_s","imbalance_SOC_s","alternative_5400_s"]:
            line["mean_"+k], line["sd_"+k] = mean_sd([v[k] for v in by_seed])
        totals.append(line)
    return seeds, totals

def recompute():
    out = {}
    fit_rows = []
    model = jread(FIT+"/control_model.json")
    for i, tag in enumerate(["begin","middle","age"],1):
        measured=rows(f"{MEAS}/Cell_{i}.csv")
        fit=rows(f"{FIT}/Cell_{i}_fit.csv")
        check(len(measured)==len(fit), "Fit length")
        for field in ("voltage_V","temperature_C"):
            inputs=[float(s) for s in (ROOT/MEAS/"source_arrays"/f"{tag}_{field}.txt").read_text(encoding="utf-8-sig").split()]
            check(inputs==[float(x[field]) for x in measured], "Raw array mismatch")
            check(inputs==[float(x["measured_"+field]) for x in fit], "Fit input mismatch")
        check(all(float(a["time_s"])==float(b["time_s"])==t for t,(a,b) in enumerate(zip(measured,fit))), "Time axis mismatch")
        ok=[x for x in fit if x["covered"]=="True"]
        result=dict(cell=i,total_samples=len(fit),covered_samples=len(ok))
        for field in ("voltage_V","temperature_C"):
            result["rmse_"+field] = math.sqrt(mean((float(x["predicted_"+field])-float(x["measured_"+field]))**2 for x in ok))
        fit_rows.append(result)
    parameters=rows(FIT+"/parameters.csv")
    check(len(parameters)==24,"SPMe parameter count")
    for item in parameters:
        idx=int(item["parameter_index"])
        x=model["parameter_vectors"][int(item["cell"])-1][idx]
        check(float(item["normalized_value"])==x and
              math.isclose(float(item["physical_value"]), x*float(item["scale"]), rel_tol=1.e-11),
              "SPMe parameter mismatch")
    out[FIT+"/fit_summary.csv"]=fit_rows
    a = rows(SAFE+"/episodes.csv")
    check(len(a)==182 and len(group(a,"method","seed","case_id"))==len(a), "E2 rows")
    e2 = []
    for (m,), data in group(a, "method").items():
        e2.append(dict(method=m, **counts(data), mean_imbalance_SOC_s=mean(map(area,data))))
    out[SAFE+"/summary.csv"]=e2
    t3 = jread(SET+"/E3/test_cases.json")
    cases={r["case_id"] for r in t3 if r["test_family"]=="random_nominal"}
    check(len(cases)==12 and all(t["plant_vectors"]==model["parameter_vectors"] for t in t3), "E3 test cases or plant mismatch")
    for directory, number, expected in [(BASE,3,396),(ABL,4,480)]:
        records=rows(directory+"/episodes.csv")
        xs=[x for x in records if x["test_family"]=="random_nominal"]
        check(len(xs)==expected and len(records)==expected//12*14, f"E{number} rows")
        for key, sample in group(xs, "method_id","seed").items():
            check({x["case_id"] for x in sample}==cases, f"E{number} mismatched case list")
        s, t = aggregate(xs,["method_id"])
        out[directory+"/seed_means.csv"]=s
        out[directory+"/summary.csv"]=t
        if number==3:
            base = {r["method_id"]:r for r in t}
            for q in ("qmix","iql_shared","dqn","mappo","mappo_continuous","sac"):
                check({int(y["seed"]) for y in s if y["method_id"]==q}=={7,17,27,37,47}, "E3 seeds")
            out[FIG+"/Table_5.csv"]=[base[m] for m in ["qmix","iql_shared","dqn","mappo","mappo_continuous","sac"]]
            traces={(v["method_id"],v["seed"],v["case_id"]):v for v in xs}
        else:
            order=["qmix_reference","qmix_no_mixer_shared","qmix_unshared","qmix_no_balance_reward","iql_independent"]
            out[FIG+"/Figure_8_seed_points.csv"]=[r for m in order for r in s if r["method_id"]==m]
            out[FIG+"/Figure_8_means.csv"]=[r for m in order for r in t if r["method_id"]==m]
    out[FIG+"/headline_effects.csv"]=[]
    for label, ref, comparator, universe in [
        ("E3","qmix","iql_shared",base),("E3","qmix","dqn",base),
        ("E2","qmix_trained_shield","qmix_frozen_shield",{x["method"]:x for x in e2})]:
        y=universe[ref]["mean_imbalance_SOC_s"]
        z=universe[comparator]["mean_imbalance_SOC_s"]
        out[FIG+"/headline_effects.csv"].append(dict(experiment=label, method_id=ref, comparator=comparator,
           method_SOC_s=y, comparator_SOC_s=z, reduction_pct=100*(1-y/z)))
    data=rows(ROB+"/E5_episodes.csv")
    check(len(data)==6100,"E5 rows")
    for tag, panel in [("sensitivity","reward_exploration_sensitivity"),("transfer",None)]:
        xs=[r for r in data if (r["test_family"]=="reward_exploration_sensitivity")==(panel is not None)]
        check(len(xs)==(900 if panel else 5200), "E5 panel selection")
        s,t=aggregate(xs,["test_family","method_id"])
        out[ROB+"/E5_"+tag+"_summary.csv"]=t
        out[ROB+"/E5_"+tag+"_seed_means.csv"]=s
    # Retain every observation, including the incomplete 12-cell run.
    obs=rows(ROB+"/E6_observed.csv")
    check(len(obs)==335 and len(group(obs,"n_agents","method_id","seed","case_id"))==335, "E6 row count")
    inventory, bysize=[],[]
    for size in (3,6,12):
        valid={x["case_id"] for x in jread(f"{SET}/E6/N{size}_test_cases.json")}
        for mid in ("qmix","mappo"):
            runs=[x for x in obs if int(x["n_agents"])==size and x["method_id"]==mid]
            complete=[]
            for seed in [7,17,27,37,47]:
                r=[x for x in runs if int(x["seed"])==seed]
                ids={x["case_id"] for x in r}
                check(ids.issubset(valid) and len(valid)==12,"E6 cases")
                if ids==valid:
                    complete+=r
                inventory.append(dict(n_agents=size,method_id=mid,seed=seed,
                     present=len(r),expected=12,status="complete" if ids==valid else "partial" if ids else "absent",
                     successes=sum(passed(x) for x in r),missing_case_ids="|".join(sorted(valid-ids))))
            for scope, items in [("complete_seeds",complete),("all_observed",runs)]:
                bysize.append(dict(n_agents=size,method_id=mid,scope=scope,**counts(items),
                     max_episode_mean_safety_s=max(float(x["timing_safety_s"])/int(x["decision_count"]) for x in items)))
    out[ROB+"/E6_coverage.csv"]=inventory
    out[ROB+"/E6_summary.csv"]=bysize
    series=[]
    for mid in ("qmix","iql_shared","dqn"):
        raw=rows(f"{CURVES}/E3/{mid}_seed_7_E3_test_000.csv.gz")
        ref=traces[(mid,"7","E3_test_000")]
        bytime=defaultdict(dict)
        for r in raw:
            if r["phase"]!="charge":
                continue
            bytime[float(r["time_s"])][int(r["cell"])]=float(r["soc"])
        end=max(bytime)
        check(math.isclose(end,float(ref["charging_time_s"]),abs_tol=1e-6), "Trajectory length")
        check(all(math.isclose(bytime[end][c],float(ref["final_charge_soc_"+str(c)]),abs_tol=1e-7) for c in (1,2,3)), "Trajectory endpoint")
        points=[(t,pstdev(v.values())) for t,v in sorted(bytime.items())]
        integral=sum((y[0]-x[0])*(x[1]+y[1])/2 for x,y in zip(points,points[1:]))
        check(math.isclose(area(ref),integral,abs_tol=1e-8),"Trajectory imbalance")
        for time,states in sorted(bytime.items()):
            check(len(states)==3, "Trajectory cell count")
            series.append(dict(method_id=mid,time_s=time,mean_SOC=mean(states.values()),sd_SOC=pstdev(states.values())))
    out[FIG+"/Figure_7_series.csv"]=series
    return out

def verify():
    covered=set()
    for l in (ROOT/"SHA256SUMS").read_text(encoding="utf-8").splitlines():
        digest, name = l.split("  ",1)
        check((ROOT/name).resolve().is_relative_to(ROOT) and name not in covered,"Unexpected manifest path")
        check(hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==digest, "Changed file "+name)
        covered.add(name)
    calculated=recompute()
    for fname, expected in calculated.items():
        stored=rows(fname)
        check(len(stored)==len(expected) and set(stored[0])==set(expected[0]),fname)
        for index,(a,b) in enumerate(zip(stored,expected),2):
            for key, value in b.items():
                ok=(math.isclose(float(a[key]),value,rel_tol=1e-10,abs_tol=1e-10)
                    if isinstance(value,(int,float)) else a[key]==str(value))
                check(ok,f"{fname} row {index}, field {key}")
    print("PASS",len(covered),"SHA-256 entries and",len(calculated),"recomputed tables or series.")
    for x in calculated[FIG+"/headline_effects.csv"]:
        print(x["experiment"],x["method_id"],"vs",x["comparator"],"%.2f%% lower accumulated imbalance"%x["reduction_pct"])
    for r in calculated[ROB+"/E6_summary.csv"]:
        if r["n_agents"]==12 and r["method_id"]=="qmix":
            print("E6 12 cells",r["scope"],str(r["successes"])+"/"+str(r["n"]))
    print("This checks archived statistics only. See README.md for the unresolved Table 3 and Figure 6 provenance.")

if __name__=="__main__":
    verify()
