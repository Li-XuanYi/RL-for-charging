"""Rebuild 90% benchmarks using the original E3/E4 episode-level CSV files in the local archive."""
import csv
import hashlib
import io
import json
import math
import os
import subprocess
import sys
from pathlib import Path
from summarize90 import HERE, archive_row, original, aggregate, save, verify_sources, read, SOURCE

E3 = "revision_results/experiment_3_gpu_parallel_2500_5seeds_90s/20260922_185259_914157"
LABELS = {"qmix":"Base QMIX", "iql_shared":"Shared IQL", "dqn":"Centralized DQN",
          "mappo":"Discrete MAPPO", "mappo_continuous":"Continuous MAPPO", "sac":"SAC"}
RULES = {"cccv":"CC-CV (discrete)", "cccv_continuous":"CC-CV (continuous)", "soc_rule":"SOC rule"}
EXTRA = {"qmix_reference":"Base QMIX", "qmix_no_mixer_shared":"No mixer",
         "qmix_unshared":"No parameter sharing", "qmix_no_balance_reward":"No balancing reward"}


def extract(repo):
    verify_sources()
    source = read(repo / "experiments/component80/e4.json")
    cache = repo / "tmp/energy80_107/main_info.git"
    out = HERE / "archive"
    hashes = {}
    def get(root, path):
        ref = source["commit"] + ":" + root + "/" + path
        data = subprocess.check_output(["git", "--git-dir="+str(cache), "show", ref],
                                       env={**os.environ,"GIT_NO_LAZY_FETCH":"1"})
        hashes[ref] = hashlib.sha256(data).hexdigest()
        return data.decode('utf-8-sig')
    def rows(root, name):
        return list(csv.DictReader(io.StringIO(get(root, name))))

    def collect(root, groups):
        return [archive_row(r, groups[r["method_id"]]) for r in rows(root,"episode_metrics.csv")
                if r["method_id"] in groups and r["test_family"] == "random_nominal"]

    def key(r):
        return r["seed"],r["case"]

    for root in (E3, source["root"]):
        for f in ("test_cases.json", "validation_cases.json"):
            assert json.loads(get(root, f)) == read(SOURCE/"ref"/f)
        assert json.loads(get(root, "e1_model_used.json"))["parameter_vectors"] == read(
            SOURCE/"ref/e1_model_used.json")["parameter_vectors"]
    learning = collect(E3, LABELS)
    components = collect(source["root"], EXTRA)
    rules = collect(E3, RULES)
    assert len(learning)==360 and len(components)==240 and len(rules)==36
    base = sorted(original(),key=key)
    for values in (learning, components):
        assert sorted((r for r in values if r["method"]=="Base QMIX"), key=key) == base
    expected = {r["method_id"]:r for r in rows(E3,"summary.csv") if r["test_family"]=="random_nominal"}
    lookup = {v:k for k,v in {**LABELS, **RULES}.items()}
    for panel, dataset in (("learning",learning),("components",components),("rules",rules)):
        runs, result = aggregate(dataset)
        if panel != "components":
            for r in result:
                stored = expected[lookup[r["method"]]]
                n, passed = r["n_tests"], r["completed"]
                logged = float(stored["mean_failure_capped_charge_s"])
                if passed < n:
                    # The E3 summary charges 5670 s to one failure. Chapter 4
                    # excludes the 270 s rest for all methods, including failures.
                    success_sum = float(stored["successful_only_mean_charge_s"])*passed
                    cap = (logged*n - success_sum)/(n-passed)
                    assert math.isclose(cap,5670,abs_tol=1e-6)
                    logged = (success_sum+5400*(n-passed))/n
                assert math.isclose(r["time_s"], logged, abs_tol=1e-6)
                assert math.isclose(r["imbalance_soc_s"], float(stored["mean_soc_std_integral"]), abs_tol=1e-6)
                assert math.isclose(r["completion_pct"], 100*float(stored["safe_success_rate"]),abs_tol=1e-6)
        save(out/(panel+"_cases.csv"),dataset)
        save(out/(panel+"_runs.csv"),runs)
        save(out/(panel+".csv"),result)
        for r in result:
            print(r['method'],round(r['time_s'],2),round(r['imbalance_soc_s'],2),r['completed'],r['n_tests'])
    (out/"inputs.json").write_text(json.dumps(hashes,indent=2),encoding="utf-8")


if __name__ == "__main__":
    extract(Path(sys.argv[1]))
