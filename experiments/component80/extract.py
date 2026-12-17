"""Extract the E4 test currents from an existing Git object store, without checkout."""
import csv
import hashlib
import io
import json
import os
import statistics
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REF = HERE.parent / "rg_qmix_80" / "all_seeds" / "ref"
COMMIT = "b4910ffdbe97e4e77e8ac668f4abde68e822079c"
ROOT = "revision_results/experiment_4_gpu_parallel_2500_5seeds_90s/20260924_175214_871584"
GROUPS = {"qmix_reference": "base_qmix", "qmix_no_mixer_shared": "no_mixer",
          "qmix_unshared": "no_sharing", "qmix_no_balance_reward": "no_balance"}


def read_blobs(repo, names):
    git = ["git", "--git-dir=" + repo]
    env = dict(os.environ, GIT_NO_LAZY_FETCH="1")
    tree = subprocess.check_output(git + ["ls-tree", "-r", f"{COMMIT}:{ROOT}"], env=env)
    objects = {}
    for line in tree.decode().splitlines():
        meta, name = line.split("\t", 1)
        objects[name] = meta.split()[2]
    payload = "".join(objects[p] + "\n" for p in names).encode()
    output = io.BytesIO(subprocess.check_output(git + ["cat-file", "--batch"], input=payload, env=env))
    for name in names:
        header = output.readline().split()
        if len(header) != 3 or header[1] != b"blob":
            raise ValueError(f"Missing Git blob for {name}: {header}")
        data = output.read(int(header[2]))
        assert output.read(1) == b"\n"
        assert hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest() == objects[name]
        yield objects[name], data.decode("utf-8-sig")


def extract(repo):
    fixed = ["test_cases.json", "e1_model_used.json", "effective_config.json", "episode_metrics.csv"]
    sources = {}
    for name, (sha, data) in zip(fixed, read_blobs(repo, fixed)):
        sources[name] = sha
        if name in fixed[:2]:
            archived = json.loads(data)
            local = json.loads((REF / name).read_text(encoding="utf-8-sig"))
            if name == "e1_model_used.json":  # Absolute vs. relative provenance path.
                archived.pop("source")
                local.pop("source")
            assert archived == local
        elif name == "effective_config.json":
            cfg = json.loads(data)
            assert [cfg[k] for k in ("decision_s", "horizon_s", "hold_s")] == [90, 5400, 270]
        else:
            metrics = {(r["method_id"], int(r["seed"]), r["case_id"]): r
                       for r in csv.DictReader(io.StringIO(data))}
    keys = [(m, s, f"E3_test_{i:03d}") for i in range(12) for m in GROUPS for s in cfg["seeds"]]
    assert len(set(keys)) == 240
    names = [f"{m}/seed_{s}/test/{c}/decisions.csv" for m, s, c in keys]
    results = []
    for key, (sha, data) in zip(keys, read_blobs(repo, names)):
        method, seed, case = key
        row = metrics[key]
        actions = []
        first = None
        for d in csv.DictReader(io.StringIO(data)):
            if d["phase"] != "charge":
                assert d["phase"] == "hold" and not any(json.loads(d["executed_current_A"]))
                continue
            assert abs(float(d["duration_s"]) - 90) < 1e-6 and int(d["decision_index"]) == len(actions)
            assert d["numerical_failure"] == d["protective_stop"] == "False"
            current = json.loads(d["executed_current_A"])
            assert len(current) == 3 and all(0 <= v <= 7.5 and (2*v) % 1 == 0 for v in current)
            actions.append([int(2*v) for v in current])
            soc = [x[0] for x in json.loads(d["next_observed_soc_v_t"])]
            if first is None and min(soc) >= 0.8 and statistics.pstdev(soc) <= 0.02:
                first = len(actions)
                stop_soc = soc
        if row["charging_time_s"]:
            assert abs(90 * len(actions) - float(row["charging_time_s"])) < 1e-6
        else:
            assert row["task_success"] == "False" and len(actions) == 60
        assert first is not None or len(actions) == 60
        assert row["constraint_audit_complete"] == row["constraints_satisfied"] == "True"
        assert row["recorded_maxima_complete"] == row["sample_finite"] == "True"
        assert float(row["terminal_hold_observed_s"]) == (270 if row["task_success"] == "True" else 0)
        assert row["terminal_hold_soc_satisfied"] == row["task_success"]
        assert abs(statistics.pstdev(soc) - float(row["final_charge_soc_std"])) < 1e-8
        results.append(dict(method=GROUPS[method], seed=seed, case=case, blob=sha,
                            original_hold_s=int(float(row["terminal_hold_observed_s"])),
                            original_area=float(row["soc_std_integral_soc_s"]),
                            original_v=float(row["max_voltage_V"]), original_k=float(row["max_temperature_K"]),
                            original_steps=len(actions), first80=first,
                            end_soc=stop_soc if first else soc, current_index=actions[:first]))
    archive = dict(commit=COMMIT, root=ROOT, sources=sources, groups=GROUPS,
                   ampere_per_index=0.5, records=results)
    (HERE / "e4.json").write_text(json.dumps(archive, separators=(",", ":")) + "\n", encoding="utf-8")
    for group in GROUPS.values():
        sample = [r for r in results if r["method"] == group]
        print(group, len(sample), "earlier", sum(len(r["current_index"]) < r["original_steps"] for r in sample),
              "no joint stop", sum(r["first80"] is None for r in sample))


if __name__ == "__main__":
    extract(sys.argv[1])
