"""Combine original outcomes with physically replayed early stops. No solver needed."""
import csv
import statistics

import evaluate as ev
from aggregate80 import measure


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def full_results():
    for seed in ev.SEEDS:
        folder = ev.ARCHIVE / ("rg7" if seed == 7 else f"multi/rg{seed}")
        audit = {a["case"]: a for a in read(folder / "audit.csv")}
        for r in ev.load(folder / "evaluation.json"):
            a = audit[r["case"]]
            assert r["method"] == "RG-QMIX" and a["passed"] == "True"
            outcome = measure(seed, r)
            steps = r["n_charge"]
            assert a["success"] == str(r["success"]) and a["safe"] == str(r["safe"])
            assert int(a["hold_s"]) == outcome["zero_hold_s"]
            yield dict(method="mba_rl", seed=seed, case=r["case"],
                       time_score_s=outcome["time_score_s"], imbalance_soc_s=outcome["imbalance_soc_s"],
                       completed=int(r["success"]), safe=int(r["safe"]), charge_s=steps*90,
                       hold_s=int(a["hold_s"]), hold_pass=int(a["hold_valid"] == "True"),
                       peak_soc=float(a["max_soc"]), peak_voltage_v=float(a["max_voltage_V"]),
                       peak_temperature_k=float(a["max_temperature_K"]),
                       terminal_min_soc=min(r["soc"][steps]), terminal_std=statistics.pstdev(r["soc"][steps]),
                       original_charge_s=steps*90, end_soc_error="", source="MBA-RL 80% audited")


def unchanged(r):
    soc = r["end_soc"]
    duration = 90*r["original_steps"]
    held = r["original_hold_s"] == 270
    assert held == (r["first80"] is not None)
    assert held or duration == 5400
    assert held == (min(soc) >= .8 and statistics.pstdev(soc) <= .02)
    assert max(soc) <= .95 and r["original_v"] <= 4.2 and r["original_k"] <= 309.
    return dict(method=r["method"], seed=r["seed"], case=r["case"],
                time_score_s=duration if held else 5400, imbalance_soc_s=r["original_area"],
                completed=int(held), safe=1, charge_s=duration, hold_s=r["original_hold_s"],
                hold_pass=int(held), peak_soc="", peak_voltage_v=r["original_v"],
                peak_temperature_k=r["original_k"], terminal_min_soc=min(soc),
                terminal_std=statistics.pstdev(soc), original_charge_s=duration,
                end_soc_error="", source="E4 unchanged")


def combine():
    raw = read(ev.HERE / "replayed.csv")
    replayed = {(x["method"], int(x["seed"]), x["case"]): x for x in raw}
    assert len(raw) == len(replayed)
    rows = list(full_results())
    for r in ev.load(ev.HERE / "e4.json")["records"]:
        if len(r["current_index"]) == r["original_steps"]:
            rows.append(unchanged(r))
            continue
        row = replayed.pop((r["method"], r["seed"], r["case"]))
        for key in row.keys() - {"method", "case"}:
            row[key] = float(row[key]) if key in ("imbalance_soc_s", "peak_soc", "peak_voltage_v",
                                                  "peak_temperature_k", "terminal_min_soc",
                                                  "terminal_std", "end_soc_error") else int(row[key])
        assert row["charge_s"] == 90*r["first80"] and row["hold_s"] == 270
        assert row["original_charge_s"] == 90*r["original_steps"]
        assert row["end_soc_error"] < 1e-7 and abs(row["terminal_min_soc"]-min(r["end_soc"])) < 1e-7
        rows.append(dict(row, source="SPMe replay"))
    assert not replayed and len(rows) == 300
    rows.sort(key=lambda x: (ev.METHODS.index(x["method"]), x["seed"], x["case"]))
    return rows


if __name__ == "__main__":
    ev.export(combine())
