"""Offline checks of the scoring protocol and the exported paired records."""
import csv
import unittest
from pathlib import Path

import numpy as np

import evaluate as ev


def read(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def intervals(n):
    values = np.zeros((n, 3, 3, 91))
    values[:, :, 0, :] = np.array([.80, .81, .82])[:, None]
    values[:, :, 1, :] = 4.1
    values[:, :, 2, :] = 302.
    return values


class Scoring(unittest.TestCase):
    def test_first_joint_threshold(self):
        self.assertTrue(ev.reached(np.array([.8, .8, .8])))
        self.assertFalse(ev.reached(np.array([.79, .8, .8])))
        self.assertFalse(ev.reached(np.array([.8, .8, .9])))

    def test_only_charge_is_integrated(self):
        result = ev.score(intervals(4), 1, True)
        self.assertEqual(result["time_score_s"], 90)
        self.assertEqual(result["hold_s"], 270)
        self.assertAlmostEqual(result["imbalance_soc_s"], 90 * np.std([.80, .81, .82]))

    def test_hold_losses_and_switch_peaks(self):
        for index, value in [(0, .79), (0, .94), (1, 4.21), (2, 309.1)]:
            data = intervals(4)
            data[3, 0, index, 42 if index == 0 else 0] = value
            result = ev.score(data, 1, True)
            self.assertEqual(result["completed"], 0)
            self.assertEqual(result["time_score_s"], 5400)

    def test_timeout(self):
        data = intervals(60)
        data[:, :, 0, :] -= .2
        result = ev.score(data, 60, False)
        self.assertEqual((result["completed"], result["hold_s"], result["time_score_s"]), (0, 0, 5400))


class Archive(unittest.TestCase):
    def test_currents_match_previous_benchmarks(self):
        cross = ev.load(ev.ARCHIVE.parent / "cross.json")
        sequences = {(x["m"], x["s"], x["c"]): x["seq"] for x in cross}
        methods = {"no_mixer": "iql_shared", "base_qmix": "qmix"}
        for r in ev.records():
            if r["method"] in methods:
                seq = sequences[methods[r["method"]], r["seed"], r["case"]]
                u = r["current_index"]
                self.assertEqual(u, [[2*x for x in entry[1]] for entry in seq[:len(u)]])

    def test_integral_against_charge_conservation(self):
        # Independent check in this nominal SPMe: SOC is affine in integrated current.
        # Estimate each cell's increment per 0.5 A step from the archived endpoints.
        inputs = ev.records()
        initial = {r["case_id"]: np.array(r["initial_soc"])
                   for r in ev.load(ev.ARCHIVE / "ref/test_cases.json")}
        observed = {(r["method"], int(r["seed"]), r["case"]): float(r["imbalance_soc_s"])
                    for r in read(ev.HERE / "cases.csv")}
        gains = []
        for r in inputs:
            total = np.sum(r["current_index"], axis=0)
            if total.min() > 0:
                gains.append((np.array(r["end_soc"]) - initial[r["case"]]) / total)
        gain = np.median(gains, axis=0)
        for r in inputs:
            u = np.repeat(r["current_index"], 90, axis=0)
            soc = initial[r["case"]] + np.vstack([np.zeros(3), u.cumsum(axis=0)]) * gain / 90
            np.testing.assert_allclose(soc[-1], r["end_soc"], rtol=0, atol=1e-7)
            sig = soc.std(axis=1)
            stops = np.nonzero((soc[::90].min(axis=1) >= .8) & (sig[::90] <= .02))[0]
            self.assertEqual(stops[0] if len(stops) else None, r["first80"])
            expected = observed[r["method"], r["seed"], r["case"]]
            self.assertAlmostEqual(np.trapz(sig), expected, delta=1e-5)

    def test_paired_records_and_reference_scores(self):
        inputs = {(r["method"], r["seed"], r["case"]): r for r in ev.records()}
        results = read(ev.HERE / "cases.csv")
        keyed = {(r["method"], int(r["seed"]), r["case"]): r for r in results}
        self.assertEqual(len(results), 300)
        self.assertEqual(set(keyed), set(inputs))
        for k, r in keyed.items():
            if r["source"] == "SPMe replay":
                self.assertLess(float(r["end_soc_error"]), 1e-7)
            self.assertEqual(int(r["charge_s"]), len(inputs[k]["current_index"]) * 90)
            self.assertEqual(int(r["hold_s"]), 270 if inputs[k]["first80"] is not None else 0)
            if int(r["completed"]):
                self.assertEqual((r["safe"], r["hold_pass"]), ("1", "1"))
            else:
                self.assertEqual(int(r["time_score_s"]), 5400)
        archived = read(ev.ARCHIVE / "multi/summary/cases.csv")
        self.assertEqual(len(archived), 120)
        for old in archived:
            method = {"RG-QMIX": "mba_rl", "MBA-RL": "base_qmix"}[old["method"]]
            new = keyed[method, int(old["seed"]), old["case"]]
            self.assertEqual(float(old["time_score_s"]), float(new["time_score_s"]))
            self.assertEqual(float(old["success_pct"]), 100 * int(new["completed"]))
            self.assertEqual(float(old["safe_pct"]), 100 * int(new["safe"]))
            self.assertAlmostEqual(float(old["imbalance_soc_s"]), float(new["imbalance_soc_s"]), delta=1e-5)

    def test_aggregates(self):
        rows = read(ev.HERE / "cases.csv")
        for r in rows:
            for key in ("completed", "safe", "seed", "time_score_s"):
                r[key] = int(r[key])
            r["imbalance_soc_s"] = float(r["imbalance_soc_s"])
        seeds, summary = ev.summarize(rows)
        for data, name in [(seeds, "seeds.csv"), (summary, "summary.csv")]:
            self.assertEqual([{k: str(v) for k, v in r.items()} for r in data], read(ev.HERE / name))


if __name__ == "__main__":
    unittest.main()
