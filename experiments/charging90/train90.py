"""Matched 90% SOC training runs for MBA-RL and its no-ranking control."""
import csv
import hashlib
import json
import os
from pathlib import Path
import sys
import time

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
SOURCE = Path(os.environ.get("ALL_SEEDS", HERE.parent / "energy80_rg_seed7_20261216")).resolve()
SEEDS = (7, 17, 27, 37, 47)
TARGET = 0.90
ARMS = {"full": "MBA-RL", "progress": "MBA-RL without ranking"}
FROZEN = {
    "run80.py": "953fac758867d7dcf273b25e1458f40891047a6d6c564a950033aba75beb964d",
    "physics80.py": "25c7eba0c878b4f6a0b166525811f2550758542ef535e8f1ce821bf540dde11f",
    "learner80.py": "c1fbb69bc648946c18effb3ee3300e437b75b13f5e5a4405fbd56a3ed0d4e0eb",
    "ref/control.py": "b86797a2d73992a04b12a089d3ee970b036b675628753123102df63937d9e45c",
    "ref/model.py": "8d3e65edf2bbac2f79df5f906565ad5b14c472f46eb3a83f1a7da4ac7cb2ae05",
    "ref/test_cases.json": "bd1f0e31cb0a05ababb192a2eba4f094fa8d48ae9500e9a13d5cf1140c691d73",
    "ref/validation_cases.json": "f98e64f10901ae7e6f6ed3f3edcabc61f2fe91fced13d094c7e25f481620d6a3",
    "audit80.py": "d882accf3407f92096f4b0819a9ba3c56da0dc5a1194cf4537d1bb4239de067d",
    "report80.py": "f9f1a8c70a036d3800570e1dd08b5692f5e7aa531b7de2ca9718ed4820cf5234",
    "aggregate80.py": "f5d499344e5d968dee21fe62c06b22d06423108253683ddce1193ec47cb3a180",
}


def read(f):
    return json.loads(f.read_text(encoding="utf-8-sig"))


def digest(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()


def verify_sources():
    if not __debug__:
        raise RuntimeError("Run with Python assertions enabled")
    for name, sha in FROZEN.items():
        assert digest(SOURCE / name) == sha, name
    vectors = read(SOURCE / "ref/e1_model_used.json")["parameter_vectors"]
    assert hashlib.sha256(json.dumps(vectors, sort_keys=True).encode()).hexdigest() == (
        "15d415c977d91ec17e65ccd76562aa500d47cc8042048a95e9803e0f631ab221")
    sys.path[:0] = [str(SOURCE), str(SOURCE/"ref")]


def install_target():
    import physics80, run80, report80, audit80, control
    import numpy as np
    from types import SimpleNamespace
    # The archived modules import scalar constants by value. Update every copy.
    physics80.Q = run80.Q = report80.TARGET = audit80.TARGET = TARGET
    assert control.TARGET == run80.Q == physics80.Q == audit80.TARGET == report80.TARGET == 0.90
    assert run80.BETA == physics80.BETA == audit80.BETA == control.BETA == .02
    assert (audit80.DT, audit80.HOLD, audit80.HORIZON) == (90, 270, 5400)
    assert run80.outcome is physics80.outcome and run80.inputs is physics80.inputs
    # Test the changed stopping and progress logic on both sides of the threshold.
    for x in (.85, .899, .90, .91):
        obs = np.array([x, 3.8, 298.15])
        s = SimpleNamespace(obs=obs, dense=np.tile(obs[:,None],(1,91)))
        slot = SimpleNamespace(state=s, cap=1, cell=SimpleNamespace(gain=.03),
                               top=1, best=lambda:x+.03, mask=np.ones(16, bool))
        z, _, p = run80.inputs([slot]*3)
        assert p == min(.90, x+.03)
        np.testing.assert_allclose(z[:,3], x-p, atol=1e-7)
        assert run80.outcome([s]*3)[1] == (x >= .90)
    print("PASS: 90% goal, shared reference, hold and independent replay settings", flush=True)


def main(arm, seed):
    verify_sources()
    assert seed in SEEDS and arm in ARMS
    ranked = arm == "full"
    weight = 0.10 if ranked else 0.0
    label = ARMS[arm]
    folder = HERE / arm / f"seed_{seed}"
    folder.parent.mkdir(exist_ok=True)
    assert not folder.exists(), "Refusing to overwrite a run"
    import torch, numpy as np, pybamm, casadi
    import run80 as run
    import learner80, physics80, audit80
    install_target()
    assert torch.cuda.device_count() >= 2 and run.Q == TARGET and run.BUDGET == 2500
    assert run.inputs is physics80.inputs
    assert run.Learner is learner80.Learner
    versions = {x.__name__: str(x.__version__) for x in (torch, np, pybamm, casadi)}
    info = dict(seed=seed, method=label, arm=arm, started=time.time(), source_hashes=FROZEN,
                driver=digest(Path(__file__)), versions=versions, pid=os.getpid(),
                affinity=sorted(os.sched_getaffinity(0)), rank_weight=weight, progress=True,
                budget=run.BUDGET, target_soc=run.Q, counterfactual_sampling=ranked)
    print(json.dumps(info), flush=True)
    run.write(folder.with_suffix(".json"), info)
    original = run.rollout

    def labelled(*args, **kwargs):
        row = original(*args, **kwargs)
        if isinstance(row, dict):
            row["method"] = label
        else:
            if not ranked:
                assert all(s["cf"] is None for s in row)
            for s in row:
                for field in ("o", "o2"):
                    obs = s[field]
                    p = (obs[:, 0] + 1.0) / 2 - obs[:, 3]
                    assert np.isfinite(p).all() and np.ptp(p) < 1e-6 and p[0] <= TARGET + 1e-6
        return row

    run.SEED = seed
    run.rollout = labelled
    run.Learner = lambda *a, **kw: learner80.Learner(*a, rank_weight=weight, **kw)
    if not ranked:
        run.alt_transition = lambda *args: None
    sys.argv = ["run80.py", str(folder)]
    run.main()
    hist = [json.loads(t) for t in (folder/"training.jsonl").read_text().splitlines()]
    assert hist[-1]["total_steps"] == 2500 and hist[-1]["updates"] == 50
    comparisons = sum(x["counterfactuals"] for x in hist)
    if ranked:
        assert comparisons > 0 and any(x.get("pairs", 0) > 0 for x in hist)
    else:
        assert not comparisons and not any(x.get("pairs") or x.get("rank") for x in hist)
        assert all(x["td"] == x["loss"] for x in hist if "loss" in x)
    cases = {c["case_id"]: c for c in read(SOURCE/"ref/test_cases.json")
             if c["test_family"] == "random_nominal"}
    rows = read(folder/"evaluation.json")
    assert len(rows) == len(cases) == 12 and {r["case"] for r in rows} == set(cases)
    assert all(r["method"] == label for r in rows)
    checks = [audit80.check(cases[r["case"]], r) for r in rows]
    with (folder/"audit.csv").open("x", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(checks[0]))
        writer.writeheader()
        writer.writerows(checks)
    assert all(r["passed"] for r in checks), "Independent replay failed"
    info.update(finished=time.time(), comparisons=comparisons, weights=digest(folder/"model.pt"),
                evaluation=digest(folder/"evaluation.json"), replayed=len(checks),
                solver_errors=sum(hist[-1]["errors"]), selected=read(folder/"selection.json")["selected"])
    run.write(folder/"verified.json", info)
    print("VERIFIED", arm, seed, flush=True)


if __name__ == "__main__":
    if sys.argv[1:] == ["--check"]:
        verify_sources()
        install_target()
    else:
        main(sys.argv[1], int(sys.argv[2]))
