"""Use the frozen seed-7 implementation, with separate RNG seeds and output directories."""
import sys, os, hashlib, json
from pathlib import Path
import run80
import torch
from datetime import datetime

seed=int(sys.argv[1])
assert seed in {17,27,37,47}
out=Path('multi')/f'rg{seed}'
assert not out.exists()
sources = {'run80.py':'953fac758867d7dcf273b25e1458f40891047a6d6c564a950033aba75beb964d',
           'physics80.py':'25c7eba0c878b4f6a0b166525811f2550758542ef535e8f1ce821bf540dde11f',
           'learner80.py':'c1fbb69bc648946c18effb3ee3300e437b75b13f5e5a4405fbd56a3ed0d4e0eb'}
assert all(hashlib.sha256(Path(fn).read_bytes()).hexdigest()==h for fn,h in sources.items())
assert torch.cuda.device_count()>=2
run80.SEED=seed
sys.argv=['run80.py',str(out)]
record=dict(seed=seed,folder=str(out),started=datetime.now().astimezone().isoformat(),pid=os.getpid(),
            cpus=sorted(os.sched_getaffinity(0)),budget=run80.BUDGET,sources=sources,online=0,target=1)
print(json.dumps(record),flush=True)
Path(f'multi/rg{seed}.json').write_text(json.dumps(record,indent=2))
run80.main()
history=[json.loads(row) for row in (out/'training.jsonl').read_text().splitlines()]
assert history[-1]['total_steps']==2500 and history[-1]['updates']==50
assert len(json.loads((out/'evaluation.json').read_text()))==12
print('TRAIN_AND_TEST_OK', seed, flush=True)
