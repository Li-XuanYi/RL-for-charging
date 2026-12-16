"""E3. Train only the new policy, on the two CUDA devices. All currents are charging-positive."""
import json
import os
import sys
import time
from pathlib import Path
import torch
import numpy as np
from learner80 import Learner
from physics80 import Physics, Slot, inputs, outcome, hold, LIMITS, Q, BETA

BASE=Path(__file__).resolve().parent
SEED=7
BUDGET=2500

def write(path,data):
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data,allow_nan=False))
    os.replace(tmp,path)

def alt_transition(slots,after,next_slots,exe,p,rng):
    # Only the selected cell departs from the executed trajectory. Rank
    # admissible alternatives by the predicted distance to the common band.
    for i in rng.permutation(3):
        i=int(i)
        s=slots[i]
        def key(k):
            z=s.state.obs[0]+k*s.cell.gain
            return (max(p-z,z-(p+2*BETA),0.),abs(z-p))
        for k in sorted(range(s.cap+1),key=key):
            if k==exe[i] or not s.mask[k] or s.check(k) is None: continue
            branch=after.copy()
            branch[i]=s.cache[k]
            r,done=outcome(branch)
            alt=next_slots.copy()
            alt[i]=Slot(s.cell,branch[i])
            o2,avail2,_=inputs(alt)
            return dict(i=i,a=k,exe=k,r=r,done=done,o2=o2,avail2=avail2)
    return None

def rollout(L,cells,case,*,training=False,eps=0.,start=0,rng=None):
    L.reset()
    states=[c.start(x) for c,x in zip(cells,case['initial_soc'])]
    prev=np.full(3,-1,dtype=np.int64)
    steps=[]
    slots=[Slot(c,s) for c,s in zip(cells,states)]
    o,avail,p=inputs(slots)
    hist=[[s.obs.tolist() for s in states]]
    dense=[np.asarray(hist[0])[None,:,:]]
    currents=[]; requested=[]; policy_ms=[]; progress=[]
    goal=False
    for j in range(min(60,BUDGET-start)):
        tick=time.perf_counter()
        a=L.act(o,avail,prev,eps)
        policy_ms.append(1000*(time.perf_counter()-tick))
        exe=np.array([s.project(k) for s,k in zip(slots,a)],np.int64)
        if min(exe)<0: raise RuntimeError('Infeasible screened action')
        after=[s.cache[k] for s,k in zip(slots,exe)]
        r,goal=outcome(after)
        nxt=[Slot(c,s) for c,s in zip(cells,after)]
        o2,avail2,p2=inputs(nxt)
        cf=None
        if training and start+j>=250 and rng.random()<.10:
            cf=alt_transition(slots,after,nxt,exe,p,rng)
        steps.append(dict(o=o,avail=avail,prev=prev,a=a,exe=exe,r=r,done=goal,
                          o2=o2,avail2=avail2,cf=cf))
        if not training:
            requested.append((a*.5).tolist())
            currents.append((exe*.5).tolist())
            hist.append([s.obs.tolist() for s in after])
            dense.append(np.stack([s.dense.T for s in after],axis=1))
            progress.append(float(p))
        prev,states,slots,o,avail,p=exe,after,nxt,o2,avail2,p2
        if goal: break
    if training:
        return steps
    hold_ok=goal
    if goal:
        for rest in hold(cells,states):
            currents.append([0.,0.,0.])
            hist.append([s.obs.tolist() for s in rest])
            d=np.stack([s.dense.T for s in rest],axis=1)
            dense.append(d)
            hold_ok=bool(hold_ok and d[:,:,0].min()>=Q-1e-7 and d[:,:,0].std(axis=1).max()<=BETA+1e-7)
    times=[0]+[90*j+t for j in range(len(currents)) for t in range(91)]
    trace=np.concatenate(dense)
    maxima=trace.max(axis=(0,1))
    safe=bool(np.isfinite(trace).all() and trace[:,:,0].min()>=-1e-7 and
              (maxima<=LIMITS+np.array([1.e-7,1.e-5,1.e-5])).all())
    return dict(method='RG-QMIX',case=case['case_id'],soc=np.asarray(hist)[:,:,0].tolist(),
                currents=currents,n_charge=len(steps),success=bool(safe and hold_ok),safe=safe,
                reason='timeout' if not goal else ('hold' if not hold_ok else ('' if safe else 'unsafe')),
                decision_ms=policy_ms,dense_t=times,dense_soc=trace[:,:,0].tolist(),
                requested_A=requested,reference_soc=progress,peaks=maxima.tolist())

def evaluate(L,cells,name,folder):
    cases=json.loads((BASE/'ref'/f'{name}_cases.json').read_text())
    cases=[case for case in cases if case['test_family']=='random_nominal']
    assert len(cases)==(4 if name=='validation' else 12)
    rows=[]
    folder.mkdir(exist_ok=True)
    for case in cases:
        row=rollout(L,cells,case)
        print(name,row['case'],row['n_charge']*90,row['success'],flush=True)
        rows.append(row)
        write(folder/'evaluation.json',rows)
    return (sum(row['success'] for row in rows),sum(row['safe'] for row in rows),
            -sum(row['n_charge']*90 if row['success'] else 5400 for row in rows)/len(rows))

def train(L,cells,folder):
    scenario=np.random.default_rng(SEED+701000)
    rng=np.random.default_rng(SEED+703000)
    steps=ep=pending=0
    start=time.perf_counter()
    checkpoints=[]
    while steps<BUDGET:
        initial=[.1,.2,.3] if ep%4==0 else [.3,.5,.7] if ep%4==1 else scenario.uniform(.1,.75,3).tolist()
        scenario.integers(0,2**32-1)
        eps=.5-.45*min(1.,steps/2000.)
        seq=rollout(L,cells,dict(initial_soc=initial),training=True,eps=eps,start=steps,rng=rng)
        L.add_episode(seq)
        ep+=1; steps+=len(seq); pending+=len(seq)
        stats={}
        while pending>=50 and ep>=5:
            stats=L.update()
            pending-=50
        if ep%50==0: L.sync_target()
        row=dict(episode=ep,steps=len(seq),total_steps=steps,epsilon=eps,initial=initial,
                 goal=seq[-1]['done'],counterfactuals=sum(s['cf'] is not None for s in seq),
                 wall_s=time.perf_counter()-start,**{'return':sum(s['r'] for s in seq)},
                 solves=[c.calls for c in cells],errors=[c.errors for c in cells],**stats)
        print(json.dumps(row),flush=True)
        with (folder/'training.jsonl').open('a') as f: f.write(json.dumps(row)+'\n')
        if len(checkpoints)<2 and steps>=(len(checkpoints)+1)*1000 or steps==BUDGET:
            L.save(folder/f'step{steps}.pt')
            checkpoints.append(steps)
            write(folder/'checkpoints.json',checkpoints)
    assert L.updates==50
    print('peak MB',[torch.cuda.max_memory_allocated(i)/1e6 for i in [0,1]],flush=True)

def main():
    folder=Path(sys.argv[1])
    if len(sys.argv)==2: folder.mkdir()
    torch.set_num_threads(1)
    L=Learner('cuda:0',SEED,target_device='cuda:1')
    print('Online and target',L.device,L.target_device,[torch.cuda.get_device_name(i) for i in [0,1]],flush=True)
    cells=[Physics(i) for i in range(3)]
    print('exact SPMe SOC gain per 0.5A',[c.gain for c in cells],flush=True)
    if len(sys.argv)==2:
        train(L,cells,folder)
    checkpoints=json.loads((folder/'checkpoints.json').read_text())
    assert len(checkpoints)==3 and checkpoints[-1]==BUDGET
    scores=[]
    for n in checkpoints:
        L.load(folder/f'step{n}.pt')
        scores.append(evaluate(L,cells,'validation',folder/f'val{n}'))
    best=checkpoints[max(range(len(scores)),key=scores.__getitem__)]
    write(folder/'selection.json',dict(scores=dict(zip(checkpoints,scores)),selected=best))
    L.load(folder/f'step{best}.pt')
    L.save(folder/'model.pt')
    print('test',best,evaluate(L,cells,'test',folder),flush=True)
if __name__=='__main__': main()
