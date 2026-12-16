"""Paired summaries for the five E3 seeds. No solver or policy calls are made here."""
import csv,json,math,statistics as st
from pathlib import Path
from datetime import datetime
import hashlib
import argparse

BASE=Path(__file__).resolve().parent
OUT=BASE/'multi'/'summary'
SEEDS=(7,17,27,37,47)
NAMES=('MBA-RL','RG-QMIX')
KEYS=('time_score_s','imbalance_soc_s','success_pct','safe_pct','t80_s','balance_s',
      'stable_balance_s','joint_onset_s','min_final_soc_pct','max_request_pct','reduced_request_pct')
def load(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))
def rows(path):
    with path.open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))
def save(name,data):
    with (OUT/name).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(data[0]))
        w.writeheader()
        w.writerows(data)
def std(v):
    m=sum(v)/len(v)
    return math.sqrt(sum((x-m)**2 for x in v)/len(v))
def pairdirs(s):
    if s==7: return BASE/'mba80',BASE/'rg7'
    return BASE/'multi'/f'mba{s}',BASE/'multi'/f'rg{s}'
def series(path):
    records=load(path/'evaluation.json')
    assert len(records)==12 and sorted(r['case'] for r in records)==[f'E3_test_{k:03d}' for k in range(12)]
    return {r['case']:r for r in records}
def measure(s,r):
    n=r['n_charge']
    T=n*90
    assert 0<n<=60 and len(r['currents']) in (n,n+3)
    assert len(r['dense_soc'])==len(r['dense_t'])
    data={}
    for t,x in zip(r['dense_t'],r['dense_soc']):
        assert abs(t-round(t))<1.e-5 and len(x)==3 and all(math.isfinite(v) for v in x)
        if round(t) in data: assert max(abs(v-w) for v,w in zip(data[round(t)],x))<1e-7
        data[round(t)]=x
    assert list(data)==list(range(len(r['currents'])*90+1))
    for k,x in enumerate(r['soc']):
        assert max(abs(v-w) for v,w in zip(x,data[k*90]))<1.e-7
    low=[min(x) for x in data.values()]
    sig=[std(x) for x in data.values()]
    assert max(max(x) for x in data.values())<=.95+1.e-7 and min(low)>=-1.e-7
    t80=next((t for t in range(T+1) if low[t]>=.80),None)
    bal=next((t for t in range(T+1) if sig[t]<=.02+1e-10),None)
    joint=next((t for t in range(T+1) if sig[t]<=.02+1e-10 and low[t]>=.80),None)
    first=next((t for t in range(0,T+1,90) if low[t]>=.80 and sig[t]<=.02),None)
    stable=next((i+1 for i in range(T-1,-1,-1) if sig[i]>.02+1e-10),0) if r['success'] else None
    held=(len(r['currents'])==n+3 and all(max(map(abs,u))==0 for u in r['currents'][n:]) and
          min(low[T:])>=.8-1.e-7 and max(sig[T:])<=.02+1.e-7)
    assert r['success']==bool(first==T and held and r['safe'])
    if not r['success']: assert T==5400 or r['reason']
    area=math.fsum(sig[1:T])+(sig[0]+sig[T])/2
    if r['method']=='MBA-RL':
        f=BASE/'e3/qmix'/f'seed_{s}'/'test'/r['case']/'decisions.csv'
        original=rows(f)[:n]
        assert [json.loads(u['executed_current_A']) for u in original]==r['currents'][:n]
        req=[json.loads(u['requested_current_A']) for u in original]
    else:
        req=r['requested_A']
    actions=[(x,y) for a,b in zip(req,r['currents'][:n]) for x,y in zip(a,b)]
    assert len(actions)==3*n and all(0<=y<=x<=7.5 for x,y in actions)
    cap=sum(x==7.5 for x,y in actions)
    changed=sum(y<x for x,y in actions)
    return dict(seed=s,case=r['case'],method=r['method'],time_score_s=T if r['success'] else 5400,
                imbalance_soc_s=area,success_pct=100*int(r['success']),safe_pct=100*int(r['safe']),
                t80_s=t80,balance_s=bal,stable_balance_s=stable,joint_onset_s=joint,
                min_final_soc_pct=low[T]*100,max_request_pct=100*cap/len(actions),reduced_request_pct=100*changed/len(actions),
                charged_s=T,zero_hold_s=90*(len(r['currents'])-n),requests=len(actions),
                max_requests=cap,reductions=changed,reason=r.get('reason',''))
def train_check(s,rg):
    hist=[json.loads(line) for line in (rg/'training.jsonl').read_text().splitlines()]
    assert sum(z['steps'] for z in hist)==hist[-1]['total_steps']==2500 and hist[-1]['updates']==50
    meta=load(rg/'selection.json')
    val={}
    for t in load(rg/'checkpoints.json'):
        checks=load(rg/f'val{t}/evaluation.json')
        assert len(checks)==4 and all(r['case'].startswith('E3_validation_') for r in checks)
        val[t]=[sum(r['success'] for r in checks),sum(r['safe'] for r in checks),
                -st.mean(90*r['n_charge'] if r['success'] else 5400 for r in checks)]
        assert val[t]==meta['scores'][str(t)]
    assert len(val)==3 and max(val,key=val.get)==meta['selected']
    if s!=7:
        info=load(rg.with_suffix('.json'))
        assert info['seed']==s and info['budget']==2500
        for name,h in info['sources'].items():
            assert hashlib.sha256((BASE/name).read_bytes()).hexdigest()==h
    return dict(seed=s,steps=2500,updates=50,episodes=len(hist),pairs=sum(r['counterfactuals'] for r in hist),
                train_s=hist[-1]['wall_s'],solver_errors=sum(hist[-1]['errors']),
                selected=meta['selected'],validation_score_s=-val[meta['selected']][2],
                weights_sha256=hashlib.sha256((rg/'model.pt').read_bytes()).hexdigest())
def gain(a,b,k):
    if a is None or b is None:return None
    if k.endswith('pct'): return b-a
    return 100*(1-b/a) if a else None
def avg(v):return st.mean(v) if v else None
def sd(v):return st.stdev(v) if len(v)>1 else None
def main(seeds=SEEDS):
    OUT.mkdir(parents=True,exist_ok=True)
    detailed=[]; paired=[]; summary=[]; perf=[]; checks=[]
    initial={r['case_id']:r['initial_soc'] for r in load(BASE/'ref/test_cases.json')}
    for s in seeds:
        mba,rg=pairdirs(s)
        perf.append(train_check(s,rg))
        a,b=series(mba),series(rg)
        rgcheck={r['case']:r for r in rows(rg/'audit.csv')}
        mbcheck={r['case']:r for r in rows(mba/'replay_audit.csv')}
        assert sorted(rgcheck)==sorted(mbcheck)==sorted(a)
        for case in sorted(a):
            assert rgcheck[case]['passed']=='True' and rgcheck[case]['success']==str(b[case]['success'])
            assert mbcheck[case]['safe']==str(a[case]['safe']) and int(mbcheck[case]['stop_s'])==a[case]['n_charge']*90
            for row,name in zip((a[case],b[case]),NAMES):
                assert row['method']==name
                assert max(abs(x-y) for x,y in zip(row['soc'][0],initial[case]))<1.e-7
            m,r=measure(s,a[case]),measure(s,b[case])
            detailed.extend((m,r))
            rec=dict(seed=s,case=case)
            for key in KEYS:
                rec[key+'_MBA']=m[key];rec[key+'_RG']=r[key]
            paired.append(rec)
        checks.append(dict(seed=s,archived_holds=sum(v['hold_source']=='archived hold' for v in mbcheck.values()),
                       new_mba_holds=sum(v['hold_source']=='SPMe replay' for v in mbcheck.values()),
                       replay_passed=sum(v['passed']=='True' for v in rgcheck.values()),
                       max_soc_error=max(float(v['max_abs_dense_soc']) for v in rgcheck.values()),
                       max_voltage=max(float(v['max_voltage_V']) for v in rgcheck.values()),
                       max_temperature=max(float(v['max_temperature_K']) for v in rgcheck.values())))
    for s in seeds:
        out=dict(seed=s)
        for key in KEYS:
            sample=[x for x in paired if x['seed']==s and x[key+'_MBA'] is not None and x[key+'_RG'] is not None]
            a,b=(avg([x[key+tag] for x in sample]) for tag in ['_MBA','_RG'])
            out[key+'_n']=len(sample);out[key+'_MBA']=a;out[key+'_RG']=b
            out[key+'_gain']=gain(a,b,key)
        summary.append(out)
        print(s,[(key,round(out[key+'_MBA'],3),round(out[key+'_RG'],3)) for key in KEYS[:4]])
    totals=[]
    for k in KEYS:
        v=[z for z in summary if z[k+'_n']]
        am=[r[k+'_MBA'] for r in v];bm=[r[k+'_RG'] for r in v]
        a,b=avg(am),avg(bm)
        totals.append(dict(metric=k,seed_count=len(v),paired_cases=sum(z[k+'_n'] for z in v),mba_mean=a,mba_sd=sd(am),
                     rg_mean=b,rg_sd=sd(bm),gain=gain(a,b,k),unit='pp' if k.endswith('pct') else '%'))
    print('Summary:',totals[:2])
    for name,entries in [('cases.csv',detailed),('paired.csv',paired),('seeds.csv',summary),('summary.csv',totals),
                         ('training.csv',perf),('checks.csv',checks)]:
        save(name,entries)
    print('VERIFIED',len(paired),'pairs')
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--check7',action='store_true')
    if p.parse_args().check7:
        OUT=BASE/'multi'/'check7'
        main([7])
    else: main()
