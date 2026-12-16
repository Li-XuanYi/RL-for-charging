"""Independent verification using only recorded E3 seed 7 results. No training or inference."""
from pathlib import Path
from statistics import mean
from math import sqrt, isclose
import csv
import json

root=Path(__file__).resolve().parent
report=root/'rg7/report'

def table(p):
    with p.open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))

def sigma(x):
    m=sum(x)/3
    return sqrt(sum((s-m)**2 for s in x)/3)

def read_requests(row):
    if row['method']=='RG-QMIX':
        return row['requested_A']
    path=root/'e3/qmix/seed_7/test'/row['case']/'decisions.csv'
    return [json.loads(d['requested_current_A']) for d in table(path)[:row['n_charge']]]

def main():
    columns=['method','case','t_s','cell','soc','requested_A','executed_A','reduced_A']
    metrics={(r['method'],r['case']):r for r in table(report/'metrics.csv')}
    out=[]
    by_method={}
    for folder in ['mba80','rg7']:
        records=json.loads((root/folder/'evaluation.json').read_text(encoding='utf8'))
        assert sorted(r['case'] for r in records)==[f'E3_test_{i:03d}' for i in range(12)]
        for r in records:
            method=r['method']
            keys=method,r['case']
            n=r['n_charge']
            assert r['safe'] and r['success'] and len(r['currents'])==n+3
            dt=list(zip(r['dense_t'],r['dense_soc']))
            samples=[(round(t),s) for t,s in dt if t<=90*n+1.e-7]
            ts,values=zip(*samples)
            sig=[sigma(s) for s in values]
            area=sum((a+b)*(y-x)*.5 for a,b,x,y in zip(sig,sig[1:],ts,ts[1:]))
            t80=next(t for t,s in samples if min(s)>=.80)
            balance=next(t for t,s in samples if sigma(s)<=.02+1.e-10)
            stable=next((ts[j+1] for j in range(len(sig)-2,-1,-1) if sig[j]>.02+1.e-10),0)
            first=next(t for t,s in samples if min(s)>=.8 and sigma(s)<=.02+1.e-10)
            stop=next(90*i for i,s in enumerate(r['soc']) if min(s)>=.80 and sigma(s)<=.02)
            assert stop==n*90 and round(dt[-1][0])==stop+270
            assert all(min(s)>=.8-1e-7 and sigma(s)<=.02+1e-7 for t,s in dt if t>=stop)
            assert all(not any(x) for x in r['currents'][n:])
            for name,x in dict(t80_s=t80,balance_s=balance,stable_balance_s=stable,first_joint_s=first,
                               time_score_s=stop,imbalance_soc_s=area).items():
                assert isclose(float(metrics[keys][name]),x,abs_tol=1.e-6),(keys,name,x)
            req=read_requests(r)
            assert len(req)==n
            for k,u in enumerate(req):
                v=r['currents'][k]
                for j in range(3):
                    assert 0<=v[j]<=u[j]<=7.5
                    out.append([method,r['case'],k*90,j+1,r['soc'][k][j],u[j],v[j],u[j]-v[j]])
        subset=[row for row in out if row[0]==method]
        cap=[sum(a[3]==j and a[5]==7.5 for a in subset) for j in range(1,4)]
        changed=sum(a[-1]>0 for a in subset)
        count=len(subset)
        end=mean(min(r['soc'][r['n_charge']]) for r in records)
        by_method[method]=(cap,changed,count,end)
        print(method,'maximum requests by cell:',cap,'reduced:',changed,'of',count,'mean terminal min SOC:',end)
    with (report/'actions.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f)
        w.writerow(columns)
        w.writerows(out)
    pairs=table(report/'paired.csv')
    outcomes=[]
    for name,unit in [('t80_s','三芯达到 80%'),('balance_s','首次均衡'),('time_score_s','停充时间分'),('imbalance_soc_s','累计不均衡')]:
        d=[float(row[name+'_saved']) for row in pairs]
        results=[sum(a>0 for a in d),sum(a==0 for a in d),sum(a<0 for a in d)]
        outcomes.append(f'{unit}　{results[0]} / {results[1]} / {results[2]}')
    print(*outcomes,sep='\n')
    cap,changed,count,end=by_method['RG-QMIX']
    intervention=[]
    for name,(c,k,n,e) in by_method.items():
        intervention.append(f'<tr><td>{name}</td><td>{sum(c)}/{n}（{sum(c)/n:.2%}）</td><td>{k}/{n}（{k/n:.2%}）</td><td>{e:.2%}</td></tr>')
    block=f'''<!--evidence-->
<section><h2>电流由谁调整？</h2>
<div class="scroll"><table><thead><tr><th>方法</th><th>请求 7.5 A</th><th>筛查后降流</th><th>停充时最低 SOC 均值</th></tr></thead>
<tbody>{''.join(intervention)}</tbody></table></div>
<p class="foot">RG-QMIX 的三芯分别有 {cap[0]}、{cap[1]}、{cap[2]} 次请求最大电流，每芯共有 {count//3} 次决策。电芯 2 和 3 在这些轨迹中始终请求最大电流。安全筛查频繁调整电流，速度和均衡的改善尚不能单独归因于智能体主动协作。</p>
<p class="hint">按单芯请求数统计，排除保持期。两种方法的停充时间不同，因而请求总数不同。最低 SOC 指停充时三芯中最低的一个，再对 12 个工况取平均。80% 是最低达标门槛。</p>
</section><!--/evidence-->'''
    assert cap[1]==cap[2]==count//3
    path=report/'compare80.html'
    page=path.read_text(encoding='utf8')
    if '<!--evidence-->' in page:
        page=page.split('<!--evidence-->')[0]+page.split('<!--/evidence-->')[1]
    page=page.replace('<footer>',block+'<footer>')
    path.write_text(page,encoding='utf8')
    print('All 24 traces independently verified.')
if __name__=='__main__':
    main()
