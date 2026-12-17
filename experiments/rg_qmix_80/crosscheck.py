from physics80 import Physics
import numpy as np,json,sys,os,time
from pathlib import Path
cases={r['case_id']:r for r in json.load(open('ref/test_cases.json'))}
allrows=json.load(open('cross.json'))
cells=[Physics(i) for i in range(3)]
def calc(r):
 c=cases[r['c']]
 states=[p.start(x) for p,x in zip(cells,c['initial_soc'])]
 n=len(r['seq'])
 ok=r['seq'][-1][-1]>89.9999
 traj=[];err=np.zeros(3);energy=0.
 for j,(a,b,obs,dt) in enumerate(r['seq']+([([0]*3,[0]*3,None,90.)]*3 if ok else [])):
  if dt<89.9999:
   from control import Pack
   pack=Pack(c['plant_vectors'],c['initial_soc'],c['ambient_K'],90,model_options=dict(rtol=1e-7,atol=1e-9,sample_dt_s=1.,physical_interlock=True,physical_soc_max=.95))
   for rec in r['seq']:res=pack.step(rec[1])
   assert res['failure']
   d=np.stack([np.stack([v[k][1:] for k in ['soc','voltage_V','temperature_K']],axis=1) for v in res['stats']],axis=1)
   grid=np.asarray(res['stats'][0]['time_s'][1:])
  else:
   states=[p.solve(x.y.full().tobytes(),x.t,2.*u) for p,x,u in zip(cells,states,b)]
   d=np.stack([x.dense.T for x in states],axis=1)
   grid=np.arange(91)+90*j
  if obs is not None:
   e=np.abs(d[-1,:,:len(obs[0])]-np.array(obs)).max(axis=0)
   err[:len(e)]=np.maximum(e,err[:len(e)])
  energy+=np.trapz((d[:,:,1]*b).sum(1),grid)/3600
  traj.append((grid,d))
 t=np.concatenate([v[0] for v in traj[:n]])
 tr=np.concatenate([v[1] for v in traj]);z=tr[:len(t),:,0];sd=z.std(1)
 safe=bool(ok and np.all(tr.max((0,1))<=[.9500001,4.20001,309.00001]) and tr[:,:,0].min()>=-1e-7)
 h=tr[len(t):,:,0]
 hold=bool(ok and h.min()>=.8-1e-7 and h.std(1).max()<=.0200001)
 def first(x):return float(t[np.flatnonzero(x)[0]]) if x.any() else None
 bal=sd<=.0200000001; charged=z.min(1)>=.8
 bad=np.flatnonzero(~bal)
 u=np.array([x[1] for x in r['seq']]);a=np.array([x[0] for x in r['seq']])
 assert err[0]<1e-6 and max(err[1:])<1e-3,err
 return dict(m=r['m'],s=r['s'],c=r['c'],time=90*n if safe and hold else 5400,area=float(np.trapz(sd,t)),t80=first(charged),balance=first(bal),stable=float(t[bad[-1]+1]) if bal[-1] and len(bad) else (0. if bal[-1] else None),joint=first(bal&charged),success=100*int(safe and hold),safe=100*int(safe),hold=100*int(hold),vmax=float(tr[:,:,1].max()),tmax=float(tr[:,:,2].max()),zmax=float(tr[:,:,0].max()),min_end=float(z[-1].min()),sd_end=float(sd[-1]),energy=float(energy),ah=float(sum(sum(x[1])*x[3] for x in r['seq'])/3600),intervene=float((abs(a-u)>1e-8).any(1).mean()*100),maxreq=float((a==7.5).mean()*100),steps=n,err=err.tolist(),final=z[-1].tolist(),duration=float(t[-1]),losses=int(np.sum(bal[:-1]&~bal[1:])))
k=int(sys.argv[1])
import traceback
for r in sorted(allrows,key=lambda x:(int(x['c'][-3:]),x['m'])):
 if int(r['c'][-3:])%6!=k:continue
 f=Path('crossout')/f"{r['m']}_{r['s']}_{r['c']}.json"
 if f.exists():continue
 try:
  data=calc(r)
  f.write_text(json.dumps(data,allow_nan=False))
  print(f,flush=True)
 except Exception:traceback.print_exc()
print('DONE',k)
