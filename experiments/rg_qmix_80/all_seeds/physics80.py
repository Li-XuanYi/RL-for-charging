"""Exact discretized PyBaMM SPMe ODE; fork candidate trajectories without mutating the plant."""
import json
from pathlib import Path
from dataclasses import dataclass
from functools import lru_cache
import numpy as np
import casadi as ca
from control import _Cell, MESH
import os
CELLS=json.loads((Path(__file__).parent/'ref/e1_model_used.json').read_text())['parameter_vectors']
AMBIENT=298.15
GRID=np.linspace(0.,90.,91)
Q=.80
BETA=.02
LIMITS=np.array([.95,4.2,309.])
GUARD=LIMITS-np.array([0.,.03,1.])

def base(i,x):
    return _Cell(CELLS[i],float(x),AMBIENT,dict(physical_interlock=False,
        var_pts=MESH,rtol=1e-7,atol=1e-9,sample_dt_s=1.0))

@dataclass
class State:
    y: object
    obs: np.ndarray   # SOC, voltage, temperature, unscaled
    peak: np.ndarray
    t: float
    dense: object = None

class Physics:
    def __init__(self,i):
        self.i=i
        ref=base(i,.1)
        self.ref=ref
        self.model=m=ref.sim.built_model
        n=m.concatenated_rhs.size
        assert n==ref.sol.y.size1()
        y=ca.MX.sym('y',n); t=ca.MX.sym('t'); cur=ca.MX.sym('I')
        ode=m.casadi_rhs(0.,y,cur) # autonomous, fixed 298.15 K ambient
        self.integ=ca.integrator('int'+str(i),'cvodes',{'x':y,'p':cur,'ode':ode},0.,GRID[1:],
                                 dict(linear_solver='csparse',reltol=1e-7,abstol=1e-9))
        def export(name):
            return ref.functions[name](t,y,cur)
        cn=export('R-averaged negative particle concentration [mol.m-3]')
        cs=(ca.sum1(cn)/cn.numel()-ref.c0)/(ref.c1-ref.c0)
        vt=ca.vertcat(cs,export('Voltage [V]'),export('X-averaged cell temperature [K]'))
        import pybamm
        events=[e.expression.to_casadi(t=t,y=y,inputs={'Current function [A]':cur})
                for e in m.events if e.event_type==pybamm.EventType.TERMINATION]
        fn=ca.Function('observe',[t,y,cur],[ca.vertcat(vt,*events)]).expand()
        self.read=fn
        self.mapped=fn.map(91)
        self.y10=ref.sol.y[:,-1]
        self.y70=base(i,.70).sol.y[:,-1]
        self.calls=self.errors=0
        self.gain=self.advance(self.start(.10),1).obs[0]-.10

    @lru_cache(maxsize=256)
    def start(self,x):
        # In this SPMe, uniform equilibrium stoichiometries vary affinely with SOC.
        y=self.y10+((float(x)-.10)/.60)*(self.y70-self.y10)
        a=self.read(1.e-6,y,0.).full().ravel()
        assert abs(a[0]-x)<2.e-6 and np.all(a[3:]>0), (a,x)
        return State(y,a[:3],a[:3],1.e-6)

    def advance(self,s,k):
        return self.solve(s.y.full().tobytes(),s.t,int(k))

    @lru_cache(maxsize=4096)
    def solve(self,raw,time,k):
        s=State(ca.DM(np.frombuffer(raw,dtype=np.float64)),None,None,time)
        self.calls+=1
        current=-.5*float(k)
        try:
            v=self.integ(x0=s.y,p=current)['xf']
            points=self.mapped((s.t+GRID)[None,:],ca.horzcat(s.y,v),current).full()
            if not np.isfinite(points).all() or np.min(points[3:],initial=1.)<=0:
                return None
            return State(v[:,-1],points[:3,-1].copy(),points[:3].max(axis=1),s.t+90.,points[:3])
        except RuntimeError:
            self.errors+=1
            return None

class Slot:
    """Predictions are valid for exactly one cell and decision state."""
    def __init__(self,physical,state):
        self.cell=physical
        self.state=state
        self.mask=np.ones(16,dtype=bool)
        x,v,t=state.obs
        if x>=.95: self.mask[1:]=False
        if v>=4.2 or t>=309: self.mask[3:]=False
        self.cache={}
        # By conservation, current exactly fixes the terminal stoichiometry.
        self.cap=min(15,int(np.floor((.95+1.e-7-x)/physical.gain)))
        self._top=None

    @property
    def top(self):
        if self._top is None:
            self._top=self.project(self.cap)
        return self._top

    def check(self,k):
        if k not in self.cache:
            # Nominal and true cells have the same parameters/initial state and
            # executed inputs in this nominal-only run, so bias corrections vanish.
            instant=self.cell.read(self.state.t,self.state.y,-.5*k).full().ravel()
            cand=None if (instant[:3]>GUARD).any() else self.cell.advance(self.state,k)
            valid=cand is not None and (cand.peak<=GUARD).all()
            if valid:
                rest=self.cell.advance(cand,0)
                valid=rest is not None and (rest.peak<=GUARD).all()
            self.cache[k]=cand if valid else None
        return self.cache[k]

    def project(self,k):
        # Nonnegative current, no side reactions: volume-average anode SOC is
        # monotone in passed charge. Never assume a monotone safety mask.
        upper=min(int(k),self.cap if self._top is None else self._top)
        for j in range(upper,-1,-1):
            if self.mask[j] and self.check(j) is not None:
                return j
        return -1

    def best(self):
        return self.cache[self.top].obs[0]

def inputs(slots):
    obs=np.array([s.state.obs for s in slots])
    p=Q
    for s in sorted(slots,key=lambda s:s.state.obs[0]+s.cap*s.cell.gain):
        # A leading cell cannot lower p with any nonnegative feasible action.
        # Its feasibility is still checked before any command is applied.
        if s.state.obs[0]>p+1e-8:
            continue
        if s.top<0: raise RuntimeError('No feasible local action')
        p=min(p,s.best())
    z=np.column_stack((2*obs[:,0]-1,obs[:,1]-3.5,(obs[:,2]-308)/11,obs[:,0]-p))
    return z.astype(np.float32),np.stack([s.mask for s in slots]),p

def outcome(states):
    arr=np.stack([s.obs for s in states])
    d=np.stack([s.dense for s in states])
    reward=float(-.75-np.trapz(50*np.maximum(d[:,0].std(axis=0)-BETA,0.)
                 +20*np.maximum(d[:,1]-4.2,0.).sum(0)
                 +2*np.maximum(d[:,2]-309.,0.).sum(0),GRID)/90.)
    success=arr[:,0].min()>=Q and arr[:,0].std()<=BETA
    return reward,bool(success)

def hold(cells,states):
    for j in range(3):
        states=[c.advance(s,0) for c,s in zip(cells,states)]
        if any(s is None for s in states):
            raise RuntimeError('invalid zero-current hold')
        yield states

def selftest():
    import time
    for i in range(3):
        p=Physics(i); cell=base(i,.35)
        state=p.start(.35)
        err=np.max(np.abs(np.array(state.y)-np.array(cell.sol.y[:,-1])))
        print('initial',i,err,flush=True)
        assert err<1e-6
        trial=Slot(p,state)
        brute=[k for k in range(16) if trial.check(k) is not None]
        assert trial.top==max(brute,key=lambda k: trial.cache[k].obs[0])
        t0=time.perf_counter()
        for j in range(5): p.advance(state,j%16)
        print('ms per segment',1000*(time.perf_counter()-t0)/5)
        for k in [10,0,5,10,14,4,0]:
            refsol=cell.propose(.5*k,90.)
            dense=cell.trajectory(refsol)
            cell.sol=refsol.last_state
            refobs=np.stack([dense[n] for n in ['soc','voltage_V','temperature_K']])
            state=p.advance(state,k)
            np.testing.assert_allclose(state.dense,refobs,rtol=1.e-7,atol=2.e-6)
        print('validated 7 segments against PyBaMM',i,state.obs)
if __name__=='__main__': selftest()
