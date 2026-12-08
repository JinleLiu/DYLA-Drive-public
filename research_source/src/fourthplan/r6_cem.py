"""Budget-matched CEM mechanism with two real batches of six scored rollouts."""
import ast,hashlib,json,time
from functools import lru_cache
from pathlib import Path
from typing import Callable,Optional,Sequence,Tuple
import numpy as np
import torch
from .r6_planner import DylaPlanner,trajectory
from .r6_candidates import paths,separation,choose

@lru_cache(maxsize=1)
def optimizer():
    path=Path('r6/external/mbrl_cem/trajectory_opt.py');digest=hashlib.sha256(path.read_bytes()).hexdigest()
    lock=json.loads(Path('r6/provenance/mbrl_source.json').read_text())
    assert digest==lock['files']['mbrl/planning/trajectory_opt.py']['sha256']
    src=path.read_text();tree=ast.parse(src);node=next(x for x in tree.body if isinstance(x,ast.ClassDef) and x.name=='CEMOptimizer')
    env=dict(Optimizer=object,torch=torch,np=np,Sequence=Sequence,Optional=Optional,Callable=Callable,Tuple=Tuple)
    exec(compile(ast.Module([node],[]),str(path),'exec'),env)
    return env['CEMOptimizer'](2,1/3,6,[[-1.]*4],[[1.]*4],.2,'cpu',return_mean_elites=False,clipped_normal=True)

def explicit(st,params,src):
    pose,s,v,a=paths(st,params,src);lim=st['x'][6];red=st['x'][8]
    pred=separation(st,pose,st['predicted']);gap=pred.min(1)
    prog=np.clip(s[:,40]/max(5.,min(lim*4,st['x'][12])),0,1)
    comfort=np.exp(-.14*np.mean(abs(a[:,1:41]),axis=1)-.045*np.mean(abs(np.diff(a[:,:41])/.1),axis=1))
    violates=(s[:,40]>red+1)&(red<130)
    plan=.50*prog+.33*np.exp(-np.maximum(.8-gap,0)*1.7)+.17*comfort-.7*violates
    adm=(pred[:,:4].min(1)>-.05)&(~violates)&(st['along']+s[:,40]<st['path'][-1,0]+1.)
    keys=[hashlib.sha256(np.round(p,5).astype('<f8').tobytes()).hexdigest()[:20] for p in pose]
    return dict(pose=pose,s=s,v=v,a=a,plan=plan,adm=adm,keys=keys,source=src)

class CEMPlanner(DylaPlanner):
    def __init__(self):super().__init__('Uniform');self.method='CEM'
    def compute_planner_trajectory(self,current_input):
        start=time.perf_counter();st=self.state(current_input);t1=time.perf_counter()
        rng=(int(st['clock'])+603)%(2**31-1);torch.manual_seed(rng)
        lo=np.array([[.72,.9,.55],[.25,.6,.9],[0,1.1,.45]])
        hi=np.array([[1.12,2.1,1.2],[.72,1.5,2.1],[0,3.6,.95]])
        trials=[];seen=set();count=np.zeros(3,int)
        def score(pop):
            unit=(pop[:,0,:].numpy()+1)/2;src=np.minimum(2,(unit[:,0]*3).astype(int))
            pars=lo[src]+unit[:,1:]*(hi[src]-lo[src]);d=explicit(st,pars,src)
            eligible=d['adm'].copy()
            for i,key in enumerate(d['keys']):
                if eligible[i]:eligible[i]=key not in seen;seen.add(key)
            count[:]+=np.bincount(src,minlength=3);d['unique_adm']=eligible
            trials.append(d)
            return torch.tensor(np.where(eligible,d['plan'],-1000.),dtype=torch.float32)
        optimizer().optimize(score,x0=torch.zeros(1,4));t2=time.perf_counter();assert len(trials)==2 and count.sum()==12
        ids=[(j,i) for j,d in enumerate(trials) for i in np.flatnonzero(d['unique_adm'])]
        if ids:
            j,i=max(ids,key=lambda ji:trials[ji[0]]['plan'][ji[1]]);d=trials[j]
            pose,v,a=d['pose'][i],d['v'][i],d['a'][i];source=int(d['source'][i])
            identity=d['keys'][i];score_out=float(d['plan'][i]);fallback_margin=None
        else:
            p,s,vv,aa=paths(st,np.array([[0.,4.,.45]]),np.array([2]));pose,v,a=p[0],vv[0],aa[0]
            fallback_margin=float(separation(st,p,st['predicted']).min());identity=None;source=-1;score_out=None
        t3=time.perf_counter();tr=trajectory(current_input.history.current_state[0],pose,v,a)
        self.ledger.append(dict(clock=st['clock'],quota=count.tolist(),generated=12,round_sizes=[6,6],
            unique=len({key for d in trials for key in d['keys']}),eligible=len(ids),fallback=int(not ids),fallback_margin=fallback_margin,
            selected_source=source,selected_id=identity,q_plan=score_out,times_s=[t1-start,0,t2-t1,t3-t2,time.perf_counter()-t3]))
        self._iteration+=1
        return tr
