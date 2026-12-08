"""One separate executable slot on top of the unchanged, first-priority Old13 anchor."""
from types import SimpleNamespace
from pathlib import Path
import json,numpy as np
from common import arrays,InterpolatedTrajectory
from observer import grid4
from fourthplan.r8_option_policy import PDMSimulator,PDMScorer
from fourthplan.r8_context import build_context
from fourthplan.r8_quality import evaluate_executable
from fourthplan.r7_metric_bank import capture,scores
from geometry16 import Zone
from shared import digest
CONFIG=json.loads(Path('r16/registration/method.json').read_text())
def normalize(f):
    return (np.clip(.75+f[9]/4,0,1)+np.clip(.72+f[10]/2.5,0,1))/2
def effects(a,b):
    return float(np.linalg.norm(a[1:11,:2]-b[1:11,:2],axis=1).max()),float(np.linalg.norm(a[1:11,3:5]-b[1:11,3:5],axis=1).max())
def same(a,b):
    return bool(np.max(np.linalg.norm(a[:,:2]-b[:,:2],axis=1))<=1e-6 and np.max(np.abs(np.arctan2(np.sin(a[:,2]-b[:,2]),np.cos(a[:,2]-b[:,2]))))<=1e-8 and np.max(np.linalg.norm(a[:,3:5]-b[:,3:5],axis=1))<=1e-6 and np.max(abs(a[:,5:]-b[:,5:]))<=1e-8)
def match(options,last):
    old=last['array'][1:41];matches=[]
    for z in options:
        fam=z['family'];prev=last['family']
        if fam[0]!=prev[0] or fam[2]!=prev[2]:continue
        a=z['array'][:40]
        rm=float(np.sqrt(np.mean(np.sum((old[:,:2]-a[:,:2])**2,axis=1))))
        v=float(np.sqrt(np.mean(np.sum((old[:,3:5]-a[:,3:5])**2,axis=1))))
        if rm<=CONFIG['family']['max_rms_m'] and v<=CONFIG['family']['max_speed_rms']:matches.append((rm,v,z['index'],z))
    matches.sort(key=lambda u:u[:3])
    table=[dict(rms_m=u[0],rms_speed=u[1],idx=u[2]) for u in matches]
    if not matches or len(matches)>1 and matches[1][0]-matches[0][0]<=CONFIG['family']['tie_m']:return None,table
    return matches[0][3],table
class Policy:
    def __init__(self,arm,target,inc,shadow):
        self.arm=arm;self.target=target;self.inc=inc;self.shadow=shadow;self.started=None;self.active=False;self.ended=None
        self.last=None;self.ticks=[];self.reason=None;self.used_previews=0
        self.sim=PDMSimulator(inc._proposal_sampling);self.scorer=PDMScorer(inc._proposal_sampling);self.simulated=None
        native=self.sim.simulate_proposals
        def keep(*args):
            self.simulated=native(*args);return self.simulated
        self.sim.simulate_proposals=keep
    def before(self,k):
        if self.active and k-self.started>=CONFIG['low_ticks']:
            self.active=False;self.ended=k;self.reason='expired'
            self.inc.rpc.end();self.inc.warm=None;self.inc.until=-1
    def summary(self):return dict(start=self.started,end=self.ended,ticks=self.ticks,reason=self.reason,additional_lqr=self.used_previews)
    def step(self,inp,k,high,old,pair,mode,old_event,snap,evidence):
        active_before=self.active
        due=self.target is None or k==self.target
        if not self.active and (not (due and high) or self.started is not None):
            return old,mode,dict(reason='target_not_high',executed=False) if self.target==k and not high else None
        rec=dict(executed=False,old_mode=mode,nom_native=None,nom_rel=None,admissible=None,active_before=active_before)
        def reject(why):
            rec['reason']=why
            if self.active:
                self.active=False;self.ended=k;self.reason=why
                # Old13 already advanced once on this exact input. Preserve its real fallback.
                if not (self.shadow.started is not None and self.shadow.ended is None):
                    self.inc.rpc.end();self.inc.warm=None;self.inc.until=-1
            return old,mode,rec
        if self.shadow.started is not None and self.shadow.ended is None:return reject('anchor_priority')
        if snap is None:return reject('native_empty')
        if not snap['options']:return reject('no_unique_native_alternate')
        clock=int(pair[0][0]);assert int(snap['clock'])==clock
        if self.shadow.cap is not None:
            scene,geo,original_pool,native,identity=self.shadow.cap
        else:
            scene=build_context(inp,self.inc._route_lane_dict,None)
            try:geo,identity=self.inc._geometry(scene)
            except ValueError:return reject('route_unknown')
            native=None;original_pool={}
        if geo is None:return reject('route_unknown')
        zone=Zone(scene,geo,pair[1])
        if not zone.reliable:return reject('route_unreliable')
        valid=[]
        for z in snap['options']:
            zgrid=grid4(z['stamps'],z['array'],clock)
            if zgrid is None:continue
            if same(z['array'],pair[1]) or any(same(z['array'],arr) for arr in original_pool.values() if arr.shape==z['array'].shape):continue
            valid.append(z)
        if not valid:return reject('duplicates_of_actual_or_five_slots')
        rows=[zone.features(z['array'],z['index'],z['rank']) for z in valid]
        if self.target is not None or k==0 or self.active:
            prefix=f'k{k}_'
            evidence[prefix+'route_xy']=geo.xy
            evidence[prefix+'route_s']=geo.s
            evidence[prefix+'cells']=zone.cells
            evidence[prefix+'poses']=zone.poses
            evidence[prefix+'zone_indices']=zone.zone
            evidence[prefix+'vehicle']=np.array([zone.car.length,zone.car.width,zone.car.rear_axle_to_center])
            evidence[prefix+'geometry_scale']=np.array([zone.scale,geo.stop,geo.limits[0],geo.v0])
            evidence[prefix+'actor_input']=np.array([[*o['pos'],*o['vel'],o['heading'],o['length'],o['width']] for o in scene.actors]).reshape(-1,7)
            rec['actor_ids']=[str(o['id']) for o in scene.actors]
            rec['signal_polygons']=[(str(token),p.wkt) for token,p in scene.red]
        best=next(z for z in valid if z['index']==int(max(rows,key=lambda a:(a['urel'],-a['native_rank']))['lineage']))
        rec.update(nom_native=valid[0]['index'],nom_rel=best['index'],cheap=rows,original_pool=list(original_pool),route_signature=identity)
        if self.active:
            z,table=match(valid,self.last);rec['match']=table
            if z is None:return reject('family_lost_or_ambiguous')
        else:z=valid[0] if self.arm in ('ForcedNative','NativeAlt') else best
        rec['selected_index']=z['index'];rec['family']=z['family']
        grid=grid4(*pair,clock);other=grid4(z['stamps'],z['array'],clock)
        if grid is None or other is None:return reject('clock_outside_preview')
        helper=SimpleNamespace(recipe=self.inc.recipe,preview_sim=self.sim,preview_score=self.scorer,_observation=self.inc._observation,
             _centerline=self.inc._centerline,_route_lane_dict=self.inc._route_lane_dict,_drivable_area_map=self.inc._drivable_area_map,_map_api=self.inc._map_api)
        f,_=evaluate_executable(helper,scene,geo,{0:grid,5:other},native,identity);self.used_previews+=2
        measured=[zone.features(s,lab,rank,all(x>0 for x in f[m][:3]),f[m][7],normalize(f[m])) for m,s,lab,rank in zip((0,5),self.simulated,('anchor',z['index']),(0,z['rank']))]
        a,b=measured;rec.update(preview=measured,hard=[f[m][:3] for m in (0,5)],admissible=b['gate_pass'], pair_pdm=[f[m][6] for m in (0,5)],first_second_m_mps=effects(pair[1],z['array']))
        if original_pool:
            raw=capture(self.inc.preview_score);alt_raw=capture(self.scorer)[1]
            if len(raw)==len(original_pool):
                rec['original_pdm']=scores(raw).tolist();rec['expanded_pdm']=scores(np.vstack([raw,alt_raw])).tolist()
        for name,array in (('old',grid),('extra',other),('old_lqr',self.simulated[0]),('extra_lqr',self.simulated[1])):evidence[f'k{k}_{name}_4s']=array
        if not b['gate_pass']:return reject('hard_admission')
        if not self.active and self.arm not in ('ForcedNative','ForcedRel'):
            key='urel' if self.arm=='R16-Rel' else 'u0'
            if a['gate_pass'] and b[key]<=a[key]+CONFIG['epsilon']:return reject('no_strict_gain')
        output=InterpolatedTrajectory(z['states']);t,x=arrays(output)
        assert np.array_equal(t,z['stamps']) and np.array_equal(x,z['array'])
        if not self.active:self.started=k;self.active=True
        self.last=z;self.ticks.append(k);self.inc.previous=(clock,np.copy(x));self.inc.warm=None
        rec.update(executed=True,reason='continue' if active_before else 'begin',executed_hash=digest(t,x))
        return output,5,rec

