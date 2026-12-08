import sys,time,gzip,hashlib,json,os
from pathlib import Path
sys.path.insert(0,str(Path.cwd()/'scripts'))
import numpy as np
from r5_io import read,save,sha
from r8_engine import create,seed,dynamics,finish
from r8_official import packed
from fourthplan.r8_pluto import PlutoOption
from fourthplan.r8_option_policy import as_array,trajectory
from nuplan.planning.simulation.trajectory.interpolated_trajectory import InterpolatedTrajectory
from omegaconf import OmegaConf

ROOT=Path('r11ab')
RECIPE='r8/configs/v3_five_calibrated.json'
def setup(row,pr,out,name):
    seed()
    cfg,sc,sim,pl=create(row,pr,out,name,read(RECIPE))
    keys=('ego_controller','observation','simulation_metric','metric_aggregator','simulation_time_controller','scenario_builder')
    save(out/'config.json',{k:OmegaConf.to_container(cfg[k],resolve=True) for k in keys})
    return cfg,sc,sim,pl
def digest(obj):return hashlib.sha256(json.dumps(obj,sort_keys=True,separators=(',',':'),default=lambda x:x.item()).encode()).hexdigest()
def input_record(inp,cache):
    from tuplan_garage.planning.simulation.planner.pdm_planner.utils.pdm_array_representation import ego_states_to_state_array
    ego=inp.history.ego_states;obs=inp.history.observations;latest=[]
    frames=[]
    for e,ds in zip(ego,obs):
        ts=int(e.time_us)
        if ts not in cache:
            things=[]
            for o in ds.tracked_objects.tracked_objects:
                vel=getattr(o,'velocity',None)
                things.append((str(o.track_token),str(o.tracked_object_type.name),*o.center.serialize(),float(o.box.width),float(o.box.length),float(o.box.height),float(vel.x) if vel else None,float(vel.y) if vel else None))
            cache[ts]=(digest(things),len(things))
        frames.append((ts,*cache[ts]))
    light=[(str(l.status.name),str(l.lane_connector_id),int(l.timestamp)) for l in inp.traffic_light_data]
    arr=ego_states_to_state_array(ego)
    d=dict(clock=int(ego[-1].time_us),iteration=int(inp.iteration.index),ego_history_hash=hashlib.sha256(arr.tobytes()).hexdigest(),object_history_hash=digest(frames),lights=light,
           ego=arr[-1].tolist(),history_frames=len(frames),visible_objects=frames[-1][2])
    d['hash']=digest(d);return d
def arrays(traj):
    states=traj.get_sampled_trajectory()
    return np.array([s.time_us for s in states],dtype=np.int64),as_array(traj)
def error(a,b):
    ta,aa=a;tb,bb=b
    if ta.shape!=tb.shape or aa.shape!=bb.shape:return dict(shape_equal=False)
    delta=aa-bb
    return dict(shape_equal=True,pos_m=float(np.linalg.norm(delta[:,:2],axis=1).max()),heading_rad=float(np.abs(np.arctan2(np.sin(delta[:,2]),np.cos(delta[:,2]))).max()),
                speed_mps=float(np.linalg.norm(delta[:,3:5],axis=1).max()),time_us=int(np.max(abs(ta-tb))),all_state_max=float(np.max(abs(delta))))
def acceptable(d,t):
    return d['shape_equal'] and all(d[k]<=t[k] for k in ('pos_m','heading_rad','speed_mps','time_us'))
class RPC(PlutoOption):
    def __init__(self,row,initialization):
        super().__init__(row,initialization);self.calls=[];self.packet=None;self.need_exact=False
    def compute(self,inp,exact=False,role='requested'):
        ts=time.perf_counter()
        rep=self.request('detail',self.session,inp,exact)
        self.calls.append(dict(tick=int(inp.iteration.index),role=role,elapsed=time.perf_counter()-ts,kind=rep['kind'],forwards=rep['forwards'],brake=rep['brake'],device_seconds=rep['device_seconds']))
        self.packet=rep
        return rep
    def trajectory(self,inp):
        rep=self.compute(inp,self.need_exact)
        if rep['kind']!='ok':raise ValueError('native PLUTO empty candidate set')
        return rep['stamps'],rep['array']
class Persistent(RPC):
    """Shadow consumes each actual input exactly once. Production high resets do not reset its manager."""
    def begin(self):
        if self.session is None:super().begin()
    def end(self):pass
    def close(self):
        PlutoOption.end(self)
        if self.connection:self.connection.close();self.connection=None
    def update(self,inp,role):
        self.begin()
        if not self.calls or self.calls[-1]['tick']!=inp.iteration.index:self.compute(inp,self.need_exact,role)
    def trajectory(self,inp):
        self.update(inp,'requested')
        self.calls[-1]['role']='production_preview_or_execution'
        if self.packet['kind']!='ok':raise ValueError('native PLUTO empty candidate set')
        return self.packet['stamps'],self.packet['array']
def native_forwards(pl):
    model=pl._planner
    counter=[];original=model.forward
    def count(*a,**kw):
        counter.append(1);return original(*a,**kw)
    model.forward=count
    return counter
def score(cfg,sc,sim,name,out):
    d=finish(cfg,sc,sim,name,out,True)
    raw,=(out/'metrics').glob('*.pickle.temp')
    return dict(status='completed',points=100*d['score'],components=d['components'],raw=str(raw),raw_sha256=sha(raw),
                aggregate=str(out/'official.parquet'),aggregate_sha256=sha(out/'official.parquet'),steps=len(sim.history.data))
def dump_trace(out,events,**arr):
    packed(out/'trace.json.gz',events)
    if arr:np.savez_compressed(out/'motions.npz',**arr)
def location(phase,row,pr,arm):
    base=Path(os.environ.get('R11AB_REPLAY_FOLDER',str(ROOT/'runs')))
    from layout import folder
    p=base/folder(phase)/pr/row['token']/arm;p.mkdir(parents=True,exist_ok=True);return p
