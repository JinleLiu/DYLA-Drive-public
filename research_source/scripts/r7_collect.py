"""On-policy bank collection; future objects are first touched after the planner output is fixed."""
import argparse,fcntl,hashlib,json,os,time,traceback
from dataclasses import astuple
from pathlib import Path
import numpy as np
from hydra.utils import instantiate
from nuplan.planning.simulation.simulation import Simulation
from nuplan.planning.simulation.simulation_setup import SimulationSetup
from tuplan_garage.planning.simulation.planner.pdm_planner.utils.pdm_array_representation import ego_states_to_state_array,ego_state_to_state_array
from tuplan_garage.planning.simulation.planner.pdm_planner.scoring.pdm_scorer import PDMScorer
from r6_official import setup_config,scenario_for,write
from r7_official import make_planner
from fourthplan.r7_candidate_sources import streams,quota_table
from fourthplan.r7_metric_bank import scores
from fourthplan.r7_reference_quality import LoggedFuture,reference

def select_quotas(raw,valid,specs,brake,qs):
    source=specs[:,0].astype(int);prefix=specs[:,1].astype(int)
    out=[]
    for batch in np.array_split(qs,max(1,len(qs)//120)):
        mask=np.tile(valid,(len(batch),1));mask[:,15:]&=prefix[15:]<batch[:,source[15:]]
        arr=np.where(mask[:,:,None],raw[None],0)
        values=np.where(mask,scores(arr),-np.inf)
        idx=values.argmax(1);out.extend(np.where(brake[idx],len(raw),idx))
    return np.asarray(out,dtype=int)
def compressed(path,**arrays):
    temp=Path(os.environ['TMPDIR'])/(path.name+'.npz');np.savez_compressed(temp,**arrays);os.replace(temp,path)
class Collector:
    def __init__(self,sc,row,method,split,cap=30):
        self.sc=sc;self.row=row;self.method=method;self.split=split;self.cap=cap;self.cache={}
        self.steps=(4,22,40,58,76) if split=='training' else (7,32,57,82)
    def __call__(self,pl,cur,x,pp,clear,astates,araw,orig,traj):
        k=cur.iteration.index
        if k not in self.steps:return
        root=Path('r7/banks')/self.split/(self.row['token']+'_'+str(k));root.mkdir(parents=True,exist_ok=True)
        if (root/'complete.json').exists():return
        ego,det=cur.history.current_state;gt=LoggedFuture(self.sc,k,ego,self.cache,pl._observation.collided_track_ids)
        fallback=pl._emergency_brake._generate_trajectory(ego)
        fstates=pl._simulator.simulate_proposals(ego_states_to_state_array(fallback.get_sampled_trajectory())[None],ego)
        ref=reference(pl,ego,np.concatenate([astates,fstates]),gt)
        qs=np.concatenate([quota_table(b) for b in (0,5,15,30,60) if b<=self.cap])
        base=np.full((15,8),-1.);base[:,2]=np.arange(15);base[:,3]=np.repeat([0,-1,1],5);base[:,4]=np.tile(np.arange(1,6)*.2,3);base[:,5:]=[1.5,1.,1.5]
        pair_error=[];label_error=[];ref_origin=astates[0,0,:2].copy()
        anchor=int(np.argmax(orig));brake0=ego.dynamic_car_state.speed<=5 and araw[anchor,6]*.1<=2
        for seed in (603,604,605):
            path=root/f'{seed}.npz'
            if path.exists():continue
            attempts=pl.prefix([self.cap]*3,pp,streams(self.row['log'],self.row['token'],seed))
            gen,accepted,states,raw,_=pl.extras(attempts,ego,clear)
            specs=np.row_stack((base,np.array([astuple(s)[:8] for s in attempts])))
            n=len(specs);ids=15+np.array(accepted,dtype=int);valid=np.zeros(n,dtype=bool);valid[:15]=True;valid[ids]=True
            cr=np.zeros((n,8));cr[:15]=araw;cr[ids]=raw
            refs=np.full((n+1,ref.shape[1]),np.nan);refs[:15]=ref[:15];refs[-1]=ref[-1]
            refs[ids]=reference(pl,ego,states,gt)
            brake=(ego.dynamic_car_state.speed<=5)&(cr[:,6]*.1<=2)
            winners=select_quotas(cr,valid,specs,brake,qs)
            anchor_id=n if brake0 else anchor;delta=refs[winners,0]-refs[anchor_id,0]
            assert np.isfinite(delta).all() and delta[0]==0
            if seed==603:
                take=np.r_[np.arange(15),ids[:min(8,len(ids))]]
                direct_inputs=np.concatenate((astates,states[:len(take)-15]))
                scorer=PDMScorer(pl._proposal_sampling)
                direct=scorer.score_proposals(direct_inputs,ego,pl._observation,pl._centerline,pl._route_lane_dict,pl._drivable_area_map,pl._map_api)
                pair_error.append(float(np.max(abs(direct-scores(cr[take])))))
                independent=reference(pl,ego,astates[[anchor]],gt)[0]
                label_error.append(float(np.max(abs(independent-ref[anchor]))))
                assert max(pair_error+label_error)<1e-8
            allstates=np.concatenate((astates,states,fstates));allstates[:,:,:2]-=ref_origin
            compressed(path,raw=cr,specs=specs,valid=valid,simulated=allstates.astype('f4'),global_ids=np.r_[np.flatnonzero(valid),n],
                origin=ref_origin,ref=refs,quota=qs.astype('i2'),winner=winners.astype('i2'),delta=delta,anchor=anchor_id,fallback_id=n,
                x=x,ego=ego_state_to_state_array(ego),parent=pp,brake=brake)
        counts=[len(frame) for frame in gt.frames];tokens=[set(frame) for frame in gt.frames]
        # Small time-indexed witnesses let reviewers check appearance, disappearance and changing heading/velocity.
        interesting=sorted(set.union(*tokens)-set.intersection(*tokens))[:3]+sorted(tokens[0])[:3]
        witnesses={t:[[j,a.box.center.x,a.box.center.y,a.box.center.heading,a.box.length,a.box.width,a.velocity.x,a.velocity.y] for j,frame in enumerate(gt.frames) if (a:=frame.get(t)) is not None] for t in interesting}
        causal=dict(history=[ego_state_to_state_array(e).tolist() for e in cur.history.ego_states],
            tracks=[[o.track_token,o.tracked_object_type.name,o.center.x,o.center.y,o.center.heading,o.box.length,o.box.width,o.velocity.x,o.velocity.y] for o in det.tracked_objects.tracked_objects],
            lights=[[int(t.lane_connector_id),t.status.name] for t in cur.traffic_light_data],route_ids=list(pl._route_roadblock_dict),parents=pp,clear=clear)
        write(root/'causal.json',causal)
        write(root/'complete.json',dict(**self.row,iteration=k,collector=self.method,ego_time=ego.time_us,logged_window=[gt.times[0],gt.times[-1]],
            q_window=[gt.times[0],gt.times[40]],actor_counts=counts,actor_witnesses=witnesses,actor_input_clocks=gt.observed_times,
            x=x.tolist(),selector_max_error=pair_error,qref_pool_max_error=label_error,selected_trajectory_first=[e.rear_axle.serialize() for e in traj.get_sampled_trajectory()[:3]]))
def collect_episode(row,idx,split,cap):
    mode='Anchor-0' if idx%2==0 else 'Uniform-30'
    root=Path('r7/collectors')/split/row['token'];root.mkdir(parents=True,exist_ok=True)
    if (root/'done.json').exists():return
    cfg=setup_config(root);sc=scenario_for(row,cfg)
    import r7_official
    r7_official.COLLECT=''
    pl,_=make_planner(mode,cfg,sc,row);observer=Collector(sc,row,mode,split,cap)
    pl.observer=observer
    setup=SimulationSetup(instantiate(cfg.simulation_time_controller,scenario=sc),instantiate(cfg.observation,scenario=sc),instantiate(cfg.ego_controller,scenario=sc),sc)
    sim=Simulation(setup,simulation_history_buffer_duration=cfg.simulation_history_buffer_duration)
    pl.initialize(sim.initialize())
    for i in range(max(observer.steps)+1):
        inp=sim.get_planner_input();assert i==inp.iteration.index
        traj=pl.compute_trajectory(inp);sim.propagate(traj)
    write(root/'done.json',dict(token=row['token'],steps=observer.steps,method=mode,completed=len(observer.steps),iterations=i+1,official_episode=False,
        rollout_budget=dict(anchors=sum(t['anchors'] for t in pl.ledger),attempted_extras=sum(t['attempted_extras'] for t in pl.ledger),
            simulated=sum(t['simulated'] for t in pl.ledger),unique=sum(t['unique'] for t in pl.ledger),native_brake=sum(t['emergency'] for t in pl.ledger))))
def main():
    ap=argparse.ArgumentParser();ap.add_argument('split',choices=['training','validation','curve']);ap.add_argument('--start',type=int,default=0);ap.add_argument('--end',type=int,default=128);ap.add_argument('--shard',type=int,default=0);ap.add_argument('--parts',type=int,default=1);args=ap.parse_args()
    panel='training' if args.split=='training' else 'development'
    rows=json.loads(Path(f'r7/manifests/{panel}.json').read_text());failed=0
    for i in range(args.start,min(len(rows),args.end)):
        if (i-args.start)%args.parts!=args.shard:continue
        try:collect_episode(rows[i],i,args.split,60 if args.split=='curve' else 30)
        except Exception as e:
            root=Path('r7/collectors')/args.split/rows[i]['token'];root.mkdir(parents=True,exist_ok=True)
            write(root/f'error_{time.time_ns()}.json',dict(error=repr(e),trace=traceback.format_exc()));traceback.print_exc();failed+=1
            if failed>=2:raise
        import gc;gc.enable();gc.collect()
if __name__=='__main__':main()
