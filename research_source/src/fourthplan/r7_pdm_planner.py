"""Two-stage PDM using native generation, LQR simulation, metrics, braking and continuation."""
from time import perf_counter
from collections import OrderedDict
import hashlib
import numpy as np
import shapely
from shapely.geometry import Point
from tuplan_garage.planning.simulation.planner.pdm_planner.pdm_closed_planner import PDMClosedPlanner
from tuplan_garage.planning.simulation.planner.pdm_planner.proposal.pdm_generator import PDMGenerator
from tuplan_garage.planning.simulation.planner.pdm_planner.utils.pdm_geometry_utils import parallel_discrete_path
from tuplan_garage.planning.simulation.planner.pdm_planner.utils.pdm_path import PDMPath
from .r7_candidate_sources import spec,streams,apportion,stream_seed,ANCHOR_OFFSETS
from .r7_metric_bank import capture,parents,scores,BrakeTimes
from .r7_proposal_manager import ExplicitProposalManager
from .r7_semantic_demand import facts

class SearchPlanner(PDMClosedPlanner):
    def __init__(self,mode,budget,seed,log,token,**kwargs):
        super().__init__(**kwargs)
        self.mode=mode;self.budget=budget;self.seed=seed;self.log=log;self.token=token
        self.points=streams(log,token,seed);self.paths=OrderedDict();self.observer=None;self.ledger=[]
        self.model=None
        if mode in ('DYLA','NoLanguage','LanguagePrior','NoFeedback','Absolute','Shuffled','First','Base','Pair'):
            from .r7_gain_model import Policy
            self.model=Policy.load(mode,seed)
    def _path(self,offset):
        if offset in ANCHOR_OFFSETS:return self._proposal_manager[5*ANCHOR_OFFSETS.index(offset)].path
        if offset not in self.paths:
            if len(self.paths)>=256:self.paths.popitem(last=False)
            self.paths[offset]=PDMPath(parallel_discrete_path(self._centerline.discrete_path,offset))
        return self.paths[offset]
    def route_bounds(self,ego):
        # Swept lateral cross-sections of the routed lane polygons, sampled on the common centerline.
        start=self._centerline.project(Point(ego.rear_axle.x,ego.rear_axle.y))
        dist=np.linspace(start,min(start+max(10.,4*ego.dynamic_car_state.speed+10),self._centerline.length),12)
        path=self._centerline.interpolate(dist,as_array=True)
        normal=np.array([-np.sin(path[:,2]),np.cos(path[:,2])]).T
        offsets=np.arange(-3.,3.01,.25)
        xy=path[:,:2,None]+normal[:,:,None]*offsets
        area=self._drivable_area_map
        ids=[i for i,t in enumerate(area.tokens) if t in self._route_lane_dict]
        allowed=np.zeros(xy.shape[::2],dtype=bool)
        for i in ids:
            allowed|=shapely.contains_xy(area._geometries[i],xy[:,0],xy[:,1])
        ok=allowed.all(0);mid=np.flatnonzero(offsets==0)[0]
        if not ok[mid]:return (0.,0.)
        left=right=mid
        while left>0 and ok[left-1]:left-=1
        while right+1<len(ok) and ok[right+1]:right+=1
        half=ego.car_footprint.vehicle_parameters.width/2
        return max(0.,float(offsets[right]-half)),max(0.,float(-offsets[left]-half))
    def _simulate(self,gen,mgr,ego):
        tick=perf_counter();plans=gen.generate_proposals(ego,self._observation,mgr)
        generated=perf_counter();states=self._simulator.simulate_proposals(plans,ego);simulated=perf_counter()
        score=self._scorer.score_proposals(states,ego,self._observation,self._centerline,self._route_lane_dict,self._drivable_area_map,self._map_api)
        raw=capture(self._scorer)
        return states,raw,score,np.array([generated-tick,simulated-generated,perf_counter()-simulated])
    def extras(self,attempts,ego,clearance):
        accepted=[i for i,s in enumerate(attempts) if s.source!=2 or -clearance[1]<=s.offset<=clearance[0]]
        if not accepted:return None,accepted,None,None,np.zeros(3)
        specs=[attempts[i] for i in accepted]
        upper=float(self._proposal_manager.max_target_velocity)
        mgr=ExplicitProposalManager(specs,[self._path(s.offset) for s in specs],upper,upper)
        gen=PDMGenerator(self._trajectory_sampling,self._proposal_sampling)
        states,raw,_,timing=self._simulate(gen,mgr,ego)
        return gen,accepted,states,raw,timing
    def prefix(self,q,pp,points):
        return [spec(g,i,pp[i%len(pp)],points[g][i]) for g,n in enumerate(q) for i in range(n)]
    def _get_closed_loop_trajectory(self,cur):
        tick=perf_counter();ego,obs=cur.history.current_state
        self._observation.update(ego,obs,cur.traffic_light_data,self._route_lane_dict)
        self._update_proposal_manager(ego)
        astates,araw,orig,timing=self._simulate(self._generator,self._proposal_manager,ego)
        assert np.allclose(orig,scores(araw),atol=1e-12)
        pp=parents(araw,orig);anchor=int(np.argmax(orig));clear=self.route_bounds(ego)
        x=facts(self,cur,araw,anchor,astates,clear)
        tmodel=perf_counter()
        if self.model is not None:q=self.model.choose(x,self.budget)
        elif self.mode=='Feedback':
            q=apportion([.15+max(0.,1-x[-6]/max(2.,4*x[3]))+(1-araw[anchor,5]),.15+1-araw[anchor,4]+(x[4]<18),.15+1-araw[:,1:3].prod(1).mean()],self.budget)
        else:q=apportion([1,1,1],self.budget)
        model_time=perf_counter()-tmodel
        generators=[self._generator];parts=[araw];positions=[astates];indices=[(0,i) for i in range(15)]
        chosen_specs=[];attempts=[];valid_attempt_ids=[];round_counts=[];round_scores=[];cem_elites=[];cumtimes=timing.copy();quota=np.zeros(3,dtype=int)
        if self.mode=='CEM' and self.budget:
            rng=np.random.default_rng(stream_seed(self.log,self.token,'cem',self.seed))
            n=self.budget//2;groups=rng.integers(0,3,n);units=rng.random((n,4))
            batches=[(groups,units),None]
        else:batches=[None] if self.budget else []
        for stage,batch in enumerate(batches):
            if self.mode=='CEM':
                if batch is None:
                    n=self.budget-len(groups)
                    elite=np.argsort(-round_scores[-1],kind='stable')[:max(1,len(groups)//4)]
                    cem_elites=elite.tolist()
                    prob=(np.bincount(groups[elite],minlength=3)+.5)/(len(elite)+1.5)
                    fam=rng.choice(3,n,p=prob);uu=[]
                    for g in fam:
                        e=units[elite[groups[elite]==g]]
                        uu.append(np.clip(rng.normal(e.mean(0),np.maximum(.1,e.std(0))),0,1) if len(e) else rng.random(4))
                    batch=(fam,np.array(uu))
                count=quota.copy();ss=[]
                for g,u in zip(*batch):
                    ss.append(spec(int(g),int(count[g]),pp[count[g]%len(pp)],u));count[g]+=1
            else:ss=self.prefix(q,pp,self.points)
            quota+=np.bincount([s.source for s in ss],minlength=3);attempts.extend(ss);round_counts.append(len(ss))
            gen,valid,states,raw,t=self.extras(ss,ego,clear);cumtimes+=t
            valid_attempt_ids.extend(len(attempts)-len(ss)+int(j) for j in valid)
            if gen is not None:
                idx=len(generators);generators.append(gen);parts.append(raw);positions.append(states)
                indices.extend((idx,i) for i in range(len(valid)));chosen_specs.extend(ss[i] for i in valid)
            if self.mode=='CEM' and stage==0:
                elite_scores=np.full(len(ss),-1.)
                if valid:elite_scores[valid]=scores(np.concatenate(parts))[-len(valid):]
                round_scores.append(elite_scores)
        raw=np.concatenate(parts);pool=scores(raw);winner=int(np.argmax(pool))
        traj=self._emergency_brake.brake_if_emergency(ego,pool,BrakeTimes(raw,self._proposal_sampling.interval_length))
        fallback=traj is not None
        if not fallback:
            group,local=indices[winner];traj=generators[group].generate_trajectory(local)
        unique=len({hashlib.blake2b(s[:,:3].tobytes(),digest_size=12).digest() for part in positions for s in part})
        winner_spec=chosen_specs[winner-15] if winner>=15 and not fallback else None
        self.ledger.append(dict(telemetry=2,valid_attempt_ids=valid_attempt_ids,selected_attempt=(None if winner_spec is None else valid_attempt_ids[winner-15]),
            selected_spec=None if winner_spec is None else vars(winner_spec),cem_first_elite_ids=cem_elites,brake_extra_generated=int(fallback),
            anchors=15,attempted_extras=len(attempts),valid_extras=len(chosen_specs),simulated=len(raw),unique=unique,
            quota=quota.tolist(),round_attempts=round_counts,selected=-1 if fallback else winner,anchor=anchor,selected_source=chosen_specs[winner-15].source if winner>=15 and not fallback else -1,
            emergency=int(fallback),parent=pp,generate_simulate_score_s=cumtimes.tolist(),model_s=model_time,stage_wall_s=perf_counter()-tick))
        if self.observer is not None:
            self.observer(self,cur,x,pp,clear,astates,araw,orig,traj)
        return traj
