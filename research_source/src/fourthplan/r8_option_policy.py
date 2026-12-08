"""One committed native state update per simulation tick. Only high decisions preview all options."""
import hashlib
from time import perf_counter
import numpy as np
from nuplan.common.actor_state.state_representation import TimePoint
from nuplan.planning.simulation.trajectory.interpolated_trajectory import InterpolatedTrajectory
from tuplan_garage.planning.simulation.planner.pdm_planner.pdm_closed_planner import PDMClosedPlanner
from tuplan_garage.planning.simulation.planner.pdm_planner.simulation.pdm_simulator import PDMSimulator
from tuplan_garage.planning.simulation.planner.pdm_planner.scoring.pdm_scorer import PDMScorer
from tuplan_garage.planning.simulation.planner.pdm_planner.utils.pdm_array_representation import ego_states_to_state_array,state_array_to_ego_states
from .r7_metric_bank import capture,scores,parents
from .r8_context import build_context,Geometry,RouteSpeeds,MODES,TIME
from .r8_refiner import refine,new_program
from .r8_quality import evaluate_executable,fixed_score,selectable_modes
from .r8_pluto import PlutoOption

def as_array(traj):
    return ego_states_to_state_array(traj.get_sampled_trajectory())

def trajectory(arr,ego):
    times=[TimePoint(ego.time_us+k*100000) for k in range(81)]
    return InterpolatedTrajectory(state_array_to_ego_states(arr,times,ego.car_footprint.vehicle_parameters))

class OptionPlanner(PDMClosedPlanner):
    def configure(self,row,method,recipe,model=None):
        self.row=row;self.method=method;self.recipe=recipe;self.model=model
        self.enforce_gates=recipe.get('admit_replayed_constraints',recipe['version']>=3)
        self.force=None;self.continuation=method
        self.previous=None;self.active=0;self.until=-1;self.start=-1;self.parent=None;self.warm=None
        self.events=[];self.ticklog=[];self.last_lights=None;self.speedmap=None
        self.preview_sim=PDMSimulator(self._proposal_sampling);self.preview_score=PDMScorer(self._proposal_sampling)
    def initialize(self,initialization):
        super().initialize(initialization);self.rpc=PlutoOption(self.row,initialization)
        self.solver_by_mode={}
    def close(self):self.rpc.close()
    def native_ready(self,ego):
        proposals=self._generator.generate_proposals(ego,self._observation,self._proposal_manager)
        simulated=self._simulator.simulate_proposals(proposals,ego)
        value=self._scorer.score_proposals(simulated,ego,self._observation,self._centerline,self._route_lane_dict,self._drivable_area_map,self._map_api)
        raw=capture(self._scorer);parent=parents(raw,value)[0]
        traj=self._emergency_brake.brake_if_emergency(ego,value,self._scorer)
        if traj is None:traj=self._generator.generate_trajectory(int(np.argmax(value)))
        return traj,parent
    def _geometry(self,scene):
        if self.speedmap is None:
            self.speedmap=RouteSpeeds(self._route_lane_dict)
            self.path_version=hashlib.sha256(self._centerline._states_se2_array.tobytes()).hexdigest()[:16]
        prop=self._proposal_manager[self.parent]
        fraction=(.2,.4,.6,.8,1.)[prop.longitudinal_idx]
        geo=Geometry(scene,prop.path,self.speedmap,max(.1,self._proposal_manager.max_target_velocity))
        return geo,dict(route_version=self.path_version,path=int(prop.lateral_idx),speed_index=int(prop.longitudinal_idx),fraction=fraction)
    def select_option(self,features,method):
        if method=='Original':pred={m:x[6] for m,x in features.items()}
        elif method.startswith('Fixed') or method=='PairOnly':pred={m:fixed_score(x,self.recipe['version']) for m,x in features.items()}
        else:pred=self.model.predict(features)
        return max(selectable_modes(features,self.enforce_gates),key=pred.get),pred
    def _get_closed_loop_trajectory(self,inp):
        t0=perf_counter();k=self._iteration;ego,tracks=inp.history.current_state
        # Replay and continuation use the very same native planner state.
        forced=self.force is not None and self.force[0]<=k<self.force[1]
        force_start=forced and k==self.force[0]
        force_end=self.force is not None and k==self.force[1]
        if force_end:
            self.until=-1;self.warm=None;self.rpc.end()
        policy=self.continuation
        if policy=='Native' and not forced:
            result=super()._get_closed_loop_trajectory(inp)
            self.previous=(ego.time_us,as_array(result))
            self.ticklog.append(dict(k=k,option=0,stage='native',seconds=perf_counter()-t0))
            return result
        self._observation.update(ego,tracks,inp.traffic_light_data,self._route_lane_dict)
        self._update_proposal_manager(ego)
        scene=build_context(inp,self._route_lane_dict,self.previous)
        current_red=tuple(x[0] for x in scene.red)
        interrupt=self.until>k and self.active in (1,2,3) and self.last_lights!=current_red
        high=k>=self.until or force_start or interrupt
        if forced and not force_start and (interrupt or k>=self.until):
            # Explicit interruption ends the intervention; resume the agreed continuation.
            self.force=(self.force[0],k,self.force[2]);self.until=-1
            if policy=='Native':
                result,_=self.native_ready(ego);self.previous=(ego.time_us,as_array(result))
                self.ticklog.append(dict(k=k,option=0,stage='interrupt',reason='signal or unavailable',seconds=perf_counter()-t0))
                self.active=0;self.rpc.end();return result
            forced=False
        self.last_lights=current_red
        native=None;arrays={};warm={};details={};features={};pred={};reasons={};identity={}
        context_s=perf_counter()-t0; qp_s=rpc_s=quality_s=model_s=native_s=0.
        if high or self.active==0:
            t=perf_counter();native,parent=self.native_ready(ego);native_s=perf_counter()-t
            arrays[0]=as_array(native)
            if high:
                self.parent=parent
                self.warm=None
        modes=list(self.recipe['pool']) if high else [self.active]
        if policy=='PairOnly':modes=[m for m in modes if m in (0,4)]
        if policy.endswith('NoPluto'):modes=[m for m in modes if m!=4]
        if high or self.active in (1,2,3):
            t=perf_counter()
            try:geo,identity=self._geometry(scene)
            except ValueError:
                geo=None;identity={'fraction':1.,'status':'degenerate_join'}
            context_s+=perf_counter()-t
        for m in modes:
            if m in (1,2,3) and geo is not None:
                t=perf_counter()
                if self.recipe['version']>=3 and m not in self.solver_by_mode:
                    self.solver_by_mode[m]=new_program(MODES[m])
                out,meta=refine(scene,geo,MODES[m],identity['fraction'],self.recipe['version'],
                                self.warm if m==self.active else None,self.solver_by_mode.get(m))
                qp_s+=perf_counter()-t;details[m]=meta
                if out is not None:arrays[m],warm[m]=out
            if m==4:
                t=perf_counter()
                if high:self.rpc.begin()
                try:
                    stamps,arr=self.rpc.trajectory(inp)
                    if len(stamps)!=81 or stamps[0]!=ego.time_us or np.max(abs(np.diff(stamps)-100000))>2:
                        raise RuntimeError('unexpected PLUTO trajectory clock')
                    arrays[4]=arr;details[4]={'status':'native_top1'}
                except ValueError as exc:details[4]={'status':str(exc)}
                rpc_s+=perf_counter()-t
        if high:
            if geo is not None:
                t=perf_counter();features,reasons=evaluate_executable(self,scene,geo,arrays,native,identity);quality_s=perf_counter()-t
            t=perf_counter()
            eligible=selectable_modes(features,self.enforce_gates) if features else [0]
            if forced:
                mode=self.force[2]
                permitted=mode in eligible if self.enforce_gates else (geo is not None or mode in (0,4))
                chosen=mode if mode in arrays and permitted else 0
            elif not features:chosen=0
            else:chosen,pred=self.select_option(features,policy)
            model_s=perf_counter()-t
            self.active=chosen;self.start=k;self.until=k+self.recipe['ticks']
            if forced:self.until=min(self.until,self.force[1])
            if chosen!=4:self.rpc.end()
            self.events.append(dict(k=k,clock=ego.time_us,until=self.until,requested=self.force[2] if forced else None,
                   pool=modes,selectable=eligible,chosen=chosen,parent=identity,features=features,pred=pred,actors=reasons,
                   solver=details,interrupt='signal' if interrupt else None))
        executed=self.active
        if executed not in arrays:
            executed=0;self.until=k+1;self.rpc.end()
            if native is None:
                t=perf_counter();native,_=self.native_ready(ego);native_s+=perf_counter()-t;arrays[0]=as_array(native)
        self.warm=warm.get(executed);self.previous=(ego.time_us,arrays[executed])
        t=perf_counter()
        result=native if executed==0 else trajectory(arrays[executed],ego)
        extension_s=perf_counter()-t
        self.ticklog.append(dict(k=k,option=executed,stage='high' if high else 'low',requested=self.active,
                 status=details.get(self.active,{}).get('status','native'),context_s=context_s,qp_s=qp_s,rpc_s=rpc_s,
                 quality_s=quality_s,model_s=model_s,native_s=native_s,extension_s=extension_s,seconds=perf_counter()-t0))
        if rpc_s:
            self.ticklog[-1].update({'pluto_'+key:v for key,v in self.rpc.last_profile.items()})
        return result
