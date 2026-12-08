"""A receding-horizon route recovery with a verified legal next interval and an executable stop from its end."""
import numpy as np
from common33 import put
from recovery_choice32 import RecoveryChoice
from risk_policy33 import EventRisk,assemble
from mission33 import tracked_facts
from peer_facts33 import physical_key,supported_prefix
from physics33 import risk
from stop_forward33 import ForwardStop
from geometry32 import integrate
from observe19 import write_gz

class PrefixRecovery(EventRisk):
    def __init__(self,owner,out,cfg,arm):
        super().__init__(owner,out,cfg,arm);self.probes=[];self.prefix_bank={};self.stop_proof=ForwardStop()
        self.confirmed_left=0;self.fixed=set();self.once=arm=="Window-PrefixProbe"
    def configure(self,spec):
        super().configure(None)
        if self.once:
            if "window_ticks" in spec:self.fixed=set(spec["window_ticks"])
            else:
                key="/".join([self.out.parts[-4],str(int(self.out.parts[-3])),self.out.parts[-2]])
                self.fixed=set(spec["windows"][key])
    def active_at(self,k):return not self.once and super().active_at(k)
    def event(self,pl,e,features,original):
        if self.once:
            q=RecoveryChoice.event(self,pl,e,features,original)
            return self.new_decision(pl,e,features,q) if e["k"] in self.fixed else q
        return super().event(pl,e,features,original)
    def contingency(self,pl,e,phase,rows,vehicle):
        from nuplan.common.actor_state.state_representation import TimePoint
        from tuplan_garage.planning.simulation.planner.pdm_planner.utils.pdm_array_representation import state_array_to_ego_state
        ego=pl.r9_input.history.current_state[0]
        state=state_array_to_ego_state(phase[10],TimePoint(int(ego.time_us)+1000000),vehicle)
        trace,commands=self.forecast.trace(state,self.stop_proof._generate_trajectory(state),int(e["k"])+10,n=30)
        rest=np.hypot(trace[:,3],trace[:,4])<=.3
        stop=next((j for j in range(len(trace)-2) if rest[j:j+3].all()),None)
        end=stop+2 if stop is not None else len(trace)-1
        safe=trace[:end+1];current=[(key,kind,x+vx,y+vy,h,l,w,(vx,vy)) for key,kind,x,y,h,l,w,(vx,vy) in rows]
        clearance=risk(safe,current,vehicle)
        geom=integrate(self.projector,self.projector.trace(safe,[vehicle.length,vehicle.width,vehicle.rear_axle_to_center]))
        prefix=supported_prefix(geom)
        ok=(stop is not None and not clearance["contacts"] and prefix["legality"]=="verified" and np.min(safe[:,3])>=-.2)
        return dict(stopped_k=stop,certified=bool(ok),clearance=clearance,route_prefix=prefix,checking_s=end*.1,
            distance_m=float(np.linalg.norm(np.diff(safe[:,:2],axis=0),axis=1).sum()),predicted_minimum_mps=float(safe[:,3].min())),trace,commands
    def new_decision(self,pl,e,features,anchor):
        k=int(e["k"]);old=e["r29"];cfg=self.settings["recovery"];past=old["high_interval_mps"]
        if not old["normal"] or old["wait"]["objects"] or e["r26"]["joint"] or e["r30"]["protected"]:
            self.confirmed_left=0;return anchor
        stalled=(len(past)==cfg["window_high_intervals"] and max(past)<=cfg["entry_max_high_mean_speed_mps"] and old["speed"]<=cfg["entry_instant_speed_mps"])
        if not (self.once or stalled or self.confirmed_left):return anchor
        if len(e["eligible"])<2:self.confirmed_left=0;return anchor
        item=self.events[-1]
        if "rows" not in item:item,_=self.enhanced(pl,e,features,anchor)
        group=tracked_facts(self,pl,e,item,anchor)
        if group is None:self.confirmed_left=0;return anchor
        physical,menu,paths,commands,bind=group;ref=paths[anchor]
        # A candidate with an unknown tail cannot claim credit for that tail. Give the anchor its full travelled arc as a conservative upper bound.
        anchor_arc=float(np.linalg.norm(np.diff(ref[:,:2],axis=0),axis=1).sum())
        threshold=cfg["min_forward_gain_m"];vehicle=pl.r9_input.history.current_state[0].car_footprint.vehicle_parameters
        evidence={};accepted=[]
        for mode,trace in paths.items():
            if mode==anchor:continue
            key=physical_key(mode);c=physical["candidates"][key];s=c["route_prefix"]
            reason=list(menu["gate"][key])
            prefix=s["known_forward_m"]
            if s["legality"]=="violated" or s["known_s"]<1. or prefix is None:reason.append("unverified_first_control_interval")
            if prefix is not None and not self.once and prefix<anchor_arc+threshold:reason.append("insufficient_certified_recovery")
            if c["first_overlap_s"] is not None and c["first_overlap_s"]<=1.:reason.append("first_interval_conflict")
            separation=float(np.max(np.linalg.norm(trace[:11,:2]-ref[:11,:2],axis=1)))
            dspeed=float(np.max(np.linalg.norm(trace[:11,3:5]-ref[:11,3:5],axis=1)))
            if separation<.2 and dspeed<.3:reason.append("unresolved_physical_difference")
            stop=None
            if not reason:
                stop,back,uc=self.contingency(pl,e,trace,self.current_rows,vehicle)
                self.prefix_bank[f"k{k:03}_{mode}_contingency"]=back
                self.prefix_bank[f"k{k:03}_{mode}_contingency_commands"]=uc
                if not stop["certified"]:reason.append("stop_after_one_second_lacks_clear_directed_path")
            evidence[mode]=dict(source=bind[mode],prefix=s,ttc_score=c["pdm_ttc"],min_first_gap_m=c["clearance_1s_m"],
                 one_second_max_position_delta_m=separation,one_second_max_speed_delta_mps=dspeed,rejected=reason,contingency=stop)
            if not reason:accepted.append((prefix,c["native_score"],-mode,mode))
        selected=max(accepted)[-1] if accepted else anchor
        if not self.once:
            if selected==anchor:self.confirmed_left=0
            else:self.confirmed_left=self.confirmed_left-1 if self.confirmed_left else cfg["hold_high_updates"]-1
        for m,tr in paths.items():
            self.prefix_bank[f"k{k:03}_{m}_candidate"]=tr;self.prefix_bank[f"k{k:03}_{m}_commands"]=commands[m]
        self.probes.append(dict(k=k,clock=e["clock"],anchor=anchor,selected=selected,stalled=stalled,rechecks_remaining=self.confirmed_left,
            single_window=self.once,anchor_four_second_arc_m=anchor_arc,minimum_certified_gain_m=threshold,rows=evidence,source_pool=e["pool_hash"],
            current_history=item["history_sha256"],submitted_prefix=self.issued_prefix.hexdigest()))
        return selected
    def save(self):
        super().save();write_gz(self.out/"prefix33.json.gz",self.probes)
        np.savez_compressed(self.out/"prefix_tracking33.npz",**self.prefix_bank)
def make_audit(arm,out,settings):
    if arm not in ("Window-PrefixProbe","PrefixEventStop"):raise ValueError(arm)
    return assemble(arm,out,settings,PrefixRecovery)
