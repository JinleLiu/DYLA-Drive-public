"""One public, physically grounded candidate interface for strong numerical and language choices."""
from pathlib import Path
import math
import numpy as np
from common33 import F,read,put,digest
from observable31 import current_packet
from behavior_v2_core31 import rng
from behaviors31 import projected_separation
from choices32 import delta
from geometry32 import integrate
from direction32 import predict
from candidate32 import Candidate
from recovery_choice32 import NUM
from observe19 import write_gz,hashed
from physics33 import native_trajectory
from risk_policy33 import EventRisk,assemble
from peer_facts33 import event_facts,physical_key,compact
from peer_pair33 import plan
from peer_decode33 import compare

SINGLE=("Window-Anchor","Window-Numeric","Window-Language")
AUTO=("Mission-Numeric","Mission-Language")
def local_xy(xy,pose):
    c,s=math.cos(pose[2]),math.sin(pose[2]);dx,dy=np.asarray(xy)-pose[:2]
    return [float(dx*c+dy*s),float(-dx*s+dy*c)]
def tracked_facts(owner,pl,e,item,anchor):
    inp=pl.r9_input;ego=inp.history.current_state[0];v=ego.car_footprint.vehicle_parameters
    packet=current_packet(inp);live=owner.current_rows
    k=int(e["k"]);tag=f"k{k:03}";clocks=owner.audit.bank[tag+"_clock"];bank=owner.audit.bank[tag+"_raw"]
    modes=list(map(int,owner.audit.bank[tag+"_modes"]))
    previews={};commands={};tracked_rows={};artifact={};aliases={v["track"]:k for k,v in item["bindings"].items()}
    for j,m in enumerate(modes):
        original=item["rows"][m];r=dict(original);tracked_rows[m]=r
        if not original["eligible"] or original["facts"] is None:continue
        traj=native_trajectory(bank[j],clocks[j],v)
        path,u=owner.forecast.trace(ego,traj,k);previews[m]=path;commands[m]=u
        geom=integrate(owner.projector,owner.projector.trace(path,item["vehicle"]))
        facts=dict(original["facts"]);ds=np.linalg.norm(path[:,:2]-path[0,:2],axis=1)
        gaps=[];overlap=[]
        for o in live:
            actor=dict(heading=o[4],length=o[5],width=o[6],xy=o[2:4],velocity=o[7])
            gap=projected_separation(path,actor,v,np.arange(len(path))*.1);gaps.append(gap)
            hit=np.flatnonzero(gap<=0.)
            if len(hit):overlap.append((int(hit[0]),aliases.get(o[0],"observed_other")))
        time,ref=min(overlap) if overlap else (None,None)
        facts.update(move1_m=float(ds[10]),move4_m=float(ds[-1]),speed1_mps=float(np.linalg.norm(path[10,3:5])),
            end_relative_m=local_xy(path[-1,:2],packet["ego"][-1]),first_overlap_s=time*.1 if time is not None else None,
            overlap_actor=ref,clearance_1s_m=min((float(a[:11].min()) for a in gaps),default=150.),
            clearance_4s_m=min((float(a.min()) for a in gaps),default=150.),early_jerk=float(np.max(abs(np.diff(path[:11,5])/.1))),
            goal_forward_m=geom["goal_forward_m"],signed_1s_m=geom["signed_1s_m"])
        r.update(facts=facts,geometry=geom,record=dict(original["record"],lqr=hashed(path)))
        artifact[m]=dict(proposal_preview_sha256=original["record"]["lqr"],tracker_41_sha256=hashed(path),
            issued_if_chosen_raw_sha256=original["record"]["raw"],tracker_40_commands_sha256=hashed(u))
    if anchor not in previews:return None
    directions=predict(owner.map.maps,packet["clocks"],[s[:3] for s in packet["ego"]],previews,v.rear_axle_to_center)
    for m in previews:
        d=directions[m];tracked_rows[m]["facts"].update(direction_min4_m=d["four_second_min_m"],direction_min1_m=d["next_one_second_min_m"])
    tile=owner.maps[item["map_sha256"]]
    physical=event_facts(dict(item,rows=tracked_rows),tile)
    for m,trace in previews.items():
        c=physical["candidates"][physical_key(m)];u=commands[m]
        c.update(tracking=dict(min_filtered_accel_mps2=float(np.min(trace[:,5])),min_command_mps2=float(np.min(u[:,0])),
            actual_tracker_dt_s=.1,visible_actor_count=len(live)))
        physical["binding"][physical_key(m)]["feature_sha256"]=digest(c)
    def different(a,b):
        x,y=(physical["binding"][i]["slot"] for i in (a,b))
        if x not in previews or y not in previews:return False
        dx,dv=delta(previews[x],previews[y]);return dx>=.2 or dv>=.3
    from crossing_observer33 import compare_exit
    physical,menu=compare_exit(owner,item,tile,previews,physical,int(anchor),different,bool(e["r30"]["protected"]))
    return physical,menu,previews,commands,artifact

class Mission(EventRisk):
    def __init__(self,audit,out,cfg,arm):
        super().__init__(audit,out,cfg,arm)
        self.menus=[];self.requests=[];self.high33=[];self.maps33={};self.tracking33={}
        self.once=arm in SINGLE;self.last_menu=None;self.fixed=set()
        self.language=arm in ("Window-Language","Mission-Language")
        self.relay=None
    def configure(self,spec):
        super().configure(None);spec=spec or {}
        if self.once:
            key="/".join([self.out.parts[-4],str(int(self.out.parts[-3])),self.out.parts[-2]])
            self.fixed=set(spec["windows"][key])
    def event(self,pl,e,features,base):
        if self.once:
            # Fixed-window intervention: full R32 on the entire common prefix and on each arm's subsequent state.
            from recovery_choice32 import RecoveryChoice
            anchor=RecoveryChoice.event(self,pl,e,features,base)
            return self.new_decision(pl,e,features,anchor)
        return super().event(pl,e,features,base)
    def active_at(self,k):
        return not self.once and super().active_at(k)
    def new_decision(self,pl,e,features,anchor):
        k=int(e["k"]);clock=int(e["clock"]);eligible=e["eligible"]
        check=dict(k=k,clock=clock,anchor=int(anchor),protected=bool(e["r30"]["protected"]),available=list(eligible),considered=False)
        self.high33.append(check)
        if self.once and k not in self.fixed:return anchor
        if not self.once and (check["protected"] or len(eligible)<2 or self.last_menu is not None and (clock-self.last_menu)*1e-6<3.):return anchor
        before=rng()
        item=self.events[-1]
        if "rows" not in item:item,_=self.enhanced(pl,e,features,anchor)
        data=tracked_facts(self,pl,e,item,anchor)
        if data is None:
            check["cause"]="anchor_lacks_evaluable_native_preview";return anchor
        physical,menu,paths,controls,bind=data
        if before!=rng():raise RuntimeError("candidate measurement advanced the planner random stream")
        apply=menu["requires_immediate_numeric"] or len(menu["pair"])==2 and menu["event"]!="no_material_task_tradeoff"
        selected=menu["anchor"];why="retain_current_anchor";calls=[]
        if apply:
            self.last_menu=clock
            if self.method!="Window-Anchor":
                selected=menu["numeric"];why="shared_numerical_utility"
                if self.language and not menu["requires_immediate_numeric"] and len(menu["pair"])==2:
                    if self.relay is None:self.relay=read(F/"decoder.json")
                    selected,why,calls=compare(menu,self.relay["socket"],self.relay)
        check.update(considered=True,applied=bool(apply),event=menu["event"],actual_choice=selected)
        if self.once or apply:
            self.maps33[item["map_sha256"]]=self.maps[item["map_sha256"]]
            for m,path in paths.items():
                self.tracking33[f"k{k:03}_{m}_tracker"]=path;self.tracking33[f"k{k:03}_{m}_commands"]=controls[m]
            self.menus.append(dict(k=k,clock=clock,prefix=self.issued_prefix.hexdigest(),observed_history=item["history_sha256"],
                map_sha256=item["map_sha256"],original_pool=e["pool_hash"],anchor=anchor,physical=physical,menu=menu,
                choice=selected,reason=why,grounding=bind,shared_rng=before,intervention=bool(apply),calls=len(calls)))
        self.requests.extend(dict(k=k,clock=clock,**c) for c in calls)
        return int(physical["binding"][selected]["slot"])
    def save(self):
        super().save()
        write_gz(self.out/"mission33.json.gz",self.menus)
        write_gz(self.out/"language33.json.gz",self.requests)
        write_gz(self.out/"mission_high33.json.gz",self.high33)
        write_gz(self.out/"mission_maps33.json.gz",self.maps33)
        np.savez_compressed(self.out/"mission_tracking33.npz",**self.tracking33)

def make_audit(arm,out,settings):
    if arm not in SINGLE+AUTO:raise ValueError(arm)
    return assemble(arm,out,settings,Mission)
