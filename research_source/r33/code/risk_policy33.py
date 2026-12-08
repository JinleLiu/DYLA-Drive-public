"""Event refresh and a single full-speed stopping successor on the immutable R32 recovery."""
from pathlib import Path
from time import perf_counter
import hashlib
import numpy as np
import torch
from recovery_choice32 import RecoveryChoice,NUM,NUM31,numeric_audit
from observable31 import current_packet
from fourthplan.r8_option_policy import as_array
from common import arrays
from observe19 import hashed,write_gz
from physics33 import actors,risk,aligned,TrackerForecast,native_trajectory,stop_trajectory,footprint_trace
from common33 import read,sha,put
REFRESH="EventRefresh"
STOP="EventStop"
MOSAIC="MosaicPool"
EMERGENCY=5

def safe_rank(data):
    q=data["risk"];hits=q["contacts"]
    return (int(not hits),-len(hits),min((h["t_s"] for h in hits),default=4.1),
            -sum(h["ego_mps"] for h in hits),q["min_gap_m"] if q["min_gap_m"] is not None else 150.)

class EventRisk(RecoveryChoice):
    def __init__(self,owner,out,cfg,arm):
        super().__init__(owner,out,cfg,NUM)
        self.method=arm;self.risk_log=[];self.dispatch=[];self.bank33={}
        self.last_seen_risk=set();self.next_refresh=0;self.keep_stop=-1;self.pending_stop=None
        self.actual_prev=None;self.hazard=False;self.forced_high=False;self.current_rows=[]
        self.issued_prefix=hashlib.sha256()
        self.start_k=0;self.end_k=None;self.reported=False;self.cooldown=3
    def configure(self,spec):
        super().configure({"recovery_only":True})
        spec=spec or {}
        self.start_k=spec.get("from_tick",0)
        self.end_k=spec.get("until_tick")
    def active_at(self,k):
        return k>=self.start_k and (self.end_k is None or k<self.end_k)
    def new_decision(self,pl,e,features,anchor):
        """Derived mission selectors share the risk branch and replace only ordinary high-level choices."""
        return anchor
    def event(self,pl,e,features,original):
        anchor=super().event(pl,e,features,original)
        k=int(e["k"]);item=self.events[-1]
        if not self.active_at(k):return anchor
        inp=pl.r9_input;ego=inp.history.current_state[0];v=ego.car_footprint.vehicle_parameters
        basepath=np.asarray(pl.r9_preview[e["modes"].index(anchor),:41])
        screening=risk(basepath,self.current_rows,v)
        check=self.method==MOSAIC or self.hazard or (screening["first_s"] is not None and screening["first_s"]<=3.) or k<=self.keep_stop
        if self.method==REFRESH:return anchor
        if not check:return self.new_decision(pl,e,features,anchor)
        if "rows" not in item:item,unused=self.enhanced(pl,e,features,anchor)
        t0=perf_counter();key=f"k{k:03}";tag=self.audit.bank
        bank=tag[key+"_raw"];clocks=tag[key+"_clock"];modes=list(map(int,tag[key+"_modes"]))
        verified={}
        stop=stop_trajectory(ego,pl);stamps,states=arrays(stop)
        options=[(m,native_trajectory(bank[j],clocks[j],v)) for j,m in enumerate(modes) if m in e["eligible"]]
        options.append((EMERGENCY,stop))
        for m,tr in options:
            path,commands=self.forecast.trace(ego,tr,k)
            checks=risk(path,self.current_rows,v)
            inside=footprint_trace(self.projector,path,v)
            finite=bool(np.isfinite(path).all() and np.isfinite(commands).all())
            data=dict(risk=checks,body_on_drivable=inside,finite=finite,initial_mps=float(path[0,3]),
                endpoint_mps=float(path[-1,3]),minimum_mps=float(np.min(path[:,3])),
                actual_tracker_min_command_mps2=float(commands[:,0].min()),model_min_filtered_accel_mps2=float(path[:,5].min()),
                arc_m=float(np.linalg.norm(np.diff(path[:,:2],axis=0),axis=1).sum()),source="Mosaic PDMEmergencyBrake" if m==EMERGENCY else "generated native slot",
                preview_sha256=hashed(path),control_sha256=hashed(commands))
            verified[m]=data
            self.bank33[f"{key}_{m}_tracker"]=path
            self.bank33[f"{key}_{m}_commands"]=commands
        self.bank33[key+"_5_raw"]=states;self.bank33[key+"_5_clock"]=stamps
        anchor_row=verified[anchor];threat=anchor_row["risk"]["first_s"]
        lock=bool(e["r30"]["protected"])
        if threat is None or threat>3.:
            choice=anchor;reason="actual_tracker_anchor_clear_to_three_seconds"
        else:
            admissible=[m for m,d in verified.items() if d["finite"] and d["body_on_drivable"] is not False and d["minimum_mps"]>=-.2 and (not lock or m in (anchor,EMERGENCY))]
            if not admissible:
                admissible=[m for m,d in verified.items() if d["finite"] and (not lock or m in (anchor,EMERGENCY))]
            if not admissible:raise RuntimeError("no finite tracked reference")
            clear=[m for m in admissible if not verified[m]["risk"]["contacts"]]
            if clear:
                if anchor in clear:choice=anchor
                else:
                    normal=[m for m in clear if m!=EMERGENCY and item["rows"][m]["facts"] and item["rows"][m]["geometry"]["body_all_drivable"] is True]
                    choice=max(normal,key=lambda m:(item["rows"][m]["facts"]["native_score"],-m)) if normal else (EMERGENCY if EMERGENCY in clear else clear[0])
                reason="collision_free_successor"
            else:
                choice=max(admissible,key=lambda m:(safe_rank(verified[m]),m==EMERGENCY,m==anchor,-m))
                reason="lowest_predicted_residual_contact"
        self.risk_log.append(dict(k=k,clock=e["clock"],anchor=int(anchor),selected=int(choice),protected=lock,
            previous_event=self.hazard,early_high=self.forced_high,source_pool=e["pool_hash"],original_modes=modes,
            issued_prefix_sha256=self.issued_prefix.hexdigest(),
            decision=reason,actual_tracker=verified,batched_anchor_screen=screening,elapsed_ms=(perf_counter()-t0)*1000))
        if choice==EMERGENCY:
            self.pending_stop=stop;self.keep_stop=k+self.cooldown
            return anchor
        self.keep_stop=-1
        return choice
    def attach(self,pl):
        super().attach(pl)
        orig=pl.compute_trajectory
        def step(inp):
            start=perf_counter();ego,observation=inp.history.current_state
            k=int(inp.iteration.index);self.pending_stop=None
            self.current_rows=actors(observation);look=aligned(self.actual_prev,ego)
            alarm=risk(look,self.current_rows,ego.car_footprint.vehicle_parameters) if look is not None else None
            hazards=set(h["track"] for h in (alarm or {}).get("contacts",[]) if h["t_s"]<=3.)
            self.hazard=bool(hazards)
            early=(bool(hazards-self.last_seen_risk) or (self.hazard and k>=self.next_refresh)) and self.active_at(k)
            self.forced_high=bool(early and pl.until>k and self.method!=MOSAIC)
            if self.forced_high:pl.until=k
            if early:self.next_refresh=k+self.cooldown
            self.last_seen_risk=hazards
            latency=(perf_counter()-start)*1000
            raw=orig(inp);stock_mode=int(pl.ticklog[-1]["option"])
            selected_stop=self.pending_stop is not None
            held=self.active_at(k) and k<self.keep_stop and self.method!=REFRESH
            actual=self.pending_stop if selected_stop else stop_trajectory(ego,pl) if held else raw
            times,state=arrays(actual)
            if selected_stop or held:
                pl.rpc.end();pl.previous=(int(times[0]),state.copy());pl.active=0;pl.warm=None
                pl.until=self.keep_stop;pl.ticklog[-1]["option"]=EMERGENCY
            self.actual_prev=(int(times[0]),state)
            prior=self.issued_prefix.hexdigest()
            self.issued_prefix.update(bytes.fromhex(hashed(times)))
            self.issued_prefix.update(bytes.fromhex(hashed(state)))
            self.dispatch.append(dict(k=k,clock=int(ego.time_us),alarm=alarm,early_high=self.forced_high,
                cheap_monitor_ms=latency,native_returned_mode=stock_mode,submitted=EMERGENCY if selected_stop or held else stock_mode,
                holding_stop=held,submitted_sha256=hashed(state),reference_start=int(times[0]),observed_count=len(self.current_rows),
                issued_prefix_sha256=prior))
            return actual
        pl.compute_trajectory=step
    def save(self):
        super().save()
        write_gz(self.out/"risk33.json.gz",self.risk_log)
        write_gz(self.out/"dispatch33.json.gz",self.dispatch)
        np.savez_compressed(self.out/"tracking33.npz",**self.bank33)
        put(self.out/"tracker33.json",self.forecast.settings)

def assemble(arm,out,settings,view_class):
    cfg=read(settings);torch.manual_seed(cfg["planner_torch_seed"])
    if torch.cuda.is_available():torch.cuda.manual_seed_all(cfg["planner_torch_seed"])
    audit=numeric_audit(NUM31,out,settings);view=view_class(audit,out,cfg,arm)
    att=audit.attach;finish=audit.finish;ctrl=audit.bind_controller;conf=getattr(audit,"configure_run",None)
    def bind(sim):
        view.forecast=TrackerForecast(sim._setup.ego_controller);ctrl(sim)
    def install(pl):
        audit.attach=att;view.attach(pl)
    def end():finish();view.save()
    def configure(spec):
        if conf:conf(None)
        view.configure(spec)
    audit.attach=install;audit.finish=end;audit.bind_controller=bind;audit.configure_run=configure
    return audit

def make_audit(arm,out,settings):
    if arm not in (REFRESH,STOP,MOSAIC):raise ValueError(arm)
    return assemble(arm,out,settings,EventRisk)
