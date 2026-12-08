"""Same-pool first-opportunity choice and history-based recovery on the planner's own inputs."""
from pathlib import Path
from time import perf_counter
import json
import policy29
from policy26 import Guard
from history_init29 import HistoryInit
from policy29 import STATELESS,Selector,value
from route_edges29 import Evidence,recording
from variants29 import H

A='D0-REC-Protected'
B='Utility-Gated-REC-CycleMargin'
GATE='-GateOff'
OFF='-RecoveryOff'
MEM='-NoMemory'
HARD=('collision','dac','direction','pdm_ttc')

def utility_decision(native,proposal,features,paths,zones,period):
    def values(mode):
        v=features[mode]
        return dict(hard=[value(v,k)>=1 for k in HARD],comfortable=value(v,'pdm_comfort')>=1,
                    score=value(v,'native_score'),forward=paths[mode]['forward'])
    old,new=values(native),values(proposal)
    released=[]
    for i,z in enumerate(zones):
        first,second=z['options'][native],z['options'][proposal]
        if first['order']=='conflict' and second['order']=='after':
            released.append(dict(zone=i,actor=z.get('actor'),identity=z.get('key')))
    veto=(old['hard']==new['hard'] and old['comfortable'] and not released
          and new['score']<old['score']-1.e-6 and new['forward']<old['forward']-.001)
    # The binary PDM gate can pass while the current box-based closing margin
    # is shorter than one high-level replanning period. Preserve the inherited
    # proposal in that state. Both the feature and cadence predate this study.
    margin=value(features[native],'ttc_s')
    return veto and margin>period,dict(native=old,proposal=new,conflict_to_after=released,
                                     v1_veto=veto,native_closing_margin_s=margin,high_period_s=period,
                                     preserve_due_to_cycle=bool(veto and margin<=period))

class Policy30(HistoryInit):
    def __init__(self,arm,out,params):
        super().__init__(H,out,params)
        self.method30=arm
        self.family=arm.removesuffix(OFF).removesuffix(MEM).removesuffix(GATE)
        assert self.family in (A,B)
        if arm.endswith(MEM):self.name29=STATELESS
    def decide(self,original,features,method):
        guarded,gains=Guard.decide(self,original,features,method)
        e=self.now
        native=e['native'];shadow=e['r25']['j1']
        start=perf_counter()
        lock=(e['protected'] or e['native_brake'] or (guarded==4 and e['pluto_brake'])
              or e['r25']['release'] or e['r26']['joint'] or e['r25']['route_red_now'])
        base=native if self.family==A else guarded
        why='direct_rule' if self.family==A else 'guarded_proposal'
        details=None
        if lock:
            base=guarded;why='inherited_protection'
        elif self.family==B and not self.method30.endswith(GATE) and e['r24']['first'] and guarded!=native:
            geo=self.data[1]
            paths={m:policy29.local_path_motion(geo,self.pl.r9_preview[e['modes'].index(m)]) for m in (native,guarded)}
            veto,details=utility_decision(native,guarded,features,paths,e['zones'],float(self.pl.recipe['option_period_seconds']))
            if veto:base=native;why='comfortable_native_dominates'
        if self.method30.endswith(OFF):
            chosen=base;info=dict(reason='recovery_off',before=self.ticks,after=self.ticks,old=base)
        else:
            chosen,info=self.choose(base,e,features)
        proposed=chosen
        if lock:
            chosen=guarded;self.ticks=0;info['after']=0
        self.changed_cycle=chosen!=base
        assert chosen in e['eligible']
        elapsed=1000*(perf_counter()-start)
        e.update(selected=int(chosen),policy=self.method30,r29=dict(info,selected=chosen,triggered=self.changed_cycle,select_ms=elapsed),
                 r30=dict(d0=native,shadow_j1=shadow,after_release=e['r26']['intended'],after_guard=guarded,
                          joint=e['r26']['joint'],first_spent=e['r25']['spent'],protected=bool(lock),base=base,
                          base_reason=why,utility=details,recovery_proposal=proposed,selected=chosen))
        return chosen,gains

def make_audit(method,out,selection):
    params=json.loads(Path(selection).read_bytes())['recovery']
    if method=='Recovery-NoMemory':return Selector(method,Path(out),params)
    if method==H:return HistoryInit(H,Path(out),params)
    return Policy30(method,Path(out),params)

def bind_edges(audit,planner,out):
    rec=Evidence(Path(out)/'technical_build')
    compute=planner.compute_trajectory;final=audit.finish
    def step(inp):
        rec.step=int(inp.iteration.index)
        with recording(rec):return compute(inp)
    def finish():
        try:final()
        finally:rec.finish()
    planner.compute_trajectory=step;audit.finish=finish
    return audit

def install_frozen(simulation,planner,out,method,selection):
    from r9_student import install
    audit=make_audit(method,out,selection)
    audit.bind_controller(simulation)
    install(planner,'DirectRule');audit.attach(planner)
    return bind_edges(audit,planner,out)


