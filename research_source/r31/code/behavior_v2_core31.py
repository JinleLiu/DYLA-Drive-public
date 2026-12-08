"""Closed-loop finite behavior selection on one frozen quality base and a shared compiler."""
from datetime import datetime,timezone
from pathlib import Path
import hashlib
import json
import os
import pickle
import random
import socket
import time

import numpy as np
import torch
from common import arrays,input_record
from observe19 import write_gz
from quality31 import make_audit as quality_audit
from observable31 import Observer,choices,hash_object,input_view,numerical,pack,resolve,to_spec
from language_service31 import GUIDE,SAMPLING,request as local_request,render,digest
from paths31 import read
from selective_gate31 import RelationObserver, EvidenceGate

B0='Behavior-Q';B1='Behavior-Numeric';L1='Behavior-Language'
ANCHOR='Window-Q';ONCE='Window-Once';HOLD='Window-Condition'
def array_sha(a):
    a=np.ascontiguousarray(a)
    return hashlib.sha256(str((a.dtype.str,a.shape)).encode()+a.tobytes()).hexdigest()
def rng():
    def state(x):return hashlib.sha256(pickle.dumps(x,protocol=4)).hexdigest()
    return dict(python=state(random.getstate()),numpy=state(np.random.get_state()),
                torch_cpu=array_sha(torch.get_rng_state().numpy()),
                torch_cuda=[array_sha(s.cpu().numpy()) for s in torch.cuda.get_rng_state_all()])
def send(payload):
    remote=os.environ.get('DYLA_R31_LANGUAGE_SOCKET')
    if not remote:return local_request(payload)
    with socket.socket(socket.AF_UNIX,socket.SOCK_STREAM) as con:
        con.settimeout(120);con.connect(remote);con.sendall(pack(payload)+b'\n')
        with con.makefile('rb') as stream:return json.loads(stream.readline(2**21))
def nearby(inp):
    ego,obs=inp.history.current_state
    front=ego.car_footprint.vehicle_parameters.front_length
    h=ego.rear_axle.heading;f=np.array([np.cos(h),np.sin(h)]);side=np.array([-f[1],f[0]])
    xy=ego.rear_axle.point.array;distance=front+max(5.,float(ego.dynamic_car_state.speed)*1.25)
    ids=[]
    for actor in obs.tracked_objects.tracked_objects:
        delta=actor.center.point.array-xy;forward=delta@f
        if -1.<forward<distance and abs(delta@side)<2.+actor.box.width/2:ids.append(str(actor.track_token))
    lights=tuple(sorted((str(x.lane_connector_id),x.status.name) for x in (inp.traffic_light_data or [])))
    return tuple(sorted(ids)),lights
class Interface:
    def __init__(self,audit,arm,out,settings):
        self.audit=audit;self.arm=arm;self.out=Path(out);self.settings=settings
        self.observer=RelationObserver();self.resolve=EvidenceGate(settings['recovery']);self.spec=None;self.open_clock=None;self.open_step=None
        self.calls=[];self.facts=[];self.events=[];self.windows=[];self.event_steps=0
        self.prefix=hashlib.sha256();self.inputs={};self.current=None;self.started=None;self.last_clock=None
        self.stalled=0.;self.last_speed=None;self.last_open=None;self.previous_risk=None;self.risk_changed=False
        self.fork=None;self.used=False;self.k0=None
        self.model=settings['language']
    def configure(self,spec):
        if self.arm in (ANCHOR,ONCE,HOLD):
            assert spec is not None
            panel,index,pr=self.out.parts[-4:-1]
            self.fork=spec['windows'][f'{panel}/{int(index)}/{pr}']
        else:assert not spec
    def attach(self,pl):
        original_attach=self.audit.attach
        original_attach(pl)
        old_decide=self.audit.decide
        def decide(select,features,method):
            tail,gains=old_decide(select,features,method)
            mode=self.event(pl,int(tail),features)
            e=self.audit.now;e['selected']=mode
            if mode!=tail:self.audit.changed_cycle=True
            return mode,gains
        self.audit.decide=decide
        compute=pl.compute_trajectory
        def step(inp):
            now=int(inp.history.current_state[0].time_us);self.current=inp
            if self.started is None:self.started=now
            speed=float(inp.history.current_state[0].dynamic_car_state.speed)
            dt=0. if self.last_clock is None else (now-self.last_clock)*1.e-6
            self.stalled=self.stalled+dt if speed<=.5 and self.last_speed is not None and self.last_speed<=.5 else 0.
            self.last_clock=now;self.last_speed=speed
            risk=nearby(inp)
            if self.previous_risk is not None and risk!=self.previous_risk:self.risk_changed=True
            self.previous_risk=risk
            measured=input_record(inp,self.inputs)
            self.state_record=measured
            out=compute(inp)
            t,a=arrays(out)
            self.prefix.update(pack([measured['hash'],array_sha(t),array_sha(a)]))
            return out
        pl.compute_trajectory=step
    def language(self,f,state,menu,k):
        payload=dict(op='infer',facts=input_view(f),state=state,contracts=menu)
        start=time.monotonic();stamp=datetime.now(timezone.utc).isoformat()
        try:
            ans=send(payload)
            if not ans.get('ok'):raise ValueError(ans.get('error','service_failure'))
            if ans['parsed'] not in menu or ans['weight']!=self.model['sha256']:raise ValueError('unexpected response identity')
            choice=ans['parsed'];reason=None;status='VALID'
        except (OSError,ValueError,AssertionError,KeyError) as ex:
            ans=locals().get('ans') or {};reason=type(ex).__name__+': '+str(ex);choice=None
            status='TIMEOUT' if isinstance(ex,TimeoutError) else 'SERVICE_FAILURE' if isinstance(ex,OSError) else 'INVALID'
        elapsed=time.monotonic()-start
        relative=f'k{k:03d}';calls=self.calls
        receipt=dict(schema_version='R31.1',run_id=self.settings['run_id'],call_id=relative,window_or_step_id=relative,
            arm_id=self.arm,model_id=self.model['model'],model_revision_or_weight_sha256=self.model['sha256'],
            prompt_sha256=digest(GUIDE.encode()),sampling_sha256=digest(SAMPLING),current_facts_sha256=hash_object(f),
            behavior_state_sha256=hash_object(state),request_ref=relative+'/request',request_sha256=hash_object(payload),
            response_ref=relative+'/response',response_sha256=hash_object(ans),service_host=ans.get('service_host',self.model['host']),
            simulation_host=socket.gethostname(),started_at_utc=stamp,elapsed_seconds=elapsed,cache_hit=False,
            cache_key_sha256=digest([payload,self.model['sha256'],digest(GUIDE.encode()),digest(SAMPLING)]),
            parse_status=status,compiled_behavior_ref=relative+'/compiled' if choice else None,fallback_to_Q=choice is None,fallback_reason=reason)
        calls.append(dict(k=k,receipt=receipt,request=payload,response=ans,rendered=render(payload) if not ans.get('rendered_prompt') else None,
                          compiled=to_spec(choice,f) if choice else None))
        return choice
    def event(self,pl,tail,features):
        e=self.audit.now;now=int(e['clock']);k=int(e['k'])
        diagnostic=self.arm in (ANCHOR,ONCE,HOLD)
        start_fork=diagnostic and self.fork and k==self.fork['k']
        if diagnostic and not start_fork and self.spec is None:return tail
        if self.arm==ONCE and self.used and not start_fork:self.spec=None;return tail
        held=0. if self.open_clock is None else (now-self.open_clock)*1.e-6
        base_lock=bool(e['protected'] or e['native_brake'] or e['r26']['joint'] or e['r25']['route_red_now'] or
                       (tail==4 and e['pluto_brake']) or e.get('r30',{}).get('protected'))
        eligible=len(e['groups'])>=2 and not base_lock
        trigger='diagnostic' if start_fork else None
        if not diagnostic and eligible and self.event_steps<self.settings['max_events']:
            time_since=float('inf') if self.last_open is None else (now-self.last_open)*1.e-6
            if self.last_open is None:trigger='first_eligible'
            elif time_since>=self.settings['minimum_rejudge_s'] and (self.risk_changed or e['r29'].get('released_object_ids')):trigger='changed_observation'
            elif time_since>=self.settings['stall_rejudge_s'] and self.stalled>=self.settings['stall_seconds']:trigger='still_observed_stall'
        if not trigger and self.spec is None:return tail
        state=dict(prior_stall_s=round(self.stalled,4),held=self.spec['behavior'] if self.spec else None,
                   held_s=round(held,4) if self.spec else 0.,elapsed=round((now-self.started)*1.e-6,4))
        f,bind=self.observer.observe(pl,e,features,state)
        f['safety_lock']=bool(f['safety_lock'] or base_lock)
        if self.spec:
            mode,why,closed=self.resolve(self.spec,f,tail)
            if self.risk_changed and not diagnostic:
                closed=True;why='changed_observation_rejudge'
            if closed:
                self.spec=None;self.open_clock=None;mode=tail
            else:trigger=None
        else:mode,why=tail,'unchanged_quality_base'
        fid=hash_object(f)
        self.facts.append(dict(k=k,clock=now,facts=f,facts_sha256=fid,current_bindings=bind,state=state))
        if start_fork:
            self.used=True
            sr=self.state_record;randoms=rng()
            self.windows.append(dict(k=k,clock=now,initial_clock=self.started,facts_sha256=fid,
                prefix_history_sha256=self.prefix.hexdigest(),ego_state_sha256=hash_object(sr['ego']),
                observation_sha256=sr['hash'],sensor_history_sha256=bind['history_sha256'],candidate_pool_sha256=e['pool_hash'],
                random_state_sha256=hash_object(randoms),random_states=randoms,Q_sha256=self.settings['Q_sha256'],
                tail=tail,hold_contract=self.fork,original_schedule=True))
        choice=None;spec_id=None
        if trigger:
            self.event_steps+=1;self.last_open=now
            mode,why=tail,'quality_passthrough'
            if self.arm not in (B0,ANCHOR) and not base_lock:
                menu=choices(f)
                if diagnostic:
                    target=self.fork['behavior'];duration=1.0 if self.arm==ONCE else 3.0
                    choice=next(x for x in menu if x[0]==target and x[-1]==duration)
                elif self.arm==B1:choice=numerical(f,menu)
                else:choice=self.language(f,state,menu,k)
                if choice is not None:
                    self.spec=to_spec(choice,f);self.open_clock=now;self.open_step=k
                    # Predicates of a newly opened contract start at elapsed time zero.
                    new_f=dict(f,held_s=0.)
                    mode,why,closed=self.resolve(self.spec,new_f,tail)
                    spec_id=hash_object(self.spec)
                    if closed:self.spec=None;self.open_clock=None
                else:why='language_fallback'
        self.risk_changed=False
        assert mode in e['eligible']
        detail=dict(k=k,clock=now,trigger=trigger,tail=tail,selected=mode,reason=why,protected=base_lock,
                    facts_sha256=fid,held_s=state['held_s'],contract=choice,spec_sha256=spec_id,
                    active_spec=self.spec,changed=mode!=tail,shadow_numeric=numerical(f,choices(f)))
        e['behavior31']=detail;self.events.append(detail)
        return mode
    def save(self):
        write_gz(self.out/'facts31.json.gz',self.facts);write_gz(self.out/'behavior31.json.gz',self.events)
        write_gz(self.out/'language31.json.gz',self.calls);write_gz(self.out/'windows31.json.gz',self.windows)

def make_audit(method,out,settings):
    options=read(settings)
    assert method in (B0,B1,L1,ANCHOR,ONCE,HOLD)
    torch.manual_seed(options['planner_torch_seed'])
    if torch.cuda.is_available():torch.cuda.manual_seed_all(options['planner_torch_seed'])
    audit=quality_audit(options['Q_method'],out,settings)
    obj=Interface(audit,method,out,options)
    original_finish=audit.finish;original_attach=audit.attach
    def attach(pl):
        # Set the already bound parent method before using Interface.attach, then retain the composed method.
        audit.attach=original_attach
        obj.attach(pl)
    def finish():original_finish();obj.save()
    audit.configure_run=obj.configure;audit.attach=attach;audit.finish=finish
    return audit

def install_frozen(simulation,planner,out,method,selection):
    from r9_student import install
    from policy30 import bind_edges
    audit=make_audit(method,out,selection);audit.bind_controller(simulation);install(planner,'DirectRule');audit.attach(planner)
    return bind_edges(audit,planner,out)
