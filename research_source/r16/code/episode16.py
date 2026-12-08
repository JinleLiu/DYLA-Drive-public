"""Production runner. Old13 executes first on every tick; extras are a separate optional decision."""
import gzip,hashlib,json,os,sys,time,resource
from pathlib import Path
P=Path.cwd()
sys.path[:0]=[str(P/'r13/code'),str(P/'r11ab/code'),str(P/'scripts')]
import numpy as np
from shared import conf,read,save,gzwrite,digest,layer_hash,sha,signature
from common import setup,arrays,input_record,dynamics,score,InterpolatedTrajectory
from observer import Observer
from metric_events import score_with_events

R=Path('r16')
def locate(stage,i,pr,arm):
    return R/'runs'/stage/f'{i:02}'/pr/arm
def sample(stage,i,pr):
    if stage in ('parity','dev'):return conf()['dev'][i],None
    if stage=='natural':return read(R/'registration/natural.json')['rows'][i],None
    d=read(R/'registration/diagnostic.json')['rows'][i]
    return d['row'],d['k'][pr]
def lean(q):
    return {a:b for a,b in q.items() if a not in ('states','stamps','array','options')}
def private(pl,shadow):
    w=pl.warm
    return dict(active=pl.active,until=pl.until,parent=int(pl.parent) if pl.parent is not None else None,
          warm=layer_hash(np.asarray(w)) if w is not None else None,previous=layer_hash(pl.previous[1]) if pl.previous else None,
          rpc_active=pl.rpc.session is not None,old_begin=shadow.started,old_end=shadow.ended)
def actor_rows(inp):
    rows=[]
    for o in inp.history.current_state[1].tracked_objects.tracked_objects:
        vel=getattr(o,'velocity',None)
        rows.append([str(o.track_token),o.tracked_object_type.name,*o.center.serialize(),o.box.length,o.box.width,vel.x if vel else 0.,vel.y if vel else 0.])
    return rows
def main(stage,i,pr,arm):
    start=time.time();cpu=time.process_time();out=locate(stage,i,pr,arm);out.mkdir(parents=True,exist_ok=True)
    if (out/'result.json').exists():return
    if stage=='design' and arm.startswith('Forced') and os.environ.get('R16_SH_PREFIX')=='v2sh' and (R/'registration/retire_clock_v2').exists():
        raise RuntimeError('Pre-repair diagnostic queued arm retired at episode boundary. Use designV3 and its registered service.')
    row,target=sample(stage,i,pr);cfg,sc,sim,inc=setup(row,pr,out,'Fixed')
    shadow=Observer(inc,row,'silent' if arm=='C8' else 'old',conf())
    request=shadow.shadow.request
    mirror=arm not in ('Original','C8')
    if mirror:shadow.shadow.request=lambda cmd,*args:request('detail16' if cmd=='detail' else cmd,*args)
    ctl=None
    if stage!='parity' and arm not in ('Original','C8','ProbeOnly'):
        from policy16 import Policy
        ctl=Policy(arm,target,inc,shadow)
    steps=[];tss=[];execs=[];actors=[];events=[];evidence={};cache={};history=hashlib.sha256()
    try:
        while sim.is_simulation_running():
            inp=sim.get_planner_input();k=int(inp.iteration.index);phys=input_record(inp,cache);tic=time.perf_counter()
            if ctl:ctl.before(k)
            shadow.before(inp,k);base=inc.compute_trajectory(inp);ts,a=arrays(base);tick=inc.ticklog[-1];b=tick['option']
            high=bool(inc.events and inc.events[-1]['k']==k)
            oe=inc.events[-1] if high else None
            original=dict(k=k,chosen=oe['chosen'],selectable=oe['selectable'],ordered_pool=list(oe['features']),feature_hash=signature(oe['features']),candidate_hashes=shadow.original_hashes()) if high else None
            orig,mode,ev=shadow.after(inp,k,base,(ts,a),b,high,original,phys['hash'],history.hexdigest())
            tt,aa=arrays(orig) if orig is not base else (ts,a);outcome=orig;actual=mode;info=None
            pre=private(inc,shadow);warm=shadow.shadow.packet
            if mirror and (high or (ctl and ctl.active)) and warm['kind']=='ok' and (ctl is None or ctl.active or (ctl.started is None and (target is None or k==target))):
                snapshot=request('alts16',shadow.shadow.session,k)
            else:snapshot=None
            if ctl:
                outcome,actual,info=ctl.step(inp,k,high,orig,(tt,aa),mode,ev,snapshot,evidence)
            elif high:
                info={'reason':'observe_only','attempt':False}
            if info is not None:
                event=dict(k=k,clock=int(tt[0]),original=original,old_admitted=bool(ev and ev['request']),
                    inc_return=digest(tt,aa),private=pre,physical=phys['hash'],pre=history.hexdigest(),new=info,
                    snapshot=lean(snapshot) if snapshot is not None else None,warm_kind=warm['kind'],warm_brake=warm['brake'])
                if snapshot is not None:
                    event['hashes']=[dict(index=z['index'],family=z['family'],hash=digest(z['stamps'],z['array'])) for z in snapshot['options']]
                    if not evidence or k==target or info.get('executed') or (stage=='parity' and k==0):
                        evidence[f'k{k}_winner']=warm['array'];evidence[f'k{k}_clock']=warm['stamps'];evidence[f'k{k}_old']=aa;evidence[f'k{k}_old_native_clock']=tt
                        for z in snapshot['options']:
                            evidence[f"k{k}_opt{z['index']}"]=z['array']
                            evidence[f"k{k}_opt{z['index']}_native_clock"]=z['stamps']
                events.append(event)
            if outcome is not orig:tt,aa=arrays(outcome)
            h=digest(tt,aa);history.update((phys['hash']+str(actual)+h).encode())
            steps.append(dict(k=k,clock=int(tt[0]),input=phys['hash'],mode=actual,old=mode,trajectory=h,old_hash=digest(*arrays(orig)) if outcome is not orig else h,
                high=high,private=pre,old_step=k in shadow.actual,latency_ms=1000*(time.perf_counter()-tic),inc_rpc=int(bool(tick.get('rpc_s',0))),shadow_rpc=1,forwards=shadow.shadow.calls[-1]['forwards'],original_preview=len(oe['features']) if high else 0,
                warm_output=digest(warm['stamps'],warm['array']) if warm['kind']=='ok' else warm['kind'],warm_brake=warm['brake'],warm_session_steps=k+1,native_post_trim=warm.get('trim_count')))
            actors.append(actor_rows(inp));tss.append(tt);execs.append(aa);sim.propagate(outcome)
        d=score_with_events(score,cfg,sc,sim,arm,out)
        gzwrite(out/'steps.json.gz',steps);gzwrite(out/'events.json.gz',events);gzwrite(out/'actors.json.gz',actors)
        np.savez_compressed(out/'motion.npz',ego=dynamics(sim),ts=tss,states=execs)
        np.savez_compressed(out/'candidates.npz',**evidence)
        from pickle import load
        with open(d['raw'],'rb') as fp:raw=load(fp)
        c=next(x for x in raw if x['metric_statistics_name']=='no_ego_at_fault_collisions')
        ct={s:int(c.get(s+'_stat_value',[0])[0]) for s in ('number_of_all_at_fault_collisions','number_of_at_fault_collisions_with_vehicles','number_of_at_fault_collisions_with_VRUs','number_of_at_fault_collisions_with_objects') if c.get(s+'_stat_value') is not None and len(c.get(s+'_stat_value'))}
        save(out/'result.json',dict(d,row=row,stage=stage,i=i,protocol=pr,arm=arm,target=target,start=start,wall=time.time()-start,cpu=time.process_time()-cpu,
             maxrss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,frames=len(steps),old=shadow.summary(len(steps)),collisions=ct,
             timings=np.quantile([q['latency_ms'] for q in steps[10:]],[.5,.95,.99]).tolist(),over100=sum(q['latency_ms']>100 for q in steps[10:]),
             new=ctl.summary() if ctl else None,hashes={n:sha(out/n) for n in ('config.json','steps.json.gz','events.json.gz','actors.json.gz','motion.npz','candidates.npz','official_event_times.json')},implementation=sha(__file__)))
    finally:shadow.close();inc.close()
if __name__=='__main__':main(sys.argv[1],int(sys.argv[2]),sys.argv[3],sys.argv[4])

