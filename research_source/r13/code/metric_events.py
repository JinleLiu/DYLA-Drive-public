"""Record timestamps from the official metric instances once driving has finished."""
from shared import *
def score_with_events(score,cfg,sc,sim,arm,out):
    import r8_engine
    original=r8_engine.build_metrics_engines;collected={};dac=[]
    def build(*args,**kwargs):
        engines=original(*args,**kwargs)
        for metric in engines[sc.scenario_type].metrics:
            collected[metric.name]=metric
            if metric.name=='drivable_area_compliance':
                previous=metric.compute_violation_for_iteration
                def keep(*a,**kw):
                    result=previous(*a,**kw);dac.append(bool(result[1]));return result
                metric.compute_violation_for_iteration=keep
        return engines
    r8_engine.build_metrics_engines=build
    try:d=score(cfg,sc,sim,arm,out)
    finally:r8_engine.build_metrics_engines=original
    times=[int(q.ego_state.time_us) for q in sim.history.data]
    collisions=collected['no_ego_at_fault_collisions'].timestamps_at_fault_collisions
    assert len(dac)==len(times)
    save(out/'official_event_times.json',dict(at_fault_collision_us=sorted(set(int(x) for x in collisions)),first_DAC_threshold_violation_us=next((t for t,v in zip(times,dac) if v),None),engine_after_episode=True,first_frame_us=times[0],last_frame_us=times[-1]))
    return d

