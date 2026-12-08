"""Run frozen mini scenarios with nuPlan SimulationRunner, MetricsEngine and WeightedAverageMetricAggregator."""
import argparse,collections,fcntl,gc,json,os,pickle,time,traceback
from pathlib import Path
import numpy as np
import pandas as pd
from hydra import compose,initialize_config_dir
from hydra.utils import instantiate
from omegaconf import OmegaConf
from nuplan.planning.scenario_builder.nuplan_db.nuplan_scenario import NuPlanScenario
from nuplan.planning.simulation.simulation import Simulation
from nuplan.planning.simulation.simulation_setup import SimulationSetup
from nuplan.planning.simulation.runner.simulations_runner import SimulationRunner
from nuplan.planning.script.builders.metric_builder import build_metrics_engines
from nuplan.planning.script.builders.metric_aggregator_builder import build_metrics_aggregators
from nuplan.planning.metrics.metric_dataframe import MetricStatisticsDataFrame
from nuplan.planning.metrics.metric_engine import construct_dataframe

DATA=Path('r6/data/dataset').resolve()
ROOT=Path('r6/external/nuplan/nuplan/planning/script/config/simulation').resolve()
GARAGE=Path('r6/external/garage/tuplan_garage/planning/script/config/simulation/planner/pdm_closed_planner.yaml')

def write(p,value):
    p=Path(p);p.parent.mkdir(exist_ok=True,parents=True)
    def conv(x):
        if isinstance(x,np.generic):return x.item()
        if isinstance(x,np.ndarray):return x.tolist()
        return str(x)
    t=Path(os.environ['TMPDIR'])/('r6out_'+str(os.getpid())+'_'+p.name)
    t.write_text(json.dumps(value,ensure_ascii=False,default=conv,allow_nan=False));os.replace(t,p)

from r6_official import setup_config,scenario_for

def make_planner(method,cfg,sc,row):
    from r6_official import make_planner as original
    if method in ('PDM','IDM','DTPP-603','PLUTO'):
        if method=='PDM':
            planner,pc=original(method,cfg,sc);native_brake=planner._emergency_brake.brake_if_emergency
            planner.emergency_updates=[]
            def record_brake(*args,**kwargs):
                result=native_brake(*args,**kwargs);planner.emergency_updates.append(result is not None);return result
            planner._emergency_brake.brake_if_emergency=record_brake
            return planner,pc
        if method=='IDM':return original(method,cfg,sc)
        from fourthplan.r7_gpu import gpu_slot
        with gpu_slot():planner,pc=original(method,cfg,sc)
        compute=planner.compute_planner_trajectory
        def serial(inp):
            with gpu_slot():return compute(inp)
        planner.compute_planner_trajectory=serial
        return planner,pc
    from fourthplan.r7_pdm_planner import SearchPlanner
    parts=method.split('-')
    mode,budget=parts[:2]
    seed=int(parts[2]) if len(parts)>2 else 603
    pc=OmegaConf.load(GARAGE).pdm_closed_planner
    pc._target_="fourthplan.r7_pdm_planner.SearchPlanner"
    pc.mode=mode;pc.budget=int(budget);pc.seed=seed;pc.log=row['log'];pc.token=row['token']
    pl=instantiate(pc)
    if COLLECT:
        from r7_collect import Collector
        pl.observer=Collector(sc,row,method,COLLECT)
    return pl,pc

def run(row,method,challenge):
    dest=Path('r7/runs')/PANEL/challenge/method/row['token']
    if (dest/'episode.json').exists() or (dest/'algorithm_failure.json').exists():return
    dest.mkdir(exist_ok=True,parents=True);start=time.monotonic()
    planner=None;sim=None;timings=[]
    try:
        cfg=setup_config(dest,challenge);sc=scenario_for(row,cfg)
        planner,pc=make_planner(method,cfg,sc,row)
        compute=planner.compute_trajectory
        def timed_planning(inp):
            tick=time.perf_counter()
            try:return compute(inp)
            finally:timings.append(time.perf_counter()-tick)
        planner.compute_trajectory=timed_planning
        protocol={k:OmegaConf.to_container(cfg[k],resolve=True) for k in ['ego_controller','observation','simulation_metric','metric_aggregator','simulation_time_controller','scenario_builder']}
        protocol['planner']=OmegaConf.to_container(pc,resolve=True);protocol['history_buffer_seconds']=cfg.simulation_history_buffer_duration
        write(dest/'resolved_config.json',protocol)
        obs=instantiate(cfg.observation,scenario=sc)
        setup=SimulationSetup(instantiate(cfg.simulation_time_controller,scenario=sc),obs,instantiate(cfg.ego_controller,scenario=sc),sc)
        sim=Simulation(setup,simulation_history_buffer_duration=cfg.simulation_history_buffer_duration)
        report=SimulationRunner(sim,planner).run()
        assert report.succeeded and setup.time_controller.reached_end()
        assert len(sim.history.data)==sc.get_number_of_iterations()-1,(len(sim.history.data),sc.get_number_of_iterations())
        engine=build_metrics_engines(cfg,[sc])[sc.scenario_type];result=engine.compute(sim.history,sc,method);engine.write_to_files(result)
        by=collections.defaultdict(list)
        for files in result.values():
            for file in files:
                for m in file.metric_statistics:
                    by[m.name].append(construct_dataframe(sc.log_name,sc.scenario_name,sc.scenario_type,method,m))
        frames={k:MetricStatisticsDataFrame(k,pd.concat([pd.DataFrame(q) for q in vals],ignore_index=True)) for k,vals in by.items()}
        agg=build_metrics_aggregators(cfg)[0];agg(frames)
        df=pd.read_parquet(agg.parquet_file)
        scored=df[df.scenario==sc.scenario_name];assert len(scored)==1
        score=float(scored.score.iloc[0]);assert np.isfinite(score)
        hist=sim.history.data
        np.savez_compressed(dest/'observed.npz',rear=[[v.ego_state.rear_axle.x,v.ego_state.rear_axle.y,v.ego_state.rear_axle.heading] for v in hist],
             long_accel_rear=[v.ego_state.dynamic_car_state.rear_axle_acceleration_2d.x for v in hist],
             long_accel_center=[v.ego_state.dynamic_car_state.center_acceleration_2d.x for v in hist],
             lat_accel_center=[v.ego_state.dynamic_car_state.center_acceleration_2d.y for v in hist],
             yaw_rate=[v.ego_state.dynamic_car_state.angular_velocity for v in hist],
             speed=[v.ego_state.dynamic_car_state.speed for v in hist],time_us=[v.ego_state.time_us for v in hist],
             expert=[[e.rear_axle.x,e.rear_axle.y] for e in sc.get_expert_ego_trajectory()])
        write(dest/'episode.json',dict(**row,planner=method,challenge=challenge,status='completed',score_official_episode=score,
            components={k:float(scored[k].iloc[0]) for k in frames if pd.notna(scored[k].iloc[0])},metrics=list(frames),
            iterations=len(hist),interval_s=sc.database_interval,wall_s=time.monotonic()-start,official_parquet=str(agg.parquet_file),
            native_sample_calls=getattr(planner,'native_sample_calls',None),budget=getattr(planner,'ledger',None),native_emergency=getattr(planner,'emergency_updates',None),planner_runtime_s=timings,
            native_tree_fallback=getattr(planner,'native_tree_fallback',None),native_proposals=getattr(planner,'native_proposals',None)))
        print(method,row['token'],len(hist),score,flush=True)
    except Exception as e:
        count=len(list(dest.glob('attempt_*_error.json')))+1
        write(dest/f'attempt_{count}_error.json',dict(error=repr(e),trace=traceback.format_exc(),wall_s=time.monotonic()-start,token=row['token'],planner=method,
            error_telemetry=1,planner_calls_started=len(timings),planner_runtime_s=timings,
            propagated_steps=len(sim.history.data) if sim is not None else None,
            completed_step_budget=getattr(planner,'ledger',None),native_emergency=getattr(planner,'emergency_updates',None),
            native_sample_calls=getattr(planner,'native_sample_calls',None),
            native_tree_fallback=getattr(planner,'native_tree_fallback',None),native_proposals=getattr(planner,'native_proposals',None)))
        raise
    finally:gc.enable();gc.collect()

def main():
    global PANEL,COLLECT
    ap=argparse.ArgumentParser()
    ap.add_argument('panel',choices=['development','training','confirmation','regression','validation'])
    ap.add_argument('challenge',choices=['nr','r']);ap.add_argument('method')
    ap.add_argument('--start',type=int,default=0);ap.add_argument('--end',type=int,default=96)
    ap.add_argument('--collect',default='');ap.add_argument('--shard',type=int,default=0);ap.add_argument('--parts',type=int,default=1)
    a=ap.parse_args();PANEL=a.panel;COLLECT=a.collect
    if PANEL=='confirmation':
        from r7_freeze import verify_freeze
        verify_freeze()
    if PANEL=='regression':rows=json.loads(Path('r6/manifests/cohorts.json').read_text())['smoke']
    else:rows=json.loads((Path('r7/manifests')/(PANEL+'.json')).read_text())
    ch='closed_loop_'+('nonreactive' if a.challenge=='nr' else 'reactive')+'_agents'
    errors=[]
    for row in rows[a.start:a.end][a.shard::a.parts]:
        dest=Path('r7/runs')/PANEL/ch/a.method/row['token'];dest.mkdir(parents=True,exist_ok=True)
        lock=os.open(dest,os.O_RDONLY|os.O_DIRECTORY)
        try:
            fcntl.flock(lock,fcntl.LOCK_EX);run(row,a.method,ch)
        except Exception:
            traceback.print_exc();errors.append(row['token'])
            # A planner failure stays in the common denominator; continue with the next token.
        finally:os.close(lock)
    if errors:raise SystemExit('failed: '+','.join(errors))
if __name__=='__main__':main()
