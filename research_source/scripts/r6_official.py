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

def setup_config(target,challenge='closed_loop_nonreactive_agents'):
    for k,v in [('NUPLAN_DATA_ROOT',DATA),('NUPLAN_MAPS_ROOT',DATA/'maps'),('NUPLAN_EXP_ROOT',target.resolve())]:
        os.environ[k]=str(v)
    with initialize_config_dir(config_dir=str(ROOT),version_base='1.1'):
        return compose(config_name='default_simulation',overrides=['+simulation='+challenge,'planner=idm_planner','worker=sequential',
            'experiment_uid=R6','output_dir='+str(target.resolve()),'scenario_builder.data_root='+str(DATA/'data/cache/mini')])

def scenario_for(row,cfg):
    b=cfg.scenario_builder
    return NuPlanScenario(str(DATA/'data/cache/mini'),str(Path(row['db']).resolve()),row['token'],row['start_time_us'],row['type'],
                         str(DATA/'maps'),b.map_version,row['map'],instantiate(b.scenario_mapping).get_extraction_info(row['type']),instantiate(b.vehicle_parameters))

def make_planner(method,cfg,sc=None):
    if method=='Uniform-World':
        from fourthplan.r6_world_planner import WorldUniformPlanner
        pl=WorldUniformPlanner();return pl,OmegaConf.create(dict(method=method,raw_budget=12,forecast='batched independent frozen vehicle + CV other or unavailable',weight_sha256=pl.provider.world.digest,returned_dynamics='geometry v2'))
    if method.endswith('-Geometry'):
        from fourthplan.r6_kinematics import GeometryPlanner
        name=method.split('-')[0];return GeometryPlanner(name),OmegaConf.create(dict(method=name,raw_budget=12,prediction='shared_CV',returned_dynamics='derived from realized rear-axle positions v2',stage='base'))
    if method=='PLUTO':
        from r6_pluto import create
        return create(sc)
    if method=='IDM':return instantiate(cfg.planner.idm_planner),cfg.planner.idm_planner
    if method=='PDM':
        pc=OmegaConf.load(GARAGE).pdm_closed_planner
        return instantiate(pc),pc
    if method=='CEM':
        from fourthplan.r6_cem import CEMPlanner
        return CEMPlanner(),OmegaConf.create(dict(method='CEM',generations=2,population=6,elites=2,clipped_normal=True,seed=603,rollouts=12))
    if method in ('DTPP','DTPP-603'):
        from r6_dtpp import create
        return create(603 if method=='DTPP-603' else None)
    from fourthplan.r6_planner import DylaPlanner
    return DylaPlanner(method),OmegaConf.create({'method':method,'raw_budget':12,'prediction':'shared_CV'})

def run(row,method,challenge):
    dest=Path('r6/runs')/challenge/method/row['token']
    if (dest/'episode.json').exists():return
    dest.mkdir(exist_ok=True,parents=True);start=time.monotonic()
    try:
        cfg=setup_config(dest,challenge);sc=scenario_for(row,cfg)
        planner,pc=make_planner(method,cfg,sc)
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
             speed=[v.ego_state.dynamic_car_state.speed for v in hist],time_us=[v.ego_state.time_us for v in hist],
             expert=[[e.rear_axle.x,e.rear_axle.y] for e in sc.get_expert_ego_trajectory()])
        write(dest/'episode.json',dict(**row,planner=method,challenge=challenge,status='completed',score_official_episode=score,
            components={k:float(scored[k].iloc[0]) for k in frames if pd.notna(scored[k].iloc[0])},metrics=list(frames),
            iterations=len(hist),interval_s=sc.database_interval,wall_s=time.monotonic()-start,official_parquet=str(agg.parquet_file),
            native_sample_calls=getattr(planner,'native_sample_calls',None),budget=getattr(planner,'ledger',None),native_emergency=getattr(planner,'emergency_updates',None),planner_runtime_s=getattr(planner,'_compute_trajectory_runtimes',[])))
        print(method,row['token'],len(hist),score,flush=True)
    except Exception as e:
        count=len(list(dest.glob('attempt_*_error.json')))+1
        write(dest/f'attempt_{count}_error.json',dict(error=repr(e),trace=traceback.format_exc(),wall_s=time.monotonic()-start,token=row['token'],planner=method))
        raise
    finally:gc.enable();gc.collect()
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--method',required=True);ap.add_argument('--end',type=int,default=2);ap.add_argument('--start',type=int,default=0)
    ap.add_argument('--challenge',default='closed_loop_nonreactive_agents');ap.add_argument('--shard',type=int,default=0);ap.add_argument('--parts',type=int,default=1)
    a=ap.parse_args();rows=json.loads(Path('r6/manifests/cohorts.json').read_text())['smoke'][a.start:a.end];errors=[]
    for r in rows[a.shard::a.parts]:
        try:
            work=Path('r6/runs')/a.challenge/a.method/r['token'];work.mkdir(parents=True,exist_ok=True)
            lock=os.open(work,os.O_RDONLY|os.O_DIRECTORY)
            try:
                fcntl.flock(lock,fcntl.LOCK_EX);run(r,a.method,a.challenge)
            finally:os.close(lock)
        except Exception as e:
            traceback.print_exc();errors.append(r['token'])
            if len(errors)>=2 and len(rows)<=2:break
    if errors:raise SystemExit('failed tokens '+','.join(errors))
if __name__=='__main__':main()
