"""Original nuPlan initialization, simulation, metrics and aggregation shared by branches and deployment."""
from collections import defaultdict
import gc,json,os,random
from pathlib import Path
import numpy as np
import pandas as pd
from hydra.utils import instantiate
from omegaconf import OmegaConf
from r6_official import setup_config,scenario_for,GARAGE
from r5_io import save,read
from nuplan.planning.simulation.simulation import Simulation
from nuplan.planning.simulation.simulation_setup import SimulationSetup
from nuplan.planning.script.builders.metric_builder import build_metrics_engines
from nuplan.planning.script.builders.metric_aggregator_builder import build_metrics_aggregators
from nuplan.planning.metrics.metric_dataframe import MetricStatisticsDataFrame
from nuplan.planning.metrics.metric_engine import construct_dataframe

def challenge(protocol):return 'closed_loop_'+('nonreactive' if protocol=='nr' else 'reactive')+'_agents'

def create(row,protocol,directory,method,recipe):
    directory.mkdir(parents=True,exist_ok=True)
    cfg=setup_config(directory,challenge(protocol));sc=scenario_for(row,cfg)
    setup=SimulationSetup(instantiate(cfg.simulation_time_controller,scenario=sc),instantiate(cfg.observation,scenario=sc),
                          instantiate(cfg.ego_controller,scenario=sc),sc)
    sim=Simulation(setup,simulation_history_buffer_duration=cfg.simulation_history_buffer_duration)
    if method in ('PDM','PLUTO','DTPP-603','IDM'):
        from r7_official import make_planner
        pl,_=make_planner(method,cfg,sc,row)
    else:
        pc=OmegaConf.load(GARAGE).pdm_closed_planner
        pc._target_='fourthplan.r8_option_policy.OptionPlanner'
        pl=instantiate(pc)
        model=None
        if method in ('Language-Mean3','NoLanguage-Mean3'):
            from fourthplan.r8_mean_critic import MeanCritic
            model=MeanCritic(recipe['model_dir'],method)
        elif method.startswith(('Language','NoLanguage','Shuffled')):
            from fourthplan.r8_critic import Critic
            model=Critic.load(recipe['model_dir'],method)
        pl.configure(row,method,recipe,model)
    pl.initialize(sim.initialize())
    return cfg,sc,sim,pl

def advance(sim,pl):
    inp=sim.get_planner_input()
    sim.propagate(pl.compute_trajectory(inp))

def finish(cfg,sc,sim,method,directory,raw=False):
    hist=sim.history.data
    assert not sim.is_simulation_running() and len(hist)==sc.get_number_of_iterations()-1
    engine=build_metrics_engines(cfg,[sc])[sc.scenario_type]
    result=engine.compute(sim.history,sc,method)
    if raw:engine.write_to_files(result)
    frames={};components={};series={}
    for f in result.values():
        for file in f:
            for m in file.metric_statistics:
                data=construct_dataframe(sc.log_name,sc.scenario_name,sc.scenario_type,method,m)
                if m.name in ('time_to_collision_within_bound','ego_lon_acceleration','ego_lon_jerk','ego_progress_along_expert_route'):
                    seq=data['time_series_values'][0]
                    series[m.name]=[] if seq is None else [round(float(v),5) if np.isfinite(v) else None for v in seq]
                frames[m.name]=MetricStatisticsDataFrame(m.name,pd.DataFrame(data))
    agg=build_metrics_aggregators(cfg)[0]
    directory.mkdir(parents=True,exist_ok=True)
    agg._parquet_file=directory/'official.parquet'
    agg(frames)
    df=pd.read_parquet(agg.parquet_file)
    row=df[df.scenario==sc.scenario_name].iloc[0]
    for k in frames:
        if pd.notna(row[k]):components[k]=float(row[k])
    assert len(components)==8
    return dict(score=float(row.score),components=components,series=series,iterations=len(hist),scenario_iterations=sc.get_number_of_iterations(),
                joint_config=OmegaConf.to_container(cfg.metric_aggregator,resolve=True))

def dynamics(sim):
    return np.array([[q.ego_state.time_us,*q.ego_state.rear_axle.serialize(),q.ego_state.dynamic_car_state.speed,
                      q.ego_state.dynamic_car_state.center_acceleration_2d.x] for q in sim.history.data])

def seed():
    random.seed(8803);np.random.seed(8803)
