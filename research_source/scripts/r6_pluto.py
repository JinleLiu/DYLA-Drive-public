"""Upstream PLUTO with render disabled; only the scenario type is exposed to the planner."""
import hashlib,sys
from pathlib import Path
from types import SimpleNamespace
from hydra.utils import instantiate
from omegaconf import OmegaConf
import torch

def create(scenario):
    root=Path('r6/external/pluto').resolve();sys.path.insert(0,str(root))
    from src.planners import pluto_planner
    cfg=OmegaConf.load(root/'config/planner/pluto_planner.yaml').pluto_planner
    cfg.planner_ckpt=str(Path('r6/external/pluto_weights/pluto_1M_aux_cil_m12_ori.ckpt').resolve())
    cfg.render=False
    def tensors_only(path):
        d=torch.load(path,map_location='cpu',weights_only=True)
        return {k.removeprefix('model.'):v for k,v in d['state_dict'].items()}
    pluto_planner.load_checkpoint=tensors_only
    settings={k:v for k,v in cfg.items() if k not in ('_target_','_convert_','planner')}
    planner=pluto_planner.PlutoPlanner(instantiate(cfg.planner),scenario=SimpleNamespace(scenario_type=scenario.scenario_type),**settings)
    record=OmegaConf.to_container(cfg,resolve=True)
    record['metadata_only']=['scenario_type'];record['strict_state_dict']=True
    record['checkpoint_sha256']=hashlib.sha256(Path(cfg.planner_ckpt).read_bytes()).hexdigest()
    # Count the native emergency branch without changing its returned trajectory or scoring rule.
    base=planner._emergency_brake.brake_if_emergency;planner.emergency_updates=[]
    def counted(*args,**kwargs):
        result=base(*args,**kwargs);planner.emergency_updates.append(result is not None);return result
    planner._emergency_brake.brake_if_emergency=counted
    return planner,OmegaConf.create(record)
