"""R8 shared nuPlan runner; recover whole cases, retain original failures and raw metrics."""
import argparse,fcntl,gc,gzip,hashlib,json,os,time,traceback
from pathlib import Path
import numpy as np
from omegaconf import OmegaConf
from r5_io import read,save,sha
from r8_engine import create,advance,finish,dynamics,seed,challenge

def packed(path,obj):
    stage=Path(os.environ['TMPDIR'])/(path.name+str(os.getpid()))
    with gzip.open(stage,'wt',encoding='utf-8') as f:json.dump(obj,f,separators=(',',':'),allow_nan=False)
    os.replace(stage,path)
def reuse(row,protocol,method,dest):
    if method not in ('PDM','PLUTO','DTPP-603','IDM'):return False
    for fold in ('development','confirmation'):
        base=Path('r7/runs')/fold/challenge(protocol)/method/row['token']
        if not base.exists():continue
        prior=base/'episode.json';bad=base/'algorithm_failure.json'
        if prior.exists():
            e=read(prior);assert all(row[k]==e[k] for k in ('token','log','db','start_time_us','type'))
            assert e['challenge']==challenge(protocol) and e['planner']==method
            source=next((base/'metrics').glob('*.pickle.temp'))
            save(dest/'episode.json',dict(row=row,method=method,status='completed',protocol=protocol,
                score=e['score_official_episode'],components=e['components'],iterations=e['iterations'],raw=str(source),
                native_source=str(prior),native_sha256=sha(prior),config=str(base/'resolved_config.json'),raw_sha256=sha(source)))
            return True
        if bad.exists():
            save(dest/'failure.json',dict(row=row,method=method,protocol=protocol,status='failed',native_source=str(bad),reason=read(bad)))
            return True
    return False
def reuse_development(row,protocol,method,dest,recipe_id):
    # fast is a fixed prefix of development; both use exactly the same input and recipe.
    recipes=[recipe_id];config=read(f'r8/configs/{recipe_id}.json')
    parent=config.get('same_physics_as')
    if parent and method in ('PDM','PLUTO','DTPP-603','IDM','Fixed','Original','PairOnly','Native'):
        ref=read(f'r8/configs/{parent}.json')
        assert all(config[k]==ref[k] for k in ('version','ticks','pool','candidate_random_seed'))
        assert config.get('admit_replayed_constraints',False)==ref.get('admit_replayed_constraints',False)
        recipes.append(parent)
    if recipe_id=='v3_collect' and method in ('Original','Fixed'):
        label='original' if method=='Original' else 'numeric'
        witness=Path('r8/metrics/checks')/('repaired_'+label+'_recipe_identity.json')
        if witness.is_file():
            proof=read(witness);sibling=read('r8/configs/v3.json')
            policy=lambda x:{k:v for k,v in x.items() if k not in ('selection','model_dir','same_physics_as')}
            assert sibling['same_physics_as']==recipe_id and policy(config)==policy(sibling)==proof['policy']
            assert proof['rows'] and proof['max_component']==proof['max_position']==0.
            recipes.append('v3')
    seen_panels=('fast','development','diagnostic','seeds','source_diagnostic','consensus8','consensus24',
                 'consensus64','order_diagnostic','comfort_pair')
    for other in [Path('r8/runs')/version/panel/protocol/method/row['token']
                  for version in recipes for panel in seen_panels]:
        if other==dest:continue
        for name in ('episode.json','failure.json'):
            path=other/name
            if not path.exists():continue
            record=read(path)
            assert record['protocol']==protocol and record['method']==method
            assert all(row[key]==record['row'][key] for key in ('token','db','log','type','start_time_us'))
            record['prior_run']=record.get('prior_run',str(path))
            record['prior_sha256']=sha(record['prior_run'])
            save(dest/name,record)
            return True
    return False
def run_case(row,panel,protocol,method,recipe_id,external_reuse=True,*,fresh=False):
    dest=Path('r8/runs')/recipe_id/panel/protocol/method/row['token']
    dest.mkdir(parents=True,exist_ok=True)
    fd=os.open(dest,os.O_RDONLY|os.O_DIRECTORY);pl=None
    try:
        fcntl.flock(fd,fcntl.LOCK_EX)
        if any((dest/name).exists() for name in ('episode.json','failure.json')):return
        if panel!='confirmation' and not fresh:
            if reuse_development(row,protocol,method,dest,recipe_id):return
            if external_reuse and reuse(row,protocol,method,dest):return
        recipe=read('r8/configs/'+recipe_id+'.json')
        if panel=='confirmation':
            from r8_freeze import validate
            validate(recipe_id,method)
        seed();t=time.monotonic();cfg,sc,sim,pl=create(row,protocol,dest,method,recipe)
        config={k:OmegaConf.to_container(cfg[k],resolve=True) for k in ('ego_controller','observation','simulation_metric','metric_aggregator','simulation_time_controller','scenario_builder')}
        save(dest/'config.json',config)
        while sim.is_simulation_running():advance(sim,pl)
        metric=finish(cfg,sc,sim,method,dest,True); motions=dynamics(sim)
        np.savez_compressed(dest/'motions.npz',states=motions)
        packed(dest/'series.json.gz',metric.pop('series'))
        if hasattr(pl,'events'):packed(dest/'options.json.gz',dict(events=pl.events,ticks=pl.ticklog))
        raw=next((dest/'metrics').glob('*.pickle.temp'))
        service=getattr(getattr(pl,'rpc',None),'endpoint',None)
        save(dest/'episode.json',dict(row=row,method=method,status='completed',protocol=protocol,
              raw=str(raw),raw_sha256=sha(raw),config=str(dest/'config.json'),elapsed=time.monotonic()-t,
              **({'option_pluto_runtime':service} if service is not None else {}),**metric))
    except Exception as e:
        errors=len(list(dest.glob('error_*.json')))+1
        save(dest/f'error_{errors}.json',dict(reason=repr(e),trace=traceback.format_exc()))
        if (method=='PLUTO' and 'zero-size array' in str(e)) or errors>=2:
            save(dest/'failure.json',dict(row=row,method=method,protocol=protocol,status='failed',reason=repr(e),attempts=errors))
        raise
    finally:
        if pl is not None and hasattr(pl,'close'):pl.close()
        os.close(fd);gc.enable();gc.collect()

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('panel');ap.add_argument('protocol');ap.add_argument('method')
    ap.add_argument('--recipe',default='v1');ap.add_argument('--start',type=int,default=0);ap.add_argument('--end',type=int,default=999)
    ap.add_argument('--parts',type=int,default=1);ap.add_argument('--shard',type=int,default=0);a=ap.parse_args()
    rows=read('r8/manifests/'+a.panel+'.json');bad=[]
    from r8_capacity import cpu_slot
    for row in rows[a.start:a.end][a.shard::a.parts]:
        existing=Path('r8/runs')/a.recipe/a.panel/a.protocol/a.method/row['token']
        if any((existing/name).is_file() for name in ('episode.json','failure.json')):continue
        try:
            # A fresh branch group and another policy each get a turn between whole episodes.
            with cpu_slot():run_case(row,a.panel,a.protocol,a.method,a.recipe)
        except Exception as exc:bad.append((row['token'],repr(exc)));traceback.print_exc()
    if bad:raise SystemExit(str(bad))
