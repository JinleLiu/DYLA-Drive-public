"""Pin the development-selected contract and models before the first new confirmation outcome."""
import argparse
from functools import lru_cache
from pathlib import Path
from r5_io import read, save, sha
from r8_sources import snapshot
from r6_official import GARAGE

def required(recipe,methods):
    config=Path(f'r8/configs/{recipe}.json')
    files=[config,Path('r8/manifests/confirmation.json'),Path('r8/manifests/development.json'),GARAGE,
           Path('r6/provenance/EXTERNAL_LOCK_R6.json'),Path('r8/provenance/ENVIRONMENT_R8.json'),
           Path('r8/manifests/pi1_bank.json'),Path('r8/manifests/bank_city.json')]
    files+=sorted(Path('src/fourthplan').glob('r8_*.py'))
    files+=list(map(Path,['scripts/r8_official.py','scripts/r8_engine.py','scripts/r8_pluto_service.py','scripts/r8_train.py',
        'scripts/r7_official.py','scripts/r6_official.py','scripts/r6_pluto.py','scripts/r6_dtpp.py',
        'r7/provenance/ENVIRONMENT_R7.json','r6/provenance/pip_freeze.txt','r6/provenance/pluto_freeze.txt',
        'r6/external/pluto/config/planner/pluto_planner.yaml']))
    model_dir=Path(read(config)['model_dir'])
    concurrency=Path('r8/metrics/diagnostics/pluto_concurrency')
    if 4 in read(config)['pool'] and (concurrency/'episode_parity.json').is_file():
        files.extend([Path('scripts/r8_pluto_parallel.py'),concurrency/'throughput.json',concurrency/'episode_parity.json'])
    if any(m.startswith(('Language','NoLanguage','Shuffled')) for m in methods):
        files.append(model_dir/'choice.json')
        choice=read(model_dir/'choice.json')
        calibration=choice.get('deployment_calibration')
        if calibration:
            parent=Path(calibration['original_choice'])
            design=Path(calibration['design'])
            assert sha(parent)==calibration['choice_sha256'] and sha(design)==calibration['design_sha256']
            files.extend([parent,design])
        addition=choice.get('additional_training')
        if addition:
            supplemental=Path(addition['manifest'])
            assert sha(supplemental)==addition['manifest_sha256']
            files.extend([supplemental,Path('r8/configs/interaction_training_study.json')])
    for method in methods:
        if method.startswith(('Language','NoLanguage','Shuffled')):
            family,seed=method.replace('NoPluto','').split('-')
            seeds=('803','804','805') if seed=='Mean3' else (seed,)
            for member in seeds:
                model_info=model_dir/(family+'_'+member+'.json')
                files.extend([model_info,model_dir/read(model_info)['weight']])
            if seed=='Mean3':
                files.append(Path('r8/metrics/diagnostics/seed_consensus/decision.json'))
    return sorted(set(files))

def lock(recipe,methods,reason):
    dest=Path(f'r8/provenance/frozen_{recipe}.json')
    if dest.exists():
        for m in methods:validate(recipe,m)
        return
    assert not any(Path('r8/runs').glob('*/confirmation/*/*/*/config.json'))
    required_dev=['PDM','Fixed',*[m for m in methods if m.startswith(('Language','NoLanguage'))]]
    for pr in ('nr','r'):
        tab=read(f'r8/metrics/cohorts/{recipe}/development/{pr}/table.json')
        for m in required_dev:
            t=read(f'r8/metrics/cohorts/{recipe}/consensus64/{pr}/table.json')[m] if m.endswith('-Mean3') else tab[m]
            assert t['planned']==64 and t['completed']+t['failed']==64
    assert Path(reason).is_file()
    rows=read('r8/manifests/confirmation.json')
    train=read('r8/manifests/bank_city.json')+read('r8/manifests/pi1_bank.json')
    rec=lambda r:r['log'].rsplit('_',2)[0]
    used=set(read('r8/manifests/panel_audit.json')['excluded_recordings'])
    assert len({r['token'] for r in rows})==len(rows)
    assert not (used|{rec(r) for r in train})&{rec(r) for r in rows}
    dependencies=read('r6/provenance/EXTERNAL_LOCK_R6.json')['weights']
    native_weights={}
    for model in ('DTPP','PLUTO'):
        asset=dependencies[model];p=Path(asset['path'])
        assert p.stat().st_size==asset['bytes'] and sha(p)==asset['sha256']
        native_weights[model]=dict(path=str(p),bytes=p.stat().st_size,sha256=asset['sha256'])
    name='confirmation_'+recipe;snapshot(name)
    policy=read(f'r8/configs/{recipe}.json')
    save(dest,dict(recipe=recipe,methods=methods,selection=reason,reason_sha256=sha(reason),
          ticks=policy['ticks'],pool=policy['pool'],source=read(f'r8/provenance/{name}/sources.json')['commit'],
          tokens=[r['token'] for r in rows],external_weights=native_weights,
          files={str(x):sha(x) for x in required(recipe,methods)}))

@lru_cache(maxsize=4)
def validate(recipe,method):
    frozen=read(f'r8/provenance/frozen_{recipe}.json')
    assert method in frozen['methods'] and frozen['recipe']==recipe
    for path,expected in frozen['files'].items():
        assert sha(path)==expected,'Frozen input changed: '+path

if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('recipe');a.add_argument('reason');a.add_argument('methods',nargs='+')
    b=a.parse_args();lock(b.recipe,b.methods,b.reason)
