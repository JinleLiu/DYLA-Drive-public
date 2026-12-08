"""Freeze model, code, configuration and panel after the common development matrix is complete."""
import argparse,hashlib,json,os,subprocess,time
from pathlib import Path
from r5_io import read,save,sha
FREEZE=Path('r7/provenance/CONFIRMATION_FREEZE.json')
def inputs():
    files=[*Path('src/fourthplan').glob('r7_*.py'),*Path('r7/models/frozen').glob('*.json'),
      *map(Path,['scripts/r7_official.py','scripts/r7_collect.py','scripts/r7_train.py','scripts/r7_teacher.py','scripts/r7_aggregate.py',
      'scripts/r7_freeze.py','scripts/r7_queue.py','scripts/r6_official.py','scripts/r6_pluto.py','scripts/r6_dtpp.py','scripts/run_r7.sh',
      'r6/provenance/EXTERNAL_LOCK_R6.json','r7/manifests/confirmation.json','r7/manifests/development.json','r7/manifests/comparison_plan.json',
      'r7/configs/panel_rule.json','r7/manifests/confirmation_seeds.json','r6/external/garage/tuplan_garage/planning/script/config/simulation/planner/pdm_closed_planner.yaml'])]
    for p in ('r7/configs/METHOD_SPEC_R7.json','r7/provenance/COST_CHOICE.json'):
        if Path(p).exists():files.append(Path(p))
    return {str(p):sha(p) for p in sorted(files)}
def verify_freeze():
    frozen=read(FREEZE);assert frozen['sha256']==inputs(),'R7 code/weights/confirmation manifest changed after freeze'
    verify_native_source()
def verify_native_source():
    expected=read('r7/provenance/ENVIRONMENT_R7.json')['pdm_source_sha256']
    digest=hashlib.sha256(json.dumps(expected,sort_keys=True,separators=(',',':')).encode()).hexdigest()
    assert digest==read('r7/configs/METHOD_SPEC_R7.json')['pdm_source_table_sha256']
    assert all(sha(p)==h for p,h in expected.items()),'Native PDM source differs from the pinned implementation'
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--wait',action='store_true');a=ap.parse_args()
    if FREEZE.exists():verify_freeze();return
    plan=read('r7/manifests/comparison_plan.json');rows=read('r7/manifests/development.json')
    from r7_queue import status_dir,final
    while True:
        missing=[(ch,m,r['token']) for ch in ['nr','r'] for m in plan['development_'+ch] for r in rows if not final(status_dir('development',ch,m,r))]
        if not missing and Path('r7/models/frozen/decision.json').exists():break
        if not a.wait:raise SystemExit(f'{len(missing)} development cells pending')
        time.sleep(30)
    from r7_queue import add_tasks,live
    for _,ch,method,left,right in add_tasks('development'):
        while any(not final(status_dir('development',ch,method,r)) for r in rows[left:right]):
            if not a.wait:raise SystemExit(f'development pending: {method} {ch}')
            time.sleep(20)
    while live()[0]:
        if not a.wait:raise SystemExit('waiting for exclusive timing window')
        time.sleep(15)
    def checked(label,*args):
        subprocess.run(['.venv/bin/python','scripts/run_checked.py','--label','R7_'+label,'--',os.sys.executable,*args],check=True)
    checked('PRECONFIRM_LATENCY','scripts/r7_latency.py')
    checked('FULL_DEV_COST','scripts/r7_aggregate.py','development','nr','--n',str(len(rows)),'--methods','PDM','Uniform-15','DYLA-15','Uniform-30','DYLA-30')
    cost=read(f'r7/metrics/cohorts/development/nr/budget_15_{len(rows)}/table.json')
    timing=read('r7/metrics/latency.json')['methods']
    full=all(cost[k]['completed']==len(rows) for k in ('DYLA-15','DYLA-30'))
    pick=15 if full and cost['DYLA-15']['official_aggregate']>=cost['DYLA-30']['official_aggregate'] and timing['DYLA-15']['end_to_end_seconds']['p95']<timing['DYLA-30']['end_to_end_seconds']['p95'] else 30
    save('r7/provenance/COST_CHOICE.json',dict(deployment_budget=pick,complete=full,main_budget=30,
        rows={m:cost[m] for m in ['DYLA-15','DYLA-30']},exclusive_seconds={m:timing[m]['end_to_end_seconds'] for m in ['DYLA-15','DYLA-30']},
        rule='B15 only if both full NR panels complete, official aggregate at least B30 and exclusive p95 lower. B30 controls retained in all cases.'))
    for ch in ('nr','r'):
        subprocess.run([os.sys.executable,'scripts/r7_aggregate.py','development',ch],check=True)
    verify_native_source()
    save(FREEZE,dict(utc=time.time(),sha256=inputs(),seed=603,main_extra_budget=30,aux_budget=15,deployment_budget=pick,
        main_methods=plan['confirmation'],source='predeclared three families with complete PDM; Uniform uses scrambled Sobol prefixes; CEM is adaptive',
        deployment_choice=read('r7/models/frozen/decision.json'),code_note='Per-file working tree snapshot; run verification before each confirmation process.'))
if __name__=='__main__':main()
