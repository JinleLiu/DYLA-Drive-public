"""Restartable official matrix on one host. Each child keeps its run_checked receipt."""
import argparse,collections,datetime,hashlib,json,os,subprocess,sys,tempfile,time
from pathlib import Path
import psutil
def read(p):return json.loads(Path(p).read_text())
def live():
    busy=0;tags=set();wrappers={};active_parents=set()
    for pr in psutil.process_iter(['cmdline','ppid']):
        try:
            cmd=pr.info['cmdline'] or []
            if len(cmd)<2 or 'python' not in Path(cmd[0]).name:continue
            if cmd[1] in ['scripts/r7_collect.py','scripts/r7_tracking_check.py','scripts/r7_train.py','scripts/r7_parity.py']:busy+=1
            if cmd[1]=='scripts/r7_official.py':
                busy+=1;tags.add(tuple(cmd[2:5]));active_parents.add(pr.info['ppid'])
            elif cmd[1]=='scripts/run_checked.py' and 'scripts/r7_official.py' in cmd:
                start=cmd.index('scripts/r7_official.py')+1
                wrappers[pr.pid]=tuple(cmd[start:start+3])
        except (psutil.NoSuchProcess,psutil.AccessDenied):pass
    for pid,tag in wrappers.items():
        tags.add(tag)
        if pid not in active_parents:busy+=1
    return busy,tags
def add_tasks(panel):
    plan=read('r7/manifests/comparison_plan.json');tasks=[]
    def add(pr,m,n,start=0):tasks.append((panel,pr,m,start,n))
    for protocol in ('nr','r'):
        if panel=='confirmation':
            for m in plan['confirmation']:add(protocol,m,128)
        else:
            for m in ['Uniform-30','CEM-30','Feedback-30','PDM','IDM','DTPP-603','PLUTO','DYLA-30','NoLanguage-30','LanguagePrior-30']:
                add(protocol,m,20)
            for m in ['Uniform-30','CEM-30','Feedback-30','PDM','IDM','DTPP-603','PLUTO','DYLA-30','NoLanguage-30','LanguagePrior-30']:
                add(protocol,m,len(plan['development_tokens']),20)
    if panel=='development':
        for m in ('DYLA-15','Uniform-15'):
            add('nr',m,len(plan['development_tokens']))
        for b in (5,15,60):
            for m in ['Uniform','DYLA']:add('nr',m+'-'+str(b),12)
        for s in (604,605):
            for m in ('DYLA','NoLanguage','CEM','Uniform'):add('nr',f'{m}-30-{s}',20)
    else:
        freeze=Path('r7/provenance/CONFIRMATION_FREEZE.json')
        if freeze.is_file() and read(freeze).get('deployment_budget',30)==15:
            for protocol in ('nr','r'):
                for m in ('Uniform-15','DYLA-15'):
                    add(protocol,m,len(plan['confirmation_tokens']))
        sensitivity=read('r7/manifests/confirmation_seeds.json')
        assert sensitivity['tokens']==plan['confirmation_tokens'][:len(sensitivity['tokens'])]
        for protocol in sensitivity['protocols']:
            for seed in sensitivity['seeds'][1:]:
                for method in sensitivity['methods']:
                    add(protocol,f"{method}-{sensitivity['budget']}-{seed}",len(sensitivity['tokens']))
    return tasks
def status_dir(panel,ch,m,r):
    return Path('r7/runs')/panel/('closed_loop_'+('nonreactive' if ch=='nr' else 'reactive')+'_agents')/m/r['token']
def final(d):
    if (d/'episode.json').exists() or (d/'algorithm_failure.json').exists():return True
    errors=sorted(d.glob('attempt_*_error.json'))
    if errors:
        e=read(errors[-1])
        # Native planner numerical/empty candidate failures are outcomes; leave shared protocol intact.
        if ('pluto' in e.get('trace','') and 'zero-size array' in e['error']) or len(errors)>=2:
            reason='native empty candidate set' if 'zero-size' in e['error'] else 'persistent after one retry; see attempts'
            category='planner' if reason.startswith('native') else ('infrastructure' if any(k in e['error'] for k in ('FileNotFound','MemoryError','out of memory','No space','Connection','database is locked')) else 'unclassified')
            with tempfile.NamedTemporaryFile(mode='w',dir=os.environ['TMPDIR'],delete=False) as fp:
                json.dump(dict(attempts=[p.name for p in errors],error=e['error'],reason=reason,category=category),fp)
            os.replace(fp.name,d/'algorithm_failure.json')
            return True
    return False
def main():
    ap=argparse.ArgumentParser();ap.add_argument('panel');ap.add_argument('--workers',type=int,default=9)
    ap.add_argument('--resume-hours',type=float,help='Newly authorized continuation window measured from this invocation, in hours.')
    a=ap.parse_args()
    if a.resume_hours is not None and not 0<a.resume_hours<=24:ap.error('--resume-hours must be in (0,24]')
    jobs=add_tasks(a.panel);rows=read(f'r7/manifests/{a.panel}.json')
    root=Path('r7/resources/queue');root.mkdir(parents=True,exist_ok=True);children={};terminal=set()
    start=read('r7/provenance/inputs.json')['start_local_run'].split('_')[0]
    deadline=datetime.datetime.strptime(start,'%Y%m%dT%H%M%SZ').replace(tzinfo=datetime.timezone.utc).timestamp()+23.5*3600
    if a.resume_hours is not None:deadline=time.time()+a.resume_hours*3600
    while len(terminal)<len(jobs):
        if time.time()>deadline:break
        busy,tags=live()
        for p,(fd,tag) in list(children.items()):
            if p.poll() is not None:
                fd.close();del children[p]
            elif tag not in tags:
                # Reserve the launch immediately, even while run_checked is walking the disk.
                tags.add(tag);busy+=1
        for idx,(panel,ch,m,start,end) in enumerate(jobs):
            if idx in terminal:continue
            if a.panel=='confirmation' and not Path('r7/provenance/CONFIRMATION_FREEZE.json').exists():continue
            mode=m.split('-')[0];seed=int(m.split('-')[2]) if len(m.split('-'))>2 else 603
            if mode in ('DYLA','NoLanguage','LanguagePrior') and not Path(f'r7/models/frozen/{("DYLA" if mode=="LanguagePrior" else mode)}_{seed}.json').exists():continue
            dirs=[status_dir(panel,ch,m,r) for r in rows[start:end]]
            pending=[start+i for i,d in enumerate(dirs) if not final(d)]
            if not pending:terminal.add(idx);continue
            tag=(panel,ch,m)
            if busy>=a.workers or tag in tags:continue
            # At most two resident external models; their GPU forwards are mutually exclusive.
            if m in ('DTPP-603','PLUTO') and sum(t[2] in ('DTPP-603','PLUTO') for t in tags)>=2:continue
            left=pending[0];right=min(end,left+5)
            fd=(root/f'{panel}_{ch}_{m}_{left}_{int(time.time())}.log').open('w')
            p=subprocess.Popen(['bash','scripts/run_r7.sh',panel,ch,m,'--start',str(left),'--end',str(right)],stdin=subprocess.DEVNULL,stdout=fd,stderr=subprocess.STDOUT)
            children[p]=(fd,tag);tags.add(tag);busy+=1
        time.sleep(6)
    for p,(fd,_) in children.items():p.wait();fd.close()
if __name__=='__main__':main()
