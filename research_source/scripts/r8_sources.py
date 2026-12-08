"""Freeze auditable R8 working sources in an isolated git bundle without staging other research."""
import argparse,os,subprocess
from pathlib import Path
from r5_io import sha,save
from r6_official import GARAGE

def snapshot(name):
    dest=Path('r8/provenance')/name
    if (dest/'sources.json').exists():return
    dest.mkdir(parents=True,exist_ok=True)
    tmp=Path(os.environ['TMPDIR'])/('source_'+name+'.git')
    subprocess.run(['git','init','--bare',str(tmp)],check=True,capture_output=True)
    files=sorted({*Path('scripts').glob('r8_*.py'),*Path('src/fourthplan').glob('r8_*.py'),
                  *Path('r8/configs').glob('*.json'),*Path('scripts').glob('verify_r8.py'),Path('scripts/run_checked.py'),GARAGE})
    env=dict(os.environ,GIT_AUTHOR_NAME='DYLA Research',GIT_AUTHOR_EMAIL='research@localhost',GIT_COMMITTER_NAME='DYLA Research',GIT_COMMITTER_EMAIL='research@localhost')
    def git(*args):return subprocess.check_output(['git','--git-dir',str(tmp),'--work-tree',str(Path.cwd()),*args],env=env,text=True).strip()
    git('add','-f','--',*map(str,files));commit=git('commit-tree',git('write-tree'),'-m','DYLA R8 '+name)
    git('update-ref','refs/heads/codex/r8-'+name,commit);bundle=(dest/'SOURCE_R8.bundle').resolve();git('bundle','create',str(bundle),'refs/heads/codex/r8-'+name)
    git('bundle','verify',str(bundle));save(dest/'sources.json',dict(name=name,commit=commit,bundle_sha256=sha(bundle),files={str(p):sha(p) for p in files}))
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('name');snapshot(a.parse_args().name)
