"""Check the source manifest and four CPU interface invariants."""
from pathlib import Path
import json,hashlib,sys
import numpy as np
root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root/'src'))
from dyla_drive.grounding import validate,prompts,geometry_facts
from dyla_drive.arrival import plan_speed,FROZEN
from dyla_drive.route import route_comparison
manifest=json.loads((root/'docs/source_identity.json').read_text())
for rel,expected in manifest.items():
    assert hashlib.sha256((root/'research_source'/rel).read_bytes()).hexdigest()==expected,rel
p=validate(json.loads((root/'examples/two_strips.json').read_text()));m,order=prompts(p)
assert [t['handle'] for t in order]==['amber','blue'] and geometry_facts(p)==[10.,4.]
assert prompts(dict(p,available_targets=list(reversed(p['available_targets']))))== (m,order)
assert 'Second has a 4.0 metre gap' in m[1]['content']
t=np.linspace(0,4,41); arc=t*8.; d,v,a=plan_speed(t,arc,np.full_like(t,8),arc,7.,0.,9.,17.,FROZEN,None,True)
assert len(d)==len(v)==41 and np.all(np.diff(d)>=0) and np.all(v>=0)
assert np.max(np.abs(np.diff(a)/np.diff(t)))<=FROZEN['jerk']+1e-10
assert route_comparison({'anchor':'A','numeric':'A'}) is None
print(f'{len(manifest)} native source hashes and CPU interface checks passed.')
