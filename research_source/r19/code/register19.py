"""Freeze only metadata and pre-existing exposure markers, before any R19 rollout."""
import hashlib
import json
import sqlite3
import time
from collections import defaultdict
from pathlib import Path

def read(p):
    return json.loads(Path(p).read_bytes())
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''): h.update(block)
    return h.hexdigest()
def key(*parts):
    return hashlib.sha256('/'.join(map(str,parts)).encode()).hexdigest()
def put(p,d):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_suffix(p.suffix+'.writing');tmp.write_text(json.dumps(d,indent=2,ensure_ascii=False,allow_nan=False)+'\n');tmp.replace(p)
def register():
    files=['r17/registration/historic.json','r17/registration/design.json','r17/registration/natural.json','r18/registration/fresh32.json','r18/registration/exclusions.json']
    hist,design,old,fresh,ex=map(read,files)
    sealed=set(ex['sealed']['hashes'])
    assert len(sealed)==28
    forbidden={x['recording'] for x in [*old['rows'],*fresh['rows'],*hist['dev']]}
    order=defaultdict(dict);rejected=[];seen={}
    allowed=('log','recording','map','db','token','type','start_time_us','split')
    for src,entries in [(files[0],hist['train']),(files[1],[obj['row'] for obj in design['rows']])]:
        for r in entries:
            row={k:r[k] for k in allowed if k in r}
            log=row['log'];parent=log.rsplit('_',2)[0]
            assert parent==row['recording']
            if parent in forbidden or key(parent) in sealed or r.get('split')!='train':
                rejected.append(dict(row=row,reason='excluded parent or partition'));continue
            p=Path(row['db'])
            if not p.is_file():rejected.append(dict(row=row,reason='missing DB'));continue
            with sqlite3.connect(p.resolve().as_uri()+'?immutable=1&mode=ro',uri=True) as c:
                matches=c.execute('select p.timestamp,t.type from lidar_pc p left join scenario_tag t on p.token=t.lidar_pc_token where p.token=?',(bytes.fromhex(row['token']),)).fetchall()
                city=c.execute('select map_version from log').fetchone()[0]
            if not matches or city!=row['map']:raise ValueError(row)
            if row['type'] not in ('unknown','unclassified') and not any(v[1]==row['type'] for v in matches):
                raise ValueError((row,matches))
            row['start_time_us']=matches[0][0]
            row['registered_sources']=sorted(set([src]+order[parent].get(row['token'],{}).get('registered_sources',[])))
            order[parent][row['token']]=row
    by_city=defaultdict(list)
    for par,options in order.items():
        best=min(options.values(),key=lambda r:(key(19031,par,r['token']),r['token']))
        by_city[best['map']].append(best)
    cities=sorted(by_city)
    for c in cities:by_city[c].sort(key=lambda r:(key(19031,c,r['recording']),r['recording']))
    assert len(cities)==4 and min(map(len,by_city.values()))>=6
    lineup=[row for i in range(max(map(len,by_city.values()))) for c in cities for row in by_city[c][i:i+1]]
    for row in lineup:
        p=row['db']
        if p not in seen:seen[p]=sha(p)
        row['db_sha256']=seen[p]
    dest=Path('r19/registration/design.json')
    manifest=dict(version='R19-draw-1',seed=19031,source_files={p:sha(p) for p in files},
        rule='Within a parent choose smallest SHA256(19031/parent/token); within each city sort SHA256(19031/city/parent). Interleave cities alphabetically and use first 16 development, next 8 validation, next 8 contingent. Only prior train/design registry metadata and SQLite map/token eligibility used.',
        city_eligible={k:len(v) for k,v in by_city.items()},rejected=rejected,episode_overlap_with_sealed=0,
        excluded_parent_hashes=sorted(sealed),excluded_open_parents=sorted(forbidden),ordered= lineup,
        development=lineup[:16],validation=lineup[16:24],contingent=lineup[24:32],parent_separation=True,
        exposure='Previously used training and design assets. Held-out means held out of R19 development only.')
    if dest.exists():assert read(dest)==manifest
    else:put(dest,manifest)
    print(manifest['city_eligible'],sha(dest))
if __name__=='__main__':register()
