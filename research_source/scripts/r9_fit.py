"""Fit matched numerical, semantic, shuffled and program-supervised models on genuine C8-continuation returns."""
import argparse, hashlib, json
from collections import Counter,defaultdict
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from r5_io import read,save,sha
from r9_evaluate_pairs import CONTRACT
from fourthplan.r9_pair import REL,OUT,PREF,ORDER,vector,rule
from fourthplan.r9_gain import GainNet,SIZES
SPEC=read('r9/configs/paired_study.json')['model']

def ordered_labels(ans,orientation,b,j):
    pref=ans['preference'];orders=[ans['left_order'],ans['right_order']]
    if orientation[0]!=b:
        orders.reverse();pref={'left':'right','right':'left'}.get(pref,pref)
    raw=[REL.index(ans['relation']),OUT.index(ans['component']),PREF.index(pref),ORDER.index(orders[0]),ORDER.index(orders[1])]
    rev=[raw[0],raw[1],{0:1,1:0}.get(raw[2],raw[2]),raw[4],raw[3]]
    return [raw,rev]

def examples(fold):
    groups=[];rows=[]
    for p in sorted((Path('r9/banks')/CONTRACT/fold).glob('*/*/group.json')):
        d=read(p);c=read(p.parent/'causal.json');b=d['reference'];idx=[]
        for k,delta in d['advantage'].items():
            j=int(k)
            if j==b:continue
            a,v=c['features'][str(b)],c['features'][k]
            teacher=Path('r9/teacher')/fold/(d['protocol']+'_'+d['token']+'_'+k+'.json')
            if teacher.exists():
                t=read(teacher);real=ordered_labels(t['answer'],t['ordering'],b,j)
                conf=t['answer']['confidence'] if t['answer']['citation_valid'] else 0.
            else:real=[[0]*5,[0]*5];conf=0.
            r=rule(a,v)
            rows.append(dict(x=vector(a),y=vector(v),same=int(a['actor_slot']!=0 and a['actor_slot']==v['actor_slot']),
                 delta=float(delta),real=real,conf=conf,prog=ordered_labels(r,[b,j],b,j),prog_conf=r['confidence'],
                 log=d['recording'],token=d['token'],protocol=d['protocol'],mode=j,ref=b,feasible=len(c['feasible']),group=len(groups)))
            idx.append(len(rows)-1)
        groups.append(dict(token=d['token'],protocol=d['protocol'],log=d['recording'],rows=idx,reference=b))
    return rows,groups

def probabilities(rows):
    logs=defaultdict(set);states=defaultdict(set);sizes=Counter()
    for r in rows:
        pr,log,state=r['protocol'],r['log'],r['group'];logs[pr].add(log);states[pr,log].add(state);sizes[state]+=1
    x=np.array([1/(len(logs[r['protocol']])*len(states[r['protocol'],r['log']])*sizes[r['group']]) for r in rows])
    return x/x.sum()

def shuffled(rows,seed):
    # Only observed semantic labels move; maintain the exact confidence multiset incl. zero.
    rng=np.random.default_rng(seed+101);mask=[i for i,r in enumerate(rows) if r['conf']>0]
    out=np.arange(len(rows))
    if len({rows[i]['log'] for i in mask})<2:return out
    # Block by recording then rotate by largest block. Disjoint source recordings when permitted.
    grouped=defaultdict(list)
    for i in mask:grouped[rows[i]['log']].append(i)
    logs=list(grouped);rng.shuffle(logs)
    for v in grouped.values():rng.shuffle(v)
    chain=[i for l in logs for i in grouped[l]];span=max(map(len,grouped.values()))
    if span*2>len(chain):raise ValueError('Insufficient independent recordings for matched permutation')
    for i,j in zip(chain,chain[span:]+chain[:span]):out[i]=j
    assert all(rows[i]['log']!=rows[out[i]]['log'] for i in mask)
    return out

def score(groups,rows,pred,threshold):
    out=[]
    for g in groups:
        i=max(g['rows'],key=lambda ix:(float(pred[ix]),-rows[ix]['mode'])) if g['rows'] else None
        use=i is not None and pred[i]>threshold
        out.append(dict(token=g['token'],protocol=g['protocol'],log=g['log'],selected=rows[i]['mode'] if use else g['reference'],
                        reference=g['reference'],points=rows[i]['delta'] if use else 0.,switched=bool(use)))
    return out

def fit(output,train,val,tg,vg,seed,variant,stats):
    torch.manual_seed(seed);rng=np.random.default_rng(seed)
    def tensors(rows):
        scale=np.array(stats['scale']);mean=np.array(stats['mean'])
        xy=[torch.tensor(np.clip((np.stack([r[k] for r in rows])-mean)/scale,-6,6),dtype=torch.float32) for k in ('x','y')]
        return xy[0],xy[1],torch.tensor([[r['same']] for r in rows],dtype=torch.float32),torch.tensor([r['delta'] for r in rows],dtype=torch.float32)
    x,y,s,ret=tensors(train);vx,vy,vs,vr=tensors(val)
    net=GainNet(x.shape[1]);init=hashlib.sha256(b''.join(t.detach().numpy().tobytes() for t in net.parameters())).hexdigest()
    opt=torch.optim.AdamW(net.parameters(),lr=SPEC['learning_rate'],weight_decay=SPEC['weight_decay'])
    order=shuffled(train,seed) if variant=='Shuffle' else np.arange(len(train))
    key='prog' if variant.startswith('Program') else 'real'
    labels=torch.tensor([train[i][key] for i in order]);weights=torch.tensor([train[i]['prog_conf' if variant=='Program' else 'conf'] for i in order],dtype=torch.float32)
    weights=weights if variant!='D9' else weights*0
    prob=probabilities(train);trace=[];sequence=hashlib.sha256()
    for step in range(SPEC['steps']):
        ix=rng.choice(len(train),size=SPEC['batch'],p=prob);sequence.update(ix.tobytes())
        pred,l,r=net(x[ix],y[ix],s[ix])
        value=F.smooth_l1_loss(pred,ret[ix],beta=SPEC['huber_beta_points'])
        aux=pred.sum()*0
        if variant!='D9':
            for side,part in enumerate([l,r]):
                for n,logit in enumerate(part[1]):
                    aux+=(F.cross_entropy(logit,labels[ix,side,n],reduction='none')*weights[ix]).mean()/10
        loss=value+SPEC['semantic_loss_weight']*aux;opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),3.);opt.step()
        if step%50==0:trace.append([step,float(value.detach()),float(aux.detach())])
    with torch.no_grad():
        pp,l,r=net(x,y,s);pred,vl,ve=net(vx,vy,vs)
        flip=net(vy,vx,vs)[0];assert torch.max(torch.abs(pred+flip))<1e-5
        identity=net(vx,vx,vs)[0];assert torch.max(torch.abs(identity))<1e-6
        clamp_pool=[dict(eligible=v['feasible'],forward=lhs.tolist(),reverse=rhs.tolist()) for v,lhs,rhs in zip(train,l[2],r[2])]
        center=((l[2]+r[2])*.5*torch.tensor(prob[:,None])).sum(0).float().tolist()
        grid={str(t):score(vg,val,pred.numpy(),t) for t in SPEC['thresholds']}
        semantic=vl[1]
        outputs=[dict(token=v['token'],protocol=v['protocol'],mode=v['mode'],covered=v['conf']>0,real=v['real'][0],prediction=[int(a[i].argmax()) for a in semantic],
                      estimate=float(pred[i]),target=v['delta']) for i,v in enumerate(val)]
    output.mkdir(exist_ok=True,parents=True);file=output/(variant+'-'+str(seed)+'.pt')
    torch.save(dict(state=net.state_dict(),stats=stats,threshold=0.,concept_mean=center,clamp_bank=clamp_pool),file)
    save(file.with_suffix('.json'),dict(model=variant,seed=seed,initial_sha256=init,training_draws=sequence.hexdigest(),trace=trace,
       architecture_parameters=sum(p.numel() for p in net.parameters()),contract=CONTRACT,shuffle_real_tuple_change=sum(train[k]['real']!=train[i]['real'] for k,i in enumerate(order) if train[k]['conf']>0),
       semantic_mask_nonzero=int((weights>0).sum()),semantic_weight_sum=float(weights.sum()),observed_true_label_rows=sum(r['conf']>0 for r in train),
       validation_grid=grid,pair_predictions=outputs,train_rows=len(train),validation_rows=len(val),train_states=len(tg),validation_states=len(vg),
       train_recordings=len({g['log'] for g in tg}),validation_recordings=len({g['log'] for g in vg})))
    return grid
def main(out=Path('r9/models/main'),pilot=False):
    torch.set_num_threads(1)
    train,tg=examples('training');val,vg=examples('branch_development')
    assert not {g['log'] for g in tg}&{g['log'] for g in vg}
    assert train and val
    arr=np.vstack([r[k] for r in train for k in ('x','y')])
    stats=dict(mean=arr.mean(0).tolist(),scale=np.maximum(.15,arr.std(0)).tolist(),fit='training pair features only')
    if not pilot:
        assert len(tg)==2*len(read('r9/manifests/training.json')) and len(vg)==2*len(read('r9/manifests/branch_development.json')), 'finish primary matched bank first'
    grids={}
    from r9_ridge import train_ridge
    ridge=train_ridge(train,tg,val,vg,stats)
    for seed in ((803,) if pilot else (803,804,805)):
        for v in ('D9','E9','Shuffle','Program','ProgramMatched'):
            grids[v,seed]=fit(out,train,val,tg,vg,seed,v,stats)
    def key(t):
        rows=grids['D9',803][str(t)];mu=[np.mean([v['points'] for v in rows if v['protocol']==p]) for p in ('nr','r')]
        return min(mu),sum(mu)/2,t
    t=max(SPEC['thresholds'],key=key)
    ridge['threshold']=t
    save(out/'ridge.json',ridge)
    hashes={}
    for (name,seed),grid in grids.items():
        path=out/(name+'-'+str(seed)+'.pt');data=torch.load(path,map_location='cpu');data['threshold']=t;torch.save(data,path);hashes[path.name]=sha(path)
    save(out/'selection.json',dict(shared_threshold_points=t,rule='803 numerical validation maximin',weights=hashes,
        data=dict(training_groups=len(tg),validation_groups=len(vg),training_pairs=len(train),validation_pairs=len(val)),config_sha256=sha('r9/configs/paired_study.json')))
    print('threshold',t,'states',len(tg),len(vg),'pairs',len(train),len(val))
if __name__=='__main__':
    arg=argparse.ArgumentParser();arg.add_argument('--pilot',action='store_true');args=arg.parse_args()
    main(Path('r9/models/integration_pilot' if args.pilot else 'r9/models/main'),args.pilot)
