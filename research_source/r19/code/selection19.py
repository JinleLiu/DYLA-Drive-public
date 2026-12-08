"""Same facts, executable shortlist and numeric rule for all treatments."""
import itertools
import numpy as np
from fourthplan.r9_pair import rule

def distinct(preview,eligible,tol):
    # Complete-link groups avoid merging A and C through a near-duplicate B.
    groups=[];diff={}
    for a,b in itertools.combinations(sorted(eligible),2):
        l=preview[a][:41];r=preview[b][:41]
        xy=float(np.linalg.norm(l[:,:2]-r[:,:2],axis=1).max());dv=float(np.linalg.norm(l[:,3:5]-r[:,3:5],axis=1).max())
        diff[a,b]=dict(xy_m=xy,speed_mps=dv,distinct=xy>=tol['position_m'] or dv>=tol['speed_mps'])
    for m in sorted(eligible):
        group=next((g for g in groups if all(not diff[min(m,o),max(m,o)]['distinct'] for o in g)),None)
        if group is None:groups.append([m])
        else:group.append(m)
    return groups,diff

def pairwise(actions,eligible,base):
    net={m:0 for m in eligible};pairs=[]
    for a,b in itertools.combinations(sorted(eligible),2):
        f=rule(actions[a],actions[b]);r=rule(actions[b],actions[a])
        sig=(f['preference'],r['preference'])
        winner=a if sig==('left','right') else b if sig==('right','left') else None
        if winner is not None:
            loser=b if winner==a else a;net[winner]+=1;net[loser]-=1
        pairs.append(dict(left=a,right=b,forward=f,reverse=r,winner=winner))
    ranking=sorted(eligible,key=lambda m:(-net[m],m!=base,m))
    return ranking,net,pairs

def ident(z):return (z['actor'],z['lane'],*z['span'])
def record(z,m):return dict(actor=z['actor'],lane=z['lane'],span=z['span'],order=z['options'][m]['order'])
def usable(z,m):return z['options'][m]['order'] in ('before','after')

class Rule:
    def __init__(self,max_cycles):
        self.max_cycles=max_cycles;self.held=[];self.cycles=0;self.consumed=[]
    def reset(self):self.held=[];self.cycles=0
    def evaluate(self,method,base,num,ranking,zones,trigger,protected,open_new=True):
        old=list(self.held);rounds=self.cycles
        def overlaps(a,b):
            return (a['actor']==b['actor'] and a['lane']==b['lane'] and
                    max(a['span'][0],b['span'][0])<=min(a['span'][1],b['span'][1]))
        # End an event only after its actor and intersecting map cells disappear.
        # While visible, follow any overlapping footprint as the crossing moves.
        self.consumed=[record(z,num) for z in zones if any(overlaps(z,o) for o in self.consumed)]
        if protected:
            self.reset();return base,'native_protection',old,rounds
        if old and method=='D-Rel-H':
            by={ident(z):z for z in zones}
            if rounds>=self.max_cycles:
                self.reset();return num,'release_cycle_limit',old,rounds
            if any(ident(o) not in by for o in old):
                self.reset();return num,'release_object_or_zone',old,rounds
            compatible=[m for m in ranking if all(by[ident(o)]['options'][m]['order']==o['order'] for o in old)
                        and all(usable(z,m) for z in zones)]
            if not compatible:
                self.reset();return num,'release_no_legal_order',old,rounds
            self.cycles+=1
            return compatible[0],'maintain_reverified',old,rounds
        if not trigger:return base,'native_no_trigger',old,rounds
        if method in ('D-0','Sham'):return base,'native_or_sham',old,rounds
        if method=='D-Num' or not open_new:return num,'numeric',old,rounds
        critical=[z for z in zones if z['options'][num]['order']=='conflict']
        if not critical:return num,'numeric_no_certain_conflict',old,rounds
        if any(overlaps(z,o) for z in critical for o in self.consumed):return num,'event_already_served',old,rounds
        feasible=[m for m in ranking if all(usable(z,m) for z in zones)]
        if not feasible:return num,'no_robust_passage',old,rounds
        chosen=feasible[0]
        if chosen!=num:self.consumed.extend(record(z,chosen) for z in critical)
        if chosen!=num and method=='D-Rel-H':
            self.held=[record(z,chosen) for z in zones];self.cycles=1
        return chosen,'one_cycle_order' if method=='D-Rel-1' else 'start_order',old,rounds
