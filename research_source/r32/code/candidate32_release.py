"""Verify that a crossing actor has cleared the candidate corridor before new recovery."""
import math
from pathlib import Path
import torch
from candidate32 import Candidate, GEO, DIR, BOTH, bin_direction, reasons, NUM31, numeric_audit, quality_audit
from paths32 import read

class ConfirmedRelease(Candidate):
    def __init__(self,audit,out,settings,arm):
        super().__init__(audit,out,settings,arm)
        self.crossings={}
    def confirm_clear(self,item,e):
        x,y,h=item['ego'][:3];cs,sn=math.cos(h),math.sin(h)
        current={}
        # Only on-route connectors actually occupied by a physically advancing, currently generated alternative.
        paths={}
        for m,r in item['rows'].items():
            if not r['eligible'] or m==item['quality'] or r['old']['arc']<self.settings['recovery']['min_forward_gain_m']:continue
            edges={s['edge'] for s in r['geometry']['rows'] if s['edge'] and s['edge'].startswith('c/')}
            if edges:paths[int(m)]=edges
        all_edges=set().union(*paths.values()) if paths else set()
        for a in item['observations']['actors']:
            if a['type'] not in ('VEHICLE','BICYCLE','PEDESTRIAN'):continue
            ref=a['ref'];lon=a['long_m'];lat=a['lat_m'];v=a['reported_velocity_in_ego_axes_mps']
            xy=[x+cs*lon-sn*lat,y+sn*lon+cs*lat]
            occupied={o[0] for o in self.projector.candidates(xy,h)}
            current[ref]=occupied
            if v is None or abs(v[1])<=abs(v[0]) or (a['speed_mps'] or 0.)<=1.:continue
            if math.hypot(lon,lat)>4.*(item['observations']['speed_mps']+a['speed_mps'])+item['vehicle'][0]:continue
            shared=occupied&all_edges
            if shared and a.get('route_ahead_m') is not None and a['route_ahead_m']>=0.:
                self.crossings[ref]=dict(edges=sorted(shared),clear_highs=0)
        required=self.settings['recovery']['window_high_intervals']
        for ref,v in list(self.crossings.items()):
            occupied=current.get(ref)
            if occupied is None:
                v['clear_highs']=0
            elif occupied and not occupied.intersection(v['edges']):
                v['clear_highs']+=1
            else:
                v['clear_highs']=0
        blocked={m:sorted(ref for ref,st in self.crossings.items() if st['clear_highs']<required and edges.intersection(st['edges']))
                 for m,edges in paths.items()}
        item['crossing_release']=dict(required_clear_observations=required,blocked=blocked,
            evidence={k:dict(v,now=sorted(current[k]) if k in current else None) for k,v in self.crossings.items()})
        self.crossings={k:v for k,v in self.crossings.items() if v['clear_highs']<required}
        return blocked
    def fix_quality(self,item,e,q,which):
        if which not in (GEO,DIR,BOTH):return super().fix_quality(item,e,q,which)
        blocked=self.confirm_clear(item,e) if which in (GEO,BOTH) else {}
        result,label=super().fix_quality(item,e,q,which)
        if result!=q and label=='legal_corridor_recovery' and blocked.get(result):
            self.geo_left=0
            return q,'crossing_route_clearance_unconfirmed'
        if result!=q or item['protected'] or which not in (DIR,BOTH):return result,label
        u=e['r30'];guard=u['after_guard']
        if u['base_reason']!='observed_utility' or guard==q or q!=u['base'] or guard not in item['rows']:
            return result,label
        b=item['rows'][q];a=item['rows'][guard]
        if not a['eligible'] or reasons(a['facts'],a['geometry']):return result,label
        before=b['facts']['direction_min4_m'];after=a['facts']['direction_min4_m']
        # Continuous margin in the occupied-lane calculation uses the existing 0.2 m physical resolution.
        if before is not None and after is not None and before < -2. and after-before>=.2:
            item['direction_margin']=dict(before=before,after=after,required_m=.2)
            return guard,'smaller_predicted_wrongway_distance'
        return result,label

def make_audit(arm,out,settings):
    config=read(settings);torch.manual_seed(config['planner_torch_seed'])
    if torch.cuda.is_available():torch.cuda.manual_seed_all(config['planner_torch_seed'])
    audit=(numeric_audit(NUM31,out,settings) if config.get('parent_kind')=='R31-Behavior-Numeric'
           else quality_audit(config['Q_method'],out,settings))
    view=ConfirmedRelease(audit,out,config,arm)
    attach_parent=audit.attach;finish_parent=audit.finish;configure_parent=getattr(audit,'configure_run',None)
    def attach(pl):
        audit.attach=attach_parent;view.attach(pl)
    def finish():
        finish_parent();view.save()
    def configure(spec):
        if configure_parent:configure_parent(None)
        view.configure(spec)
    audit.attach=attach;audit.finish=finish;audit.configure_run=configure
    return audit
def install_frozen(simulation,planner,out,method,selection):
    from r9_student import install
    from policy30 import bind_edges
    audit=make_audit(method,out,selection)
    audit.bind_controller(simulation);install(planner,'DirectRule');audit.attach(planner)
    bind_edges(audit,planner,out)
    return audit
