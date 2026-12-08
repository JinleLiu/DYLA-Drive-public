"""Evaluate actual returns from a C8 prefix and common C8 continuation, including abstentions."""
import argparse
from collections import Counter,defaultdict
from pathlib import Path
import numpy as np
from r5_io import read,save
from fourthplan.r9_pair import rule
CONTRACT='C8_deployed_1s_then_C8_v1'
TIE=.001
METRICS={'ttc':'time_to_collision_within_bound','collision':'no_ego_at_fault_collisions',
         'progress':'ego_progress_along_expert_route','comfort':'ego_is_comfortable','speed':'speed_limit_compliance'}
def read_groups(panel):
    base=Path('r9/banks')/CONTRACT/panel
    groups=[]
    for p in sorted(base.glob('*/*/group.json')):
        d=read(p);folder=p.parent;c=read(folder/'causal.json');b=d['reference']
        ref=read(folder/'ref/result.json')
        options={}
        for j,a in d['advantage'].items():
            m=int(j)
            if m==b:continue
            obj=read(folder/('j'+j)/'result.json')
            assert obj['start']==ref['start'] and abs(obj['official_points']-ref['official_points']-a)<1e-8
            path=Path('r9/teacher')/panel/(d['protocol']+'_'+d['token']+'_'+j+'.json')
            teach=read(path) if path.is_file() else None
            r=rule(c['features'][str(b)],c['features'][j])
            def effect(ans,order):
                pref=ans['preference'];picked=(order[('left','right').index(pref)] if pref in ('left','right') else b)
                key=METRICS.get(ans['component']);true_diff=(obj['components'][key]-ref['components'][key])*100 if key else None
                supports=(true_diff if picked==m else -true_diff) if true_diff is not None and pref in ('left','right') else None
                return dict(picked=picked,preference=pref,confidence=ans['confidence'],component=ans['component'],component_effect_points=true_diff,
                            directional_support=supports,correct_observed_citation=ans.get('citation_valid'),relation=ans['relation'],signed_points=a if picked==m else 0.)
            v=dict(action=m,advantage=a,executed_displacement_difference=float(np.linalg.norm(np.subtract(obj['first_second_xy'],ref['first_second_xy']))),
                   requested_executed=Counter(t['option'] for t in obj['first_second_ticks']),component_differences={k:(val-ref['components'][k])*100 for k,val in obj['components'].items()},
                   actual_fallback_ticks=sum(t.get('requested') is not None and t['requested']!=t['option'] for t in obj['first_second_ticks']),
                   program=effect(r,[b,m]),teacher=effect(teach['answer'],teach['ordering']) if teach else None)
            if teach:
                rev=path.with_name(path.stem+'_swap.json')
                if rev.is_file():
                    data=read(rev);v['swap_same_decision']=effect(data['answer'],data['ordering'])['picked']==v['teacher']['picked']
            options[j]=v
        groups.append(dict(path=str(p),token=d['token'],recording=d['recording'],protocol=d['protocol'],fold=panel,continuation='C8',
              model='v3_five_calibrated/Fixed',reference=b,options=options,sampling=d['stratum'],all_actions=d['all_actions'],feasible=d['feasible']))
    return groups
def summarize(groups):
    if not groups:return dict(n=0)
    best=[max([0.]+[v['advantage'] for v in g['options'].values()]) for g in groups]
    budget_weights=[1.0/len(groups)]*len(groups)
    rec=defaultdict(float)
    for g,v,w in zip(groups,best,budget_weights):rec[g['recording']]+=w*v
    omit=max(rec,key=rec.get);remain=[v for g,v in zip(groups,best) if g['recording']!=omit]
    flat=[a for g in groups for a in g['options'].values()]
    res=dict(n=len(groups),recordings=len(rec),challenges=len(flat),no_challenge=sum(not g['options'] for g in groups),best_evaluated_mean_points=float(np.mean(best)),
             opportunity_gt1_groups=sum(v>1 for v in best),opportunity_gt1_recordings=sorted({g['recording'] for g,v in zip(groups,best) if v>1}),
             signed_distribution=dict(positive=sum(a['advantage']>TIE for a in flat),negative=sum(a['advantage']<-TIE for a in flat),tie=sum(abs(a['advantage'])<=TIE for a in flat)),
             executed_equal_positions=sum(a['executed_displacement_difference']<1e-5 for a in flat),
             largest_two_recording_contributions=sorted(rec.items(),key=lambda x:-x[1])[:2],omit_best_recording=float(np.mean(remain)) if remain else None)
    res['largest_two_groups']=[dict(token=g['token'],recording=g['recording'],points=v) for g,v in sorted(zip(groups,best),key=lambda v:-v[1])[:2]]
    res['actual_fallback_ticks']=sum(a['actual_fallback_ticks'] for a in flat)
    res['actual_challenge_ticks']=sum(sum(a['requested_executed'].values()) for a in flat)
    eligible=[g for g in groups if all(o['teacher'] is not None for o in g['options'].values())]
    choices=[]
    for g in eligible:
        acts=list(g['options'].values());values={}
        for name in ('program','teacher'):
            proposed=[o for o in acts if o[name]['picked']==o['action'] and o[name]['confidence']>=.5]
            # Teacher must identify the change before its realized return is read. Fixed tie order.
            selected=sorted(proposed,key=lambda o:(-o[name]['confidence'],o['action']))[0] if proposed else None
            values[name]=dict(action=selected['action'] if selected else g['reference'],points=selected['advantage'] if selected else 0.)
        choices.append(dict(recording=g['recording'],token=g['token'],reference=g['reference'],
                            best_evaluated_points=max([0.]+[o['advantage'] for o in acts]),**values))
    res['teacher_complete_groups']=len(eligible)
    res['choice_keys']=choices
    for name in ('teacher','program'):
        x=[v[name]['points'] for v in choices];sw=[v[name]['points'] for v in choices if v[name]['action']!=v['reference']]
        complete=[o for g in eligible for o in g['options'].values()]
        keep=[o for o in complete if o[name]['picked']!=o['action']]
        dirs=[o[name]['directional_support'] for o in complete if o[name]['directional_support'] is not None]
        res[name]=dict(n=len(x),net_points_per_group=float(np.mean(x)) if x else None,switches=len(sw),positive=sum(v>TIE for v in sw),neutral=sum(abs(v)<=TIE for v in sw),
                       harmful=sum(v<-TIE for v in sw),severe=sum(v<=-10 for v in sw),wrong_switch_cost_points=sum(min(v,0) for v in sw),
                       avoided_negative_challenge_points=sum(-min(o['advantage'],0) for o in keep),kept_against_challenges=len(keep),
                       missed_positive_points=sum(max(o['advantage'],0) for o in keep),component_direction_n=len(dirs),component_direction_positive=sum(v>TIE for v in dirs),
                       component_direction_adverse=sum(v<-TIE for v in dirs),component_direction_zero=sum(abs(v)<=TIE for v in dirs))
        recs=defaultdict(list)
        for row in choices:recs[row['recording']].append(row[name]['points'])
        sizable=[v for v in choices if v['best_evaluated_points']>1.]
        w=sum(v['best_evaluated_points'] for v in sizable)
        res[name].update(explicit_preference_keep_pairs=sum(o[name]['preference'] in ('left','right') for o in keep),
                         abstained_pairs=sum(o[name]['preference'] in ('unknown','tie') for o in keep),
                         equal_recording_mean=float(np.mean([np.mean(v) for v in recs.values()])) if recs else None,
                         opportunity_groups=len(sizable),opportunity_only_mean=float(np.mean([v[name]['points'] for v in sizable])) if sizable else None,
                         captured_share_on_opportunity_groups=sum(v[name]['points'] for v in sizable)/w if w else None)
    res['teacher_better_than_rule_recordings']=sorted({v['recording'] for v in choices if v['teacher']['points']>v['program']['points']+TIE})
    res['rule_better_than_teacher_recordings']=sorted({v['recording'] for v in choices if v['teacher']['points']<v['program']['points']-TIE})
    return res
def evaluate(panel,dest):
    groups=read_groups(panel); sections={}
    for pr in ('nr','r'):
        rr=[g for g in groups if g['protocol']==pr]
        for name,part in [('all',rr),('all_feasible_presampled',[g for g in rr if g['all_actions']])]+[(s,[g for g in rr if g['sampling']==s]) for s in ('random','interaction','near_tie','random_fallback')]:
            sections[pr+'/'+name]=summarize(part)
    save(dest,dict(contract=CONTRACT,fold=panel,units='0–100 official score points',groups=groups,sections=sections,
                   reference='C8 first pick; both branches then repeatedly execute C8. Best is restricted to evaluated feasible challengers.'))
    print(panel,[(p,sections[p+'/all']['n'],sections[p+'/all'].get('best_evaluated_mean_points')) for p in ('nr','r')])
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('panel');a.add_argument('output');b=a.parse_args();evaluate(b.panel,b.output)
