"""Signed physical progress on connected, occupied, goal-reachable map baselines."""
import math
from shapely.geometry import Point
from corridor32 import wrap

def tangent(line,xy):
    s=line.project(Point(*xy))
    a=line.interpolate(max(0.,s-.25));b=line.interpolate(min(line.length,s+.25))
    return math.atan2(b.y-a.y,b.x-a.x),s

def integrate(projection,trace):
    rows=trace['rows'];increments=[];flags=[];ok=True;worst=0.;along=[0.]
    for j,row in enumerate(rows):
        if row['edge'] is None:
            ok=False
        if not j:continue
        prev=rows[j-1];a,b=prev['edge'],row['edge'];ds=None;flag='unknown'
        dx=row['center'][0]-prev['center'][0];dy=row['center'][1]-prev['center'][1];step=math.hypot(dx,dy)
        if a and b and (a==b or b in projection.edges[a]['successors']):
            la=projection.shapes[a][1];lb=projection.shapes[b][1]
            ha,sa=tangent(la,prev['center']);hb,sb=tangent(lb,row['center'])
            ta=dx*math.cos(ha)+dy*math.sin(ha);tb=dx*math.cos(hb)+dy*math.sin(hb)
            normal=row['ds'];clamped=min(sa,la.length-sa,sb,lb.length-sb)<.05
            if a==b and normal is not None and not clamped:
                ds=normal;flag='arc_difference'
            elif abs(wrap(hb-ha))<=math.pi/3. and abs(ta-tb)<=max(.15,.5*step):
                ds=(ta+tb)/2.;flag='signed_physical_step_through_seam' if a!=b else 'terminal_tangent_physical_step'
            elif a!=b and normal is not None and abs(normal)<=1.25*step+.05:
                ds=normal;flag='connected_arc_difference'
        if ds is None:ok=False
        along.append(along[-1]+(ds or 0.));increments.append(ds);flags.append(flag)
    one=min(10,len(increments));first_ok=rows[0]['edge'] is not None and all(x is not None for x in increments[:one])
    reverse=any(r['heading_error'] is not None and abs(r['heading_error'])>math.pi/2 for r in rows)
    return dict(trace,status=('verified_reverse' if reverse else 'verified_forward') if ok else 'ambiguous_or_unconnected',
        goal_forward_m=along[-1] if ok else None,signed_1s_m=along[one] if first_ok else None,
        worst_signed_window_m=min(along[j]-along[max(0,j-10)] for j in range(len(along))) if ok else None,
        signed_backwards_sum_m=sum(min(v,0.) for v in increments) if ok else None,
        measurement_ds_m=increments,measurement_rule=flags,
        old_unstitched_goal_forward_m=trace['goal_forward_m'])
