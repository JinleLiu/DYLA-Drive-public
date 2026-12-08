"""Measure progress toward a currently visible, directed goal corridor on tracked candidate poses."""
import math
import numpy as np
from shapely.geometry import Point
from shapely import wkb

def wrap(a):
    return math.atan2(math.sin(a),math.cos(a))

class LocalTask:
    def __init__(self,tile,poses0,footprint0,api=None):
        self.edges={x["id"]:x for x in tile["edges"]}
        self.lines={k:wkb.loads(x["line"],hex=True) for k,x in self.edges.items()}
        self.complete=tile["goal_search_complete"]
        self.goal_available=tile["goal"] is not None
        self.local_info={}
        self.start=set(footprint0["occupants"])
        self.initial_on_goal=any(self.compat(k) for k in self.start)
        # Direct successors are part of the declared graph. A lateral neighbour is a target
        # hypothesis. Crossing the dividing line itself requires separate boundary evidence.
        self.successor={j for k in self.start if k in self.edges for j in self.edges[k]["successors"] if self.compat(j)}
        self.adjacent=set()
        if api is not None:
            from nuplan.common.maps.maps_datatypes import SemanticMapLayer as Layer
            for key in self.start:
                if not key.startswith("l/"):continue
                lane=api.get_map_object(key.split("/",1)[1],Layer.LANE)
                for direction,other in enumerate(lane.adjacent_edges):
                    if other is None:continue
                    adjacent="l/"+str(other.id)
                    if self.compat(adjacent):
                        self.adjacent.add(adjacent)
                        self.local_info[adjacent]="left" if direction==0 else "right"
        self.target=(self.start & {k for k in self.start if self.compat(k)})|self.successor|self.adjacent
        self.origin=tuple(poses0[:3]);self.origin_center=footprint0["center"]

    def compat(self,key):
        e=self.edges.get(key)
        return bool(e and e["in_route"] and e["goal_reachable"])

    def project(self,xy,yaw,key):
        line=self.lines[key];pt=Point(*xy);s=line.project(pt)
        l=line.interpolate(max(0.,s-.3));r=line.interpolate(min(line.length,s+.3))
        if math.hypot(r.x-l.x,r.y-l.y)<1e-6:return None
        h=math.atan2(r.y-l.y,r.x-l.x);err=abs(wrap(yaw-h))
        if err>math.pi/3:return None
        return s,line.distance(pt),h

    def inspect(self,preview,geometry):
        states=geometry["rows"]
        assert len(states)==len(preview)
        evidence=[];active={};start_signed=None;lo=hi=0.;verified_last=-1;still=True
        for j,(row,pose) in enumerate(zip(states,preview)):
            choices={}
            for key in row["occupants"]:
                if key not in self.lines:continue
                point=self.project(row["center"],float(pose[2]),key)
                if point is not None:choices[key]=point
            eligible={k:p for k,p in choices.items() if self.compat(k)}
            next_state={}
            for k,(_s,_d,h) in eligible.items():
                candidates=[]
                if j==0:candidates=[(0.,0.)]
                else:
                    delta=np.asarray(row["center"])-np.asarray(states[j-1]["center"])
                    for old,(a,b,old_heading) in active.items():
                        if old!=k and k not in self.edges[old]["successors"]:continue
                        if abs(wrap(h-old_heading))>math.pi/3:continue
                        ds=.5*((math.cos(h)+math.cos(old_heading))*delta[0]+(math.sin(h)+math.sin(old_heading))*delta[1])
                        candidates.append((a+float(ds),b+float(ds)))
                if candidates:next_state[k]=(min(a for a,_ in candidates),max(b for _,b in candidates),h)
            active=next_state
            if still and row.get("body_on_drivable") is True and active:
                lo=min(a for a,b,h in active.values());hi=max(b for a,b,h in active.values())
                verified_last=j
            else:still=False
            # Distances are to the same initial local target identities on every candidate.
            # Source, map IDs and all support samples stay in audit and are never shown as labels.
            dist={}
            for key in self.target:
                p=self.project(row["center"],float(pose[2]),key)
                if p is not None:dist[key]=float(p[1])
            evidence.append(dict(goal_aligned=sorted(eligible),retained_prefix_paths=len(active),
                                 permitted_body=row.get("body_on_drivable"),target_distance=dist))
        end=evidence[-1];first=evidence[0]
        changes=[]
        for key,begin in first["target_distance"].items():
            final=end["target_distance"].get(key)
            if final is None:continue
            changes.append((begin-final,key,begin,final))
        # Direction of change for all plausible initial targets is explicit. Prefer no single
        # slope when unrelated target hypotheses disagree about approach.
        changes.sort()
        goal_entry=next((j for j,r in enumerate(evidence) if r["goal_aligned"] and r["permitted_body"] is True),None)
        body_all=all(r["permitted_body"] is True for r in evidence)
        last_known=bool(end["goal_aligned"] and end["permitted_body"] is True)
        continuous_terminal=next((j for j in range(len(evidence)) if all(q["goal_aligned"] and q["permitted_body"] is True for q in evidence[j:])),None)
        signals=dict(current_goal_lane=self.initial_on_goal,goal_available=self.goal_available,
                     directed_successor_count=len(self.successor),adjacent_goal_lane_sides=sorted(self.local_info.values()),
                     known_prefix_s=max(0,verified_last)*.1,known_prefix_distance_bounds_m=[lo,hi] if verified_last>=0 else None,
                     entry_s=None if goal_entry is None else .1*goal_entry,terminal_on_goal_directed_lane=last_known,
                     continuous_terminal_goal_support_s=None if continuous_terminal is None else .1*(len(evidence)-1-continuous_terminal),
                     comparable_targets=len(changes),approach_range_m=[changes[0][0],changes[-1][0]] if changes else None,
                     target_center_distance_at_start_m=min((c[2] for c in changes),default=None),
                     target_center_distance_at_end_m=min((c[3] for c in changes),default=None),
                     whole_body_measured_drivable=body_all,source_boundary_permission="unmeasured" if self.adjacent else "no_adjacent_target",
                     route_graph_complete=self.complete)
        return signals,evidence
