"""Measure each controller preview on occupied directed lane/connector geometry."""
from collections import deque
import math
import numpy as np
from shapely import wkb
from shapely.geometry import Point, Polygon, box
from shapely.ops import unary_union
from shapely.prepared import prep

def xy_rows(a):
    return np.asarray(a,dtype=float).tolist()

class LocalMap:
    def __init__(self,initial):
        from nuplan.common.actor_state.state_representation import Point2D
        from nuplan.common.maps.maps_datatypes import SemanticMapLayer as Layer
        self.maps=initial.map_api
        self.point=Point2D
        self.layer=Layer
        self.route=set(map(str,initial.route_roadblock_ids))
        self.goal=initial.mission_goal
        self.goal_pose=self.goal.serialize() if self.goal is not None else None
        self.objects={}
        self.reachable=set()
        self.goal_ids=[]
        if self.goal is not None:
            goalpt=Point2D(self.goal.x,self.goal.y)
            for layer in (Layer.LANE,Layer.LANE_CONNECTOR):
                for edge in self.maps.get_all_map_objects(goalpt,layer):
                    self.goal_ids.append(self.name(edge))
                    if str(edge.get_roadblock_id()) in self.route:
                        self.objects[self.name(edge)]=edge
        queue=deque(self.objects.values())
        while queue and len(self.reachable)<2048:
            edge=queue.popleft();key=self.name(edge)
            if key in self.reachable:continue
            self.reachable.add(key)
            for prev in edge.incoming_edges:
                if self.name(prev) not in self.reachable and str(prev.get_roadblock_id()) in self.route:
                    queue.append(prev)
        self.search_complete=not queue
        self.edges={}
        self.tile=None
    @staticmethod
    def name(edge):
        return ('c/' if 'Connector' in type(edge).__name__ else 'l/')+str(edge.id)
    def record(self,edge):
        name=self.name(edge)
        if name not in self.edges:
            rb=str(edge.get_roadblock_id())
            self.edges[name]=dict(id=name,roadblock=rb,in_route=rb in self.route,goal_reachable=name in self.reachable,
                successors=sorted(self.name(v) for v in edge.outgoing_edges),
                polygon=edge.polygon.wkb_hex,line=edge.baseline_path.linestring.wkb_hex)
        return self.edges[name]
    def snapshot(self,xy,extent):
        x,y=map(float,xy)
        if self.tile and abs(x-self.tile[0])+extent<self.tile[2] and abs(y-self.tile[1])+extent<self.tile[2]:
            return self.tile[3]
        radius=max(50.,float(extent)+15.)
        layers=[self.layer.LANE,self.layer.LANE_CONNECTOR]
        found=self.maps.get_proximal_map_objects(self.point(x,y),radius,layers)
        edges=sorted((self.record(e) for layer in layers for e in found[layer]),key=lambda a:a['id'])
        region=box(x-radius,y-radius,x+radius,y+radius)
        areas=self.maps._get_vector_map_layer(self.layer.DRIVABLE_AREA)
        cuts=[g.intersection(region) for g in areas.cx[x-radius:x+radius,y-radius:y+radius].geometry if g.intersects(region)]
        road=unary_union(cuts)
        doc=dict(edges=edges,drivable_area=road.wkb_hex,center=[x,y],radius=radius,goal=self.goal_pose,
                 goal_lane_connector=sorted(self.goal_ids),goal_search_complete=self.search_complete,
                 route_roadblocks=sorted(self.route))
        self.tile=(x,y,radius,doc)
        return doc

def wrap(angle):
    return math.atan2(math.sin(angle),math.cos(angle))

class Projection:
    def __init__(self,raw):
        self.raw=raw;self.edges={e['id']:e for e in raw['edges']}
        self.shapes={}
        for key,e in self.edges.items():
            shape=wkb.loads(e['polygon'],hex=True);line=wkb.loads(e['line'],hex=True)
            if line.length<1e-6:continue
            self.shapes[key]=(prep(shape),line,shape.bounds)
        road=wkb.loads(raw['drivable_area'],hex=True)
        self.road=prep(road.buffer(1e-7)) if not road.is_empty else None
    def candidates(self,xy,h):
        point=Point(*xy);found=[]
        for key,(poly,line,(x0,y0,x1,y1)) in self.shapes.items():
            if not (x0<=xy[0]<=x1 and y0<=xy[1]<=y1 and poly.covers(point)):continue
            s=float(line.project(point));p=line.interpolate(max(0.,s-.25));q=line.interpolate(min(line.length,s+.25))
            error=wrap(math.atan2(q.y-p.y,q.x-p.x)-h)
            found.append((key,s,float(line.distance(point)),error))
        return found
    def trace(self,poses,vehicle=None):
        center_offset=0 if vehicle is None else float(vehicle[2])
        dims=vehicle
        rows=[];prev=None;continuous=True;known_start=True
        sums=[0.];wrong=[0.]
        for j,(x,y,h) in enumerate(np.asarray(poses)[:,:3]):
            c,sn=math.cos(h),math.sin(h)
            cx,cy=x+center_offset*c,y+center_offset*sn
            candidates=self.candidates([cx,cy],h)
            choices=[p for p in candidates if self.edges[p[0]]['in_route'] and self.edges[p[0]]['goal_reachable']]
            if prev is not None:
                connected=[p for p in choices if p[0]==prev[0] or p[0] in self.edges[prev[0]]['successors']]
                if connected:choices=connected
                elif choices:continuous=False
            # Heading resolves crossing roads. Track the same edge if equally supported.
            choices.sort(key=lambda p:(round(abs(p[3]),2),p[0]!=(prev[0] if prev else None),p[2],p[0]))
            ambiguous=len(choices)>1 and abs(abs(choices[0][3])-abs(choices[1][3]))<.10 and abs(choices[0][2]-choices[1][2])<.35 and (not prev or choices[0][0]!=prev[0])
            chosen=choices[0] if choices and not ambiguous else None
            if j==0 and chosen is None:known_start=False
            if chosen is None:continuous=False
            ds=None
            if j and chosen and prev:
                if chosen[0]==prev[0]:ds=chosen[1]-prev[1]
                elif chosen[0] in self.edges[prev[0]]['successors']:
                    ds=self.shapes[prev[0]][1].length-prev[1]+chosen[1]
                if ds is not None:
                    step=math.hypot(cx-rows[-1]['center'][0],cy-rows[-1]['center'][1])
                    if abs(ds)>step*1.5+.5:
                        ds=None;continuous=False
            if j:sums.append(sums[-1]+(ds if ds is not None else 0.))
            if j:wrong.append(wrong[-1]+min(0.,ds or 0.))
            if dims is not None and self.road is not None:
                a,b=dims[0]/2,dims[1]/2
                corners=[(cx+u*c-v*sn,cy+u*sn+v*c) for u,v in ((a,b),(a,-b),(-a,-b),(-a,b))]
                body=self.road.covers(Polygon(corners))
            else:body=None
            rows.append(dict(center=[float(cx),float(cy)],occupants=[p[0] for p in candidates],edge=chosen[0] if chosen else None,
                along=chosen[1] if chosen else None,off=chosen[2] if chosen else None,heading_error=chosen[3] if chosen else None,
                ds=ds,ambiguous=ambiguous,body_on_drivable=body))
            prev=chosen
        forward=float(sums[-1]) if continuous and known_start else None
        reverse=any(r['heading_error'] is not None and abs(r['heading_error'])>math.pi/2 for r in rows)
        idx=min(10,len(rows)-1)
        first_complete=all(r['edge'] is not None for r in rows[:idx+1]) and all(r['ds'] is not None for r in rows[1:idx+1])
        worst=min((sums[j]-sums[max(0,j-10)] for j in range(len(rows))),default=0.) if continuous else None
        return dict(status='verified_reverse' if forward is not None and reverse else 'verified_forward' if forward is not None else 'ambiguous_or_unconnected',
                    goal_forward_m=forward,signed_1s_m=float(sums[idx]) if first_complete else None,
                    worst_signed_window_m=worst,known_steps=sum(r['edge'] is not None for r in rows),
                    total_steps=len(rows),max_lateral_m=max((r['off'] for r in rows if r['off'] is not None),default=None),
                    body_all_drivable=all(r['body_on_drivable'] for r in rows) if self.road and dims is not None else None,
                    at_terminal=bool(prev and prev[0] in self.raw['goal_lane_connector'] and self.shapes[prev[0]][1].length-prev[1]<.25),
                    signed_backwards_sum_m=wrong[-1] if continuous else None,rows=rows)
