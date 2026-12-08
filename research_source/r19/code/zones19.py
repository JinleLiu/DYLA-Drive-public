"""Causal conflict intervals on globally indexed route-lane baseline cells."""
import numpy as np
from geometry16 import extent,unit
import shapely

HORIZON=4.
FINE=np.arange(81)*.05

def swept_mask(xy,heading,length,width,poses,cell_length,cell_width,pad):
    # Sample twice per native tick. Inflate by half a fine-step of translation and
    # circumradius times heading change. This also bounds the intervening box sweep.
    if not len(poses):return np.zeros((len(xy),0),bool)
    dist=np.linalg.norm(np.diff(xy,axis=0),axis=1)
    angles=np.abs(np.diff(np.unwrap(heading)))
    motion=.5*(dist+np.hypot(length,width)*.5*angles)
    extra=np.maximum(np.r_[motion[0],motion],np.r_[motion,motion[-1]])+pad
    d=xy[:,None,:]-poses[None,:,:2]
    hs=heading[:,None];hc=poses[None,:,2]
    overlap=np.ones(d.shape[:2],bool)
    for axis in (hc,hc+np.pi/2,hs,hs+np.pi/2):
        proj=np.abs(d[:,:,0]*np.cos(axis)+d[:,:,1]*np.sin(axis))
        overlap &= proj<=extent(hs,axis,length,width)+extent(hc,axis,cell_length,cell_width)+extra[:,None]
    return overlap

def interval(mask):
    k=np.flatnonzero(mask)
    if not len(k):return None
    return [round(float(FINE[k[0]]),3),round(float(FINE[k[-1]]),3)]

def order(ego,actor,pad):
    if ego is None or actor is None:return dict(order='unobserved_in_horizon',margin_s=None)
    if ego[0]<=0 or actor[0]<=0 or ego[1]>=HORIZON or actor[1]>=HORIZON:
        return dict(order='censored',margin_s=None)
    before=actor[0]-ego[1]-2*pad;after=ego[0]-actor[1]-2*pad
    return dict(order=('before' if before>0 else 'after' if after>0 else 'conflict'),margin_s=max(before,after))

class MapCells:
    def __init__(self,limits):
        self.cfg=limits;self.signature=None;self.lanes={}
    def prepare(self,route):
        key=tuple(sorted(route))
        if self.signature==key:return
        self.signature=key;self.lanes={}
        step=self.cfg['fixed_cell_length_m']
        for lane_id in key:
            line=route[lane_id].baseline_path.linestring
            length=float(line.length)
            if length<step:continue
            ss=np.arange(0,length,step)
            curves=shapely.line_interpolate_point(line,ss)
            xy=shapely.get_coordinates(curves)
            right=shapely.get_coordinates(shapely.line_interpolate_point(line,np.minimum(length,ss+.1)))
            left=shapely.get_coordinates(shapely.line_interpolate_point(line,np.maximum(0,ss-.1)))
            h=np.arctan2(right[:,1]-left[:,1],right[:,0]-left[:,0])
            self.lanes[str(lane_id)]=np.column_stack((xy,h))
    def measure(self,pl,scene,preview,held):
        self.prepare(pl._route_lane_dict)
        car=scene.ego.car_footprint.vehicle_parameters
        pad=self.cfg['lateral_tracking_pad_m'];dt=self.cfg['time_pad_each_s']
        ego={}
        for m,s in preview.items():
            aa=s[:41];h=np.interp(FINE,FINE[::2],np.unwrap(aa[:,2]))
            rear=np.column_stack([np.interp(FINE,FINE[::2],aa[:,j]) for j in (0,1)])
            ego[m]=(rear+car.rear_axle_to_center*unit(h),h)
        allxy=np.vstack([a for a,_ in ego.values()]);lo=allxy.min(0)-car.length-1;hi=allxy.max(0)+car.length+1
        relevant=[]
        for o in scene.actors:
            v=np.asarray(o['vel']);sp=np.linalg.norm(v)
            if sp<self.cfg['moving_min_mps']:continue
            pred=o['pos']+FINE[:,None]*v
            halo=np.hypot(o['width'],o['length'])/2+pad+car.width
            if np.any(pred.max(0)+halo<lo) or np.any(pred.min(0)-halo>hi):continue
            relevant.append((o,pred,v,sp))
        findings=[];seen=set()
        for lane,allposes in self.lanes.items():
            valid=np.flatnonzero(np.all((allposes[:,:2]>=lo)&(allposes[:,:2]<=hi),axis=1))
            if not len(valid) or not relevant:continue
            poses=allposes[valid]
            possible={}
            def ego_masks():
                if not possible:
                    for m,(xy,head) in ego.items():
                        possible[m]=swept_mask(xy,head,car.length,car.width,poses,self.cfg['fixed_cell_length_m'],car.width,pad)
                return possible
            for o,pred,v,sp in relevant:
                heading=np.full(len(FINE),o['heading'])
                crossing=np.abs(np.cos(poses[:,2])*v[1]-np.sin(poses[:,2])*v[0])/sp>=self.cfg['crossing_min_sine']
                if not np.any(crossing):continue
                actor=swept_mask(pred,heading,o['length'],o['width'],poses,self.cfg['fixed_cell_length_m'],car.width,pad)&crossing[None,:]
                ids=np.flatnonzero(actor.any(0))
                if not len(ids):continue
                masks=ego_masks()
                # The zone is common to every action; do not pick a different
                # nearest actor or conflict position for each candidate.
                spans=[(int(z[0]),int(z[-1])) for z in np.split(valid[ids],np.flatnonzero(np.diff(valid[ids])!=1)+1) if len(z)]
                track=str(o['id'])
                required=[tuple(q['span']) for q in held if q['actor']==track and q['lane']==lane]
                for start,end in dict.fromkeys(spans+required):
                    ix=np.flatnonzero((valid>=start)&(valid<=end))
                    if not len(ix) or valid[ix[0]]!=start or valid[ix[-1]]!=end:continue
                    a=interval(actor[:,ix].any(1))
                    if a is None:continue
                    units={};occupied=0
                    for m,mask in masks.items():
                        e=interval(mask[:,ix].any(1));occupied+=int(e is not None)
                        units[m]=dict(ego=e,**order(e,a,dt))
                    if not occupied:continue
                    zone=dict(actor=track,kind=o['kind'],lane=lane,span=[start,end],actor_interval=a,actor_xy=o['pos'].tolist(),velocity=v.tolist(),
                        measured_velocity=o['measured'].tolist(),box=[float(o['length']),float(o['width']),float(o['heading'])],
                        cells=poses[ix].tolist(),options=units,held_exact=(start,end) in required)
                    findings.append(zone)
        return findings
