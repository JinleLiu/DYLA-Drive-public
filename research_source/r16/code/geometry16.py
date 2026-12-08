"""Causal conflict-zone quantities in metres and seconds, computed on a shared route lattice."""
from dataclasses import dataclass
import numpy as np
import shapely
from decision_reference import Proposal,value
DT=.1
TIME=np.arange(41)*DT
def clip(x):return float(np.clip(x,0,1))
def unit(h):return np.stack((np.cos(h),np.sin(h)),axis=-1)
def orth(u):return np.stack((-u[...,1],u[...,0]),axis=-1)
def extent(h1,h2,length,width):
    angle=h1-h2
    return (length*np.abs(np.cos(angle))+width*np.abs(np.sin(angle)))/2
class Zone:
    def __init__(self,scene,geo,anchor):
        self.scene=scene;self.geo=geo;self.car=scene.ego.car_footprint.vehicle_parameters
        self.scale=max(5.,min(float(geo.limits[0]),max(geo.v0,3.))*4.)
        reach=min(geo.s[-1],max(10.,geo.v0*4+1.2*16+self.car.front_length))
        self.reliable=bool(reach>self.car.front_length+1 and np.linalg.norm(np.asarray(geo.xy)[0]-scene.ego.rear_axle.point.array)<2)
        self.cells=np.arange(0,reach,.5);self.poses=geo.poses(self.cells);self.zone=[];self.objects=[]
        for o in scene.actors:
            centers=o['pos']+TIME[:,None]*o['vel']
            occ=self.hit(centers,np.full(41,o['heading']),o['length'],o['width'])
            if occ.any():self.objects.append((str(o['id']),occ))
        if geo.stop<geo.s[-1]-.05:
            ix=np.argmin(abs(self.cells-(geo.stop+self.car.front_length+.5)))
            if abs(self.cells[ix]-(geo.stop+self.car.front_length+.5))<1:
                red=np.zeros((41,len(self.cells)),bool);red[:,ix]=True;self.objects.append(('red_light',red))
        union=np.zeros(len(self.cells),bool)
        for _,v in self.objects:union|=v.any(0)
        idx=np.flatnonzero(union)
        if len(idx):
            cuts=np.flatnonzero(np.diff(idx)>1)
            self.zone=idx[:cuts[0]+1] if len(cuts) else idx
        self.zone=np.asarray(self.zone,dtype=int)
        self.relevant=[(obj,vals[:,self.zone]) for obj,vals in self.objects if len(self.zone) and vals[:,self.zone].any()]
        self.release=max((int(np.where(v)[0].max()) for _,v in self.relevant),default=-1)
    def hit(self,centers,head,length,width):
        # Separating axes for a physical box against each oriented route cell.
        route=self.poses;d=centers[:,None,:]-route[None,:,:2];rh=route[:,2][None,:];h=np.asarray(head)[:,None]
        ru=unit(rh);rn=orth(ru);u=unit(h);n=orth(u)
        cell_len=.5;cell_width=self.car.width
        return ((np.abs((d*ru).sum(-1))<=cell_len/2+extent(h,rh,length,width)) &
                (np.abs((d*rn).sum(-1))<=cell_width/2+extent(h,rh+np.pi/2,length,width)) &
                (np.abs((d*u).sum(-1))<=length/2+extent(rh,h,cell_len,cell_width)) &
                (np.abs((d*n).sum(-1))<=width/2+extent(rh,h+np.pi/2,cell_len,cell_width)))
    def features(self,arr,index,rank,hard=True,ttc=None,comfort=None):
        a=arr[:41];head=a[:,2];u=unit(head);centers=a[:,:2]+u*self.car.rear_axle_to_center
        s=shapely.line_locate_point(self.geo.line,shapely.points(a[:,:2]))
        prog=clip((s[-1]-s[0])/self.scale)
        occ=self.hit(centers,head,self.car.length,self.car.width)[:,self.zone]
        gap=1.;refs=[]
        for who,b in self.relevant:
            # Compare the two time intervals at each shared spatial cell.
            joint=occ.any(0)&b.any(0);inds=np.flatnonzero(joint)
            if not len(inds):continue
            ea=np.argmax(occ[:,inds],axis=0);eb=40-np.argmax(occ[::-1,inds],axis=0)
            oa=np.argmax(b[:,inds],axis=0);ob=40-np.argmax(b[::-1,inds],axis=0)
            gg=np.maximum(0,np.maximum(ea-ob-1,oa-eb-1))*.1;j=int(np.argmin(gg));gap=min(gap,clip(gg[j]))
            refs.append(dict(id=who,cell_m=float(self.cells[self.zone[inds[j]]]),ego=[float(.1*ea[j]),float(.1*eb[j])],actor=[float(.1*oa[j]),float(.1*ob[j])],gap_s=float(gg[j])))
        after=clip((s[-1]-s[min(self.release+1,40)])/self.scale)
        if ttc is None:
            ttc=4.
            for o in self.scene.actors:
                centers_o=o['pos']+TIME[:,None]*o['vel'];h2=o['heading'];delta=centers_o-centers
                distances=[]
                for axis_h in (head,head+np.pi/2,np.full(41,h2),np.full(41,h2+np.pi/2)):
                    distances.append(np.abs((delta*unit(axis_h)).sum(-1))-extent(head,axis_h,self.car.length,self.car.width)-extent(h2,axis_h,o['length'],o['width']))
                sep=np.maximum.reduce(distances);hits=np.flatnonzero(sep<=0)
                if len(hits):ttc=min(ttc,TIME[hits[0]])
                closing=-np.diff(sep)/DT;relevant=(closing>.35)&(sep[:-1]<20)
                if relevant.any():ttc=min(ttc,float(np.min(np.maximum(sep[:-1][relevant],0)/closing[relevant])))
        if comfort is None:
            ac=a[:,5]-self.car.rear_axle_to_center*a[:,9]**2
            jerk=np.diff(np.r_[self.scene.hist[-4:-1,2],ac])/.1
            comfort=(clip(.75+(8.37-np.max(abs(jerk)))/4)+clip(.72+min(2.4-np.max(ac),np.min(ac)+4.05)/2.5))/2
        p=Proposal(str(index),int(rank),bool(hard),self.reliable,prog,clip(ttc/4),clip(comfort),after,gap)
        return dict(vars(p),u0=value(p,False,bool(len(self.zone))),urel=value(p,True,bool(len(self.zone))),conflict=bool(len(self.zone)),release_s=None if self.release<0 else .1*min(40,self.release+1),constraint_ids=[x[0] for x in self.relevant],intervals=refs,scale_m=self.scale)

