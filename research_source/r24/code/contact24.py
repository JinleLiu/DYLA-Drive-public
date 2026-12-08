"""Exact four-axis CV predicate from the supplied R24 reference."""
import numpy as np

def contact_sets(previews, actors, body):
    # Four-axis rectangle separation under recorded current velocities (R20/R22 CV predicate).
    t = np.arange(41)*.1
    masks = {m:set() for m in previews}
    for m, states in previews.items():
        yaw = states[:,2]
        u = np.stack((np.cos(yaw),np.sin(yaw)), axis=-1)
        v = np.stack((-u[:,1],u[:,0]), axis=-1)
        center = states[:,:2]+body[2]*u
        for actor in actors:
            ident,_,x,y,h,length,width,vx,vy = actor
            f = np.array([np.cos(h),np.sin(h)])
            side = np.array([-f[1],f[0]])
            diff = np.array([x,y])+t[:,None]*np.array([vx,vy])-center
            gaps = []
            for axis in (u,v,f,side):
                radius = .5*(body[0]*abs((u*axis).sum(-1))+body[1]*abs((v*axis).sum(-1)))
                radius += .5*(length*abs((f*axis).sum(-1))+width*abs((side*axis).sum(-1)))
                gaps.append(abs((diff*axis).sum(-1))-radius)
            if np.any(np.maximum.reduce(gaps)<=0):
                masks[m].add(ident)
    return masks
