"""Frozen local path projection with a left endpoint for each actual edge."""
import numpy as np

def local_path_motion(geo,preview):
    xy=preview[:41,:2]
    lengths=np.linalg.norm(np.diff(xy,axis=0),axis=1)
    arc=float(lengths.sum())
    # Only the initial connected length of the current local route is eligible.
    # Bound movement at each sample by its physical step; this avoids jumping between nearby pieces.
    route=np.asarray(geo.xy);edges=np.diff(route,axis=0);s=np.asarray(geo.s)
    limit=np.searchsorted(s,arc+2)+1
    left=route[:-1][:max(2,limit)-1];edges=edges[:len(left)];sq=(edges*edges).sum(axis=1)
    along=0.;off=0.;initial=0.
    for j,p in enumerate(xy):
        near=np.maximum(0.,along-1.)<=s[1:len(left)+1]
        near &= s[:len(left)]<=along+(float(lengths[j-1]) if j else 0.)+1.
        ix=np.flatnonzero(near)
        if not len(ix):return dict(forward=0.,arc=arc,cross=1e6,straight=0.)
        f=np.clip(((p-left[ix])*edges[ix]).sum(1)/np.maximum(sq[ix],1e-12),0,1)
        ds=np.linalg.norm(p-left[ix]-f[:,None]*edges[ix],axis=1)
        jx=int(ds.argmin());edge=ix[jx]
        proj=float(s[edge]+f[jx]*(s[edge+1]-s[edge]))
        if j:along=float(np.clip(proj,along-lengths[j-1]-.1,along+lengths[j-1]+.1))
        else:along=proj;initial=proj
        off=max(off,float(ds[jx]))
    return dict(forward=along-initial,arc=arc,cross=off,straight=float(np.linalg.norm(xy[-1]-xy[0]))/max(arc,1e-6))
