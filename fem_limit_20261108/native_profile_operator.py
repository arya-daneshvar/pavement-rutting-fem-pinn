"""Fixed LTPP modern-laser observation scenario for modal FEM surfaces.

The export is already processed: apply this to predicted FEM surfaces only.
Acquisition XML/control edits and cross-visit lane-edge registration remain missing.
Coordinates are native export offsets; no fitted shifts or transverse rescaling.
"""
import numpy as np
from quadratic_axisym_split import shape

def observe(model,u,x_m,transverse_window_m=.0508,longitudinal_window_m=.3048):
    x=np.asarray(x_m,float)
    if x.ndim!=1 or len(x)<2 or np.any(np.diff(x)<=0):raise ValueError('Strictly increasing native offsets required')
    if transverse_window_m<=0 or longitudinal_window_m<=0:raise ValueError('Positive averaging windows required')
    half=transverse_window_m/2
    if x[0]-half<model.xc[0] or x[-1]+half>model.xc[-1]:raise ValueError('Prediction domain must cover averaging-window support; no extrapolation')
    averaged=[];q,w=np.polynomial.legendre.leggauss(3)
    for center in x:
        lo=center-half;hi=center+half
        cuts=np.r_[lo,model.xc[(model.xc>lo)&(model.xc<hi)],hi]
        value=0j
        for a,b in zip(cuts[:-1],cuts[1:]):
            pos=(a+b)/2+(b-a)*q/2
            value+=(b-a)/2*np.dot(w,model.surface(u,pos))
        averaged.append(value/transverse_window_m)
    longitudinal_factor=np.sinc(model.k*longitudinal_window_m/(2*np.pi))
    # FEM is downward-positive metres; exported normalized elevations are upward mm.
    elevation=-1000*np.asarray(averaged)*longitudinal_factor
    return elevation-elevation[0]-(elevation[-1]-elevation[0])*(x-x[0])/(x[-1]-x[0])
