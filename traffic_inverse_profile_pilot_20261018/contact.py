"""Consistent nodal quadrature for vertical rectangular traction patches."""
import numpy as np
def patch_load(mesh,force,xc,yc,pressure=700000.,order=4):
 side=np.sqrt(force/pressure);half=side/2;f=np.zeros(mesh.nd)
 # Split at all mesh-cell boundaries, and clip to physical domain, never renormalize truncation.
 xs=np.unique(np.r_[max(xc-half,mesh.x[0]),mesh.x[(mesh.x>xc-half)&(mesh.x<xc+half)],min(xc+half,mesh.x[-1])]);ys=np.unique(np.r_[max(yc-half,mesh.y[0]),mesh.y[(mesh.y>yc-half)&(mesh.y<yc+half)],min(yc+half,mesh.y[-1])])
 if xc+half<=mesh.x[0] or xc-half>=mesh.x[-1] or yc+half<=mesh.y[0] or yc-half>=mesh.y[-1]:return f
 gp,gw=np.polynomial.legendre.leggauss(order)
 for xa,xb in zip(xs[:-1],xs[1:]):
  for ya,yb in zip(ys[:-1],ys[1:]):
   x=(xa+xb)/2+(xb-xa)/2*gp;y=(ya+yb)/2+(yb-ya)/2*gp;xx,yy=np.meshgrid(x,y,indexing='ij');weights=(pressure*(xb-xa)*(yb-ya)/4*np.outer(gw,gw)).ravel();xx=xx.ravel();yy=yy.ravel();ix=np.clip(np.searchsorted(mesh.x,xx)-1,0,mesh.nx-1);iy=np.clip(np.searchsorted(mesh.y,yy)-1,0,mesh.ny-1);tx=(xx-mesh.x[ix])/(mesh.x[ix+1]-mesh.x[ix]);ty=(yy-mesh.y[iy])/(mesh.y[iy+1]-mesh.y[iy]);node=iy*(mesh.nx+1)+ix
   for ind,w in [(node,(1-tx)*(1-ty)),(node+1,tx*(1-ty)),(node+mesh.nx+1,(1-tx)*ty),(node+mesh.nx+2,tx*ty)]:np.add.at(f,3*ind+2,weights*w)
 return f
def axle_load(mesh,y,force=80000.,pressure=700000.,wander=0.,order=4):
 return patch_load(mesh,force/2,-.9+wander,y,pressure,order)+patch_load(mesh,force/2,.9+wander,y,pressure,order)
