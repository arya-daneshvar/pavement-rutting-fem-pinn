"""Project saved states to fixed physical samples without interpolating across layers.
No equilibrium solves. The original case sample exports are retained for provenance.
"""
from runtime import *
import numpy as np
from scipy.interpolate import RegularGridInterpolator

def project_case(name):
 src=O/'numerics'/f'{name}_state.npz';d=np.load(src);nodes=d['nodes'];x=np.unique(nodes[:,0]);y=np.unique(nodes[:,1]);z=np.unique(nodes[:,2]);nx,ny,nz=len(x)-1,len(y)-1,len(z)-1;cx=(x[:-1]+x[1:])/2;cy=(y[:-1]+y[1:])/2;cz=(z[:-1]+z[1:])/2;vol=d['gauss_weights'];layer=d['layer'].reshape(nz,ny,nx)[:,0,0];bounds=[0,.05334,.09144,.11684,.18034,.26416,.381,4.];samples=[];weights=[];layers=[]
 for k,(lo,hi) in enumerate(zip(bounds[:-1],bounds[1:])):
  zz,yy,xx=np.meshgrid(lo+(hi-lo)*(np.arange(3)+.5)/3,np.linspace(-1,1,7),np.linspace(-1.5,1.5,17),indexing='ij');samples.append(np.c_[zz.ravel(),yy.ravel(),xx.ravel()]);weights.extend([(hi-lo)/3*2/7*3/17]*zz.size);layers.extend([k]*zz.size)
 pts=np.concatenate(samples);layers=np.array(layers);out={};sx,sy=np.meshgrid(np.linspace(-1.5,1.5,31),np.linspace(-1,1,9),indexing='ij')
 for ep in ['peak','loaded_end','unload','recovery']:
  u=d[ep+'__u'];surface=u[2:3*(nx+1)*(ny+1):3].reshape(ny+1,nx+1);out[ep+'__surface_mm']=RegularGridInterpolator((y,x),surface)(np.c_[sy.ravel(),sx.ravel()])*1000
  for field in ['stress','strain','p']:
   f=d[ep+'__'+field];vals=(f*vol[:,:,None]).sum(axis=1)/vol.sum(axis=1)[:,None];vals=vals.reshape(nz,ny,nx,6);sampled=np.zeros((len(pts),6))
   for k in range(7):
    mask=layer==k;interp=RegularGridInterpolator((cz[mask],cy,cx),vals[mask],bounds_error=False,fill_value=None);sampled[layers==k]=interp(pts[layers==k])
   out[ep+'__'+field]=sampled
  out[ep+'__weights']=np.array(weights);out[ep+'__layers']=layers;out[ep+'__sample_coords_zyx']=pts
 np.savez_compressed(O/'numerics'/f'{name}_samples_layerwise.npz',**out)
if __name__=='__main__':
 for f in sorted((O/'numerics').glob('*_state.npz')):project_case(f.name.removesuffix('_state.npz'))
 save('SAMPLING_CONTRACT.json',{'projection':'Gauss-weighted cell values, interpolated within each physical layer only; original exports retained','cross_interface_interpolation':False,'strain_tensor_metric_weights':[1,1,1,.5,.5,.5],'stress_tensor_metric_weights':[1,1,1,2,2,2],'purpose':'fixed common-volume refinement diagnostics; no extra equilibrium solves'})
