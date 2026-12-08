"""Native shoulder-offset shape operator; no crop recentering or stretching."""
import numpy as np

def reference_line(x,z):
 x=np.asarray(x);z=np.asarray(z)
 if len(x)<3 or np.any(np.diff(x)<=0):raise ValueError('ordered unique offsets required')
 return z-z[0]-(z[-1]-z[0])*(x-x[0])/(x[-1]-x[0])
def wire(x,z):
 # Independent upper-hull construction, affine-invariant; native half-lane only.
 x=np.asarray(x);z=reference_line(x,z);h=[]
 for i in range(len(x)):
  while len(h)>1:
   a,b=h[-2:]
   cross=(x[b]-x[a])*(z[i]-z[b])-(z[b]-z[a])*(x[i]-x[b])
   if cross>=0:h.pop()
   else:break
  h.append(i)
 upper=np.interp(x,x[h],z[h]);depth=upper-z;mid=(x[0]+x[-1])/2
 return np.array([depth[x<=mid].max(),depth[x>=mid].max()])
def signed_change(x,z0,z1):return reference_line(x,np.asarray(z1)-z0)
