"""Compensated element action with exact two-component local differences."""
import numpy as np
from numba import njit

@njit(cache=True,fastmath=False)
def add(a,b):
    s=a+b;z=s-a
    return s,(a-(s-z))+(b-z)

@njit(cache=True,fastmath=False)
def product(a,b):
    p=a*b;split=134217729.
    ca=split*a;ah=ca-(ca-a);al=a-ah
    cb=split*b;bh=cb-(cb-b);bl=b-bh
    return p,((ah*bh-p)+ah*bl+al*bh)+al*bl

@njit(cache=True,fastmath=False)
def dot(a,b):
    s=0.;c=0.
    for i in range(len(a)):
        p,e=product(a[i],b[i]);s,t=add(s,p);c+=t+e
    return s+c

@njit(cache=True,fastmath=False)
def action(B,W,C,layers,dofs,high,low):
    force=np.zeros(len(high));correction=np.zeros(len(high));energy=0.;ec=0.
    for e in range(len(dofs)):
        h=high[dofs[e]].copy();l=low[dofs[e]].copy()
        reference=h[17];reference_low=l[17]
        for j in range(1,18,2):
            value,error=add(h[j],-reference)
            h[j]=value;l[j]=(l[j]-reference_low)+error
        local=np.zeros(18);local_c=np.zeros(18)
        for q in range(len(W)):
            strain=np.empty(4);stress=np.empty(4)
            for i in range(4):strain[i]=dot(B[q,e,i],h)+dot(B[q,e,i],l)
            for i in range(4):stress[i]=dot(C[layers[e],i],strain)
            value=.5*dot(strain,stress)*W[q,e];energy,error=add(energy,value);ec+=error
            for j in range(18):
                value=dot(B[q,e,:,j],stress)*W[q,e]
                local[j],error=add(local[j],value);local_c[j]+=error
        local+=local_c
        local[17]=-dot(np.ones(8),local[1:17:2])
        for j in range(18):
            k=dofs[e,j];force[k],error=add(force[k],local[j]);correction[k]+=error
    return force+correction,energy+ec

def verify():
    from decimal import Decimal,localcontext
    a=np.array([1e16,1.,-1e16]);assert dot(a,np.ones(3))==1.
    high,error=add(1e16,1.);assert high==1e16 and error==1.
    a=np.array([.1,1e12,-1e12,1e-8]);b=np.array([.3,.7,.7,1.])
    with localcontext() as context:
        context.prec=80
        exact=sum((Decimal(float(x))*Decimal(float(y)) for x,y in zip(a,b)),Decimal(0))
        assert abs(Decimal(float(dot(a,b)))-exact)<Decimal('1e-16')
    return dict(cancellation_pass=True,error_free_difference_pass=True,decimal_dot_reference_pass=True)
