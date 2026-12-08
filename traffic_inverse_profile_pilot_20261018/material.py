"""Positive-dissipation event flow; stress tensor Voigt, strain engineering shear."""
import numpy as np
W=np.array([1,1,1,2,2,2.])
def elasticity(E,nu):
 E=np.asarray(E);nu=np.asarray(nu);G=E/(2*(1+nu));lam=E*nu/((1+nu)*(1-2*nu));C=np.zeros((*E.shape,6,6));C[...,:3,:3]=lam[...,None,None]
 for i in range(3):C[...,i,i]+=2*G
 for i in range(3,6):C[...,i,i]=G
 return C
def invariants(s):
 p=s[...,:3].mean(axis=-1);d=s.copy();d[...,:3]-=p[...,None];q=np.sqrt(1.5*np.sum(d*d*W,axis=-1));return p,d,q
def potential(s,A=1e-5,n=2,beta=.3,q0=1e6):
 p,d,q=invariants(s);return A*q0/(n+1)*((q/q0)**(n+1)+beta*(np.maximum(-p,0)/q0)**(n+1))
def rate(s,A=1e-5,n=2,beta=.3,q0=1e6,event=True):
 if not event:return np.zeros_like(s)
 p,d,q=invariants(s);fac=1.5*A*q**(n-1)/q0**n;r=fac[...,None]*d;r[...,3:]*=2;r[...,:3]-=(A*beta*(np.maximum(-p,0)/q0)**n/3)[...,None];return r

def tensor(s,engineering=False):
 t=np.zeros((*s.shape[:-1],3,3));t[...,0,0]=s[...,0];t[...,1,1]=s[...,1];t[...,2,2]=s[...,2]
 for j,(a,b) in enumerate([(0,1),(1,2),(0,2)],3):t[...,a,b]=t[...,b,a]=s[...,j]/(2 if engineering else 1)
 return t
def voigt(t,engineering=False):
 return np.stack([t[...,0,0],t[...,1,1],t[...,2,2],t[...,0,1]*(2 if engineering else 1),t[...,1,2]*(2 if engineering else 1),t[...,0,2]*(2 if engineering else 1)],axis=-1)
def equivalent(e):
 t=tensor(e,True);dev=t-np.trace(t,axis1=-2,axis2=-1)[...,None,None]*np.eye(3)/3;return np.sqrt(2/3*np.sum(dev*dev,axis=(-2,-1)))
