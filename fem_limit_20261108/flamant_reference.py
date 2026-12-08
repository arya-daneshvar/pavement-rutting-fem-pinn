"""Independent mean-mode half-space surface reference for smooth strip loads.

Plane strain: w(x)=-2(1-nu^2)/(pi E) integral p(s) log(|x-s|/1m) ds + C.
Only endpoint-normalized displacement is compared; C cancels exactly.
Reference: Tezzon, Tullini, Minghini, equation7 and plane-strain E definition,
https://iris.unife.it/retrieve/handle/11392/2330466/233155/11392_2330466_POST_TezzonTulliniMinghini_2015.pdf
"""
import numpy as np
from scipy.integrate import quad

def reference(x,E_Pa=1e8,nu=.35,centers=(.8,2.5),halfwidth=.15,total_line_force_N_m=80000/152.4,window=.0508):
 x=np.asarray(x,float);h=window/2
 if E_Pa<=0 or not -1<nu<.5 or h<=0:raise ValueError('Invalid physical reference parameters')
 def antiderivative(t):return 0. if t==0. else t*np.log(abs(t))-t
 def averaged_negative_log(t):return -(antiderivative(t+h)-antiderivative(t-h))/(2*h)
 values=[];errors=[];force=[]
 for c in centers:
  p=lambda s:.5*total_line_force_N_m/(len(centers)*halfwidth)*(1+np.cos(np.pi*(s-c)/halfwidth))
  force.append(quad(p,c-halfwidth,c+halfwidth,epsabs=1e-11,epsrel=1e-12)[0])
 for value in x:
  result=0.;error=0.
  for c in centers:
   a,b=c-halfwidth,c+halfwidth
   def integrand(s):
    p=.5*total_line_force_N_m/(len(centers)*halfwidth)*(1+np.cos(np.pi*(s-c)/halfwidth))
    return p*averaged_negative_log(value-s)
   points=[t for t in [value-h,value+h] if a<t<b]
   q,err=quad(integrand,a,b,points=points,epsabs=1e-10,epsrel=1e-11,limit=150)
   result+=q;error+=err
  values.append(2*(1-nu**2)/(np.pi*E_Pa)*result);errors.append(error)
 elevation=-1000*np.asarray(values)
 observed=elevation-elevation[0]-(elevation[-1]-elevation[0])*(x-x[0])/(x[-1]-x[0])
 return observed,dict(integrated_line_force_N_m=sum(force),load_relative_error=abs(sum(force)/total_line_force_N_m-1),max_quadrature_error_before_elastic_factor=max(errors),reference='independent logarithmic Green function plus analytic transverse box average; no FEM interpolation or stiffness routines')
