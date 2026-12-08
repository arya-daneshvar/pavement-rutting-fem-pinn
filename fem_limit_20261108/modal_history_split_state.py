"""Retained-state modal FEM Maxwell integration; conditional candidate only.

Clock units are explicit. Synthetic time histories do not establish field loading,
mixture permanent parameters, or a conversion between exposure and elapsed time.
"""
import numpy as np
import hashlib
from maxwell_state import mobility,effective

class History:
    def __init__(self,model,C0,eta,kappa,clock_unit):
        if not clock_unit:raise ValueError('Declare the constitutive clock unit')
        self.m=model;self.C0=np.asarray(C0);self.M=mobility(eta,kappa);self.clock_unit=clock_unit
        self.signature=hashlib.sha256(b'split-state-v1'+self.C0.tobytes()+self.M.tobytes()+model.nodes.tobytes()+model.e.tobytes()+str(model.k).encode()+clock_unit.encode()).hexdigest()
        self.elastic=None;self.cached=None
        self.p=np.zeros((len(model.e),9,6),complex);self.u=np.zeros(model.nd,complex);self.u_low=np.zeros(model.nd,complex)
        self.eps,self.coords,self.w=model.gp_fields(self.u)
        self.sigma=np.zeros_like(self.p);self.force=np.zeros(model.nd,complex)
        self.clock=0.;self.records=[];self.total_work=0.;self.total_diss=0.;self.total_numerical=0.
    def dot(self,a,b):return float(np.real(np.einsum('eqi,eqi,eq->',a.conj(),b,self.w,optimize=True)))
    def apply(self,C,e):return np.einsum('eij,eqj->eqi',C[self.m.layer],e,optimize=True)
    def energy(self,eps,p):
        e=eps-p
        return .5*self.dot(e,self.apply(self.C0,e))
    def _accept(self,result,pnew,force,kind,h,work,diss,numerical,old_energy):
        new_energy=self.energy(result['strain'],pnew)
        sigma=self.apply(self.C0,result['strain']-pnew)
        identity=float(np.linalg.norm(sigma-result['stress'])/max(np.linalg.norm(sigma),1.))
        scale=max(abs(work),abs(diss),abs(numerical),abs(old_energy),abs(new_energy),1e-16)
        error=abs(work-(new_energy-old_energy)-diss-numerical)/scale
        self.total_work+=work;self.total_diss+=diss;self.total_numerical+=numerical
        global_error=abs(self.total_work-new_energy-self.total_diss-self.total_numerical)/max(abs(self.total_work),abs(new_energy),abs(self.total_diss),abs(self.total_numerical),1e-16)
        record=dict(kind=kind,h=h,clock=self.clock+h,energy=new_energy,external_work=work,dissipation=diss,numerical_dissipation=numerical,energy_relative=error,global_energy_relative=global_error,constitutive_relative=identity,checks=result['checks'],diagnostics=result.get('diagnostics',{}),max_abs_p=float(abs(pnew).max()))
        if max(error,global_error,identity,max(result['checks'].values()))>1e-8 or diss< -1e-12:raise RuntimeError(f'History force/constitutive/energy gate failed: {record}')
        self.p=pnew;self.u=result['u'];self.u_low=result['u_low'];self.eps=result['strain'];self.sigma=sigma;self.force=np.asarray(force).copy();self.clock+=h;self.records.append(record)
        return record
    def jump(self,force):
        force=np.asarray(force,complex);old_energy=self.energy(self.eps,self.p)
        self.cached=None
        if self.elastic is None:self.elastic=self.m.operator(self.C0)
        result=self.m.solve(self.elastic,force,self.p)
        load=.5*(self.force+force)
        work=float(np.real(np.vdot(load,result['u']-self.u)+np.vdot(load,result['u_low']-self.u_low)))
        return self._accept(result,self.p.copy(),force,'elastic_load_jump',0.,work,0.,0.,old_energy)
    def step(self,h):
        if h<=0 or not np.isfinite(h):raise ValueError('Positive finite integration step required')
        if self.cached is None or self.cached[0]!=h:
            # Retain exactly one factor: rebuild the elastic operator only for load jumps.
            self.cached=None
            self.elastic=None
            self.cached=(h,self.m.operator(effective(self.C0,self.M,h)))
        old_energy=self.energy(self.eps,self.p)
        result=self.m.solve(self.cached[1],self.force,self.p)
        dp=h*np.einsum('eij,eqj->eqi',self.M[self.m.layer],result['stress'],optimize=True)
        pnew=self.p+dp
        diss=self.dot(result['stress'],dp)
        de=(result['strain']-pnew)-(self.eps-self.p)
        numerical=.5*self.dot(de,self.apply(self.C0,de))
        work=float(np.real(np.vdot(self.force,result['u']-self.u)+np.vdot(self.force,result['u_low']-self.u_low)))
        return self._accept(result,pnew,self.force,'backward_Euler',h,work,diss,numerical,old_energy)
    def checkpoint(self):
        return dict(u=self.u.copy(),u_low=self.u_low.copy(),p=self.p.copy(),eps=self.eps.copy(),sigma=self.sigma.copy(),force=self.force.copy(),clock=self.clock,total_work=self.total_work,total_diss=self.total_diss,total_numerical=self.total_numerical,signature=self.signature,records=[dict(r,checks=dict(r['checks'])) for r in self.records])
    def restore(self,state):
        if state.get('signature')!=self.signature:raise ValueError('Checkpoint model/material/clock signature mismatch')
        for key in ['u','u_low','p','eps','sigma','force']:
            if np.shape(state[key])!=np.shape(getattr(self,key)):raise ValueError(f'Checkpoint shape mismatch: {key}')
            setattr(self,key,np.asarray(state[key]).copy())
        for key in ['clock','total_work','total_diss','total_numerical']:setattr(self,key,float(state[key]))
        self.records=[dict(r,checks=dict(r['checks'])) for r in state['records']]

    def permanent_at(self,x,z,layer):
        # Exact within the biquadratic state space of this linear Maxwell model.
        # This is interpolation of integration-point state, not stress recovery.
        m=self.m
        ix=np.clip(np.searchsorted(m.xc,x,side='right')-1,0,len(m.xc)-2)
        iz=np.clip(np.searchsorted(m.zc,z,side='right')-1,0,len(m.zc)-2)
        e=iz*(len(m.xc)-1)+ix
        if m.layer[e]!=layer:raise ValueError('Material query mismatch')
        qx=2*(x-m.xc[ix])/(m.xc[ix+1]-m.xc[ix])-1
        qz=2*(z-m.zc[iz])/(m.zc[iz+1]-m.zc[iz])-1
        gp,_=np.polynomial.legendre.leggauss(3)
        def basis(q):
            return np.array([np.prod([(q-gp[j])/(gp[i]-gp[j]) for j in range(3) if j!=i]) for i in range(3)])
        return np.einsum('i,j,ijc->c',basis(qx),basis(qz),self.p[e].reshape(3,3,6))
    def fields(self,points):
        return self.m.fields(dict(u=self.u,u_low=self.u_low),points,self.C0,self.permanent_at)
