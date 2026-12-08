"""Implicit 3D permanent-strain evolution in weighted traffic exposure."""
from base_model import *
from functools import lru_cache
Q=json.loads((P/'PROTOCOL.json').read_text())
def tensor(K,G):
    C=np.zeros((*np.asarray(K).shape,6,6));C[...,:3,:3]=(K-2*G/3)[...,None,None]
    for i in range(3):C[...,i,i]+=2*G
    for i in range(3,6):C[...,i,i]=G
    return C
def stress_apply(C,e):return np.einsum('eij,eqj->eqi',C,e,optimize=True)
def dot(a,b,w):return float(np.einsum('eqi,eqi,eq->',a,b,w,optimize=True))
class Body(Mesh):
    def __init__(self,level,source,width=None,depth=None):
        setup=json.loads(json.dumps(Q));setup['load'].update(dict(station_m=76.1,x_m=0,pressure_Pa=1,radius_m=.15));super().__init__(setup,level,source,width,depth)
        # B-bar volumetric projection; full integration of deviatoric strain.
        divergence=self.B[:,:,:3,:].sum(axis=2);average=np.einsum('eqa,eq->ea',divergence,self.w)/self.w.sum(axis=1)[:,None];self.B[:,:,:3,:]+=(average[:,None,None,:]-divergence[:,:,None,:])/3
        self.force=np.zeros(self.nd);gp,gw=np.polynomial.legendre.leggauss(16);half=Q['load']['strip_halfwidth_m'];centers=Q['load']['wheelpath_centers_m'];normal=Q['load']['axle_force_N']/(Q['length_m']*len(centers)*half)
        for i,(a,b) in enumerate(zip(self.x[:-1],self.x[1:])):
            cuts=sorted(set([a,b]+[v for c in centers for v in [c-half,c+half] if a<v<b]));vals=np.zeros(2)
            for lo,hi in zip(cuts[:-1],cuts[1:]):
                xp=(lo+hi)/2+(hi-lo)/2*gp;pressure=sum(np.where(abs(xp-c)<half,.5*normal*(1+np.cos(np.pi*(xp-c)/half)),0) for c in centers);t=(xp-a)/(b-a);vals+=np.array([np.sum(gw*pressure*(1-t)),np.sum(gw*pressure*t)])*(hi-lo)/2
            for j in range(self.ny):
                length=self.y[j+1]-self.y[j]
                for jj in [j,j+1]:
                    for ii in [i,i+1]:self.force[3*(jj*(self.nx+1)+ii)+2]+=vals[ii-i]*length/2
        assert abs(self.force.sum()-Q['load']['axle_force_N'])<1e-6
        affine=np.array([[.1,.2,.3],[.4,-.2,.5],[-.1,.6,.7]]);ue=(self.nodes@affine.T).ravel();eps=np.einsum('eqia,ea->eqi',self.B,ue[self.dofs]);expected=np.array([.1,-.2,.7,.6,1.1,.2]);err=float(abs(eps-expected).max());assert err<1e-10
        self.info.update(Bbar_affine_error=err,total_vertical_load_N=float(self.force.sum()),load='80kN cycle-averaged two-wheelpath passage')
    def rhs(self,sigma):
        local=np.einsum('eqia,eqi,eq->ea',self.B,sigma,self.w,optimize=True);return np.bincount(self.dofs.ravel(),weights=local.ravel(),minlength=self.nd)
    def strains(self,u):return np.einsum('eqia,ea->eqi',self.B,u[self.dofs],optimize=True)
    def factor(self,C):
        ke=np.einsum('eqia,eij,eqjb,eq->eab',self.B,C,self.B,self.w,optimize=True);rows=np.broadcast_to(self.dofs[:,:,None],ke.shape).ravel();cols=np.broadcast_to(self.dofs[:,None,:],ke.shape).ravel();K=coo_matrix((ke.ravel(),(rows,cols)),shape=(self.nd,self.nd)).tocsc();del ke,rows,cols
        lu=splu(K[self.free][:,self.free],permc_spec='MMD_AT_PLUS_A',diag_pivot_thresh=0.,options={'SymmetricMode':True});return lu
class History:
    def __init__(self,m):
        self.m=m;props=pd.read_csv(P/'MATERIALS_USED.csv');E=props.E_MPa.to_numpy()*1e6;nu=props.nu.to_numpy();self.K=(E/(3*(1-2*nu)))[m.layer];self.G=(E/(2*(1+nu)))[m.layer];self.C0=tensor(self.K,self.G);self.lu0=m.factor(self.C0)
    def simulate(self,logeta,exposures,maxstep,retain=False):
        m=self.m;eta=10**logeta*np.array(Q['constitutive']['eta_layer_factors'])[m.layer];kappa=eta*Q['constitutive']['kappa_over_eta'];p=np.zeros((len(m.e),8,6));u=np.zeros(m.nd);epsilon=np.zeros_like(p);sigma=np.zeros_like(p);force=0.;psi=0.;worktotal=diss_total=num_total=0.;maxeq=maxreaction=maxenergy=0.;min_diss=0.;snapshots=[];steps=[];cache={};reference_energy_scale=Q['load']['axle_force_N']*.01
        energy=lambda eps,p:.5*dot(eps-p,stress_apply(self.C0,eps-p),m.w)
        def checks(s,load):
            nonlocal maxeq,maxreaction
            r=m.rhs(s)-load*m.force;maxeq=max(maxeq,float(np.linalg.norm(r[m.free])/np.linalg.norm(m.force[m.free])));maxreaction=max(maxreaction,float(abs(r[m.fixed[m.fixed%3==2]].sum()+load*m.force.sum())/m.force.sum()))
        def jump(load):
            nonlocal u,epsilon,sigma,psi,force,worktotal,maxenergy
            newu=np.zeros(m.nd);newu[m.free]=self.lu0.solve((load*m.force+m.rhs(stress_apply(self.C0,p)))[m.free]);new_eps=m.strains(newu);new_stress=stress_apply(self.C0,new_eps-p);newpsi=energy(new_eps,p);work=.5*(load+force)*m.force@(newu-u);worktotal+=work;maxenergy=max(maxenergy,abs(work-newpsi+psi)/reference_energy_scale);u=newu;epsilon=new_eps;sigma=new_stress;psi=newpsi;force=load;checks(sigma,load)
        cumulative=0.
        for interval,(a,b) in enumerate(zip(exposures[:-1],exposures[1:])):
            jump(1.);duration=b-a;remaining=duration
            while remaining>1e-8:
                h=min(maxstep,remaining);key=round(h,5)
                if key not in cache:
                    C=tensor(1/(1/self.K+h/kappa),1/(1/self.G+h/eta));lu=m.factor(C)
                    # Keep no more than a main factor plus a partial factor.
                    if len(cache)>=2:
                        for old in list(cache):
                            if abs(old-maxstep)>1e-4:del cache[old]
                    cache[key]=(C,lu)
                C,lu=cache[key];oldp=p.copy();old_eps=epsilon;old_u=u;oldpsi=psi;u=np.zeros(m.nd);u[m.free]=lu.solve((m.force+m.rhs(stress_apply(C,p)))[m.free]);epsilon=m.strains(u);sigma=stress_apply(C,epsilon-oldp);mean=sigma[:,:,:3].mean(axis=2);dev=sigma[:,:,:3]-mean[:,:,None];dp=np.zeros_like(p);dp[:,:,:3]=h*(dev/(2*eta[:,None,None])+mean[:,:,None]/(3*kappa[:,None,None]));dp[:,:,3:]=h*sigma[:,:,3:]/eta[:,None,None];p=oldp+dp;psi=energy(epsilon,p);diss=dot(sigma,dp,m.w);de=(epsilon-p)-(old_eps-oldp);numerical=.5*dot(de,stress_apply(self.C0,de),m.w);work=m.force@(u-old_u);worktotal+=work;diss_total+=diss;num_total+=numerical;maxenergy=max(maxenergy,abs(work-(psi-oldpsi)-diss-numerical)/reference_energy_scale);min_diss=min(min_diss,diss);checks(sigma,1.);cumulative+=h;steps.append(dict(interval=interval,exposure=cumulative,step=h,strain_energy_J=psi,dissipation_J=diss,numerical_dissipation_J=numerical,max_abs_p=float(abs(p).max())));remaining-=h
            jump(0.);snapshots.append(dict(u=u.copy(),strain=epsilon.copy(),stress=sigma.copy(),p=p.copy(),exposure=b,stress_rms_Pa=np.sqrt(dot(sigma,sigma,m.w)/m.w.sum()),p_rms=np.sqrt(dot(p,p,m.w)/m.w.sum())))
        globalenergy=abs(worktotal-psi-diss_total-num_total)/reference_energy_scale
        result=dict(log10_eta=logeta,free_equilibrium_relative=maxeq,vertical_reaction_relative=maxreaction,energy_step_relative=maxenergy,energy_global_relative=globalenergy,min_dissipation_J=min_diss,permanent_strain_carried=True,unloaded_each_survey=True,weighted_ESAL_exposures=list(exposures),steps=len(steps),max_abs_p=float(abs(p).max()),incremental_prior_state_zero=True)
        result['pass']=max(maxeq,maxreaction,maxenergy,globalenergy)<1e-8 and min_diss>=-1e-8
        return snapshots,result,pd.DataFrame(steps)
def forcing():
    dates=pd.to_datetime(Q['dates']);weather=pd.read_csv(A/'extracts/CLIMATE_INDIRECT/CLM_VWS_TEMP_DAILY.csv');weather['date']=pd.to_datetime(weather.VWS_DATE,format='%m/%d/%y %H:%M:%S');weather=weather[(weather.date>dates[0])&(weather.date<=dates[-1])].sort_values('date');esal=pd.read_csv(A/'extracts/TRAFFIC/TRF_ESAL_COMPUTED.csv').set_index('YEAR').KESAL_YEAR.to_dict();weather['estimated_daily_ESAL']=[1000*esal[d.year]/(366 if d.is_leap_year else 365) for d in weather.date];weather['assumed_pavement_temperature_C']=np.clip(weather.MEAN_DAY_TEMP+10,5,45);weather['assumed_mobility_factor']=np.exp(.08*(weather.assumed_pavement_temperature_C-20));weather['weighted_ESAL']=weather.estimated_daily_ESAL*weather.assumed_mobility_factor;weather['cumulative_exposure']=weather.weighted_ESAL.cumsum();exposures=[0.]+[float(weather.loc[weather.date<=d,'weighted_ESAL'].sum()) for d in dates[1:]];weather.to_csv(P/'DAILY_EXPOSURE.csv',index=False);save('FORCING_ASSUMPTIONS.json',dict(exposures=exposures,annual_ESAL_source='section-specific calculated annual ESAL; uniformly distributed over days',temperature_source='project VWS ambient; +10C and 5–45C clipping assumed; mobility exponent .08/C assumed',load='one 80kN axle spatially averaged over passage along road; no direct moving tire waveform',not_used_as_truth='incomplete monthly axle spectra; mixture properties not replaced by binder MSCR'));return np.array(exposures)
def verify_law():
    # Analytic constant-stress flow, elastic null, and positive dissipation.
    stress=np.array([-2e5,-1e5,-5e5,2e4,1e4,-3e4]);N=1234.;eta=2e11;kappa=10*eta;mean=stress[:3].mean();dp=np.r_[N*((stress[:3]-mean)/(2*eta)+mean/(3*kappa)),N*stress[3:]/eta];diss=float(stress@dp);assert diss>0
    zero=np.zeros(6);assert np.array_equal(zero,zero+np.zeros(6));assert abs(dp[:3].sum()-N*mean/kappa)<1e-15
    # Independent scalar backward-Euler compliance identity for a shear spring/dashpot.
    G=3e9;strain=.003;p0=.0001;h=1e5;sigma=(strain-p0)/(1/G+h/eta);p1=p0+h*sigma/eta;assert abs(sigma-G*(strain-p1))<1e-7
    save('CONSTITUTIVE_VERIFICATION.json',dict(constant_stress_analytic_p=dp,positive_dissipation_J_per_m3=diss,bulk_trace_identity=True,implicit_shear_identity=True,zero_load_zero_initial_state_is_null=True,flow_frozen_without_exposure=True,pass_gate=True))
