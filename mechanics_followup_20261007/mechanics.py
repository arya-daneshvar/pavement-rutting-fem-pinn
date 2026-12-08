"""Bounded displacement-only neural verification. No FEM fields in training."""
import copy, json, time
from pathlib import Path
import numpy as np
import torch
import yaml
from scipy.stats import qmc
from pde_pinn_elastic.interface_research.src.models import TwoLayerPINN
from pde_pinn_elastic.interface_research.src.mechanics import fields, equilibrium
from pde_pinn_elastic.interface_research.src.losses import compute, weighted_total, interface_values
from .reference_repairs import generate, q4_B
import pde_pinn_elastic.src.fem_benchmark as reference_module
from pde_pinn_elastic.interface_research.src.evaluate import fem_config, evaluate_pinn, interface_diagnostics, scales
from pde_pinn_elastic.src.fem_benchmark import solve, evaluate_points, plane_strain_matrix, save_solution
from pde_pinn_elastic.src.materials import stack_from_config
from pde_pinn_elastic.src.boundary_conditions import cosine_pressure_numpy

ROOT=Path(__file__).resolve().parents[1]; OUT=Path(__file__).parent/'outputs'
P=json.loads((Path(__file__).parent/'protocol.json').read_text())
torch.set_default_dtype(torch.float64); torch.set_num_threads(1)
# Isolated successor correction; axis-aligned rectangular-reference values are identical.
reference_module.q4_B=q4_B

def config(ratio=1,seed=7103):
    c=yaml.safe_load((ROOT/'pde_pinn_elastic/interface_research/configs/dd_displacement_fixed.yaml').read_text())
    c['experiment']['seed']=seed
    c['materials'][0]['E_mpa']=100.*ratio
    # Keep original geometry, pressure, Poisson ratios and physical scales.
    c['collocation']['train'].update(interior_per_layer=256,interface=256,force=257)
    c['benchmark'].update(nx=60,elements_per_layer=[6,18])
    return c

def tensor(a): return torch.tensor(a,requires_grad=True)
def stats(a,points=None):
    a=np.asarray(a); magnitude=np.linalg.norm(a,axis=1) if a.ndim==2 else np.abs(a)
    d=dict(rmse=float(np.sqrt(np.mean(a*a))),p99=float(np.percentile(magnitude,99)),max=float(magnitude.max()))
    if points is not None: d['max_location_m']=np.asarray(points)[int(np.argmax(magnitude))].tolist()
    return d

class ExactManufactured:
    formulation='displacement'
    def __init__(self,c): self.c=c
    def forward_layer(self,q,k):
        # t=z*-zi*, C=lam+2mu; uz=t/C + t² (1+x²)/Ehat.
        # ux=0. Interface u=0, szz=1, txz=0 exactly, despite E jump.
        e=self.c['materials'][k]['E_mpa']/self.c['scales']['modulus_mpa']; nu=self.c['materials'][k]['nu']
        mu=e/(2*(1+nu)); lam=e*nu/((1+nu)*(1-2*nu))
        x=q[:,0:1]; t=q[:,1:2]-self.c['geometry']['interface_depth_m']/self.c['scales']['length_m']
        return torch.cat([0*x, t/(lam+2*mu)+t*t*(1+x*x)/e],dim=1)

def manufactured_forcing(q,k,c):
    e=c['materials'][k]['E_mpa']/c['scales']['modulus_mpa']; nu=c['materials'][k]['nu']
    mu=e/(2*(1+nu)); lam=e*nu/((1+nu)*(1-2*nu))
    x=q[:,0:1]; t=q[:,1:2]-c['geometry']['interface_depth_m']/c['scales']['length_m']
    # div sigma + b =0, no coefficient differentiation across interface.
    return -torch.cat([4*(lam+mu)*x*t/e, 2*mu*t*t/e+2*(lam+2*mu)*(1+x*x)/e],dim=1)

def derivative_checks():
    c=config(50); torch.manual_seed(P['seed']); model=TwoLayerPINN(c)
    out={}; identities=[]
    for k in (0,1):
        q=generate(c,920001,validation=True).interior[k][:32]
        cur=fields(model,tensor(q),k,c); h=1e-5
        grads=[]; stressgrads=[]
        for axis in (0,1):
            dq=np.zeros_like(q); dq[:,axis]=h
            plus=model.forward_layer(tensor(q+dq),k).detach().numpy(); minus=model.forward_layer(tensor(q-dq),k).detach().numpy()
            grads.append((plus-minus)/(2*h))
            sp=fields(model,tensor(q+dq),k,c).stress_star.detach().numpy(); sm=fields(model,tensor(q-dq),k,c).stress_star.detach().numpy()
            stressgrads.append((sp-sm)/(2*h))
        strain=np.column_stack([grads[0][:,0],grads[1][:,1],grads[1][:,0]+grads[0][:,1]])
        eq=np.column_stack([stressgrads[0][:,0]+stressgrads[1][:,2],stressgrads[0][:,2]+stressgrads[1][:,1]])
        L,S,U=scales(c); mat=c['materials'][k]; C=plane_strain_matrix(mat['E_mpa']*1e6,mat['nu'])
        replay=(cur.strain_star.detach().numpy()*U/L)@C.T/S
        out[str(k)]=dict(fd_strain_max=float(np.max(np.abs(strain-cur.strain_star.detach().numpy()))),fd_equilibrium_max=float(np.max(np.abs(eq-equilibrium(cur).detach().numpy()))),physical_constitutive_replay_max=float(np.max(np.abs(replay-cur.stress_star.detach().numpy()))))
        exact=ExactManufactured(c); f=fields(exact,tensor(q),k,c)
        x=q[:,0]; z=q[:,1]-c['geometry']['interface_depth_m']/L; e=mat['E_mpa']/c['scales']['modulus_mpa']; nu=mat['nu']; mu=e/(2*(1+nu)); lam=e*nu/((1+nu)*(1-2*nu))
        analytic=np.column_stack([x*0,1/(lam+2*mu)+2*z*(1+x*x)/e,2*x*z*z/e])
        identities.append(float(np.max(np.abs(f.strain_star.detach().numpy()-analytic))))
        out[str(k)]['manufactured_forcing_identity_max']=float(torch.max(torch.abs(equilibrium(f)+manufactured_forcing(f.coordinates_star,k,c))).detach())
    ix=np.linspace(-2,2,1001); interface=interface_diagnostics(ExactManufactured(c),c,ix,'exact')
    out['manufactured_kinematic_identity_max']=max(identities)
    out['manufactured_interface']={k:v for k,v in interface.items() if k.endswith('metrics')}
    out['pass']=max(identities)<=P['kinematic_identity_max'] and all(out[str(k)]['physical_constitutive_replay_max']<=1e-10 and out[str(k)]['manufactured_forcing_identity_max']<=1e-10 and out[str(k)]['fd_strain_max']<1e-5 and out[str(k)]['fd_equilibrium_max']<1e-4 for k in (0,1))
    (OUT/'derivative_checks.json').write_text(json.dumps(out,indent=2)); print('derivative checks',out['pass'],flush=True)
    return out

def independent_points(c):
    # Frozen, never used by either optimizer; one-sided interface/contact neighborhoods included.
    uv=qmc.Sobol(2,scramble=True,seed=920001).random_base2(10)
    pts=[]; tags=[]; zi=c['geometry']['interface_depth_m']; H=c['geometry']['depth_m']
    for k,(a,b) in enumerate(((0,zi),(zi,H))):
        q=np.column_stack([-2+4*uv[:,0],a+(b-a)*(.001+.998*uv[:,1])]); pts.extend(q); tags.extend(['interior']*len(q))
        for z in (a+1e-4,b-1e-4):
            q=np.column_stack([np.linspace(-2,2,161),np.full(161,z)]); pts.extend(q); tags.extend(['interface' if abs(z-zi)<.001 else 'boundary']*len(q))
    for x in (-.2,0,.2):
        for k,(a,b) in enumerate(((0,zi),(zi,H))):
            q=np.column_stack([np.full(100,x),np.linspace(a+1e-4,b-1e-4,100)]); pts.extend(q); tags.extend(['contact']*len(q))
    return np.asarray(pts),np.asarray(tags)

def reference(c,ratio):
    path=OUT/f'reference_ratio_{ratio}'; path.mkdir(exist_ok=True)
    pts,tags=independent_points(c); np.savez(path/'frozen_points.npz',points_m=pts,tags=tags)
    fc=fem_config(c); stack=stack_from_config(fc); history=[]; prior=None; start=time.perf_counter()
    for refinement in (1,2,4,8):
        t=time.perf_counter(); sol=solve(fc,stack,refinement=refinement); f=evaluate_points(sol,stack,pts)
        x=np.linspace(-2,2,801); surface=evaluate_points(sol,stack,np.column_stack([x,x*0]))['displacement_m'][:,1]
        row=dict(nx=len(sol.x_m)-1,nz=len(sol.z_m)-1,wall_seconds=time.perf_counter()-t,load_error=abs(sol.applied_load_n_per_m-140000)/140000,balance_error=abs(sol.applied_load_n_per_m+sol.reaction_n_per_m)/140000,free_residual=sol.free_residual_relative)
        if prior is not None:
            row['surface_change_fraction']=float(np.max(np.abs(surface-prior[1]))/np.max(np.abs(surface)))
            for field in ('displacement_m','stress_pa'):
                for tag in ('all','interior','interface','contact','boundary'):
                    mask=np.ones(len(pts),bool) if tag=='all' else tags==tag
                    # Relative RMS vector change; report stress separately from near-zero components.
                    row[field+'_'+tag+'_change_fraction']=float(np.sqrt(np.mean((f[field][mask]-prior[0][field][mask])**2))/np.sqrt(np.mean(f[field][mask]**2)))
            row['pass']=all(v<=.02 for key,v in row.items() if key.endswith('change_fraction')) and row['load_error']<.02 and row['balance_error']<.05
        else: row['pass']=False
        history.append(row); (path/'convergence.json').write_text(json.dumps(history,indent=2)); print('reference',ratio,row,flush=True)
        prior=f,surface
        if row['pass']: break
    save_solution(sol,path/'solution.npz'); np.savez(path/'fields.npz',**f)
    return dict(pass_gate=history[-1]['pass'],wall_seconds=time.perf_counter()-start,history=history),pts,tags,f

def optimize(model,objective,path):
    path.mkdir(exist_ok=True); start=time.perf_counter(); count=0; hist=[]
    optimizer=torch.optim.LBFGS(model.parameters(),lr=1,max_iter=P['lbfgs_max_iterations'],max_eval=P['lbfgs_max_evaluations'],history_size=50,line_search_fn='strong_wolfe',tolerance_grad=1e-9,tolerance_change=1e-12)
    class BudgetStop(Exception): pass
    def closure():
        nonlocal count
        if time.perf_counter()-start>P['per_run_wall_limit_s']: raise BudgetStop()
        optimizer.zero_grad(); value=objective(); value.backward(); count+=1
        hist.append(dict(evaluation=count,loss=float(value.detach()),wall_seconds=time.perf_counter()-start))
        if count==P['pilot_evaluations']:
            pilot=dict(wall_seconds=time.perf_counter()-start,estimated_max_eval_seconds=(time.perf_counter()-start)*P['lbfgs_max_evaluations']/count,wall_limit_seconds=P['per_run_wall_limit_s'])
            (path/'pilot.json').write_text(json.dumps(pilot,indent=2)); print('pilot',path.name,pilot,flush=True)
        return value
    reason='optimizer_budget_complete'
    try: optimizer.step(closure)
    except BudgetStop: reason='wall_budget_reached'
    torch.save(model.state_dict(),path/'model.pt'); (path/'convergence.json').write_text(json.dumps(hist,indent=2))
    result=dict(wall_seconds=time.perf_counter()-start,evaluations=count,stop=reason,final_training_objective=hist[-1]['loss'],uses_fem_training=False)
    (path/'runtime.json').write_text(json.dumps(result,indent=2)); return result

def manufactured(candidate):
    c=config(2); c['model'].update(hard_boundaries=False,shared_trace=False)
    torch.manual_seed(P['seed']); model=TwoLayerPINN(c); exact=ExactManufactured(c)
    train=generate(c,P['seed']); qs=[tensor(p) for p in train.interior]
    bounds=[tensor(np.vstack([train.loaded,train.unloaded,train.sides[0][0],train.sides[1][0]])),tensor(np.vstack([train.bottom,train.sides[0][1],train.sides[1][1]]))]
    targets=[exact.forward_layer(p,k).detach() for k,p in enumerate(bounds)]
    ip=tensor(train.interface)
    def objective():
        val=0
        for k,q in enumerate(qs):
            f=fields(model,q,k,c); val=val+torch.mean((equilibrium(f)+manufactured_forcing(q,k,c))**2)
            val=val+20*torch.mean((model.forward_layer(bounds[k],k)-targets[k])**2)
        _,_,j=interface_values(model,ip,c,'exact'); return val+20*sum(torch.mean(a*a) for a in j.values())
    path=OUT/(candidate+'_manufactured'); runtime=optimize(model,objective,path)
    test=generate(c,920001,validation=True); met={}; errors=[]; truth=[]
    for k in (0,1):
        q=tensor(test.interior[k]); f=fields(model,q,k,c); target=exact.forward_layer(q,k).detach().numpy(); pred=f.displacement_star.detach().numpy()
        met[str(k)]=stats((equilibrium(f)+manufactured_forcing(q,k,c)).detach().numpy(),test.interior[k]*1.5)
        errors.extend((pred-target).ravel()); truth.extend(target.ravel())
    nrmse=float(np.sqrt(np.mean(np.square(errors)))/np.percentile(np.abs(truth),95))
    inter=interface_diagnostics(model,c,np.linspace(-2,2,1001),'exact'); jumps={k:v for k,v in inter.items() if k.endswith('metrics')}
    passes=nrmse<=.05 and all(met[str(k)]['rmse']<=.02 for k in (0,1)) and all(v['rmse_star']<=(.01 if '_u' in k else .03) for k,v in jumps.items())
    result=dict(candidate=candidate,case='manufactured',u_nrmse=nrmse,equilibrium=met,interface=jumps,pass_gate=passes,**runtime)
    (path/'metrics.json').write_text(json.dumps(result,indent=2)); print('manufactured',candidate,nrmse,passes,flush=True)
    return result

class ManufacturedEnergyModel(TwoLayerPINN):
    """Coons lift of boundary data, plus layer bubbles and an unknown shared trace."""
    def __init__(self,c):
        c=copy.deepcopy(c); c['model'].update(shared_trace=True,hard_boundaries=False)
        super().__init__(c); self.c=c; self.exact=ExactManufactured(c)
    def forward_layer(self,q,k):
        x=q[:,0:1]; z=q[:,1:2]; a,b=self.layer_bounds_star[k]
        s=(x+self.width_star/2)/self.width_star; t=(z-a)/(b-a)
        def edge(xx,zz): return self.exact.forward_layer(torch.cat([xx,zz],dim=1),k)
        left=edge(x*0-self.width_star/2,z); right=edge(x*0+self.width_star/2,z)
        top=edge(x,z*0+a); bottom=edge(x,z*0+b)
        corners=(1-s)*(1-t)*edge(x*0-self.width_star/2,z*0+a)+s*(1-t)*edge(x*0+self.width_star/2,z*0+a)+(1-s)*t*edge(x*0-self.width_star/2,z*0+b)+s*t*edge(x*0+self.width_star/2,z*0+b)
        lift=(1-s)*left+s*right+(1-t)*top+t*bottom-corners
        raw=self._symmetric_output(self.networks[k],self._input(q,k))
        trace=self._trace(q)*(1-(2*x/self.width_star)**2)
        return lift+s*(1-s)*t*(1-t)*raw+(t if k==0 else 1-t)*trace

def manufactured_energy():
    c=config(2); torch.manual_seed(P['seed']); model=ManufacturedEnergyModel(c)
    # Same volume quadrature as candidate 2, b is independently derived analytically.
    L,_,_=scales(c); x,wx=gauss_panels([-2,-.6,-.2,0,.2,.6,2],8)
    qs=[]; ws=[]
    for a,b in ((0,.25),(.25,1.5)):
        z,wz=gauss_panels(np.linspace(a,b,5),4); xx,zz=np.meshgrid(x,z)
        qs.append(tensor(np.column_stack([xx.ravel(),zz.ravel()])/L)); ws.append(torch.tensor(np.outer(wz,wx).ravel()/L**2))
    def objective():
        val=0
        for k,q in enumerate(qs):
            f=fields(model,q,k,c); b=manufactured_forcing(q,k,c)
            val+=torch.sum(ws[k]*(.5*torch.sum(f.strain_star*f.stress_star,dim=1)-torch.sum(b*f.displacement_star,dim=1)))
        return val
    path=OUT/'displacement_energy_shared_trace_manufactured_energy'; runtime=optimize(model,objective,path)
    pts,tags=independent_points(c); pred=evaluate_pinn(model,pts,c); exact=ExactManufactured(c); truth=evaluate_pinn(exact,pts,c)
    errors=pred['displacement_m']-truth['displacement_m']; norm=np.percentile(np.abs(truth['displacement_m']),95)
    met={str(k):stats(pred['equilibrium_star'][pred['layer']==k]+manufactured_forcing(tensor(pts[pred['layer']==k]/L),k,c).detach().numpy(),pts[pred['layer']==k]) for k in (0,1)}
    inter=interface_diagnostics(model,c,np.linspace(-2,2,1001),'exact'); jumps={k:v for k,v in inter.items() if k.endswith('metrics')}
    nrmse=stats(errors)['rmse']/norm
    passes=nrmse<=.05 and all(met[str(k)]['rmse']<=.02 for k in (0,1)) and all(v['rmse_star']<=(.01 if '_u' in k else .03) and v['max_star']<=(.03 if '_u' in k else .1) for k,v in jumps.items())
    result=dict(candidate='displacement_energy_shared_trace',case='manufactured_energy',u_nrmse=nrmse,equilibrium=met,interface=jumps,pass_gate=passes,**runtime)
    (path/'metrics.json').write_text(json.dumps(result,indent=2));print('energy manufactured',nrmse,passes,flush=True);return result

def gauss_panels(edges,n):
    x,w=np.polynomial.legendre.leggauss(n); coords=[]; weights=[]
    for a,b in zip(edges[:-1],edges[1:]): coords.extend((a+b)/2+(b-a)/2*x); weights.extend((b-a)/2*w)
    return np.array(coords),np.array(weights)

def energy_objective(model,c):
    L,_,_=scales(c); x,wx=gauss_panels([-2,-.6,-.2,0,.2,.6,2],8)
    qs=[]; weights=[]
    for a,b in ((0,.25),(.25,1.5)):
        z,wz=gauss_panels(np.linspace(a,b,5),4); xx,zz=np.meshgrid(x,z)
        qs.append(tensor(np.column_stack([xx.ravel(),zz.ravel()])/L)); weights.append(torch.tensor(np.outer(wz,wx).ravel()/L**2))
    sx,sw=gauss_panels([-.2,0,.2],24); sq=tensor(np.column_stack([sx,sx*0])/L)
    p=torch.tensor(cosine_pressure_numpy(sx,c['loading'])/(c['scales']['stress_kpa']*1e3)); sw=torch.tensor(sw/L)
    def objective():
        val=0
        for k,q in enumerate(qs):
            f=fields(model,q,k,c); val+=.5*torch.sum(weights[k]*torch.sum(f.strain_star*f.stress_star,dim=1))
        return val-torch.sum(sw*p*model.forward_layer(sq,0)[:,1])
    return objective

def evaluate(model,c,pts,tags,ref,path):
    pred=evaluate_pinn(model,pts,c); L,S,U=scales(c); result={}
    for key,index in [('u',None),('uz',1),('szz',1)]:
        field='stress_pa' if key=='szz' else 'displacement_m'; a=pred[field]; b=ref[field]
        if index is not None: a=a[:,index]; b=b[:,index]
        norm=float(np.percentile(np.linalg.norm(b,axis=1) if b.ndim==2 else np.abs(b),95))
        result[key]=dict(nrmse=stats(a-b)['rmse']/norm,normalizer=norm,**stats(a-b,pts))
    result['equilibrium']={str(k):stats(pred['equilibrium_star'][pred['layer']==k],pts[pred['layer']==k]) for k in (0,1)}
    result['local']={tag:dict(u_error=stats(pred['displacement_m'][tags==tag]-ref['displacement_m'][tags==tag],pts[tags==tag]),stress_error=stats(pred['stress_pa'][tags==tag]-ref['stress_pa'][tags==tag],pts[tags==tag]),equilibrium=stats(pred['equilibrium_star'][tags==tag],pts[tags==tag])) for tag in np.unique(tags)}
    inter=interface_diagnostics(model,c,np.linspace(-2,2,1001),'exact'); result['interface']={k:v for k,v in inter.items() if k.endswith('metrics')}
    validation=generate(c,920001,validation=True); loss=compute(model,validation,c,torch.float64,torch.device('cpu'))
    result['force_vertical_fraction']=float(loss.diagnostics['vertical_force_imbalance_fraction'].detach())
    result['force_horizontal_fraction']=abs(float(loss.diagnostics['horizontal_force_imbalance_star'].detach()))/(140000/(S*L))
    result['constitutive_exact']=True
    # Preserve the prior localized interface guards (0.03 displacement, 0.10 traction).
    # Numerical p99/max and locations are retained for human review; no new max threshold.
    gates=dict(displacement=result['u']['nrmse']<=.10 and result['uz']['nrmse']<=.10,stress=result['szz']['nrmse']<=.15,local_equilibrium=all(v['rmse']<=.075 for v in result['equilibrium'].values()),force=result['force_vertical_fraction']<=.05 and result['force_horizontal_fraction']<=.05,interface=all(v['rmse_star']<=(.01 if '_u' in k else .03) and v['max_star']<=(.03 if '_u' in k else .10) for k,v in result['interface'].items()),local_neighborhood_equilibrium=all(v['equilibrium']['rmse']<=.075 for v in result['local'].values()))
    result['gates']=gates; result['pass_gate']=all(gates.values())
    np.savez(path/'independent_fields.npz',points_m=pts,tags=tags,**pred)
    import pandas as pd
    pd.DataFrame({k:v for k,v in inter.items() if isinstance(v,np.ndarray)}).to_csv(path/'interface.csv',index=False)
    return result

def elastic(candidate,ratio,refbundle):
    c=config(ratio); c['model']['shared_trace']=candidate.endswith('shared_trace')
    torch.manual_seed(P['seed']); model=TwoLayerPINN(c)
    path=OUT/f'{candidate}_ratio_{ratio}'; path.mkdir(exist_ok=True)
    (path/'config.yaml').write_text(yaml.safe_dump(c))
    if candidate.endswith('shared_trace'): objective=energy_objective(model,c)
    else:
        points=generate(c,P['seed']); points.save(path/'training_points.npz',P['seed'])
        weights=dict(upper_pde=20,lower_pde=20,surface=100,displacement_boundary=20,side_boundary=20,outer_boundary=0,interface_u=200,interface_t=200,force=200,upper_constitutive=0,lower_constitutive=0)
        def objective(): return weighted_total(compute(model,points,c,torch.float64,torch.device('cpu')),weights,None)
    runtime=optimize(model,objective,path); refstatus,pts,tags,ref=refbundle
    met=evaluate(model,c,pts,tags,ref,path); met['gates']['reference_convergence']=refstatus['pass_gate']; met['pass_gate']=all(met['gates'].values())
    met['reference_field_comparison_status']='verified' if refstatus['pass_gate'] else 'provisional only; do not judge neural field accuracy against unconverged reference'
    if not refstatus['pass_gate']:
        met['gates']['displacement']=None; met['gates']['stress']=None
    result=dict(candidate=candidate,case=f'ratio_{ratio}',**met,**runtime)
    (path/'metrics.json').write_text(json.dumps(result,indent=2)); print('elastic',candidate,ratio,result['pass_gate'],result['gates'],flush=True)
    return result

def run():
    OUT.mkdir(exist_ok=True); results=[]; checks=derivative_checks()
    if not checks['pass']: raise RuntimeError('diagnostic defect requires repair before optimization')
    refs={}
    for candidate in P['candidates']:
        m=manufactured(candidate); results.append(m)
        (OUT/'experiment_results.json').write_text(json.dumps(results,indent=2))
        if not m['pass_gate']: continue
        for ratio in (1,2,50):
            if ratio not in refs: refs[ratio]=reference(config(ratio),ratio)
            if not refs[ratio][0]['pass_gate']: break
            r=elastic(candidate,ratio,refs[ratio]); results.append(r)
            (OUT/'experiment_results.json').write_text(json.dumps(results,indent=2))
            if not r['pass_gate']: break
        else:
            raise RuntimeError('Passing candidate requires separately authorized-by-protocol three-seed implementation; do not silently promote')
    print('bounded screen complete',flush=True)

if __name__=='__main__': run()
