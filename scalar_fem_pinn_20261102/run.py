"""Bounded numerical experiment; field audit is separate from synthetic training."""
from pathlib import Path
import sys,json,hashlib,time
import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve
import torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from pde_pinn_elastic.src.fem_benchmark import q4_B,plane_strain_matrix
from ablation_study.wire_rut import wire_reference_depths
HERE=Path(__file__).resolve().parent
torch.set_num_threads(1);torch.set_default_dtype(torch.float64)

def scalar(x,surfaces):
    sides=np.array([[w['LLH'],w['RLH']] for z in surfaces for w in [wire_reference_depths(x,z)]])
    means=sides.mean(axis=0)
    return dict(left_mm=float(means[0]),right_mm=float(means[1]),Y_mm=float(max(means)))

def fem(nx,nz):
    x=np.linspace(-1.8,1.8,nx+1);z=np.linspace(0,2,nz+1)
    xx,zz=np.meshgrid(x,z);nodes=np.c_[xx.ravel(),zz.ravel()];nd=2*len(nodes)
    rows=[];cols=[];vals=[];f=np.zeros(nd);C=plane_strain_matrix(1e8,.3)
    for j in range(nz):
        for i in range(nx):
            n=j*(nx+1)+i;ids=np.array([n,n+1,n+nx+2,n+nx+1]);xy=nodes[ids]
            dofs=np.c_[2*ids,2*ids+1].ravel();ke=np.zeros((8,8));fe=np.zeros(8)
            for a in [-1/np.sqrt(3),1/np.sqrt(3)]:
                for b in [-1/np.sqrt(3),1/np.sqrt(3)]:
                    B,det,N=q4_B(xy,a,b);qx,qz=N@xy
                    ep=np.array([0,-.01*np.exp(-qz/.4)*(np.exp(-((qx+.8)/.25)**2)+.8*np.exp(-((qx-.8)/.25)**2)),0])
                    ke+=B.T@C@B*det;fe+=B.T@C@ep*det
            rr,cc=np.meshgrid(dofs,dofs,indexing='ij');rows.extend(rr.ravel());cols.extend(cc.ravel());vals.extend(ke.ravel());f[dofs]+=fe
    K=coo_matrix((vals,(rows,cols)),shape=(nd,nd)).tocsr()
    bottom=np.flatnonzero(nodes[:,1]==2);sides=np.flatnonzero(abs(nodes[:,0])==1.8)
    fixed=np.unique(np.r_[2*bottom,2*bottom+1,2*sides]);free=np.setdiff1d(np.arange(nd),fixed)
    u=np.zeros(nd);u[free]=spsolve(K[free][:,free],f[free]);res=(K@u-f)[free]
    return dict(x=x,nodes=nodes,K=K,f=f,free=free,u=u,scalar=scalar(x,[-1000*u.reshape(-1,2)[:nx+1,1]]),residual=float(np.linalg.norm(res)/np.linalg.norm(f[free])))

class Net(torch.nn.Module):
    def __init__(self,seed):
        super().__init__();torch.manual_seed(seed)
        self.net=torch.nn.Sequential(torch.nn.Linear(2,32),torch.nn.Tanh(),torch.nn.Linear(32,32),torch.nn.Tanh(),torch.nn.Linear(32,2))
    def forward(self,p):
        q=torch.stack((p[:,0]/1.8,p[:,1]-1),1);v=self.net(q)
        return .004*(1-p[:,1:2]/2)*torch.stack(((1-(p[:,0]/1.8)**2)*v[:,0],v[:,1]),1)

def main():
    out=HERE/'run_001';out.mkdir(exist_ok=False);start=time.perf_counter()
    src=ROOT/'02 - First test/data/interim/rutting_observations_all_gps1.csv'
    obs=pd.read_csv(src);obs=obs[obs.valid_observation.astype(str).str.lower().eq('true')].copy()
    left=obs.LLH_DEPTH_WIRE_REF_MEAN.to_numpy(float);right=obs.RLH_DEPTH_WIRE_REF_MEAN.to_numpy(float)
    assert np.array_equal(np.maximum(left,right),obs.MAX_MEAN_DEPTH_WIRE_REF.to_numpy(float))
    obs['physical_id']=obs.section_id.str.replace(r'_CN\d+$','',regex=True)
    obs['Y_mm']=np.maximum(left,right)
    obs[['physical_id','section_id','SURVEY_DATE','T_PROF_DEVICE_CODE','LLH_DEPTH_WIRE_REF_MEAN','RLH_DEPTH_WIRE_REF_MEAN','Y_mm']].to_csv(out/'FIELD_TARGETS.csv',index=False)
    data=pd.read_csv(ROOT/'brute_force_rutting_20261017/dataset.csv')
    merged=data.merge(obs[['section_id','SURVEY_DATE','Y_mm']],left_on=['section_id','target_date'],right_on=['section_id','SURVEY_DATE'],validate='one_to_one')
    assert len(merged)==len(data)==len(obs) and np.array_equal(merged.target_mm,merged.Y_mm)
    avail=pd.DataFrame([dict(input=c,available=int(data[c].notna().sum()),missing=int(data[c].isna().sum())) for c in data.columns if c not in ['target_mm']]);avail.to_csv(out/'FIELD_INPUT_AVAILABILITY.csv',index=False)
    required=['projected_lifetime_kesal','E_ac_ref_MPa','E_base_MPa','E_subgrade_MPa','ac_thickness_mm','base_thickness_mm']
    audit=dict(rows=len(obs),physical_sections=int(obs.physical_id.nunique()),construction_cycles=int(obs.section_id.nunique()),label_match=True,complete_selected_numeric_inputs=int(data[required].notna().all(axis=1).sum()),field_training_executed=False,field_gate_pass=False,reason='Complete selected numeric values alone do not qualify forcing since reset, permanent material law, road numerical convergence or observation mapping; no missing inputs fabricated.',source_sha256=hashlib.sha256(src.read_bytes()).hexdigest())
    (out/'FIELD_AUDIT.json').write_text(json.dumps(audit,indent=2))
    # Invariance and a deliberately unequal station-side fixture distinguish max-of-means.
    x=np.linspace(-1.8,1.8,101);z=-np.exp(-((x+.8)/.2)**2)
    assert np.allclose(list(scalar(x,[z]).values()),list(scalar(x,[z+7+2*x]).values()),atol=1e-10)
    a=np.zeros_like(x);a[np.argmin(abs(x+.8))]=-10
    b=np.zeros_like(x);b[np.argmin(abs(x-.8))]=-10
    assert abs(scalar(x,[a,b])['Y_mm']-5)<1e-10
    meshes=[];sol=[]
    for nx,nz in [(32,12),(64,24),(128,48)]:
        s=fem(nx,nz);sol.append(s);meshes.append(dict(nx=nx,nz=nz,**s['scalar'],free_residual_relative=s['residual']))
        np.savez_compressed(out/f'FEM_{nx}x{nz}.npz',nodes=s['nodes'],u_m=s['u'],eigenstrain_rhs_N_per_m=s['f'])
        print('FEM',meshes[-1],flush=True)
    pd.DataFrame(meshes).to_csv(out/'MESH_CHECKS.csv',index=False)
    change=abs(meshes[-1]['Y_mm']/meshes[-2]['Y_mm']-1)
    gate=change<=.02 and max(s['residual'] for s in sol)<1e-8
    decision=dict(synthetic_only=True,scalar_mesh_change=change,FEM_gate_pass=bool(gate),wire_invariance_pass=True,station_first_pass=True,field_gate_pass=False)
    (out/'DECISION.json').write_text(json.dumps(decision,indent=2))
    if not gate:return
    s=sol[0];v=sol[1];p=torch.tensor(s['nodes']);truth=torch.tensor(s['u']/.004)
    k=s['K'].tocoo();kt=torch.sparse_coo_tensor(np.array([k.row,k.col]),k.data,k.shape).coalesce()
    ft=torch.tensor(s['f']);free=torch.tensor(s['free']);scale=torch.sqrt(torch.mean(ft[free]**2))
    records=[];losses=[]
    for seed in [17,29,43]:
        net=Net(seed);opt=torch.optim.Adam(net.parameters(),lr=.003)
        def loss():
            u=net(p).ravel();r=(torch.sparse.mm(kt,u[:,None]).ravel()-ft)[free]/scale
            return torch.mean(r*r)+10*torch.mean((u/.004-truth)**2)
        for epoch in range(2000):
            opt.zero_grad();l=loss();l.backward();opt.step()
            if epoch%200==0:losses.append(dict(seed=seed,epoch=epoch,loss=float(l.detach())))
        opt=torch.optim.LBFGS(net.parameters(),max_iter=300,line_search_fn='strong_wolfe',tolerance_grad=1e-10,tolerance_change=1e-13)
        def closure():
            opt.zero_grad();l=loss();l.backward();return l
        opt.step(closure)
        with torch.no_grad():pred=net(torch.tensor(v['nodes'])).numpy().ravel();train=net(p).numpy().ravel()
        wire=scalar(v['x'],[-1000*pred.reshape(-1,2)[:65,1]])
        rel=float(np.linalg.norm(pred-v['u'])/np.linalg.norm(v['u']))
        force=float(np.linalg.norm((s['K']@train-s['f'])[s['free']])/np.linalg.norm(s['f'][s['free']]))
        err=abs(wire['Y_mm']/v['scalar']['Y_mm']-1)
        records.append(dict(seed=seed,offgrid_field_relative_L2=rel,training_force_relative_RMS=force,scalar_relative_error=err,**wire,all_gates_pass=rel<=.02 and force<=.02 and err<=.02))
        torch.save(net.state_dict(),out/f'PINN_seed_{seed}.pt')
        pd.DataFrame(dict(x_m=v['nodes'][:,0],z_m=v['nodes'][:,1],fem_ux_m=v['u'][::2],fem_uz_m=v['u'][1::2],pinn_ux_m=pred[::2],pinn_uz_m=pred[1::2])).to_csv(out/f'FIELDS_seed_{seed}.csv',index=False)
        print('PINN',records[-1],flush=True)
    pd.DataFrame(records).to_csv(out/'PINN_METRICS.csv',index=False);pd.DataFrame(losses).to_csv(out/'TRAINING_LOSS.csv',index=False)
    decision.update(PINN_seeds_trained=3,PINN_all_gates_pass=all(r['all_gates_pass'] for r in records),seconds=time.perf_counter()-start)
    (out/'DECISION.json').write_text(json.dumps(decision,indent=2))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(8,4));ax.plot(v['x'],-1000*v['u'].reshape(-1,2)[:65,1],label='Synthetic unloaded FEM')
    for r in records:
        f=pd.read_csv(out/f"FIELDS_seed_{r['seed']}.csv");ax.plot(v['x'],-1000*f.pinn_uz_m.iloc[:65],ls='--',label=f"PINN seed {r['seed']}")
    ax.set(xlabel='Transverse position (m)',ylabel='Upward surface displacement (mm)',title='Synthetic prescribed permanent strain; no field validation');ax.legend();fig.tight_layout();fig.savefig(out/'SURFACE.png',dpi=160)
    print(json.dumps(decision),flush=True)

if __name__=='__main__':main()
