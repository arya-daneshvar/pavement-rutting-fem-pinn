"""Check saved neural derivatives independently; no retraining or FEM execution."""
import json
import numpy as np
import torch, yaml
from .mechanics import OUT,tensor,fields,equilibrium,TwoLayerPINN,scales
from pde_pinn_elastic.src.fem_benchmark import plane_strain_matrix

def run():
    path=OUT/'displacement_energy_shared_trace_ratio_1'
    c=yaml.safe_load((path/'config.yaml').read_text());model=TwoLayerPINN(c)
    model.load_state_dict(torch.load(path/'model.pt',weights_only=True)); L,S,U=scales(c)
    records={}
    for k in (0,1):
        q=np.array([[.1/L,(.0001 if k==0 else .2501)/L],[.2/L,(.10 if k==0 else .5)/L]])
        cur=fields(model,tensor(q),k,c);ad=equilibrium(cur).detach().numpy();steps=[]
        for h in (1e-5,5e-6):
            grads=[];sg=[]
            for axis in (0,1):
                dq=np.zeros_like(q);dq[:,axis]=h
                plus=fields(model,tensor(q+dq),k,c);minus=fields(model,tensor(q-dq),k,c)
                grads.append((plus.displacement_star.detach().numpy()-minus.displacement_star.detach().numpy())/(2*h))
                sg.append((plus.stress_star.detach().numpy()-minus.stress_star.detach().numpy())/(2*h))
            strain=np.column_stack([grads[0][:,0],grads[1][:,1],grads[1][:,0]+grads[0][:,1]])
            eq=np.column_stack([sg[0][:,0]+sg[1][:,2],sg[0][:,2]+sg[1][:,1]])
            steps.append(dict(h_star=h,fd_strain_max=float(np.max(np.abs(strain-cur.strain_star.detach().numpy()))),fd_equilibrium_max=float(np.max(np.abs(eq-ad)))))
        mat=c['materials'][k];C=plane_strain_matrix(mat['E_mpa']*1e6,mat['nu'])
        replay=(cur.strain_star.detach().numpy()*U/L)@C.T/S
        records[str(k)]=dict(points_m=(q*L).tolist(),ad_equilibrium=ad.tolist(),steps=steps,constitutive_replay_max=float(np.max(np.abs(replay-cur.stress_star.detach().numpy()))))
    (OUT/'saved_model_derivative_replay.json').write_text(json.dumps(records,indent=2))
    print(json.dumps(records,indent=2))

if __name__=='__main__':run()
