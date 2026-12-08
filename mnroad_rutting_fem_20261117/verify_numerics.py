"""Analytical and independent observation checks of the production successor."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy.optimize import linprog
import fem_contact_physical as f
from qualify import rel
P=Path(__file__).resolve().parent

def main():
 cfg=json.loads((P/'inputs/materials.json').read_text())[0];m=f.Mesh(cfg,1,48);op=m.operator(homogeneous=(3e9,.35));u,es,check=op.solve(m.force)
 a=pd.read_csv(P/'qualification_001/HALFSPACE.csv');x=a.x_m.to_numpy();w=m.query(u,np.c_[x,np.zeros(len(x))])[0][:,1];w-=w[0]
 half=rel(w,a.green_relative_w_m.to_numpy())
 ep=np.zeros_like(es);ep[:,:,1]=-1e-4;un,eps,uc=op.solve(op.eigen_force(ep),external=False)
 uniform=rel(un.high[1::2]+un.low[1::2],1e-4*(48-m.nodes[:,1]))
 # Exact quadratic field tests both raw tensor derivatives and coordinate axes.
 X,Z=m.nodes.T;pu=f.State(np.column_stack([.003*X**2+.002*X*Z,-.001*Z**2+.004*X*Z]).ravel())
 pts=np.array([[-.91,.017],[.27,.081],[1.08,.182],[-.61,.65],[.15,2.1]])
 disp,strain,_=m.query(pu,pts);px,pz=pts.T
 expected=np.c_[.006*px+.002*pz,-.002*pz+.004*px,np.zeros(len(px)),.002*px+.004*pz]
 patch=float(np.max(abs(strain-expected)))
 # Independent LP implementation of supporting rigid straightedge placement.
 xx=np.linspace(-1,1,501);yy=.004*xx**2+.001*xx+.0002*np.cos(xx*9)
 lp=linprog([1,0],A_ub=-np.c_[np.ones(len(xx)),xx],b_ub=-yy,bounds=[(None,None),(None,None)],method='highs')
 line=lp.x[0]+lp.x[1]*xx;depth=float(np.max(line-yy));hull=f.straightedge(xx,-yy,0,2.)
 obs=float(abs(depth-hull))
 del op,m
 m=f.Mesh(cfg,0,24);ref=m.operator(21.1);op=m.operator(54.4);loaded,_,_=op.solve(m.force)
 f16=f.eigen_force(m,ref,loaded,16);f32=f.eigen_force(m,ref,loaded,32);qerr=rel(f16,f32)
 pblock={}
 for b in [.37795,.43925,.5456]:
  n=np.linspace(0,2.5e6,4097);parts=np.diff((n/1e6)**b);pblock[str(b)]=float(abs(parts.sum()-(2.5)**b))
 checks=dict(production_halfspace_surface_relative=half,uniform_eigenstrain_relative=uniform,quadratic_tensor_patch_abs=patch,independent_straightedge_LP_difference_m=obs,signsplit_xi16_xi32_force_relative=qerr,power_block_absolute_errors=pblock,halfspace_force_checks=check,uniform_state_checks=uc)
 passed=bool(half<=.02 and uniform<1e-8 and patch<1e-11 and obs<1e-9 and qerr<1e-4 and max(pblock.values())<1e-12)
 (P/'EXTRA_NUMERICAL.json').write_text(json.dumps(dict(pass_gate=passed,checks=checks),indent=2));print(json.dumps(dict(pass_gate=passed,checks=checks),indent=2))

if __name__=='__main__':main()
