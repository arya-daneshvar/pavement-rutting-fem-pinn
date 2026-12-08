from pathlib import Path
import json,numpy as np,pandas as pd
from scipy.sparse.linalg import splu
from solver import Mesh,Transient
P=Path(__file__).resolve().parent;R=P.parent;C=json.loads((P/'PROTOCOL.json').read_text());sx=np.linspace(-1.828995,1.828995,121);st=C['station_train'];d=pd.read_parquet(R/C['source'],filters=[('section_id','==',C['section']),('SURVEY_DATE','==',pd.Timestamp(C['dates'][0])),('STATION','in',st)]);dep=[]
for s in st:
 g=d[np.isclose(d.STATION,s)].sort_values('x_m');x=g.x_m.to_numpy();e=g.elevation_mm.to_numpy().copy();e-=np.interp(x,[x[0],x[-1]],[e[0],e[-1]]);dep.append(np.interp(sx,x,-e))
native=np.sort(d[np.isclose(d.STATION,st[0])].x_m.unique());m=Mesh(*C['geometry']['mesh_levels'][0],sx,st,np.array(dep),native);A=np.array([[.1,.2,.3],[.4,-.2,.5],[-.1,.6,.7]]);u=(m.nodes@A.T).ravel();eps=m.strains(u);expected=np.array([.1,-.2,.7,.6,1.1,.2]);patch=float(abs(eps-expected).max());assert patch<1e-11
spin=np.array([[0,.3,-.1],[-.3,0,.2],[.1,-.2,0]]);rot=float(abs(m.strains((m.nodes@spin.T).ravel())).max());assert rot<1e-11
ctx=Transient(m,C['scenarios'][0]);K=ctx.K0[m.free][:,m.free];rhs=np.random.default_rng(61210).normal(size=len(m.free));ordinary=splu(K);u1=ordinary.solve(rhs);u2=ctx.lu0.solve(rhs);relative=float(np.linalg.norm(u1-u2)/np.linalg.norm(u1));residual=float(np.linalg.norm(K@u2-rhs)/np.linalg.norm(rhs));assert relative<1e-8 and residual<1e-8
result=dict(Bbar_affine_patch_error=patch,Bbar_rigid_rotation_error=rot,symmetric_sparse_vs_default_relative=relative,symmetric_sparse_residual=residual,minimum_Jacobian=float(m.w.min()),pass_gate=True);(P/'BBAR_AND_FACTOR_CHECKS.json').write_text(json.dumps(result,indent=2));print(result)
