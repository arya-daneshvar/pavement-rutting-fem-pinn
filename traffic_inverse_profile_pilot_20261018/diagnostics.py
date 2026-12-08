"""Fixed tensor norms on layerwise saved-state projections; no new simulations."""
from runtime import *
import numpy as np,pandas as pd

def compare(a,b,kind):
 aa=np.load(O/'numerics'/f'{a}_samples_layerwise.npz');bb=np.load(O/'numerics'/f'{b}_samples_layerwise.npz');rows=[];source_hash=sha(O/'numerics'/f'{a}_state.npz')+';'+sha(O/'numerics'/f'{b}_state.npz')
 for ep in ['peak','loaded_end','unload','recovery']:
  w=bb[ep+'__weights'];layers=bb[ep+'__layers'];coords=bb[ep+'__sample_coords_zyx'];regions={'common_volume':np.ones(len(w),bool),'contact_band':(abs(abs(coords[:,2])-.9)<.3)&(abs(coords[:,1])<.4),'interface_band':np.min(abs(coords[:,0,None]-np.array([.05334,.09144,.11684,.18034,.26416,.381])),axis=1)<.025};regions.update({f'layer_{7-k}':layers==k for k in range(7)})
  for field in ['surface_mm','stress','strain','p']:
   x=aa[ep+'__'+field];y=bb[ep+'__'+field];tensor_weights=np.array([1,1,1,2,2,2]) if field=='stress' else np.array([1,1,1,.5,.5,.5])
   for region,mask in ({'surface':None} if field=='surface_mm' else regions).items():
    if mask is None:err=float(np.sqrt(np.mean((x-y)**2)));scale=float(np.sqrt(np.mean(y*y)));floor=.01
    else:
     if not mask.any():continue
     ww=w[mask,None];err=float(np.sqrt(np.sum(ww*tensor_weights*(x[mask]-y[mask])**2)/ww.sum()));scale=float(np.sqrt(np.sum(ww*tensor_weights*y[mask]**2)/ww.sum()));floor=1. if field=='stress' else 1e-12
    relative=err/max(scale,floor);passed=relative<=.02 and (field!='surface_mm' or err<=.05)
    rows.append(dict(comparison=kind,coarser=a,finer=b,endpoint=ep,field=field,region=region,difference_RMS=err,reference_RMS=scale,scale_floor=floor,relative=relative,absolute_surface_mm=err if field=='surface_mm' else None,pass_gate=passed,provenance_kind='derived',status='synthetic_numerical_diagnostic',transformation_id='layerwise-tensor-norm-v1',source_path=f'numerics/{a}_state.npz;numerics/{b}_state.npz',source_sha256=source_hash,native_primary_key=f'{kind}|{ep}|{field}|{region}'))
 # Integrated dissipation is compared directly, separate from field/state agreement.
 da=json.loads((O/'numerics'/f'{a}.json').read_text());db=json.loads((O/'numerics'/f'{b}.json').read_text());xx=da['physical_dissipation_J'];yy=db['physical_dissipation_J'];err=abs(xx-yy);rel=err/max(abs(yy),1e-12)
 rows.append(dict(comparison=kind,coarser=a,finer=b,endpoint='whole_pass',field='dissipation_J',region='whole_domain',difference_RMS=err,reference_RMS=abs(yy),scale_floor=1e-12,relative=rel,absolute_surface_mm=None,pass_gate=rel<=.02,provenance_kind='derived',status='synthetic_numerical_diagnostic',transformation_id='integrated-dissipation-v1',source_path=f'numerics/{a}.json;numerics/{b}.json',source_sha256=sha(O/'numerics'/f'{a}.json')+';'+sha(O/'numerics'/f'{b}.json'),native_primary_key=f'{kind}|whole_pass|dissipation_J|whole_domain'))
 return rows

def build():
 pairs=[('mesh0','mesh1','mesh_0_to_1'),('mesh1','mesh2_isolated','mesh_1_to_2'),('mesh0','time_half','time_dt_to_half'),('time_half','time_quarter','time_half_to_quarter'),('mesh0','width12','width_8_to_12'),('width12','width16','width_12_to_16'),('mesh0','depth8','depth_4_to_8'),('depth8','depth12','depth_8_to_12'),('mesh0','length24','length_12_to_24'),('length24','length48','length_24_to_48'),('mesh0','joint','joint_extension'),('mesh0','kernel_reference','kernel_reference'),('coupled_high','kernel_high','kernel_high'),('coupled_low','kernel_low','kernel_low')]
 rows=[]
 for a,b,k in pairs:
  if all((O/'numerics'/f'{c}_samples_layerwise.npz').exists() for c in [a,b]):rows.extend(compare(a,b,k))
 df=pd.DataFrame(rows);df.to_csv(O/'CONVERGENCE.csv',index=False);return df
if __name__=='__main__':build()
