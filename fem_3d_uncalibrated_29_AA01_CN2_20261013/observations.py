from permanent import *
import sys
sys.path.insert(0,str(ROOT))
from ablation_study.wire_rut import normalize_profile,wire_reference_depths
def native(visit):
    d=pd.read_parquet(ROOT/'fem_validation_29_AA01_CN2_201804_202212'/'NATIVE_LASER_POINTS.parquet',filters=[('VISIT_NO','==',visit)],columns=['STATION','TRANS_OFFSET','NORMALIZED_ELEVATION']);out={}
    for st,g in d.groupby('STATION',sort=True):
        g=g.sort_values('TRANS_OFFSET');x=g.TRANS_OFFSET.to_numpy();x=x-.5*(x[0]+x[-1]);out[st]=(x,g.NORMALIZED_ELEVATION.to_numpy())
    return out
def compare(m,u,baseline,target,wire=False):
    interp=RegularGridInterpolator((m.y,m.x),u[3*m.top+2].reshape(m.ny+1,m.nx+1));rows=[];curves=[]
    for st,(x,z) in target.items():
        bx,bz=baseline[st];persist=normalize_profile(x,np.interp(x,bx,bz));displacement=interp(np.c_[np.full(len(x),st),x]);pred=normalize_profile(x,persist-1000*displacement);truth=normalize_profile(x,z);err=pred-truth;pe=persist-truth
        row=dict(station_m=st,profile_RMSE_mm=float(np.sqrt(np.mean(err**2))),profile_MAE_mm=float(np.mean(abs(err))),maximum_error_mm=float(abs(err).max()),persistence_RMSE_mm=float(np.sqrt(np.mean(pe**2))))
        if wire:
            pw=wire_reference_depths(x,pred);tw=wire_reference_depths(x,truth);bw=wire_reference_depths(x,persist)
            row.update(predicted_LLH_wire_mm=pw['LLH'],predicted_RLH_wire_mm=pw['RLH'],recomputed_truth_LLH_wire_mm=tw['LLH'],recomputed_truth_RLH_wire_mm=tw['RLH'],persistence_LLH_wire_mm=bw['LLH'],persistence_RLH_wire_mm=bw['RLH'])
            # Compact plot samples; numerical metrics above use every native point.
            if any(abs(st-selected)<.001 for selected in [.3048,30.48,60.96,76.2,91.44,121.92,152.0952]):
                for ii in range(0,len(x),max(1,len(x)//400)):curves.append(dict(station_m=st,x_m=x[ii],measured_elevation_mm=truth[ii],FEM_elevation_mm=pred[ii],persistence_elevation_mm=persist[ii]))
        rows.append(row)
    df=pd.DataFrame(rows);metrics=dict(full_visit_profile_RMSE_mm=float(np.sqrt(np.mean(df.profile_RMSE_mm**2))),full_visit_profile_MAE_mm=float(df.profile_MAE_mm.mean()),maximum_profile_error_mm=float(df.maximum_error_mm.max()),persistence_profile_RMSE_mm=float(np.sqrt(np.mean(df.persistence_RMSE_mm**2))),stations=len(df),basis='native target offsets, equal station weights, centered crops and affine-normalized elevations; not absolute geodetic height')
    if wire:
        for name,l,r in [('predicted','predicted_LLH_wire_mm','predicted_RLH_wire_mm'),('recomputed_measured','recomputed_truth_LLH_wire_mm','recomputed_truth_RLH_wire_mm'),('persistence','persistence_LLH_wire_mm','persistence_RLH_wire_mm')]:metrics[name+'_full_visit_wire_mm']=float(max(df[l].mean(),df[r].mean()))
    return metrics,df,pd.DataFrame(curves)
