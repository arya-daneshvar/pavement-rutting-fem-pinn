from permanent import *
from scipy.optimize import minimize_scalar
from ablation_study.wire_rut import normalize_profile,wire_reference_depths
def native(visit):
    d=pd.read_parquet(A/'NATIVE_LASER_POINTS.parquet',filters=[('VISIT_NO','==',visit)],columns=['STATION','TRANS_OFFSET','NORMALIZED_ELEVATION']);out={}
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
def main():
    start=time.monotonic();assert hashlib.sha256((P/'PROTOCOL.json').read_bytes()).hexdigest()==(P/'PROTOCOL_SHA256.txt').read_text();verify_law();patch_checks();exposure=forcing();source=surface_data();baseline=native('29AA01SD');train=native('29AA01SF');fitbody=Body(0,source);fitmodel=History(fitbody);trials=[];best=None
    def objective(logeta):
        nonlocal best
        if len(trials)>=Q['budget']['max_fit_evaluations']:raise RuntimeError('optimizer exceeded frozen fitting budget')
        snaps,checks,steps=fitmodel.simulate(logeta,exposure[:2],Q['time']['max_weighted_ESAL_step']);assert checks['pass'];metrics,_,_=compare(fitbody,snaps[0]['u'],baseline,train);loss=metrics['full_visit_profile_RMSE_mm'];row=dict(evaluation=len(trials)+1,log10_eta=float(logeta),eta_Pa_weighted_ESAL=float(10**logeta),training2020_profile_RMSE_mm=loss,max_abs_permanent_strain=checks['max_abs_p'],checks=checks);trials.append(row);save('FIT_TRIALS.json',trials);print('2020 fitting evaluation',len(trials),'log eta',logeta,'profile RMSE mm',loss,flush=True)
        if best is None or loss<best[0]:best=(loss,logeta)
        return loss
    result=minimize_scalar(objective,bounds=(9,14),method='bounded',options={'maxiter':6,'xatol':.05});logeta=float(best[1]);save('PARAMETERS_FROZEN_BEFORE_EVALUATION.json',dict(log10_eta=logeta,eta_Pa_weighted_ESAL=10**logeta,selected_by='lowest 2020 native whole-profile RMSE among capped evaluations',optimizer_success=bool(result.success),optimizer_message=str(result.message),evaluation_outcomes_loaded_during_fit=False,fit_mesh=0,primary_mesh=1,all_other_law_forcing_choices_assumed=True));del fitmodel,fitbody;gc.collect();histories=[];states={};bodies={}
    cases=[('coarse',0,Q['time']['max_weighted_ESAL_step'],None,None),('primary',1,Q['time']['max_weighted_ESAL_step'],None,None),('step_refined',1,Q['time']['refined_step'],None,None),('domain',1,Q['time']['max_weighted_ESAL_step'],12,6)]
    for name,level,step,width,depth in cases:
        if time.monotonic()-start>Q['budget']['wall_seconds']:raise TimeoutError('frozen run budget exhausted')
        print('Running permanent 3D history',name,flush=True);m=Body(level,source,width,depth);ctx=History(m);snaps,checks,steps=ctx.simulate(logeta,exposure,step);save(name.upper()+'_CHECKS.json',dict(mesh=m.info,**checks));assert checks['pass'];steps.to_csv(P/(name.upper()+'_HISTORY.csv'),index=False);grid=[]
        for j,snap in enumerate(snaps):
            xi=np.linspace(-1.8,1.8,121);yi=np.linspace(.3048,152.0952,121);xx,yy=np.meshgrid(xi,yi);g=m.interpolate_surface(snap['u'],xx.ravel(),yy.ravel());grid.append(g)
            if name=='primary':np.savez_compressed(P/f'PRIMARY_STATE_{Q["dates"][j+1]}.npz',nodes_m=m.nodes,elements=m.e,physical_layer_no=np.array(Q['layer_numbers'])[m.layer],displacement_unloaded_m=snap['u'].reshape(-1,3),strain=snap['strain'],stress_unloaded_Pa=snap['stress'],permanent_strain=snap['p'],gauss_xyz_m=m.qcoords,gauss_weights_m3=m.w,top_nodes=m.top,x_grid=m.x,y_grid=m.y,z_grid=m.z)
        summaries=[dict(stress_rms_Pa=float(s['stress_rms_Pa']),p_rms=float(s['p_rms'])) for s in snaps];histories.append(dict(name=name,checks=checks,mesh=m.info));states[name]=(np.array(grid),summaries)
        if name=='primary':bodies[name]=m;primary_snaps=snaps
        del ctx
        if name!='primary':del m,snaps
        gc.collect()
    comparisons=[]
    for name in ['coarse','step_refined','domain']:
        g,n=states[name];pg,pn=states['primary'];delta=np.linalg.norm(pg-g,axis=1)/np.linalg.norm(pg,axis=1);sd=np.array([abs(a['stress_rms_Pa']-b['stress_rms_Pa'])/max(a['stress_rms_Pa'],1) for a,b in zip(pn,n)]);pdiff=np.array([abs(a['p_rms']-b['p_rms'])/max(a['p_rms'],1e-12) for a,b in zip(pn,n)])
        for date,a,b,c in zip(Q['dates'][1:],delta,sd,pdiff):comparisons.append(dict(check=name,date=date,surface_relative=float(a),stress_norm_relative=float(b),permanent_strain_norm_relative=float(c),pass_gate=bool(max(a,b,c)<=.02)))
    pd.DataFrame(comparisons).to_csv(P/'CONVERGENCE.csv',index=False)
    # Seal all predicted displacements before reading later surface outcomes in this run.
    seals={f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in P.glob('PRIMARY_STATE_*.npz')};save('PREDICTION_SEAL_BEFORE_EVALUATION.json',dict(parameters_sha256=hashlib.sha256((P/'PARAMETERS_FROZEN_BEFORE_EVALUATION.json').read_bytes()).hexdigest(),state_sha256=seals,later_surface_outcomes_used_for_fit=False))
    metrics=[];primary=bodies['primary'];official=pd.read_csv(A/'LASER_SURVEY_QUALIFICATION.csv').set_index('date').primary_full_visit_wire_mm.to_dict()
    for j,(date,visit) in enumerate(zip(Q['dates'][1:],['29AA01SF','29AA01SG','29AA01SH'])):
        target=train if j==0 else native(visit);mm,df,curves=compare(primary,primary_snaps[j]['u'],baseline,target,wire=True);mm.update(date=date,role='calibration' if j==0 else 'excluded_from_fit_evaluation',official_measured_full_visit_wire_mm=official[date],wire_difference_vs_official_mm=mm['predicted_full_visit_wire_mm']-official[date]);metrics.append(mm);df.to_csv(P/f'STATION_METRICS_{date}.csv',index=False);curves.to_csv(P/f'PROFILE_CURVES_{date}.csv',index=False);print('Surface comparison',date,mm,flush=True)
    pd.DataFrame(metrics).to_csv(P/'PROFILE_AND_RUT_METRICS.csv',index=False)
    save('RESULT.json',dict(section='29_AA01_CN2',permanent_3D_model_run=True,law='conditional elasto-viscous irreversible accumulation in weighted ESAL exposure',primary_mesh=primary.info,log10_eta=logeta,constitutive_calibration_is_physical_identification=False,surface_prediction='2018 native baseline elevation minus unloaded FEM displacement; affine-normalized for LTPP comparison',surface_registration='provisional centered survey crops; changing widths remain unresolved',metrics=metrics,convergence_checks=comparisons,previous_elastic_domain_failure_preserved=True,physical_validation=False,PINN_training=False,wall_seconds=time.monotonic()-start));print('Permanent FEM and comparisons completed',flush=True)
if __name__=='__main__':main()
