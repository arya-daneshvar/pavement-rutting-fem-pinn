from observations import *
OUT=P
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
def write(name,obj):save(name,obj)
def post(results):
    base=native('29AA01SD');target=native('29AA01SH');s=np.load(OUT/'baseline_STATE.npz');x=np.linspace(-1.52663,1.52663,801);stations=np.array(sorted(base));interp=RegularGridInterpolator((s['y_grid'],s['x_grid']),s['displacement_unloaded_m'][s['top_nodes'],2].reshape(len(s['y_grid']),len(s['x_grid'])))
    measured=[];pred=[]
    for st in stations:
        bx,bz=base[st];tx,tz=target[st];measured.append(normalize_profile(x,np.interp(x,tx,tz))-normalize_profile(x,np.interp(x,bx,bz)));pred.append(normalize_profile(x,-1000*interp(np.c_[np.full(len(x),st),x])))
    measured=np.array(measured);pred=np.array(pred);np.savez_compressed(OUT/'COMMON_WIDTH_INCREMENT.npz',x_m=x,station_m=stations,measured_increment_mm=measured,predicted_increment_mm=pred)
    write('INCREMENT_METRICS.json',dict(RMSE_mm=float(np.sqrt(np.mean((pred-measured)**2))),MAE_mm=float(np.mean(abs(pred-measured))),zero_increment_RMSE_mm=float(np.sqrt(np.mean(measured**2))),stations=499,common_width_m=float(x[-1]-x[0]),reference='same common edge chord; relative normalized increment, not absolute settlement'))
    fig,axs=plt.subplots(2,3,figsize=(13,7),sharex=True,sharey=True)
    for ax,st in zip(axs.flat,[.3048,30.48,60.96,76.2,91.44,121.92]):
        i=np.argmin(abs(stations-st));ax.plot(x,measured[i],label='Measured 2022 minus 2018');ax.plot(x,pred[i],label='FEM unloaded increment');ax.axhline(0,color='gray',lw=.5);ax.set_title(f'Station {stations[i]:.3f} m');ax.set_xlabel('Centered transverse offset (m)');ax.set_ylabel('Relative elevation increment (mm)')
    axs.flat[0].legend(fontsize=8);fig.suptitle('Common observed width; centered registration remains provisional');fig.tight_layout();fig.savefig(OUT/'INCREMENT_PROFILES.png',dpi=180);plt.close(fig)
    fig,axs=plt.subplots(1,3,figsize=(14,5));limit=max(abs(measured).max(),abs(pred).max())
    for ax,a,title in zip(axs,[measured,pred,pred-measured],['Measured increment','FEM increment','FEM minus measured']):
        im=ax.imshow(a,origin='lower',aspect='auto',extent=[x[0],x[-1],stations[0],stations[-1]],cmap='RdBu_r',vmin=-limit,vmax=limit);ax.set_title(title);ax.set_xlabel('Transverse offset (m)');ax.set_ylabel('Station (m)')
    fig.colorbar(im,ax=axs,label='mm');fig.savefig(OUT/'INCREMENT_MAPS.png',dpi=180,bbox_inches='tight');plt.close(fig)
    rows=[];fig,axs=plt.subplots(1,3,figsize=(14,4));groups=[('Asphalt',[3,4,5,6,7]),('Granular subbase',[2]),('Subgrade',[1])]
    for date in Q['dates'][1:]:
        d=np.load(P/f'PRIMARY_STATE_{date}.npz');p=d['permanent_strain'];w=d['gauss_weights_m3'];xyz=d['gauss_xyz_m'];trace=p[:,:,:3].sum(2)
        for ax,(group,layers) in zip(axs,groups):
            mask=np.isin(d['physical_layer_no'],layers);ww=w[mask];pp=p[mask];tr=trace[mask];rows.append(dict(date=date,group=group,pzz_volume_mean=float(np.sum(ww*pp[:,:,2])/ww.sum()),pzz_min=float(pp[:,:,2].min()),pzz_max=float(pp[:,:,2].max()),volumetric_mean=float(np.sum(ww*tr)/ww.sum()),volumetric_min=float(tr.min()),volumetric_max=float(tr.max()),compressive_volume_fraction=float(ww[tr<-1e-12].sum()/ww.sum()),dilative_volume_fraction=float(ww[tr>1e-12].sum()/ww.sum())))
            near=mask & (abs(xyz[:,:,1].mean(1)-76.1)<.08);xs=xyz[near,:,0].mean(1);v=np.sum(w[near]*p[near,:,2],axis=1)/w[near].sum(1);weights=w[near].sum(1);data=pd.DataFrame(dict(x=xs,v=v*weights,w=weights)).groupby('x').sum();ax.plot(data.index,100*data.v/data.w,label=date);ax.set_title(group);ax.set_xlabel('Transverse offset (m)');ax.set_ylabel('Accumulated plastic vertical strain (%)');ax.set_xlim(-2,2)
    axs[0].legend(fontsize=8);fig.tight_layout();fig.savefig(OUT/'LAYER_VERTICAL_STRAIN.png',dpi=180);plt.close(fig);pd.DataFrame(rows).to_csv(OUT/'LAYER_STRAIN_STATS.csv',index=False)
    fig,axs=plt.subplots(1,2,figsize=(12,4));j=np.argmin(abs(s['y_grid']-76.1));top=s['top_nodes'].reshape(len(s['y_grid']),len(s['x_grid']))[j];con=np.load(OUT/'LAYER_DISPLACEMENT_CONTRIBUTIONS.npz')
    for group in con.files:axs[0].plot(s['x_grid'],-1000*con[group][top,2],label=group.replace('_',' '))
    axs[0].plot(s['x_grid'],-1000*s['displacement_unloaded_m'][top,2],'k--',label='Total');axs[0].set_ylabel('Permanent vertical elevation increment (mm)');axs[0].legend(fontsize=8)
    axs[1].plot(s['x_grid'],1000*s['displacement_unloaded_m'][top,0]);axs[1].set_ylabel('Transverse displacement (mm)')
    for ax in axs:ax.set_xlabel('Transverse offset (m)');ax.set_xlim(-2,2);ax.axhline(0,color='gray',lw=.5)
    fig.tight_layout();fig.savefig(OUT/'LAYER_CONTRIBUTIONS_AND_LATERAL.png',dpi=180);plt.close(fig)
    xyz=s['gauss_xyz_m'];mask=abs(xyz[:,:,1].mean(1)-76.1)<.08;tr=s['permanent_strain'][mask,:,:3].sum(2).mean(1);pos=xyz[mask].mean(1);fig,ax=plt.subplots(figsize=(9,5));im=ax.scatter(pos[:,0],pos[:,2],c=100*tr,s=35,cmap='RdBu_r');ax.invert_yaxis();ax.set_xlim(-2,2);ax.set_xlabel('Transverse offset (m)');ax.set_ylabel('Depth (m)');ax.set_title('Plastic volumetric strain; negative = compression');fig.colorbar(im,label='%');fig.tight_layout();fig.savefig(OUT/'VOLUMETRIC_STRAIN.png',dpi=180);plt.close(fig)
    fig,axs=plt.subplots(1,2,figsize=(12,4))
    for ax,names,title in zip(axs,[['baseline','wander_015','wander_030'],['baseline','contact_015','contact_035']],['Wheel wander only (fixed contact width)','Contact width only (fixed wander)']):
        for name in names:
            df=pd.read_csv(OUT/(name+'_CURVES.csv'));g=df[abs(df.station_m-76.2)<.001];ax.plot(g.x_m,g.FEM_elevation_mm,label={'baseline':'Zero wander; halfwidth 0.25 m','wander_015':'Wander sigma 0.15 m','wander_030':'Wander sigma 0.30 m','contact_015':'Contact halfwidth 0.15 m','contact_035':'Contact halfwidth 0.35 m'}[name])
        ax.plot(g.x_m,g.measured_elevation_mm,'k--',lw=1,label='Measured 2022')
        ax.set_title(title);ax.set_xlabel('Transverse offset (m)');ax.set_ylabel('2022 relative surface elevation (mm)');ax.legend(fontsize=8)
    fig.tight_layout();fig.savefig(OUT/'INDEPENDENT_LOADING_SENSITIVITY.png',dpi=180);plt.close(fig)
    flat=[]
    for r in results:
        flat.append(dict(case=r['case'],**r['surface_metrics'],**{k+'_relative':v for k,v in r.get('relative_to_baseline',{}).items()}))
    pd.DataFrame(flat).to_csv(OUT/'SCENARIO_COMPARISON.csv',index=False)
    write('LATERAL_DISPLACEMENT_STATS.json',{key:dict(min_mm=float(s['displacement_unloaded_m'][:,i].min()*1000),max_mm=float(s['displacement_unloaded_m'][:,i].max()*1000)) for i,key in enumerate(['transverse','longitudinal','vertical_down'])})
    domain=[r for r in results if 'relative_to_baseline' in r and r['case'].startswith(('width','depth','domain'))]
    inc=json.loads((OUT/'INCREMENT_METRICS.json').read_text());report=['# Fixed-parameter 3D permanent-rutting diagnostics','', 'Section 29-AA01, construction episode 2; 23 April 2018 to 7 December 2022. All five diagnostics rerun without rutting-outcome calibration. Original results preserved. No parameter refit or PINN training.','',f"Common-width incremental profile RMSE: {inc['RMSE_mm']:.3f} mm; zero-increment baseline: {inc['zero_increment_RMSE_mm']:.3f} mm. This uses all 499 stations and a common 3.05326 m observed span. Centering and edge-chord normalization do not establish physical lateral registration or absolute settlement.",'','## Files','', '- INCREMENT_PROFILES.png and INCREMENT_MAPS.png: measured versus predicted change.', '- LAYER_VERTICAL_STRAIN.png and LAYER_STRAIN_STATS.csv: asphalt, granular subbase (the requested base), and subgrade.', '- LAYER_CONTRIBUTIONS_AND_LATERAL.png: exact elastic-compatible displacement contribution of each permanent strain group; contributions sum to total.', '- VOLUMETRIC_STRAIN.png and LATERAL_DISPLACEMENT_STATS.json: compaction/dilation and movement.', '- INDEPENDENT_LOADING_SENSITIVITY.png and SCENARIO_COMPARISON.csv: independent wander/contact/force cases.', '- *_STATE.npz and *_HISTORY.csv: full 3D fields and evolution for each scenario.','', '## Domain sensitivity','', 'Core coordinates, quadrature geometry, strain operators, and resolution are preserved exactly when extending the domain. Norms compare fields over the common original 8 m wide, 4 m deep volume. The same 2% gate is retained.','', '| Case | Surface change | Permanent-strain field change | Stress field change | 2% gate |','|---|---:|---:|---:|---|']
    for r in domain:
        v=r['relative_to_baseline'];report.append(f"| {r['case']} | {100*v['surface']:.2f}% | {100*v['p']:.2f}% | {100*v['stress']:.2f}% | {'pass' if r['domain_gate_pass'] else 'fail'} |")
    r=results[-1];report+=['', 'Largest domain versus 12 x 8 m: '+str(r.get('relative_to_12x8')), '', '## Interpretation limits','', 'These are diagnostic scenarios, not physically identified mixture behavior. The existing zero-yield, no-hardening flow law, assumed layer viscosity ratios, weighted traffic exposure, temperature approximation, wheel positions, and perfectly bonded interfaces remain fixed. Contact loading is an axle passage average, not an instantaneous tire pressure. Gaussian wander uses 161-point Hermite quadrature and should not be mistaken for measured trajectories. Force-amplitude results are exact linear scaling for this law.', '', 'The earlier mesh-convergence failure remains unresolved. Domain extensions do not repair that failure. Measured total surface change cannot identify which layer produced rutting; layer fields are conditional model outputs. Comparing 2022 diagnostic scores does not authorize selecting or recalibrating a scenario. These fields remain unqualified for physical validation or PINN supervision.']
    (OUT/'REPORT.md').write_text('\n'.join(report)+'\n');print('Diagnostics and plots complete',flush=True)
