"""Chronological replay and a small neural constitutive law with a fixed FEM decoder."""
import os
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
from argparse import ArgumentParser
from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd
from scipy.optimize import least_squares
from scipy.ndimage import gaussian_filter1d
from data import ANCHOR, DEFAULT_DATA, HERE, STATIONS, X, forcing, remove_datum, rut_operator, scans

MODELS = ("Persistence","FEM linear","FEM hardening","FEM neural","Field-only neural")
EARLY = pd.Timestamp("2018-06-07")

def kernel_design(kernels, date_indices, cumulative):
    return np.einsum("dt,stx->dsx", cumulative[date_indices],kernels)

def paired(records, dates, cutoff):
    early = {}
    fit = []
    forecast = []
    for rec in records:
        d = dates.get_loc(rec["day"])
        s = int(np.where(STATIONS==rec["station"])[0][0])
        if rec["day"]<=cutoff:
            if s in early:
                d0,s0,prev = early[s]
                fit.append((d0,d,s,rec["z"]-prev["z"]))
            early[s]=(d,s,rec)
        elif s in early:
            d0,s0,prev = early[s]
            forecast.append((d0,d,s,rec,prev))
    return fit, forecast

def residual(design, fit):
    d0,d,s,yy = zip(*fit)
    return design[d,s]-design[d0,s]-np.array(yy)

def train_neural(kernels,daily,progress,date_indices,fit,prior=None):
    import torch
    from torch import nn
    torch.manual_seed(235)
    torch.set_num_threads(1)
    torch.set_default_dtype(torch.float64)
    net=nn.Sequential(nn.Linear(1,6),nn.Tanh(),nn.Linear(6,1))
    nn.init.zeros_(net[-1].weight)
    nn.init.zeros_(net[-1].bias)
    params=nn.Parameter(torch.tensor([0.,-.1]))
    opt=torch.optim.Adam([*net.parameters(),params],lr=.024)
    t,k,dd,ii = map(torch.as_tensor,(progress[:,None],kernels,daily,date_indices))
    train_end=ii[max(o[1] for o in fit)]+1
    d0,d,s,yy=zip(*fit)
    d0,d,s = [torch.as_tensor(a) for a in (d0,d,s)]
    target=torch.as_tensor(np.asarray(yy))
    prior_t=None if prior is None else torch.as_tensor(prior[:train_end])
    def rates(h):
        return nn.functional.softplus(params[0])*torch.exp(
            -nn.functional.softplus(params[1])*h[:,0]+.4*(net(h)-net(h[:1]))[:,0])
    def decode(r,k,weights,indices):
        acc=torch.cumsum(r[:,None]*weights,dim=0)
        return torch.einsum("dt,stx->dsx",acc[indices],k)
    for _ in range(550):
        rate=rates(t[:train_end])
        pred=decode(rate,k,dd[:train_end],ii[ii<train_end])
        loss=(pred[d,s]-pred[d0,s]-target).square().mean()
        # Penalize rate increases and strongly regularize additional capacity.
        loss=loss+0.025*sum(p.square().sum() for p in net[-1].parameters())
        loss=loss+5*torch.relu(rate[1:]-rate[:-1]).square().sum()
        if prior_t is not None:
            mask=dd[:train_end].sum(dim=1)>0
            prior_design=decode(prior_t,k,dd[:train_end],ii[ii<train_end])
            # FEM-generated, unloaded field-observable targets at every
            # calibration date, plus a rate prior at every loaded step.
            loss=loss+.15*(pred-prior_design).square().mean()
            loss=loss+.015*(rate[mask]-prior_t[mask]).square().mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.no_grad():
        rate=rates(t)
        pred=decode(rate,k,dd,ii).numpy()
        checkpoint = {"rate_parameters": params.tolist(),
                      "network": {k: v.tolist() for k,v in net.state_dict().items()}}
        return pred,rate.numpy(),checkpoint

def fit_models(kernels, daily, date_indices, fit, neural=True):
    progress=np.cumsum(daily.sum(axis=1))-.5*daily.sum(axis=1)
    def forward(rate,k=kernels):
        return kernel_design(k,date_indices,np.cumsum(rate[:,None]*daily,axis=0))
    unit=forward(np.ones_like(progress))
    d0,d,s,yy=zip(*fit)
    v=(unit[d,s]-unit[d0,s]).ravel()
    obs=np.asarray(yy).ravel()
    scale=max(0.,v@obs/(v@v))
    # Positive rate with exponential hardening versus thermal exposure.
    # Very early replay has a single growth interval, so hardness is fixed at zero.
    if len(set(d))>1:
        def loss(par):
            pred=forward(par[0]*np.exp(-par[1]*progress))
            return np.r_[residual(pred,fit).ravel()/np.sqrt(len(obs)),.08*par[1]]
        sat=least_squares(loss,[max(.01,scale),.5],bounds=([0,0],[40,10])).x
    else:
        sat=np.array([scale,0.])
    r=sat[0]*np.exp(-sat[1]*progress)
    models={"Persistence":np.zeros_like(unit),"FEM linear":scale*unit,"FEM hardening":forward(r)}
    multipliers={"FEM linear": np.full(len(progress), scale), "FEM hardening":r}
    checkpoints={}
    if neural:
        models["FEM neural"],multipliers["FEM neural"],checkpoints["FEM neural"] = train_neural(
            kernels,daily,progress,date_indices,fit,r)
        # Equivalent low-capacity schedule with a spatial basis learned
        # exclusively from training-profile differences, without FEM inputs.
        times=np.cumsum(daily.sum(axis=1))[date_indices]
        dt=times[list(d)]-times[list(d0)]
        empirical=gaussian_filter1d(np.einsum("i,ix->x",dt,np.asarray(yy))/(dt@dt),3)
        empirical=remove_datum(empirical)
        ek=np.broadcast_to(empirical,(len(STATIONS),3,len(X))).copy()
        models["Field-only neural"],multipliers["Field-only neural"],checkpoints["Field-only neural"] = train_neural(
            ek,daily,progress,date_indices,fit)
        checkpoints["field_only_surface_basis_mm"] = empirical.tolist()
    return models, multipliers, dict(linear_amplitude=scale,hardening_amplitude=sat[0],hardening_decay=sat[1]), checkpoints

def stats(error):
    error=np.asarray(error)
    error=error[np.isfinite(error)]
    if not len(error):
        return dict(n=0,rmse=np.nan,mae=np.nan,bias=np.nan)
    return dict(n=len(error),rmse=float(np.sqrt(np.mean(error**2))),
                mae=float(np.mean(abs(error))),bias=float(np.mean(error)))

def main(args):
    output=args.out
    summary, scanned = scans(args.data)
    for idx,row in summary.iterrows():
        k=(row.day,row.lane,row.station,row.scan)
        if k in scanned:
            summary.loc[idx,["trace_inner","trace_outer"]]=rut_operator(scanned[k])
    summary.to_csv(output/"alps_scan_audit.csv",index=False)
    records=[]
    for _,row in summary[summary.scan==1].sort_values(["day","station","lane"]).iterrows():
        r=row.to_dict()
        r["z"]=remove_datum(scanned[(row.day,row.lane,row.station,1)])
        records.append(r)
    inside=[r for r in records if r["lane"]=="Inside"]
    outside=[r for r in records if r["lane"]=="Outside"]
    dates=pd.DatetimeIndex(sorted(summary.day.unique()))
    daily,_=forcing(args.data,dates)
    daily.to_csv(output/"daily_forcing.csv",index_label="day")
    date_indices=daily.index.get_indexer(dates)-1
    expcols=["exposure_5","exposure_20","exposure_35"]
    # Normalize solely with exposure already logged before the anchor.
    norm=daily.loc[daily.index<ANCHOR,expcols].sum().sum()
    daily_weights=daily[expcols].to_numpy()/norm
    bank=np.load(output/"truck_kernels.npz")
    assert np.array_equal(bank["station"],STATIONS)
    sampled=np.array([[np.interp(X,bank["x_m"],z) for z in station] for station in bank["elevation_mm"]])
    kernels=remove_datum(sampled)
    surface_scale=np.sqrt(np.mean(kernels**2))
    kernels=kernels/surface_scale
    protocol={}
    predictions, observations, absolute_scores, control_rows = [], [], [], []
    timeline=[]
    for cutoff,run in [(ANCHOR,"main"),(EARLY,"early")]:
        fit,forecast=paired(inside,dates,cutoff)
        weights = daily_weights if run=="main" else daily_weights / daily_weights[:date_indices[dates.get_loc(cutoff)]+1].sum()
        models,rates,par,checkpoints=fit_models(kernels,weights,date_indices,fit,neural=run=="main")
        protocol[run]=dict(cutoff=str(cutoff.date()), fitted_intervals=len(fit), **par)
        if run=="main":
            (output/"neural_checkpoint.json").write_text(json.dumps(checkpoints,indent=2))
            pd.DataFrame({"day":daily.index,**rates}).to_csv(output/"model_rates.csv",index=False)
            forecast_daily={}
            for model,rate in rates.items():
                if model.startswith("FEM"):
                    coef=np.cumsum(daily_weights*rate[:,None],axis=0)/surface_scale
                    forecast_daily[model]=coef
            np.savez_compressed(output/"daily_fem_state_weights.npz", days=daily.index.to_numpy().astype("datetime64[D]"),
                                **{name.replace(" ","_").lower():v for name,v in forecast_daily.items()})
        for d0,d,s,rec,prev in forecast:
            if run=="early" and rec["day"]>ANCHOR:
                continue
            base=(run,rec["day"],rec["station"],prev["day"])
            y=rec["z"]
            anchor=prev["z"]
            observations.append((*base,y,anchor))
            for name,design in models.items():
                p=anchor+design[d,s]-design[d0,s]
                predictions.append((*base,name,p))
                rut=rut_operator(p)
                anchor_rut=rut_operator(anchor)
                for j,side in enumerate(("inner","outer")):
                    pub_y,pub0=rec["official_"+side],prev["official_"+side]
                    transfer=pub0+rut[j]-anchor_rut[j]
                    absolute_scores.append(dict(run=run,day=rec["day"],station=rec["station"],
                              anchor_day=prev["day"],model=name,wheelpath=side,
                              trace_rut_actual_mm=rec["trace_"+side],trace_rut_pred_mm=rut[j],
                              official_rut_actual_mm=pub_y,official_rut_pred_mm=transfer,
                              official_location_m=rec["official_"+side+"_x"],
                              official_anchor_location_m=prev["official_"+side+"_x"]))
        if run=="main":
            # Fixed 2017-origin reconstruction for the six eligible stations,
            # plus June 2018 origin for 7650 and 7700.
            for s,station in enumerate(STATIONS):
                recs=[r for r in inside if r["station"]==station]
                source=recs[0]
                d0=dates.get_loc(source["day"])
                for r in recs:
                    i=dates.get_loc(r["day"])
                    for name,design in models.items():
                        p=source["z"]+design[i,s]-design[d0,s]
                        timeline.append(dict(day=r["day"],station=station,origin_day=source["day"],model=name,
                                             actual=r["z"],predicted=p))
    for _,d,s,rec,prev in paired(outside,dates,ANCHOR)[1]:
        diff=rec["z"]-prev["z"]
        control_rows.append(dict(day=rec["day"],station=rec["station"],
                     profile_rmse_mm=np.sqrt(np.mean(diff**2)),
                     trace_inner_change_mm=rec["trace_inner"]-prev["trace_inner"],
                     trace_outer_change_mm=rec["trace_outer"]-prev["trace_outer"],
                     official_inner_change_mm=rec["official_inner"]-prev["official_inner"],
                     official_outer_change_mm=rec["official_outer"]-prev["official_outer"]))
    def long(rows,destination,pred=False):
        result=[]
        for run,day,station,anchor,*r in rows:
            base=dict(run=run,day=day,station=station,anchor_day=anchor)
            if pred:
                model,p=r
                result.extend(dict(**base,model=model,x_m=x,predicted_mm=py) for x,py in zip(X,p))
            else:
                y,b=r
                result.extend(dict(**base,x_m=x,actual_mm=yy,anchor_mm=bb) for x,yy,bb in zip(X,y,b))
        frame=pd.DataFrame(result)
        frame.to_csv(output/destination,index=False)
        return frame
    ps=long(predictions,"profile_predictions.csv",True)
    oba=long(observations,"profile_observations.csv")
    tr=pd.DataFrame(absolute_scores)
    tr.to_csv(output/"rut_predictions.csv",index=False)
    ct=pd.DataFrame(control_rows)
    ct.to_csv(output/"outside_lane_control.csv",index=False)
    reconstruction=[]
    for r in timeline:
        reconstruction.extend({**{k:v for k,v in r.items() if k not in ("actual","predicted")},
                               "x_m":x,"actual_mm":y,"predicted_mm":p}
                              for x,y,p in zip(X,r["actual"],r["predicted"]))
    pd.DataFrame(reconstruction).to_csv(output/"full_timeline_profiles.csv",index=False)
    protocol["holdout"]=list(map(str,dates[dates>ANCHOR].date))
    protocol["normalization"]=dict(exposure=norm,spatial_kernel_rms_mm=surface_scale,
                                   last_loading_day="day preceding each ALPS survey")
    protocol["prediction_sha256"]=hashlib.sha256((output/"profile_predictions.csv").read_bytes()).hexdigest()
    (output/"replay_protocol.json").write_text(json.dumps(protocol,indent=2))
    joined=ps.merge(oba,on=["run","day","station","anchor_day","x_m"],validate="many_to_one")
    joined["error_mm"]=joined.predicted_mm-joined.actual_mm
    joined.to_csv(output/"paired_profiles.csv",index=False)
    tr["trace_error"]=tr.trace_rut_pred_mm-tr.trace_rut_actual_mm
    tr["official_error"]=tr.official_rut_pred_mm-tr.official_rut_actual_mm
    tr["official_central_error"]=tr.official_error.where(tr.official_location_m.between(.3,3.4)&
                                                         tr.official_anchor_location_m.between(.3,3.4))
    runs=[]
    for (run,model),g in joined.groupby(["run","model"]):
        h=tr[(tr.run==run)&(tr.model==model)]
        for metric,e in [("Transverse profile",g.error_mm),("ALPS data rut",h.trace_error),
                         ("ALPS results rut",h.official_error),("ALPS results rut, central",h.official_central_error)]:
            runs.append(dict(run=run,model=model,target=metric,
                             station_dates=g.groupby(["day","station"]).ngroups,**stats(e)))
    sm=pd.DataFrame(runs)
    sm.to_csv(output/"metrics.csv",index=False)
    print(sm.to_string(index=False),flush=True)
    per_station=[]
    for (day,s,name),gg in joined[joined.run=="main"].groupby(["day","station","model"]):
        per_station.append(dict(day=day,station=s,model=name,**stats(gg.error_mm)))
    pd.DataFrame(per_station).to_csv(output/"profile_metrics_by_station.csv",index=False)

if __name__=="__main__":
    cli=ArgumentParser(description=__doc__)
    cli.add_argument("--data",type=Path,default=DEFAULT_DATA)
    cli.add_argument("--out",type=Path,default=HERE/"results")
    main(cli.parse_args())
