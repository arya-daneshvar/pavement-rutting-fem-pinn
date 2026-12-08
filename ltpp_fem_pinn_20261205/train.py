"""Fit a FEM-constrained rut accumulation law on held-section LTPP splits."""
import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
from argparse import ArgumentParser
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
from scipy.optimize import minimize_scalar
from sklearn.ensemble import HistGradientBoostingRegressor
import joblib

HERE = Path(__file__).resolve().parent
SEEDS = (17, 29, 43)
SIDES = ["LLH_DEPTH_WIRE_REF_MEAN", "RLH_DEPTH_WIRE_REF_MEAN"]
FEATURES = ["ac_thickness_mm", "base_thickness_mm", "air_voids_pct", "E_ac_ref_MPa",
            "E_base_MPa", "E_subgrade_MPa", "historical_annual_kesal",
            "historical_MEAN_ANN_TEMP_AVG", "historical_DAYS_ABOVE_32_C_YR",
            "historical_DAYS_BELOW_0_C_YR", "count_origin", "count_target",
            "horizon_years", "assumed_T_F", "anchor_left", "anchor_right"]
FEM_FEATURES = ["fem_left", "fem_right"]


def assemble(root):
    fem = root/"conditional_fem_pinn_20261103"
    fields = fem/"teachers_001"
    paths = [fem/"cohort_002/ELIGIBLE_ROWS.csv", fields/"STATUS.csv",
             root/"multisection_field_20261102/audit_001/TARGETS.csv"]
    eligible, status, targets = [pd.read_csv(path) for path in paths]
    good = status.loc[status.teacher_qualified, "section_id"]
    basis = []
    for section in good:
        path = fields/section/"TEACHER.npz"
        paths.append(path)
        with np.load(path) as saved:
            left,right,_ = saved["scalar_mm"]
        assert np.isfinite([left,right]).all() and min(left,right) >= 0
        basis.append(dict(section_id=section, fem_left=left, fem_right=right))
    data = eligible.merge(pd.DataFrame(basis),on="section_id",validate="many_to_one")
    targets = targets[["section_id","SURVEY_DATE","Y_mm",*SIDES]].copy()
    for frame in (data,targets):
        frame["SURVEY_DATE"] = pd.to_datetime(frame.SURVEY_DATE)
    data["origin_date"] = pd.to_datetime(data.origin_date)
    data["traffic_start"] = pd.to_datetime(data.assumed_traffic_start)
    data = data.merge(targets,on=["section_id","SURVEY_DATE"],validate="one_to_one")
    assert np.allclose(data.target_mm,data.Y_mm)
    assert np.allclose(data[SIDES].max(axis=1),data.Y_mm)
    anchors = targets.rename(columns={"SURVEY_DATE":"anchor_date",SIDES[0]:"prior_left",SIDES[1]:"prior_right"})[
        ["section_id","anchor_date","prior_left","prior_right"]]
    data = pd.merge_asof(data.sort_values("origin_date"),anchors.sort_values("anchor_date"),
                         left_on="origin_date",right_on="anchor_date",by="section_id")
    assert (data.origin_date < data.SURVEY_DATE).all()
    assert (data.loc[data.anchor_date.notna(),"anchor_date"]<=data.loc[data.anchor_date.notna(),"origin_date"]).all()
    assert data.groupby("physical_id").section_role.nunique().max()==1
    return data.sort_values("row_id").reset_index(drop=True), paths, len(eligible)


def cohort(data, mode):
    d=data.copy()
    if mode=="anchored":
        d=d[d.anchor_date.notna() & d.anchor_date.ge(d.traffic_start)].copy()
        d["anchor_left"] = d.prior_left
        d["anchor_right"] = d.prior_right
        d["start"] = d.anchor_date
    else:
        d[["anchor_left","anchor_right"]] = 0.
        d["start"] = d.traffic_start
    d["horizon_years"] = (d.SURVEY_DATE-d.start).dt.days/365.25
    rate=d.historical_annual_kesal/1000.
    d["count_origin"] = ((d.start-d.traffic_start).dt.days/365.25).clip(lower=0)*rate
    d["count_target"] = d.count_origin + d.horizon_years*rate
    assert d.horizon_years.gt(0).all() and d.count_target.gt(d.count_origin).all()
    return d.reset_index(drop=True)


class RutNet(nn.Module):
    def __init__(self, n_features, physics):
        super().__init__()
        self.physics=physics
        self.net=nn.Sequential(nn.Linear(n_features,24),nn.SiLU(),nn.Linear(24,16),
                               nn.SiLU(),nn.Linear(16,1 if physics else 2))
        self.exponent_shift=nn.Parameter(torch.zeros(())) if physics else None

    def exponent(self):
        return .4791 + .40*torch.tanh(self.exponent_shift)

    def forward(self, x, initial, basis, count0, count1, temp):
        output=self.net(x)
        if self.physics:
            # Exact integration of dA/dn = gain * p * (n+.01)^(p-1) * theta^1.5606.
            # The equilibrium displacement field scales linearly with A.
            p=self.exponent()
            move=(count1+.01).pow(p)-(count0+.01).pow(p)
            gain=torch.nn.functional.softplus(output)
            return initial + basis * gain * move[:,None] * temp[:,None].pow(1.5606)
        return initial + 6*output


def train_net(d, columns, arrays, weights, method, out):
    train=d.evaluation_role.eq("training").to_numpy()
    dev=d.evaluation_role.eq("development").to_numpy()
    raw=d[columns].to_numpy()
    mean=np.nanmedian(raw[train],axis=0)
    values=np.where(np.isfinite(raw),raw,mean)
    scale=np.maximum(values[train].std(axis=0),1e-6)
    x=tensor(np.clip((values-mean)/scale,-6,6))
    target=tensor(d[SIDES])
    mask=torch.from_numpy(train)
    check=torch.from_numpy(dev)
    w=tensor(weights[train])
    wd=tensor(weights[dev])
    predictions=[]
    records=[]
    for seed in SEEDS:
        torch.manual_seed(seed)
        model=RutNet(x.shape[1],method=="PINN")
        optimizer=torch.optim.AdamW(model.parameters(),lr=.007,weight_decay=.04)
        best_score=np.inf
        for step in range(401):
            if step%5==0:
                with torch.no_grad():
                    valid=model(x[check],*(a[check] for a in arrays)).clamp(min=0)
                    err=valid.max(dim=1).values-target[check].max(dim=1).values
                    score=(wd*err.square()).sum()/wd.sum()
                    if score < best_score:
                        best_score=float(score)
                        best_step=step
                        best={k:v.detach().clone() for k,v in model.state_dict().items()}
            pred=model(x[mask],*(a[mask] for a in arrays))
            residual=pred-target[mask]
            loss=(w*residual.square().mean(dim=1)).sum()/w.sum()
            if model.physics:
                loss=loss+10*(model.exponent()-.4791).square()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        info=dict(state_dict=best,columns=columns,median=mean.tolist(),scale=scale.tolist(),
                  method=method)
        path=out/f"{method}_{seed}.pt"
        torch.save(info,path)
        checkpoint=torch.load(path,weights_only=True)
        model.load_state_dict(checkpoint["state_dict"])
        with torch.no_grad():
            result=model(x,*arrays).clamp(min=0).numpy()
        assert np.isfinite(result).all()
        if model.physics:
            assert np.all(result>=arrays[0].numpy()-1e-6)
            # Zero equivalent axle loading produces zero permanent increment.
            with torch.no_grad():
                frozen=model(x,arrays[0],arrays[1],arrays[2],arrays[2],arrays[4])
            assert torch.equal(frozen,arrays[0])
            with torch.no_grad():
                longer=model(x,arrays[0],arrays[1],arrays[2],arrays[3]+1.,arrays[4])
            assert torch.all(longer >= torch.from_numpy(result)-1e-6)
        predictions.append(result)
        records.append(dict(method=method,seed=seed,step=best_step,dev_mse=best_score,
                            exponent=float(model.exponent().detach()) if model.physics else None))
    return np.mean(predictions,axis=0),records


def tensor(x):
    return torch.tensor(np.asarray(x),dtype=torch.float32)


def run(d,out,mode):
    out.mkdir(exist_ok=False)
    train=d.evaluation_role.eq("training").to_numpy()
    assert all(d.loc[d.evaluation_role.eq(role),"physical_id"].nunique()>=5
               for role in ("training","development","section_holdout"))
    weights=1/d.groupby(["evaluation_role","physical_id"]).physical_id.transform("size").to_numpy()
    a=d[["anchor_left","anchor_right"]].to_numpy()
    b=d[FEM_FEATURES].to_numpy()
    temp=d.assumed_T_F.to_numpy()/100.
    start=d.count_origin.to_numpy()
    end=d.count_target.to_numpy()
    arrays=tuple(map(tensor,(a,b,start,end,temp)))
    assert all(torch.isfinite(x).all() for x in arrays)
    effect=b*(end**.4791-start**.4791)[:,None]*temp[:,None]**1.5606
    def loss(gain):
        error=(a[train]+gain*effect[train]).max(axis=1)-d.Y_mm.to_numpy()[train]
        return np.average(error**2,weights=weights[train])
    gain=float(minimize_scalar(loss,bounds=(0,100),method="bounded").x)
    reference={"Fixed-law FEM":a+effect,"Calibrated FEM":a+gain*effect}
    if mode=="anchored":
        reference["Persistence"]=a
    x=d[FEATURES].to_numpy()
    anchor=a.max(axis=1)
    model=HistGradientBoostingRegressor(max_iter=170,max_leaf_nodes=7,l2_regularization=8,
                                         learning_rate=.045,min_samples_leaf=12,random_state=17)
    model.fit(x[train],(d.Y_mm-anchor).to_numpy()[train],sample_weight=weights[train]/weights[train].mean())
    joblib.dump(model,out/"boosting.joblib")
    results=[]
    hyper=[]
    for method in ("PINN","FEM-feature MLP","Data-only MLP"):
        columns=FEATURES+FEM_FEATURES if method!="Data-only MLP" else FEATURES
        if method=="PINN":
            # Future duration enters through the integration bounds only.
            columns=[c for c in columns if c not in {"count_target","horizon_years"}]
        reference[method],records=train_net(d,columns,arrays,weights,method,out)
        hyper.extend(records)
    output=d[["row_id","physical_id","section_id","evaluation_role","SURVEY_DATE","origin_date",
              "start","anchor_date","Y_mm",*SIDES,"horizon_years"]]
    for name,sides in reference.items():
        results.append(output.assign(model=name,prediction_mm=sides.max(axis=1),
                                     predicted_left=sides[:,0],predicted_right=sides[:,1]))
    results.append(output.assign(model="Boosted trees",prediction_mm=np.maximum(0,anchor+model.predict(x))))
    predictions=pd.concat(results,ignore_index=True)
    predictions.to_csv(out/"predictions.csv",index=False)
    d.to_csv(out/"inputs.csv",index=False)
    pd.DataFrame(hyper).to_csv(out/"fit_metadata.csv",index=False)
    (out/"calibration.json").write_text(json.dumps({"fixed_law_gain":gain},indent=2))
    metric=[]
    for (role,name),g in predictions.groupby(["evaluation_role","model"]):
        err=g.prediction_mm-g.Y_mm
        q=g.assign(sq=err**2,ab=abs(err),err=err).groupby("physical_id")[["sq","ab","err"]].mean()
        metric.append(dict(role=role,model=name,rows=len(g),sections=len(q),
                           rmse_mm=np.sqrt(q.sq.mean()),mae_mm=q.ab.mean(),bias_mm=q.err.mean(),
                           pooled_rmse_mm=np.sqrt(np.mean(err**2)),
                           pooled_r2=1-(err**2).sum()/((g.Y_mm-g.Y_mm.mean())**2).sum()))
    table=pd.DataFrame(metric)
    table.to_csv(out/"metrics.csv",index=False)
    held=predictions.query("evaluation_role=='section_holdout'").copy()
    held["sq"]=(held.prediction_mm-held.Y_mm)**2
    paired=held.groupby(["physical_id","model"]).sq.mean().unstack()
    rng=np.random.default_rng(20261205)
    sampled=rng.integers(0,len(paired),(10000,len(paired)))
    ci=[]
    for baseline in paired.columns.drop("PINN"):
        net,base=paired[["PINN",baseline]].to_numpy()[sampled].mean(axis=1).T
        lo,hi=np.quantile(np.sqrt(net)-np.sqrt(base),[.025,.975])
        ci.append(dict(baseline=baseline,rmse_delta_mm=np.sqrt(paired.PINN.mean())-
                       np.sqrt(paired[baseline].mean()),ci_low=lo,ci_high=hi))
    pd.DataFrame(ci).to_csv(out/"paired_bootstrap.csv",index=False)
    print(mode, table.query("role in ['section_holdout','training_site_later']").round(4).to_string(index=False),flush=True)


def main():
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("--project",type=Path,default=HERE.parent)
    parser.add_argument("--out",type=Path,default=HERE/"results")
    args=parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    args.project=args.project.resolve()
    data,paths,eligible=assemble(args.project)
    args.out.mkdir(exist_ok=False)
    (args.out/"provenance.json").write_text(json.dumps(
        {"eligible":eligible,"fem_qualified_rows":len(data),"torch":torch.__version__,
         "training_source":hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
         "sources":{str(p.relative_to(args.project)):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}},
        indent=2))
    for mode in ("anchored","cold_start"):
        run(cohort(data,mode),args.out/mode,mode)


if __name__=="__main__":
    main()
