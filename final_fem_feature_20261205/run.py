"""Reproduce the frozen matched FEM-feature experiment from project artifacts."""
import hashlib
import json
import os
from io import StringIO
from pathlib import Path
import subprocess
from itertools import product

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import GroupKFold

OUT = Path(__file__).resolve().parent
ROOT = OUT.parent
PRIOR = ROOT / "final_transfer_20261205"
DATE_FORMAT = "%m/%d/%y %H:%M:%S"
SIDES = ["LLH_DEPTH_WIRE_REF", "RLH_DEPTH_WIRE_REF"]
MODELS = ["control", "fem", "persistence"]
THRESHOLDS = [0, 1, 2, 3, 5]
GRID = list(product([3, 7], [4, 12]))
SOURCE_HASHES = {}


def record(path):
    if path not in SOURCE_HASHES:
        with path.open("rb") as source:
            SOURCE_HASHES[path] = hashlib.file_digest(source, "sha256").hexdigest()
    return path


def read(path, **kwargs):
    return pd.read_csv(record(path), **kwargs)


def add_ids(frame):
    frame["physical_id"] = (frame.STATE_CODE.astype(int).astype(str).str.zfill(2)
                            + "_" + frame.SHRP_ID.astype(str).str.zfill(4))
    if "CONSTRUCTION_NO" in frame:
        frame["section_id"] = frame.physical_id + "_CN" + frame.CONSTRUCTION_NO.astype(int).astype(str)
    return frame


def inputs():
    data = read(PRIOR / "section/anchored/inputs.csv")
    reference = read(PRIOR / "origin/anchored/inputs.csv").set_index("row_id")
    targets = read(ROOT / "multisection_field_20261102/audit_001/TARGETS.csv")
    previous = read(PRIOR / "paired.csv.gz")
    eligible = read(ROOT / "conditional_fem_pinn_20261103/cohort_002/ELIGIBLE_ROWS.csv")
    study_history = ROOT / "multisection_field_20261102/audit_001/PROVENANCE.json"
    assert "all observations are previously inspected" in record(study_history).read_text()
    assert set(data.row_id) <= set(previous.query("mode == 'anchored'").row_id)
    assert set(eligible.physical_id) <= set(targets.physical_id)
    assert data.row_id.is_unique and set(data.row_id) == set(reference.index)
    data = data.sort_values("row_id").reset_index(drop=True)
    for col in ("origin_date", "target_date", "anchor_date", "traffic_start"):
        data[col] = pd.to_datetime(data[col])
    targets["SURVEY_DATE"] = pd.to_datetime(targets.SURVEY_DATE)
    targets_by_cycle = dict(iter(targets.groupby("section_id")))
    for row in data.itertuples():
        cycle = targets_by_cycle[row.section_id]
        past = cycle[cycle.SURVEY_DATE.le(row.origin_date)]
        anchor = past.loc[past.SURVEY_DATE.idxmax()]
        endpoint = cycle[cycle.SURVEY_DATE.eq(row.target_date)].iloc[0]
        assert row.traffic_start <= anchor.SURVEY_DATE == row.anchor_date <= row.origin_date < row.target_date
        assert np.allclose([anchor[s+"_MEAN"] for s in SIDES], [row.anchor_left, row.anchor_right])
        assert endpoint.Y_mm == row.Y_mm
    archive = ROOT / "02 - First test/data/interim"
    weather_fields = ["MEAN_ANN_TEMP_AVG", "DAYS_ABOVE_32_C_YR", "DAYS_BELOW_0_C_YR"]
    traffic = add_ids(read(archive / "traffic_annual.csv", dtype={"SHRP_ID": str}))
    climate = add_ids(read(archive / "climate_annual.csv", dtype={"SHRP_ID": str}))
    for row in data.itertuples():
        year = row.origin_date.year
        t = traffic.loc[traffic.physical_id.eq(row.physical_id) & traffic.YEAR.between(year-5, year-1)]
        c = climate.loc[climate.physical_id.eq(row.physical_id) & climate.YEAR.between(year-10, year-1)]
        assert np.isclose(t.KESAL_YEAR.median(), row.historical_annual_kesal)
        assert np.allclose(c[weather_fields].mean(), [getattr(row, "historical_"+f) for f in weather_fields], equal_nan=True)
    ledger = read(ROOT / "section_forecast_20261103/dated_run_001/DATED_INPUT_LEDGER.csv")
    ledger = ledger[ledger.row_id.isin(data.row_id)]
    valued = ledger[ledger.value.notna()]
    assert pd.to_datetime(valued.latest_test_date).lt(pd.to_datetime(valued.cutoff_date)).all()
    assert pd.to_datetime(valued.cutoff_date).eq(
        valued.row_id.map(data.set_index("row_id").origin_date) - pd.DateOffset(years=1)).all()
    dated = ledger.pivot(index="row_id", columns="field", values="value")
    data = data.join(dated, on="row_id")
    anchors = data[["anchor_left", "anchor_right"]].to_numpy()
    baseline = anchors.max(axis=1)
    data["observed_change_mm"] = data.Y_mm - baseline
    assert np.allclose(data.horizon_years, (data.target_date-data.anchor_date).dt.days / 365.25)
    rate = data.historical_annual_kesal / 1000
    assert np.allclose(data.count_origin, (data.anchor_date-data.traffic_start).dt.days / 365.25 * rate)
    assert np.allclose(data.count_target, data.count_origin+data.horizon_years*rate)
    assert np.allclose(data.assumed_T_F, (data.historical_MEAN_ANN_TEMP_AVG+20)*1.8+32)
    scale = (data.count_target**.4791-data.count_origin**.4791)*(data.assumed_T_F/100)**1.5606
    for name, basis in [("origin", reference.loc[data.row_id, ["fem_left", "fem_right"]]),
                        ("as_built", data[["fem_left", "fem_right"]])]:
        data[name+"_response"] = (anchors+basis.to_numpy()*scale.to_numpy()[:,None]).max(axis=1)-baseline
    base = ["anchor_left", "anchor_right", "horizon_years", "historical_annual_kesal",
            "count_origin", "count_target"] + ["historical_"+f for f in weather_fields] + list(dated.columns)
    static = ["ac_thickness_mm", "base_thickness_mm", "E_ac_ref_MPa", "E_base_MPa", "E_subgrade_MPa", "air_voids_pct"]
    coverage = dict(eligible_before_fem_rows=len(eligible), eligible_before_fem_sections=eligible.physical_id.nunique(),
                    anchored_rows=len(data), anchored_cycles=data.section_id.nunique(), anchored_sections=data.physical_id.nunique(),
                    anchored_rows_previously_scored=len(data), documented_untouched_sections=0,
                    dated_input_rows=data[dated.columns].count().to_dict())
    return data, targets, {"origin":base, "as_built":base+static}, coverage


def repeat_audit(data, targets):
    def day(values):
        return pd.to_datetime(values, format=DATE_FORMAT, errors="coerce").dt.normalize()

    db = record(ROOT / "01 - LTPP/SDR/SDR39 - MONITORING/Monitoring.accdb")
    summaries, candidates = [], []
    keys = ["section_id", "date", "device"]
    run = ["VISIT_NO", "RUN_NUMBER"]
    for table in ["MON_T_PROF_VISIT", "MON_T_PROF_INDEX_SECTION", "ANALYSIS_RUTTING"]:
        source = subprocess.run(["mdb-export", str(db), table], check=True, capture_output=True, text=True)
        raw = pd.read_csv(StringIO(source.stdout), dtype={"SHRP_ID":str,"VISIT_NO":str}, low_memory=False)
        f = add_ids(raw.drop_duplicates().copy())
        f["date"] = day(f["START_DATE" if table.endswith("VISIT") else "SURVEY_DATE"])
        f["device"] = f["DEVICE_CODE" if table.endswith("VISIT") else "T_PROF_DEVICE_CODE"]
        good = f[f.RECORD_STATUS.eq("E")].drop_duplicates(keys+run)
        repeat = good[good.duplicated(keys,keep=False)].copy()
        repeat["forecast_cycle"] = repeat.section_id.isin(data.section_id)
        repeat["forecast_physical_section"] = repeat.physical_id.isin(data.physical_id)
        columns = keys+run+["physical_id","forecast_cycle","forecast_physical_section","NO_PROFILES"]
        columns += [s+"_MEAN" for s in SIDES if s+"_MEAN" in repeat]
        candidates.append(repeat[columns].assign(source=table))
        summaries.append(dict(source=table, raw_rows=len(raw), deduplicated_rows=len(f),
                              valid_rows=len(good), missing_valid_key_rows=int(good[keys+run].isna().any(axis=1).sum()),
                              repeat_groups=repeat.groupby(keys).ngroups,
                              forecast_cycle_repeat_groups=repeat[repeat.forecast_cycle].groupby(keys).ngroups,
                              forecast_site_repeat_groups=repeat[repeat.forecast_physical_section].groupby(keys).ngroups))
        if table.endswith("VISIT"):
            device_map = good[keys+run].drop_duplicates()
            assert not device_map.duplicated(["section_id","date"]+run).any()
    pd.concat(candidates).to_csv(OUT/"repeat_candidates.csv",index=False)
    sources = sorted(ROOT.glob("**/MON_T_PROF_INDEX_POINT*.csv")) + sorted(ROOT.glob("**/index_points.parquet"))
    details = []
    for path in sources:
        source = pd.read_parquet(record(path)) if path.suffix == ".parquet" else read(path,dtype={"SHRP_ID":str,"VISIT_NO":str})
        f = add_ids(source.drop_duplicates().copy())
        f["date"] = pd.to_datetime(f.SURVEY_DATE,format="mixed").dt.normalize()
        f["VISIT_NO"] = f.VISIT_NO.astype(str)
        f["RUN_NUMBER"] = f.RUN_NUMBER.astype(int)
        f = f.merge(device_map,on=["section_id","date"]+run,how="left",validate="many_to_one")
        good = f[f.RECORD_STATUS.eq("E") & f.device.notna() & f.STATION.notna()
                 & f[SIDES].apply(pd.to_numeric,errors="coerce").ge(0).all(axis=1)
                 & f[[s+"_FLAG" for s in SIDES]].apply(pd.to_numeric,errors="coerce").eq(1).all(axis=1)
                 & pd.to_numeric(f.SECTION_STAT_INCLUDE_FLAG,errors="coerce").eq(1)]
        station_keys = keys+["STATION"]
        good = good.drop_duplicates(station_keys+run)
        matched = good.loc[good.duplicated(station_keys,keep=False),station_keys+run+SIDES]
        if not matched.empty:
            details.append(matched.assign(source=str(path.relative_to(ROOT))))
        summaries.append(dict(source=str(path.relative_to(ROOT)),raw_rows=len(source),
                              deduplicated_rows=len(f),matched_device_rows=int(f.device.notna().sum()),
                              valid_rows=len(good),repeat_groups=matched.groupby(station_keys).ngroups,
                              forecast_cycle_repeat_groups=matched[matched.section_id.isin(data.section_id)].groupby(station_keys).ngroups))
    stations = pd.concat(details,ignore_index=True) if details else pd.DataFrame(columns=keys+["STATION"]+run+SIDES+["source"])
    stations.to_csv(OUT/"station_repeat_candidates.csv",index=False)
    pd.DataFrame(summaries).to_csv(OUT/"repeat_audit.csv",index=False)
    devices = targets.set_index(["section_id","SURVEY_DATE"]).T_PROF_DEVICE_CODE
    pair = pd.DataFrame({col:[devices.loc[(s, str(day.date()))] for s,day in zip(data.section_id,data[col])]
                         for col in ["anchor_date","target_date"]})
    return pair.value_counts().rename("intervals").reset_index()


def weights(frame):
    values = 1 / frame.groupby("physical_id").row_id.transform("size")
    return values / values.mean()


def mse(frame, predictions):
    return np.average((frame.observed_change_mm-predictions)**2, weights=weights(frame))


def fit(train, test, cols, setting):
    leaves, penalty = setting
    model = HistGradientBoostingRegressor(max_iter=150, learning_rate=.05, min_samples_leaf=12,
                                         max_leaf_nodes=leaves, l2_regularization=penalty,
                                         random_state=17, early_stopping=False)
    model.fit(train[cols], train.observed_change_mm, sample_weight=weights(train))
    return model.predict(test[cols])


def nested(data, feature_sets):
    splits, tuning, outputs = [], [], []
    for fold, (train_idx, test_idx) in enumerate(GroupKFold(5).split(data, groups=data.physical_id), 1):
        train, test = data.iloc[train_idx], data.iloc[test_idx]
        assert set(train.physical_id).isdisjoint(test.physical_id)
        splits.append(test[["row_id","physical_id"]].assign(outer_fold=fold))
        inner = list(GroupKFold(4).split(train, groups=train.physical_id))
        for left, right in inner:
            assert set(train.iloc[left].physical_id).isdisjoint(train.iloc[right].physical_id)
        for name, base in feature_sets.items():
            columns = [base, base+[name+"_response"]]
            scores = []
            for setting in GRID:
                errors = []
                for cols in columns:
                    predicted = np.empty(len(train))
                    for left,right in inner:
                        predicted[right] = fit(train.iloc[left], train.iloc[right], cols, setting)
                    errors.append(mse(train,predicted))
                scores.append(float(np.mean(errors)))
                tuning.append(dict(fold=fold,setting=name,leaves=setting[0],l2=setting[1],
                                   control_mse=errors[0],fem_mse=errors[1],joint_mse=scores[-1]))
            chosen = GRID[int(np.argmin(scores))]
            out = test[["row_id","physical_id","section_id","origin_date","anchor_date","target_date",
                        "evaluation_role","observed_change_mm"]].copy()
            out = out.assign(setting=name, outer_fold=fold, leaves=chosen[0], l2=chosen[1], persistence=0.)
            for model,cols in zip(MODELS,columns):
                out[model] = fit(train,test,cols,chosen)
            outputs.append(out)
    pd.concat(splits).to_csv(OUT/"outer_folds.csv",index=False)
    pd.DataFrame(tuning).to_csv(OUT/"inner_scores.csv",index=False)
    output = pd.concat(outputs,ignore_index=True)
    assert output.groupby(["setting","row_id"]).size().eq(1).all()
    assert output.groupby("physical_id").outer_fold.nunique().eq(1).all()
    output.to_csv(OUT/"predictions.csv",index=False)


def score():
    d = pd.read_csv(OUT/"predictions.csv")
    metrics, contrasts, folds, sensitivity, captures = [], [], [], [], []
    for name,g in d.groupby("setting"):
        error = g[MODELS].sub(g.observed_change_mm,axis=0)
        squared = error.pow(2).groupby(g.physical_id).mean()
        rmse = np.sqrt(squared.mean())
        for model in MODELS:
            metrics.append(dict(setting=name,model=model,rmse=rmse[model],
                                mae=error[model].abs().groupby(g.physical_id).mean().mean(),
                                bias=error[model].groupby(g.physical_id).mean().mean()))
            assert np.isclose(rmse[model],np.sqrt(mse(g,g[model])))
        samples = np.random.default_rng(20261205).integers(len(squared),size=(10000,len(squared)))
        boot = np.sqrt(squared.to_numpy()[samples].mean(axis=1))
        for ref in ["control","persistence"]:
            low,high = np.quantile(boot[:,1]-boot[:,MODELS.index(ref)],[.025,.975])
            contrasts.append(dict(setting=name,reference=ref,delta=rmse.fem-rmse[ref],low=low,high=high))
        for fold, batch in g.groupby("outer_fold"):
            folds.append(dict(setting=name,fold=fold,sections=batch.physical_id.nunique(),
                              **{m: np.sqrt(mse(batch,batch[m])) for m in MODELS}))
        if name == "origin":
            old = g[g.evaluation_role.eq("section_holdout")]
            assert round(np.sqrt(mse(old,old.persistence)),2) == 2.06
            for threshold in THRESHOLDS:
                for cohort, batch in [("all",g),("previous_holdout",old)]:
                    positive = batch.observed_change_mm.gt(threshold)
                    sensitivity.append(dict(cohort=cohort,threshold_mm=threshold,intervals=int(positive.sum()),
                                            total_intervals=len(batch),sections=batch.loc[positive,"physical_id"].nunique(),
                                            total_sections=batch.physical_id.nunique()))
        latest = g.sort_values(["physical_id","target_date","row_id"]).drop_duplicates("physical_id",keep="last")
        ranking = {m:pd.concat([x.sort_values([m,"physical_id"],ascending=[False,True]).head(int(np.ceil(.2*len(x))))
                                for _,x in latest.groupby("outer_fold")]) for m in MODELS}
        for threshold in THRESHOLDS:
            for model, selected in ranking.items():
                captures.append(dict(setting=name,model=model,threshold_mm=threshold,
                                     event_sections=int(latest.observed_change_mm.gt(threshold).sum()),
                                     evaluated_sections=len(latest),inspected=len(selected),
                                     captured=int(selected.observed_change_mm.gt(threshold).sum())))
    for filename, rows in [("metrics",metrics),("contrasts",contrasts),("fold_metrics",folds),
                           ("thresholds",sensitivity),("inspection",captures)]:
        pd.DataFrame(rows).to_csv(OUT/(filename+".csv"),index=False)
    f = pd.DataFrame(folds).query("setting=='origin'")
    wins = int(f.fem.lt(f.control).sum())
    stop = wins < 4 or any(c["high"] >= 0 for c in contrasts if c["setting"] == "origin")
    return dict(origin_fold_wins=wins, close_predictive_branch=stop)


if __name__ == "__main__":
    protocol = record(OUT/"Protocol.md")
    assert SOURCE_HASHES[protocol] == "c146ce4765982ec1ee499f1145eb5187080b1d03346fee2cbd0b0fb3bd9757b7"
    record(Path(__file__).resolve())
    data, targets, features, coverage = inputs()
    repeat_audit(data, targets).to_csv(OUT/"device_pairs.csv",index=False)
    config = dict(coverage=coverage, features=features, sources={str(p.relative_to(ROOT)):v for p,v in SOURCE_HASHES.items()})
    (OUT/"pre_fit_audit.json").write_text(json.dumps(config,indent=2))
    data.to_csv(OUT/"inputs.csv",index=False)
    nested(data,features)
    (OUT/"decision.json").write_text(json.dumps(score(),indent=2))
