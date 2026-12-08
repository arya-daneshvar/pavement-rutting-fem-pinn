"""Replay saved PINN predictions and independently reconstruct reported scores."""
import hashlib
from argparse import ArgumentParser
import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from predict import predict

HERE=Path(__file__).resolve().parent
def verify(result):
    torch.set_num_threads(1)
    checks={}
    for mode in ("anchored","cold_start"):
        folder=result/mode
        inputs=pd.read_csv(folder/"inputs.csv")
        holdout=inputs.query("evaluation_role == 'section_holdout'")
        train=inputs.query("evaluation_role == 'training'")
        dev=inputs.query("evaluation_role == 'development'")
        assert not set(holdout.physical_id)&(set(train.physical_id)|set(dev.physical_id))
        assert not set(train.physical_id)&set(dev.physical_id)
        if mode=="anchored":
            assert (pd.to_datetime(inputs.anchor_date)<=pd.to_datetime(inputs.origin_date)).all()
        else:
            assert (inputs[["anchor_left","anchor_right"]]==0).all().all()
        predictions=pd.read_csv(folder/"predictions.csv")
        saved=predictions.query("model == 'PINN'")
        assert saved.row_id.is_unique
        replay=predict(inputs,folder).set_index("row_id")
        columns=["predicted_left","predicted_right","prediction_mm"]
        error=abs(replay.loc[saved.row_id,columns].to_numpy()-saved[columns].to_numpy()).max()
        assert error<1e-5
        original=pd.read_csv(folder/"metrics.csv")
        for row in original.itertuples():
            subset=predictions[(predictions.evaluation_role==row.role)&(predictions.model==row.model)]
            assert len(subset)==row.rows and subset.physical_id.nunique()==row.sections
            diff=subset.prediction_mm-subset.Y_mm
            per_section=subset.assign(sq=diff.pow(2),abs_err=diff.abs()).groupby("physical_id")[["sq","abs_err"]].mean()
            assert abs(np.sqrt(per_section.sq.mean())-row.rmse_mm)<1e-7
            assert abs(per_section.abs_err.mean()-row.mae_mm)<1e-7
        checks[mode]={"max_replay_error_mm":float(error),"metrics_recomputed":len(original),
                      "holdout_sections":holdout.physical_id.nunique(),"holdout_rows":len(holdout)}
        # Check predicted response at zero exposure and one additional million axles.
        unchanged=inputs.head(12).copy()
        unchanged["count_target"]=unchanged.count_origin
        assert np.allclose(predict(unchanged,folder).prediction_mm,
                           unchanged[["anchor_left","anchor_right"]].max(axis=1))
        longer=inputs.copy()
        longer["count_target"]+=1.
        assert (predict(longer,folder).prediction_mm>=replay.loc[longer.row_id,"prediction_mm"].to_numpy()-1e-6).all()
    provenance=json.loads((result/"provenance.json").read_text())
    assert hashlib.sha256((HERE/"train.py").read_bytes()).hexdigest()==provenance["training_source"]
    (result/"verification.json").write_text(json.dumps(checks,indent=2))
    print(json.dumps(checks,indent=2))

if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("--results",type=Path,default=HERE/"results")
    verify(parser.parse_args().results)
