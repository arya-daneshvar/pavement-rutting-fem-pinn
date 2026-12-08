"""Apply the three saved PINN checkpoints to prepared LTPP input rows."""
from argparse import ArgumentParser
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from train import FEM_FEATURES, RutNet, SEEDS, tensor


def predict(data, checkpoint_dir):
    initial = data[["anchor_left","anchor_right"]].to_numpy(dtype=float)
    basis = data[FEM_FEATURES].to_numpy(dtype=float)
    count0 = data.count_origin.to_numpy(dtype=float)
    count1 = data.count_target.to_numpy(dtype=float)
    temperature = data.assumed_T_F.to_numpy(dtype=float)/100.
    arguments = (initial,basis,count0,count1,temperature)
    if (not all(np.isfinite(a).all() for a in arguments)
            or (initial < 0).any() or (basis < 0).any() or (count0 < 0).any()
            or (count1 < count0).any() or (temperature <= 0).any()):
        raise ValueError("Invalid FEM basis, anchor, axle exposure or temperature")
    arrays = tuple(map(tensor, arguments))
    predictions = []
    for seed in SEEDS:
        checkpoint = torch.load(checkpoint_dir/f"PINN_{seed}.pt",map_location="cpu",weights_only=True)
        raw = data[checkpoint["columns"]].to_numpy(dtype=float)
        median = np.asarray(checkpoint["median"])
        values = np.where(np.isfinite(raw),raw,median)
        x = tensor(np.clip((values-median)/checkpoint["scale"],-6,6))
        model = RutNet(x.shape[1],physics=True)
        model.load_state_dict(checkpoint["state_dict"])
        model.eval()
        with torch.inference_mode():
            predictions.append(model(x,*arrays).numpy())
    sides = np.mean(predictions,axis=0)
    return data[["row_id"]].assign(predicted_left=sides[:,0],predicted_right=sides[:,1],
                                   prediction_mm=sides.max(axis=1))


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("--inputs",type=Path,required=True)
    parser.add_argument("--checkpoints",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    torch.set_num_threads(1)
    predict(pd.read_csv(args.inputs),args.checkpoints).to_csv(args.out,index=False)
