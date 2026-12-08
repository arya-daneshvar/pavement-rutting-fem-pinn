import os
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"

from pathlib import Path
from argparse import ArgumentParser
import json
from data import DEFAULT_DATA, HERE
from mechanics import fwd_fit, truck_run

if __name__ == "__main__":
    cli = ArgumentParser(description="Solve Cell 235 FWD and 3-D moving truck FEM")
    cli.add_argument("--data", type=Path, default=DEFAULT_DATA)
    cli.add_argument("--out", type=Path, default=HERE/"results")
    cli.add_argument("--mesh", choices=("refined","coarse"), default="refined")
    cli.add_argument("--reuse-fwd", action="store_true")
    args = cli.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    if args.reuse_fwd:
        import pandas as pd
        import numpy as np
        frame = pd.read_csv(args.out/"fwd_moduli.csv")
        moduli = {(r.lane,r.station): np.array([r.bound_scale,r.base_mpa,r.clay_mpa])
                  for r in frame.itertuples()}
    else:
        moduli, sensitivity = fwd_fit(args.data,args.out)
        print("FWD solved, probe relative refinement change",sensitivity,flush=True)
        (args.out/"fwd_numerics.json").write_text(json.dumps({"relative_bowl_refinement_change":sensitivity},indent=2))
    truck_run(moduli,args.out,refine="xz" if args.mesh=="refined" else False)
