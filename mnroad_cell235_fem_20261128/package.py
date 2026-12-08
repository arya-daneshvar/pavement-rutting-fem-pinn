"""Build a compact, reproducible ZIP with each station's center-cut FE fields."""
from argparse import ArgumentParser
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
import numpy as np
from data import HERE, STATIONS

def package(out, destination):
    source=["README.md","requirements.txt","data.py","hex8.py","mechanics.py","solve.py",
            "replay.py","figures.py","report.py","package.py"]
    mesh=np.load(out/"fields"/"mesh.npz")
    center_y=mesh["nodes"][mesh["elements"],1].mean(axis=1)
    dy=np.min(center_y[center_y>0])
    with ZipFile(destination,"w",compression=ZIP_DEFLATED,compresslevel=6) as z:
        for name in source:
            z.write(HERE/name,name)
        for root in (out,out/"fields"):
            for f in sorted(root.iterdir()):
                if not f.is_file():
                    continue
                name=f"results/{f.relative_to(out)}"
                if root==out or f.stem=="mesh":
                    z.write(f,name)
                    continue
                with np.load(f) as full:
                    index=full["element_index"]
                    keep=np.isclose(center_y[index],dy)
                    arrays={k:(full[k][:,:,keep] if k in {"permanent_strain","residual_stress_pa","loading_stress_pa"}
                                else full[k][keep] if k=="element_index" else full[k]) for k in full.files}
                target=BytesIO()
                np.savez_compressed(target,**arrays)
                z.writestr(name,target.getvalue())
        assert all(f"results/fields/{s}.npz" in z.namelist() for s in STATIONS)
    with ZipFile(destination) as z:
        if z.testzip() is not None:
            raise ValueError("Unreadable model package")
    mesh.close()

if __name__=="__main__":
    cli=ArgumentParser(description=__doc__)
    cli.add_argument("--out",type=Path,default=HERE/"results")
    cli.add_argument("--zip",type=Path,default=HERE.parent/"MnROAD_Cell_235_FEM.zip")
    args=cli.parse_args()
    package(args.out,args.zip)
