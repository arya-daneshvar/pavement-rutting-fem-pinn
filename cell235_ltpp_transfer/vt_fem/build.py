"""Generate Vermont geometry-specific 3D permanent response without sensor fitting."""
import os
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['OMP_NUM_THREADS'] = '1'

from argparse import ArgumentParser
from pathlib import Path
import sys
import json

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d

HERE = Path(__file__).resolve().parent
TRANSFER = HERE.parent
ROOT = TRANSFER.parent
sys.path.insert(0,str(ROOT/'mnroad_cell235_fem_20261128'))
import mechanics as fem


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('--fwd', type=Path)
    cli.add_argument('--output', type=Path, default=HERE)
    args = cli.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    fwd = json.loads(args.fwd.read_text()) if args.fwd else None
    layers_path = ROOT/'01 - LTPP/SDR/SDR39 - BACKCALCULATION/export_csv/SECTION_LAYER_STRUCTURE.csv'
    inventory = pd.read_csv(layers_path,dtype={'SHRP_ID':str}).query(
        "STATE_CODE == 50 and SHRP_ID == '1002' and CONSTRUCTION_NO == 1").sort_values('LAYER_NO',ascending=False)
    assert inventory.LAYER_TYPE.tolist() == ['AC','AC','GB','SS']
    thickness = inventory.REPR_THICKNESS.iloc[:3].to_numpy()*.0254
    field = pd.read_csv(ROOT/'final_transfer_20261205/section/anchored/inputs.csv').query(
        "section_id == '50_1002_CN1'").iloc[0]
    moduli = np.array([field.E_ac_ref_MPa,field.E_ac_ref_MPa,field.E_base_MPa,field.E_subgrade_MPa])
    if fwd is not None:
        moduli = np.asarray(fwd['moduli_mpa'])
    poisson = np.array([.35,.35,field.nu_base,field.nu_subgrade])
    mesh_layers = [dict(type=kind,thickness_m=t)
                   for kind,t in zip(('hma','hma','aggregate','subgrade'),np.r_[thickness,0])]
    temperatures = np.array([5.,20.,35.])
    x = np.linspace(-.20,fem.WIDTH+.20,281)
    points = np.column_stack((abs(x-fem.WIDTH/2),np.zeros((len(x),2))))
    results = {}
    diagnostics = []
    for refinement in ('xz',True):
        mesh = fem.Mesh(dict(layers=mesh_layers),refine=refinement,extent=12.)
        load = fem.truck_load(mesh)
        reference_e = moduli[mesh.layer]*1e6
        nu = poisson[mesh.layer]
        ref = fem.Operator(mesh,fem.elasticity(reference_e,nu),np.full(mesh.nel,20.),direct=True)
        for t in temperatures:
            material = moduli.copy()
            if fwd is None:
                material[:2] *= np.exp(-.070*(t-20)*np.array([1.,.8]))
            else:
                material[:2] = np.exp([np.interp(t,fwd['temperature_c'],np.log(c))
                                       for c in fwd['asphalt_curves_mpa']])
            operator = fem.Operator(mesh,fem.elasticity(material[mesh.layer]*1e6,nu),
                                    np.full(mesh.nel,t),direct=True)
            _, strain, loaded = operator.solve(load)
            stress = np.einsum('eij,qej->qei',operator.C,strain)
            flow = fem.flow(stress,reference_e,compaction=.45)
            for assumption, susceptibility in [('same HMA', [.24,.24,.04,.012]),
                                                ('softer lower lift sensitivity',[.24,1.,.04,.012])]:
                ep = flow*np.asarray(susceptibility)[mesh.layer][None,:,None]
                u, _, unloaded = ref.solve(ref.eigen_force(ep))
                z = -mesh.query(u,points)[:,2]*1000.
                z = gaussian_filter1d(z,fem.WANDER/(x[1]-x[0]),mode='nearest')
                results.setdefault((str(refinement),assumption),[]).append(z)
                diagnostics.append(dict(mesh=str(refinement), temperature_c=t,assumption=assumption,
                    loaded_equilibrium=loaded['equilibrium'],unloaded_equilibrium=unloaded['equilibrium'],
                    min_dissipation=np.min(np.sum(stress*ep,axis=-1))))
            del operator, strain, stress, flow, ep
            print(refinement,t,flush=True)
        del ref, mesh
    metadata = dict(layer_thickness_m=thickness.tolist(), moduli_mpa=moduli.tolist(),
                    poisson=poisson.tolist(), stiffness_source=str(args.fwd) if fwd else 'inventory priors', load='Cell 235 nominal five-axle proxy')
    (args.output/'fem_inputs.json').write_text(json.dumps(metadata,indent=2))
    pd.DataFrame(diagnostics).to_csv(args.output/'fem_diagnostics.csv',index=False)
    np.savez_compressed(args.output/'vermont_response.npz',x_m=x,temperature_c=temperatures,
      same_hma=results['xz','same HMA'], soft_lower=results['xz','softer lower lift sensitivity'],
      same_hma_refined=results['True','same HMA'], soft_lower_refined=results['True','softer lower lift sensitivity'])


if __name__ == '__main__':
    main()
