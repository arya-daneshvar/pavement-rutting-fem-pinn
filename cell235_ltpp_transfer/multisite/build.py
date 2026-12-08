"""Generate one section-specific swept-load 3D response at a time."""
import os
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['OMP_NUM_THREADS'] = '1'

from argparse import ArgumentParser
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0,str(ROOT/'mnroad_cell235_fem_20261128'))
import mechanics as fem


def build(section, refinement):
    target = HERE/section/refinement
    target.mkdir(parents=True,exist_ok=True)
    file = target/'response.npz'
    if file.exists():
        return
    state,code,cycle = section.split('_')
    inventory = pd.read_csv(ROOT/'01 - LTPP/SDR/SDR39 - BACKCALCULATION/export_csv/SECTION_LAYER_STRUCTURE.csv',
                            dtype={'SHRP_ID':str})
    d = inventory[(inventory.STATE_CODE==int(state)) & (inventory.SHRP_ID==code) &
                  (inventory.CONSTRUCTION_NO==int(cycle[2:]))].sort_values('LAYER_NO',ascending=False)
    kinds = {'AC':'hma','GB':'aggregate','GS':'aggregate','SS':'subgrade'}
    layer_types = d.LAYER_TYPE.map(kinds).tolist()
    if not set(d.LAYER_TYPE) <= set(kinds) or layer_types[-1] != 'subgrade':
        raise ValueError(f'Unsupported layer stack for {section}')
    thickness = d.REPR_THICKNESS.to_numpy(float)*.0254
    thickness[-1] = 0.
    if not np.all(thickness[:-1]>0):
        raise ValueError(f'Missing finite layer thickness for {section}')
    feature = pd.read_csv(ROOT/'final_transfer_20261205/section/anchored/inputs.csv').query('section_id == @section').iloc[0]
    moduli_map = dict(hma=feature.E_ac_ref_MPa,aggregate=feature.E_base_MPa,subgrade=feature.E_subgrade_MPa)
    susceptibility = dict(hma=.24,aggregate=.04,subgrade=.012)
    reference = np.array([moduli_map[k] for k in layer_types])
    nu = np.array([.40 if k=='subgrade' else .35 for k in layer_types])
    flow_weight = np.array([susceptibility[k] for k in layer_types])
    asphalt = np.array([k=='hma' for k in layer_types])
    layers = [dict(type=k,thickness_m=z) for k,z in zip(layer_types,thickness)]
    mesh = fem.Mesh(dict(layers=layers),refine=refinement,extent=12.)
    load = fem.truck_load(mesh)
    pp = nu[mesh.layer]
    ref_e = reference[mesh.layer]*1e6
    ref = fem.Operator(mesh,fem.elasticity(ref_e,pp),np.full(mesh.nel,20.),direct=True)
    x = np.linspace(-.20,fem.WIDTH+.20,281)
    points = np.column_stack((abs(x-fem.WIDTH/2),np.zeros((len(x),2))))
    results, qa = [], []
    for t in (5.,20.,35.):
        if t==20.:
            op = ref
        else:
            e = reference.copy()
            e[asphalt] *= np.exp(-.070*(t-20.))
            op = fem.Operator(mesh,fem.elasticity(e[mesh.layer]*1e6,pp),np.full(mesh.nel,t),direct=True)
        _, strain, loaded = op.solve(load)
        stress = np.einsum('eij,qej->qei',op.C,strain)
        ep = fem.flow(stress,ref_e,compaction=.45)*flow_weight[mesh.layer][None,:,None]
        u, _, unloaded = ref.solve(ref.eigen_force(ep))
        z = -mesh.query(u,points)[:,2]*1000.
        results.append(gaussian_filter1d(z,fem.WANDER/(x[1]-x[0]),mode='nearest'))
        qa.append(dict(temperature_c=t,loaded=loaded['equilibrium'],
                       unloaded=unloaded['equilibrium'],min_dissipation=float(np.min(np.sum(stress*ep,axis=-1)))))
        del op,strain,stress,ep
        print(section,refinement,t,flush=True)
    info = dict(section=section,layer_types=layer_types,thickness_m=thickness.tolist(),
                moduli_mpa=reference.tolist(),elements=mesh.nel,diagnostics=qa)
    (target/'fem_inputs.json').write_text(json.dumps(info,indent=2))
    with file.with_suffix('.tmp').open('wb') as stream:
        np.savez_compressed(stream,x_m=x,profiles_mm=results,temperature_c=[5.,20.,35.])
    file.with_suffix('.tmp').replace(file)


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('sections',nargs='+')
    cli.add_argument('--mesh',choices=('xz','xz2'),default='xz')
    args=cli.parse_args()
    for section in args.sections:
        build(section,args.mesh)
