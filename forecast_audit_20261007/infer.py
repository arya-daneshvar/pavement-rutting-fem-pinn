"""FEM-free compact-baseline replay; accepts only a whitelisted feature payload."""
import argparse
import json
import numpy as np


def predict(bundle, inputs):
    expected = set(bundle['features'])
    if set(inputs) != expected:
        raise ValueError(f'Input keys must be exactly {sorted(expected)}')
    x = np.asarray([inputs[c] for c in bundle['features']], dtype=float)
    med = np.asarray(bundle['imputer_median'])
    x = np.where(np.isnan(x), med, x)
    if not np.isfinite(x).all():
        raise ValueError('Nonfinite inference inputs')
    delta = float(((x-np.asarray(bundle['mean']))/np.asarray(bundle['scale'])) @ np.asarray(bundle['coef']) + bundle['intercept'])
    return {'prediction_mm': float(inputs['anchor_mm'] + delta), 'predicted_progression_mm': delta}


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('bundle'); parser.add_argument('inputs')
    args = parser.parse_args()
    # Forbid scientific-teacher/neural imports in this clean replay process.
    import sys
    class NoFEM:
        def find_spec(self, fullname, path=None, target=None):
            if fullname.split('.')[0] in {'fem_v2', 'torch', 'ablation_study', 'pde_pinn_elastic'}:
                raise ImportError('FEM/neural execution disabled during baseline replay')
    sys.meta_path.insert(0, NoFEM())
    print(json.dumps([predict(json.load(open(args.bundle)), r) for r in json.load(open(args.inputs))]))
