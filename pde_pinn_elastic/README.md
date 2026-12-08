# PDE PINN elastic pavement milestone

This is a genuine displacement-form, strong-equilibrium PINN for 2D plane-strain layered elasticity. It is separate from the earlier physics-constrained field-learning work and never trains on FEM fields or LTPP rutting variables.

Run from the workspace root:

```bash
python3 -m unittest discover -s pde_pinn_elastic/tests -v
python3 -m pde_pinn_elastic.src.train --manufactured --output pde_pinn_elastic/results/manufactured_solution --epochs 800
python3 -m pde_pinn_elastic.src.train --config pde_pinn_elastic/configs/homogeneous_smoke.yaml --output pde_pinn_elastic/results/homogeneous_block
python3 -m pde_pinn_elastic.src.evaluate --config pde_pinn_elastic/configs/homogeneous_smoke.yaml --run-dir pde_pinn_elastic/results/homogeneous_block --output pde_pinn_elastic/results/homogeneous_block
```

Proceed to `two_layer_smoke.yaml` only after the manufactured and homogeneous acceptance gates pass, then to `three_layer_idealized_09_1803.yaml` only after the interface gate passes. `development_smoke.yaml` checks wiring only and cannot support a scientific claim.
