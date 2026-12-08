# Pavement rutting with finite elements and physics-informed neural networks

Can simulated internal pavement response improve forecasts of permanent wheelpath deformation when only routine monitoring data are available at prediction time? This research code follows that question from an elastic equilibrium benchmark through instrumented MnROAD experiments and held-out Long-Term Pavement Performance (LTPP) forecasts.

## Start with the elastic benchmark

From the repository root, using Python 3.11 in a virtual environment:

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r pde_pinn_elastic/requirements.txt
python -m unittest discover -s pde_pinn_elastic/tests -v
python -m pde_pinn_elastic.src.train --manufactured --output pde_pinn_elastic/results/manufactured_solution --epochs 800
```

This example runs without field records. Its governing equations and interface assumptions are documented in [GOVERNING_EQUATIONS.md](pde_pinn_elastic/GOVERNING_EQUATIONS.md). The network predicts displacement under load. Forecasting deformation retained after unloading requires an additional accumulation model.

## Field experiments

| Question | Entry points |
| --- | --- |
| How are LTPP survey targets and simulated internal response assembled? | `multisection_field_20261102/audit.py`, `conditional_fem_pinn_20261103/prepare.py`, `conditional_fem_pinn_20261103/teachers.py` |
| How does response vary by station at LTPP section 50-1002? | `fem_50_1002_CN1/run.py` |
| How is MnROAD Cell 235 modeled and checked against truck measurements? | `mnroad_cell235_fem_20261128/solve.py`, `mnroad_cell235_dynamic_20261205/run.py` |
| Can a learned surrogate replace repeated FEM solves? | `cell235_fem_free/build_training_grid.py`, `cell235_fem_free/train.py` |
| Does an FEM-constrained accumulation law forecast future rutting with fewer training sections? | `ltpp_fem_pinn_20261205/train.py`, `ltpp_fem_pinn_20261205/limited_data/run.py` |
| Does the MnROAD calibration transfer, and do FEM features improve a matched empirical forecast? | `final_transfer_20261205/mnroad.py`, `final_transfer_20261205/ltpp.py`, `final_fem_feature_20261205/run.py` |
| What changes when layer deformation is observed? | `alf_training_only_layers_20261206/run.py`, `independent_rutting_checks_20261206/alf_pilots/` |

The dated directory names preserve paths used by the experiments. Field scripts require separately obtained survey, materials, loading or sensor records and, in some cases, intermediate outputs from earlier stages. The repository distributes source and benchmark configuration. It does not bundle the field datasets or frozen training artifacts. Review each script's input paths and stage-specific requirements before running it.

For example, the LTPP training script joins `conditional_fem_pinn_20261103/cohort_002/ELIGIBLE_ROWS.csv`, the qualified section list in `teachers_001/STATUS.csv`, each qualified section's `TEACHER.npz`, and `multisection_field_20261102/audit_001/TARGETS.csv`. When extending this comparison, preserve section-level splits, match the evaluated intervals across models, and include the last observed wheelpath depth as a persistence baseline.
