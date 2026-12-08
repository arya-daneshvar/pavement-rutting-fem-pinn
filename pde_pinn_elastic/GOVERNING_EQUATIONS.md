# Governing equations and enforced conditions

The network predicts only horizontal and vertical displacement. All strains, stresses, tractions, and equilibrium residuals are derived by PyTorch automatic differentiation. No finite-difference PDE derivative is used.

## Plane-strain elasticity

The small-strain vector is `[epsilon_xx, epsilon_zz, gamma_xz]`, with engineering shear `gamma_xz=u_x,z+u_z,x`. For each isotropic layer,

\[
\mu=E/[2(1+\nu)],\qquad \lambda=E\nu/[(1+\nu)(1-2\nu)],
\]

\[
\sigma_{xx}=2\mu\varepsilon_{xx}+\lambda(\varepsilon_{xx}+\varepsilon_{zz}),
\quad
\sigma_{zz}=2\mu\varepsilon_{zz}+\lambda(\varepsilon_{xx}+\varepsilon_{zz}),
\quad
\tau_{xz}=\mu\gamma_{xz}.
\]

With no body force, strong equilibrium is

\[
\sigma_{xx,x}+\tau_{xz,z}=0,\qquad
\tau_{xz,x}+\sigma_{zz,z}=0.
\]

The manufactured test adds a known body force to these equations.

## Boundary conditions

- Bottom `z=H`: `u_x=u_z=0`.
- Left/right `x=+/-W/2`: essential roller `u_x=0` and natural vertical/shear traction `tau_xz=0`; `u_z` is not restrained.
- Unloaded surface: `sigma_zz=tau_xz=0`.
- Loaded surface: `sigma_zz=-p(x)` and `tau_xz=0`.

The compact-cosine pressure is continuous at both contact edges and has an exact integral `P=p0 a`.

## Interfaces

PDE points are kept at least `epsilon` away from each interface. At `z=z_i`, paired coordinates `z_i-epsilon` and `z_i+epsilon` use the actual upper and lower material and, for the layer-wise architecture, the corresponding subnetworks. Four residuals are logged independently:

\[
[u_x],\quad [u_z],\quad [\sigma_{zz}],\quad [\tau_{xz}].
\]

No averaged interface modulus exists in the implementation. The baseline `epsilon=0.5 mm`; the three-layer configuration predeclares 0.25, 0.5, and 1.0 mm for sensitivity checks.

## Loss and staged optimization

The total loss contains equilibrium, surface, bottom, side, interface displacement, interface traction, and global force components. Every term is dimensionless before weighting. Configuration files retain manually interpretable weights and log raw/reference-scaled loss, normalized loss, weight, weighted contribution, overall gradient norm, wall time, and memory.

Stage 1 activates displacement restraints and interface displacement continuity. Stage 2 adds strong equilibrium and traction conditions. Stage 3 adds the weak global force check. Adam, deterministic seeds, periodic Sobol resampling, a fixed saved validation set, checkpoints, early stopping, gradient clipping, and non-finite detection are implemented. FEM is absent from this sequence.
