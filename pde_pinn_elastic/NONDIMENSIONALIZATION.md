# Consistent nondimensional formulation

## Scales

Define positive characteristic scales `L_c`, `sigma_c`, and `E_ref`. This branch uses total depth for `L_c`, peak contact pressure for `sigma_c`, and a configurable representative modulus for `E_ref`. The displacement scale is not independent:

\[
U_c=\frac{\sigma_c L_c}{E_{ref}}.
\]

The baseline three-layer configuration uses `L_c=1.5 m`, `sigma_c=700 kPa`, and `E_ref=500 MPa`, giving `U_c=2.1 mm`. This keeps expected elastic displacements and all material modulus ratios within tractable orders of magnitude.

Define

\[
x^*=x/L_c,\quad z^*=z/L_c,\quad u_i^*=u_i/U_c,
\quad \sigma_{ij}^*=\sigma_{ij}/\sigma_c,\quad E^*=E/E_{ref}.
\]

## Kinematics and constitutive law

Because `d/dx=(1/L_c)d/dx*`, dimensional strain is

\[
\boldsymbol\varepsilon=\frac{U_c}{L_c}\boldsymbol\varepsilon^*,
\]

where

\[
\varepsilon_{xx}^*=u_{x,x^*}^*,\quad
\varepsilon_{zz}^*=u_{z,z^*}^*,\quad
\gamma_{xz}^*=u_{x,z^*}^*+u_{z,x^*}^*.
\]

The code uses engineering shear strain `gamma_xz`; consequently `tau_xz=mu gamma_xz`. For each layer,

\[
\mu^*=\frac{E^*}{2(1+\nu)},\qquad
\lambda^*=\frac{E^*\nu}{(1+\nu)(1-2\nu)}.
\]

Since `sigma_c=E_ref U_c/L_c`, the dimensionless stresses are exactly

\[
\sigma_{xx}^*=2\mu^*\varepsilon_{xx}^*+\lambda^*(\varepsilon_{xx}^*+\varepsilon_{zz}^*),
\]

\[
\sigma_{zz}^*=2\mu^*\varepsilon_{zz}^*+\lambda^*(\varepsilon_{xx}^*+\varepsilon_{zz}^*),
\qquad \tau_{xz}^*=\mu^*\gamma_{xz}^*.
\]

No dimensional and dimensionless quantities are mixed in the constitutive calculation.

## Equilibrium, traction, and force scales

The dimensional equilibrium residual has scale `sigma_c/L_c`:

\[
r_x=\frac{\sigma_c}{L_c}(\sigma_{xx,x^*}^*+\tau_{xz,z^*}^*),\quad
r_z=\frac{\sigma_c}{L_c}(\tau_{xz,x^*}^*+\sigma_{zz,z^*}^*).
\]

The PINN minimizes the bracketed dimensionless residuals. Surface pressure is divided by `sigma_c`, displacement boundary residuals by `U_c`, traction/interface stress residuals by `sigma_c`, and integrated force by `sigma_c L_c`. For a body force, `b*=b L_c/sigma_c`.

The vertical global-balance residual is

\[
R_F^*=\int_{bottom}\sigma_{zz}^*dx^*
-\int_{left}\tau_{xz}^*dz^*
+\int_{right}\tau_{xz}^*dz^*
+\frac{P}{\sigma_c L_c}.
\]

The sign follows outward normals with `z` positive downward: top loading has `sigma_zz=-p`, and the bottom reaction is normally negative.

## Verification

`tests/test_mechanics.py` compares dimensionless stresses converted back to pascals with a direct dimensional Lamé calculation for an affine displacement field. It also checks the engineering-shear convention. The manufactured polynomial solution independently checks strain derivatives and equilibrium/body-force cancellation at float64 precision.
