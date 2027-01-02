# Local MP2 field derivatives on UKS orbitals

Use the [spin-resolved local MP2 driver](M5_DLPNO_UMP2.md#analytic-field-derivatives)
on a converged molecular UKS reference. An RKS input is split into
two spin channels. The same field interface accepts LDA, GGA and
kinetic-energy-density meta-GGA functionals with third derivatives
available, including tested hybrids and range separation. It uses
the direct, RI-J or RI-JK reference chosen for the energy.

```python
from pyscf import dft, gto
from electrolites.dhdft import PARAMETERS
from electrolites.dlpno_ump2 import DLPNO_UMP2, tighten

mol = gto.M(atom='N 0 0 0; H 0 .8 .62; H .05 -.82 .6',
            spin=1, basis='6-31g', verbose=0)
xc, c_os, c_ss = PARAMETERS['B2PLYP']
mf = dft.UKS(mol, xc=xc)
mf.run(conv_tol=1.e-11, direct_scf_tol=1.e-15)
mp = DLPNO_UMP2(tighten(mf), auxbasis='def2-svp-ri',
                c_os=c_os, c_ss=c_ss, R_CONVERGENCE=1.e-11,
                E_CONVERGENCE=1.e-13, MAXITER=200)
mp.kernel()
alpha = mp.analytic_polarizability()
print(alpha, mp.dipole())
```

The analytic method has no field step. The older
`polarizability(step=...)` provides a separate dipole-difference
calculation. `field_hessian` accepts a stack of independent alpha and
beta potentials with shape `(n,2,nao,nao)`. Its derivatives include
the KS energy once and the individually scaled aa, ab and bb terms.
For a uniform field the electronic dipole and polarizability are the
negatives of the gradient and Hessian, respectively.

## Electronic response

At fixed coordinates define $V(D)$ as the two spin-dependent
potentials, including Coulomb, exact exchange and XC. Along a field,

$$
V' = V_D[D'], \qquad V''=V_D[D''] + K_{xc}[D',D'].
$$

The same Hermitian KS response operator solves both orbital equations.
The extra source uses both spin indices of the first density response
and all density, gradient and kinetic energy density components.
The second density contains a term quadratic in the first occupied
orbital derivatives. Its contribution through $V_D$ is separate
from the third XC derivative. The resulting occupied, localized and
virtual responses feed the [local pair equations](M5_DLPNO_UMP2.md).

For r²SCAN the third derivative can overflow on effectively empty
grid points. As in `mp2_polar`, only nonfinite third derivative
coefficients with total density at or below 10⁻¹² are set to zero.
A nonfinite contracted potential raises an error. The reference grid
must reproduce the parent Fock operator. The KS response and grid
contractions use the host. Pair tensor algebra accepts NumPy or CuPy.

Scalar molecular ECPs enter the stationary orbitals but have no
explicit electric derivative. Spin-orbit ECPs, X2C, external point
charges, solvent, Laplacian-dependent XC and nonlocal correlation
are excluded. Use smooth fixed pair selections and canonical orbitals
with separated occupied, virtual and frozen spaces.

## Independent numerical controls

`python -m benchmarks.dlpno_uks_second` compares the complete-space
limit to the separate canonical RI-MP2 response. The latter uses a
Z-vector without second-order orbitals. Maximum component differences
for B2PLYP in atomic units were

| Molecule | Polarizability | Dipole |
|---|---:|---:|
| NH₂ | 5.18e−12 | 6.90e−14 |
| H₂O, restricted input | 4.76e−13 | 4.75e−14 |
| SiH₂, LANL2DZ scalar core | 1.24e−12 | 5.44e−14 |

With truncated PNOs, four-point differences of the two relaxed
spin densities on NH₂ check all entries of a two-field matrix.
The largest discrepancies were 1.69e−8 for PBE0 RI-J, 1.90e−9 for
PBE RI-JK, 4.78e−9 for TPSSh and 4.92e−9 for CAM-B3LYP.
All four mixed entries were nonzero.

With `--scan` the same benchmark differentiates a relaxed dipole
for NH₂/6-31G, r²SCAN and spin scaling 1.2 and 1/3. The field is
the stated step times (0.3, 0.5, 0.8). Absolute deviations from the
analytic energy curvature, in atomic units, were

| Step | Grid level 0 | Grid level 1 |
|---:|---:|---:|
| 0.001 | 3.13e−4 | 2.82e−5 |
| 0.0005 | 7.12e−5 | 1.26e−5 |
| 0.00025 | 1.53e−5 | 3.34e−6 |
| 0.000125 | 1.21e−5 | 1.22e−7 |
| 0.0000625 | 8.05e−9 | 4.52e−7 |

The analytic projections were −7.9077441564 and −7.9179965236
respectively. Reducing the field eventually increases the numerical
error on the second grid. A step study on one grid does not measure
quadrature convergence.
