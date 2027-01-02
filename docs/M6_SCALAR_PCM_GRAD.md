# Scalar property derivatives with an equilibrium reaction field

A single coupled calculation gives the nuclear derivatives of the electric
field gradient (EFG), contact density, and, for a spin-polarized solute,
the spin hyperfine tensor. The same response enters the
[⁵⁷Fe observables and spectrum](M3_MOSSBAUER_GRAD.md). Cartesian
derivatives and arbitrary stacks of displacement directions are available.
For C-PCM with potentials sampled at the surface centers, see the
[separate point-solute driver](M6_SCALAR_POINT_POTENTIAL.md).

```python
import numpy as np
from pyscf import gto, scf, solvent
from electrolites import efg_hfc
from electrolites.scalar_rel import scalar_relativistic

mol = gto.M(atom="N 0 0 0; H 0 .79 .62; H 0 -.79 .62",
            basis="6-31g", spin=1, verbose=0)
core = scalar_relativistic(scf.UHF(mol), "dkh2")
mf = solvent.PCM(core)
mf.with_solvent.set(method="C-PCM", eps=80.151, lebedev_order=17,
                    surface_discretization_method="ISWIG")
mf.run(conv_tol=1e-12, conv_tol_grad=1e-9)
axis = np.zeros((mol.natm, 3))
axis[1:, 1] = 1., -1.
n, = efg_hfc.gradients(mf, [0], directions=axis, tol=1e-11)
print(n["solvent"], n["response_residual"])
print(n["drho0"][0], n["dV"][0], n["dA"][0])
```

For GPU4PySCF either transfer the converged calculation with `mf.to_gpu()`
or construct a device reference before wrapping it. Apply a scalar core
before density fitting. Use `density_fit(only_dfj=True)` for RI-J or
`density_fit()` for RI-JK, then attach PCM.
Device orbital algebra, the native solvent response and the scalar
transformation run on the GPU. Host code supplies libcint derivatives
and the final records. A converted reference can lack a cached surface.
The derivative rebuilds a private equilibrium field on the orbital
backend, validates its energy and the full canonical Fock matrix, and
keeps the original reaction charges and vertical-response setting intact.

## Equations and scope

Let $D$ be the spin-summed density in the contracted AO basis and
$B_u = \partial \phi_u/\partial D$ the electronic part of the surface
potential map. With the [PCM matrices](M3_EFG_HFC_GRAD.md) $K$ and $R$,

$$
\phi = \phi_{\rm nuc} + B:D,\qquad
M = \tfrac12(K^{-1} R + R^T K^{-T}),\qquad q = M\phi.
$$

For displacement $x$ the reaction part of the one-electron derivative is

$$
V^x = (B^x)^T q + B^T \{ M^x\phi + M[\phi_{\rm nuc}^x + B^x:D]\}
       + B^T M [B:D^x].
$$

The native solvent Hessian supplies the fixed-density terms. The last term
depends on the unknown orbital and metric responses. Both spin channels
see this same induced field in every coupled iteration. Only the molecular
core contribution to the Hessian right hand side is replaced by its scalar
derivative. The reaction field remains outside the relativistic
decoupling. The [electric](M6_ELECTRIC_PC_GRAD.md) and
[magnetic](M6_MAGNETIC_PC_GRAD.md) picture-change adjoints use the
resulting total and spin density derivatives.

* This differentiates the polarized solute. Surface charges do not enter
  the molecular EFG, Fermi contact or spin-dipole operators directly.
  Gaussian nuclei change the scalar core and probe. The PCM nuclear
  source uses the backend's charge centers.
* Use real all-electron RHF/RKS or UHF/UKS with a complete canonical
  orbital space. C-PCM, COSMO, IEF-PCM and SS(V)PE support SWIG or ISWIG.
  The cavity moves even for `grid_response=False`, which fixes only the
  XC grid. Use a differentiable electronic branch with fixed occupations,
  radii, dielectric and nuclear model.
* For one electron select `scf.uhf.UHF(mol)` explicitly. The `HF1e`
  shortcut skips self-consistent polarization. Frozen fields, on-demand
  low-memory PCM matrices, external fields and a solvent attached only
  after SCF are excluded. Reset and reconverge after changing the model.
* NR, DKH1, DKH2 and X2C support electric derivatives. ZORA supports
  spin derivatives only. The spin channel requires UHF or UKS, and a
  nonzero magnetic picture change requires molecular decoupling.
  The [ORCA magnetic component audit](M6_MAGNETIC_PC_SANDHOEFER.md)
  still applies. No reflected component enters the production tensor.
* Use a calibration with matching solvent, electronic structure,
  geometry and nuclear model. The spectrum example below checks the
  chain rule using an artificial fixed linear transformation. It
  supplies no fitted relativistic isomer shifts.

## Fitting only Coulomb

In vacuum and equilibrium PCM, `only_dfj=True` retains direct exchange,
including its long-range part. The fixed-density derivative starts with
a conventional Hessian driver. The [RI-J correction](../electrolites/_rij_hessian.py)
replaces its Coulomb term by the derivative of the fitted Coulomb
operator, including derivatives of the three-center integrals and the
auxiliary metric. The coupled response uses the original type of
density fitting, with private integral caches. For iterative one-electron
UHF, the residual fitted J minus direct K enters this response even in
vacuum. The vacuum `HF1e` driver still solves a bare-core eigenproblem.
These options apply to `efg_hfc.gradients` and its electric or spin
components. The separate DKH orbital/SOC route has its
[own restrictions](M6_DKH_HFC_GRAD.md).

```sh
python -m benchmarks.scalar_property_rij
python -m pytest -q tests/test_scalar_property_rij{,_gpu}.py
```

The [ten RI-J controls](../benchmarks/scalar_property_rij.py) use
def2-universal-jkfit, 6-31G, $c=17$ a.u. and five-point reoptimization
at 0.001 bohr (0.0002 for fixed XC quadrature). They include a
one-center DKH1 electric response, CAM-B3LYP X2C in COSMO, point-nucleus
PBE0 DKH2 in IEF-PCM, ZORA spin response in SS(V)PE and one-electron
NH₂⁸⁺. Across all sites, maximum absolute differences were 2.50e−10
in EFG derivatives (a.u./bohr), 7.36e−10 in contact density,
3.31e−10 in the spin tensor divided by its magnetic prefactor and
3.80e−11 in spin density (the last three in bohr⁻⁴).

## Independent displacements

```sh
python -m benchmarks.scalar_pcm_grad --iron
python -m benchmarks.scalar_pcm_grad --gpu --iron
python -m pytest -q tests/test_scalar_pcm_grad{,_gpu}.py
```

The [small controls](../benchmarks/scalar_pcm_grad.py) use 6-31G and
$c=17$ a.u. to make the scalar terms conspicuous. The finite cases
have a deliberately broad central Gaussian of exponent 13.17 bohr⁻².
Five-point differences at 0.002 and 0.001 bohr reoptimize every SCF
and verify occupied-subspace continuity. The table gives maximum absolute
differences across both steps, all three sites and every component of
$dV$, $d\rho$, $dA/P$ and $d\rho_{\rm spin}$ that applies, in atomic units
per bohr. $P$ is the returned hyperfine prefactor.

| Solute and response | CPU | Native A100 |
|---|---:|---:|
| NH₂ X2C, UHF, COSMO | 1.54e−10 | 1.13e−9 |
| H₂O DKH2, DF-PBE0, COSMO | 6.25e−11 | 7.05e−11 |
| NH₂ DKH1, B3LYP5, IEF-PCM, SWIG | 6.43e−11 | 1.67e−9 |
| NH₂⁸⁺ NR, iterative UHF, C-PCM | 7.59e−11 | 9.71e−11 |
| NH₂ ZORA, UHF spin, SS(V)PE | 2.26e−10 | 9.13e−10 |
| NH₂ X2C, fitted UHF, point nuclei, COSMO | 8.02e−10 | 4.73e−8 |

The last device row is limited by the spin tensor. Its discrepancies
at 0.002 and 0.001 bohr are 4.71e−8 and 4.72e−8. Halving the step
does not remove that residual. The device tests separately compare
native and round-trip CPU/GPU references and check that response
evaluation never invokes a conversion back to the CPU.

For sextet FeF₃/STO-3G use the same perturbed structures and physical
speed of light as in the [vacuum benchmark](M6_ELECTRIC_PC_GRAD.md).
C-PCM uses $\epsilon=80.151$, ISWIG and 110 points per sphere before
screening. The central CPU SCF is transferred for a second analytic
calculation on an A100. Independent CPU displacements give the 0.004 and
0.002 bohr five-point estimates and their fourth-order extrapolation.
The minimum occupied overlap singular value is 0.99846 or greater.

| Protocol | Max CPU/A100 Δ in dV | Max Δ in 241 profile slopes | A100 vs extrapolated dV | A100 vs extrapolated profile |
|---|---:|---:|---:|---:|
| DKH2, finite charge | 2.09e−13 | 8.25e−11 | 5.98e−7 | 7.53e−7 |
| X2C, point charge | 2.33e−13 | 1.15e−10 | 9.36e−7 | 1.45e−6 |

These small-basis tests target derivatives at a fixed spin expectation,
calibration and line width. They give no estimate of basis-set error,
experimental accuracy or spin-orbit corrections.
