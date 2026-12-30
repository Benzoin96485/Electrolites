# Spin-conserving UHF and UKS excited-state second derivatives

`utd_hessian` and `utd_response` differentiate the total energy of a
single isolated TDA or full TDHF/TDDFT state. Both spin orbital sets can
change. The orbital response, the Z vector and the signed TD response are
coupled across spin. The derivatives include the UHF or UKS reference.
For third derivatives and projection onto normal modes, see
[open-shell Raman scattering and hyperpolarizability](M3_UTD_RAMAN.md).

```python
from pyscf import gto, scf
from electrolites import utd_hessian, utd_response

mol = gto.M(atom="N 0 0 0; H 0 .80 .61; H 0 -.80 .61", spin=1, basis="sto-3g")
mf = scf.UHF(mol).run(conv_tol=1e-13)
td = mf.TDA().set(nstates=4, conv_tol=1e-11).run()
vib = utd_response.vibrational(td, state=1)
electric = utd_response.analyze(td, state=1, origin=(0., 0., 0.))
grad = utd_hessian.gradient(td, state=1)
```

Use converged, real, complete canonical orbitals with integer occupations.
`state` indexes the supplied roots starting at one. Inspect `root_number`
for the corresponding rank in the unrestricted spectrum, `separation` in
Eh and the residuals. A symmetry-filtered input, a frozen space, missing
states in a multiple root, unstable full TD equations, a singular orbital
response and an inconsistent input vector are outside the domain.
The eigenvector is checked against the complete matrix before refinement.
The calculation does not follow a crossing. It also does not treat spin
flips. See [the population conventions](M3_UTD_CPCM.md) for the LR-C-PCM
boundary conditions.

* `utd_hessian.analyze` gives the energy, gradient in Eh/bohr and Hessian
  in Eh/bohr² with axes (atom, atom, Cartesian, Cartesian). `kernel`
  returns this array. `gradient` avoids second integral derivatives and
  only requires XC derivatives through KXC.
* `utd_response.operators(td, fields, state)` accepts either shared fields
  of shape `(m,n,n)` or `(2,m,n,n)` for independent real symmetric AO
  matrices on the two spins. For a spin probe supply `(+V,-V)`, with any
  factor of one half included by the caller. The derivatives are of the
  energy for a **positive** one-electron perturbation. The outputs give
  total, reference and excitation contributions. A fixed one-body
  perturbation does not act directly on the nuclei or the cavity.
* `utd_response.analyze` implements the same nuclear terms, origin in
  bohr, primitive quadrupoles, signs and 9 by 9 ordering as
  [the restricted calculation](M3_TDA_RESPONSE.md).
  `polarizability` computes the dipole block. `vibrational` adds the
  three electric fields to the nuclear solve. It includes moving
  dipole integrals, the nuclear dipole derivative, the mixed block and
  intensities in km/mol. Inspect stationarity before assigning bands.

## Equations and cost

Write `p` for the total number of alpha and beta occupied-virtual pairs.
Pack both sectors by spin, virtual index then occupied index. Perturbing
the two nonsymmetric transition densities builds the blocks A and B.
For the orbital response the real symmetric displacement gives A+B,
including the static surface reaction on the total density. In the
excitation problem the transition surface uses the selected optical or
equilibrium constant on the spin sum. This distinction survives in
the surface derivatives. Both point and Gaussian charge models are
supported. The vacuum case needs no surface.

The parallel occupied and virtual frames in each spin channel have
symmetric part fixed by the derivative of the AO overlap. Solving for
the occupied-virtual blocks uses one factorization for the adjoint and
the forward right sides. The explicit stationary part contracts spin
densities, the relaxed difference density, energy-weighted terms, two
transition factors and their orbital derivatives. Coulomb terms couple
the spin sum. Exchange acts within each spin. The UKS grid contractions
retain spin-mixed derivatives of the density, gradients and kinetic
energy density, including moving quadrature and AO terms. Nuclear
second derivatives need the supported original Becke partition.
The XC functional must supply fourth derivatives, including on the host
in a GPU run. The field-only solve avoids moving the grid.

For TDA the excitation contribution for two perturbations is twice
the contraction of the first source with the projected solution for
the second. A complementary eigenvector j has denominator ω−ω_j. Full
TD uses both X and Y sources and the negative-frequency partners with
their negative metric, as in [the signed resolvent](M3_TD_HESSIAN.md).
The determinant overlap test below uses that same X·X−Y·Y sign.
The returned `asymmetry` is measured before averaging transpose pairs.

The dense orbital and excitation matrices cost O(p²) storage and O(p³)
factorization. `max_memory` in MB bounds an estimate of the working
arrays. `block_size` limits XC grid batches. This is a small-system
implementation. Device runs keep response solves, transition and orbital
contractions on the GPU. `host_terms` records staging, one-electron,
Libxc and nuclear work as applicable. Returned arrays are on the host.

## Independent checks

```sh
python -m benchmarks.utd_hessian nh2-uhf-td-eq nh2-cam-td-eq --fd all
python -m benchmarks.utd_hessian ch2-tpss-td-opt --point --spin
python -m benchmarks.utd_hessian nh2-pbe0-tda-opt --steps
python -m benchmarks.utd_hessian ch2-uhf-td-opt --point --gpu
python -m benchmarks.utd_hessian_orca --compare
python -m benchmarks.utd_hessian_orca --run "$SCRATCH/new-unrestricted" --orca "$ORCA_PATH/orca" --compare
```

The finite-difference series uses STO-3G, state 1, grid level 0 and
surface order 11. NH₂ uses Gaussian charges and CH₂ point charges.
The NH₂ cases are UHF TDA vacuum and optical, UHF full vacuum and
equilibrium, VWN and Slater TDA vacuum, PBE full vacuum, PBE0 TDA
optical and CAM-B3LYP full equilibrium. CH₂ uses UHF and TPSS full
optical and TPSSh TDA equilibrium. These small quadratures test
derivative consistency at fixed numerical settings. They are unsuitable
for inferring a basis or quadrature limit.

* 864 displaced calculations reoptimize SCF and TD and use separate
  first derivatives. The smallest state overlap is 0.9999828. Maximum
  absolute deviations in atomic units are 4.09e-10 for the Hessian
  from gradients, 3.66e-9 for dipole derivatives from displacements,
  2.44e-8 for the mixed derivatives from field-dependent gradients and
  3.59e-7 for the multipole response from moments.
* 1080 runs varying the field step test electronic energy curvatures
  without using analytic first derivatives. The worst fourth-order
  discrepancy at 0.0005 au is 5.94e-6 and grows to 1.02e-4 at 0.000125
  au. Cancellation limits this check. Another 288 reoptimizations
  with charge, spin and single-spin fields give maximum errors of
  8.56e-6 from energies and 1.75e-7 from first derivatives.
* Paired CPU and A100 calculations on all 12 cases agree within
  2.1e-11 Eh/bohr² for the Hessian and 3.8e-10 au for the nine
  multipoles' response. The automated tests also include a
  one-electron limit, a restricted limit and a spin reversal.

## ORCA 7.0.0 checks

[Section 5.7.18](https://www.faccts.de/docs/orca/7.0/manual/contents/spectroscopyproperties/tddft.html#excited-state-hessian)
describes numerical Hessians for RPA. The comparison uses `NumFreq`
for both TDA and RPA and additionally `Freq` for TDA. Both molecules use
UHF/def2-SVP, all electrons, NoRI, NoCOSX, NoSym and VeryTightSCF.
The archive
`benchmarks/data/utd_hessian_orca7.json` contains 212 normally terminated
calculations. Rebuild inputs with `inputs()` and recheck a raw directory
with `--audit`. Both spin orbital sets and the signed .cis blocks
are read independently. On 196 energy and gradient jobs the minimum
determinant-minor overlap is 0.999133 and the smallest separation from
other returned roots is 0.00620 Eh.

For the four states below the maximum Hessian difference from the
extrapolated `NumFreq` at 0.001 and 0.002 bohr is 1.50e-5 Eh/bohr².
`Freq` differs appreciably for TDA. For example NH₂ root 1 N_y,N_y
is 0.07700707 compared with 0.59846621 from numerical gradients and
0.59846572 here. A separate set of four displaced ORCA gradients
gives 0.59846576. These are local curvatures at fixed test geometries.

Each of the eight excited `NumFreq` dipole derivative matrices equals
its ground-state counterpart element for element at the same step.
Compare the heavy-atom y derivative of the y dipole in atomic units.
The last three columns use independent ORCA energy/gradient jobs
varying geometry, field or both. The sign for the latter two includes
μ = −∂E/∂F. Rounded entries use the coarser four-point estimates.

| State | Analytic here | NumFreq | Dipoles vs y | −gradient vs field | Mixed energy |
|---|---:|---:|---:|---:|---:|
| NH₂ TDA 1 | −0.332182 | −0.186317 | −0.332181 | −0.332182 | −0.332222 |
| NH₂ TDHF 1 | −0.321974 | −0.186317 | −0.321973 | −0.321974 | −0.322011 |
| CH₂ TDA 2 | 9.816168 | −0.056024 | 9.816198 | 9.815802 | 9.816173 |
| CH₂ TDHF 2 | 9.999223 | −0.056024 | 9.999218 | 9.999235 | 9.999228 |

The derivative discrepancies survive these checks of state identity
and finite differences. The tests identify the affected outputs on
these inputs. They do not identify a particular internal ORCA routine.
Use the displaced state observables for an independent comparison.

In a separate export check the default `orca_2json calc.gbw` succeeded
for the two ground-state jobs but failed for 110 excited-state jobs out
of the original 112 attempts. The diagnostic described 175 elements
(NH₂) or 158 (CH₂) for a 95-element alpha block. Both spin blocks
together account for those lengths. The benchmark requests MO
coefficients, basis and overlap explicitly and decodes the transition
blocks separately. It verifies normal termination, geometry, energies,
occupations, root count and overlap in addition to the converter status.
