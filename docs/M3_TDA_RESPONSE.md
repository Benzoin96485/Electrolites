# Static electric response of excited CIS and TDA states

Use `tda_response` to obtain the first and second energy derivatives of
an isolated restricted singlet or triplet. The reference SCF, the TDA
kernel and the normalized excited root all respond to the perturbation.
The calculation is analytic. It does not sample field points.

## Example

```python
from pyscf import gto, scf
from electrolites import tda_response

mol = gto.M(atom='O 0 0 0; H .10 .75 .52; H 0 -.78 .60',
            basis='def2-svp', verbose=0)
mf = scf.RHF(mol).run(conv_tol=1e-12, conv_tol_grad=1e-9)
td = mf.TDA().set(singlet=True, nstates=8, conv_tol=1e-8, lindep=1e-16).run()
r = tda_response.analyze(td, state=2)
print(r['dipole'], r['dipole_dipole'][1, 1], r['separation'])
print(r['dipole_quadrupole'].shape, r['quadrupole_quadrupole'].shape)
print(tda_response.polarizability(td, state=1)[1, 1])
```

The distorted water molecule gives $\alpha_{yy}$ of about −76.7121
a.u. for S₂ and +89.0131 a.u. for S₁. The other lower state enters
the S₂ response with a signed denominator. The first of the three
printed diagnostics for S₂ is its total electric dipole, about
$(−0.05282,−0.64203,−0.08549)$ a.u. The nearest same-spin root
is about 0.01942 Eh away.

Specify the one-based root **within the requested spin sector**. Set
`singlet=False` before the TDA solve for a triplet. Verify the returned
convergence flags. For example, the four-root PySCF 2.13.0 solve with
`conv_tol=1e-10, lindep=1e-18` left an unconverged root here. The
eight-root example above agrees with a complete diagonalization.

## Which derivative to use

* `tda_response.operators(td, fields, state=1)` accepts a nonempty
  real array in `(nfield, nao, nao)` order. Each matrix $B_i$ must be
  symmetric in the original spherical AO basis. The perturbation is
  $h(t)=h(0)+\sum_i t_i B_i$. The AO functions, overlap, grid, cavity
  and electron repulsion integrals are fixed. Only this *linear*
  one-electron coupling is included. For a nonlinear probe, add the
  relaxed density contracted with the second operator derivatives,
  plus any classical derivatives, separately.
* `gradient` and `hessian` refer to $E_{\rm SCF}+\omega_s$.
  `ground_gradient` and `ground_hessian` refer to $E_{\rm SCF}$.
  `excitation_gradient` and `excitation_hessian` are the differences,
  i.e. derivatives of $\omega_s$. The energy derivatives retain their
  mathematical signs.
* `tda_response.analyze(td, state=1, origin=None)` uses the nine
  [molecular multipole operators](M3_MULTIPOLE_RESPONSE.md#operators-and-response)
  $x,y,z,xx,yy,zz,xy,xz,yz$ and includes the nuclear term. The origin
  is fixed in bohr. Off-diagonal Cartesian products occur once.
  The **negative** energy gradient gives `dipole` and `quadrupole`.
  The negative Hessian gives `dipole_dipole`, `dipole_quadrupole`,
  `quadrupole_dipole` and `quadrupole_quadrupole` in atomic units.
  The observed moment is the row index. The traceless conventions
  match `multipole`. `tda_response.polarizability(td, state=1)`
  evaluates just the three dipole directions and returns the 3×3
  excited-state polarizability.
* [`tda_response.vibrational`](M3_TDA_IR.md) combines the three
  electric directions with nuclear displacements. It includes explicit
  field-integral derivatives and returns the total atomic polar tensor,
  a Cartesian Hessian and harmonic IR intensities.
* [First hyperpolarizability and Raman](M3_TDA_RAMAN.md) add third
  derivatives on this state. CIS uses analytic field derivatives.
  RKS uses a fourth-order external-field difference of analytic
  second derivatives, with explicit tracking of the electronic state.
* Results are host arrays on both backends. `min_gap`, `root_tol`,
  `block_size`, `max_memory` in decimal MB, the response residuals and
  dense occupied–virtual workspace have the meanings in
  [TDA Hessians](M3_TDA_HESSIAN.md). The spectral isolation test
  includes roots omitted from the input. No full TD, frozen windows,
  degeneracy handling, complex fields or frequency dependence is implied.

## Stationary variation

With $D$ and $R$ the ground and relaxed difference densities of the
[stationary TDA functional](M3_TDA_HESSIAN.md#stationary-second-derivative),
$E_i=(D+R)\mathbin{\cdot} B_i$. For each field solve the charge
CP-SCF equation with explicit Fock derivative $B_i$ and zero overlap
derivative. Evaluate the stationary curvature at fixed spin-adapted
amplitude $X$. The two mixed integral terms are
$\delta_i(D+R)\mathbin{\cdot}B_j+\delta_j(D+R)\mathbin{\cdot}B_i$.
Both density variations use the orbital tangents with the adjoint held
fixed. The quadratic orbital terms include the metric multiplier even
though the field does not change the metric.

For $b_i=(d_i A)X$, where $A$ is the TDA matrix and $d_i$ includes
the preceding orbital response, the remaining contribution is

$$
2\sum_{k\ne s}
 \frac{(X_k^T b_i)(X_k^T b_j)}{\omega_s-\omega_k}.
$$

Both signs of the denominator matter. The XC path contracts through
fourth derivatives with fixed AO and quadrature data. Non-Slater
functionals need the host Libxc LXC build described in
[the Hessian setup](M3_TDA_HESSIAN.md#scope-and-dependencies).
GPU4PySCF retains the CP-SCF, transition response and density algebra
on device. PySCF provides the Cartesian AO operators.

[Gaussian](M3_TDA_CPCM.md) and [point-solute](M3_TDA_POINT_HESSIAN.md)
LR-C-PCM use the static dielectric for orbital relaxation. Only a singlet
transition couples to the transition dielectric. The applied field
couples directly to the solute. The cavity charges respond to changing
densities with the surface fixed. No direct coupling of the external
field to the surface or macroscopic local-field conversion is included.

## Independent tests

`benchmarks.tda_response` reoptimizes the SCF and solves all singles
at every field, checking the many-electron overlap of each restored
root. In a full check, three field increments (0.001, 0.0005, 0.00025)
resolve nine columns from separately relaxed densities. Two increments
on 45 directions (axes and pairwise sums) also determine all 45 independent
curvatures from energies alone. The extra short-step density probes use
the same nine axes. Each calculation below required 198 displaced solves.

| H₂O, STO-3G, level 0, sphere order 11 | Largest energy curvature error | Largest relaxed-moment derivative error |
| --- | ---: | ---: |
| HF S₁ vacuum | 4.83e−6 | 3.24e−8 |
| HF S₂ vacuum | 4.82e−6 | 2.91e−8 |
| HF T₁ vacuum | 3.44e−6 | 5.65e−8 |
| Slater S₁ vacuum | 1.69e−6 | 5.30e−9 |
| HF S₁ optical, point | 9.50e−6 | 3.06e−8 |
| HF T₁ equilibrium, Gaussian | 7.02e−6 | 3.35e−8 |
| PBE0 S₁ optical, point | 4.37e−6 | 9.33e−9 |
| CAM-B3LYP T₁ equilibrium, Gaussian | 2.42e−6 | 1.11e−8 |

These are upper bounds after centered differences and extrapolation
(fourth order for energies, sixth order for moments), in atomic units.
The minimum same-state overlap was 0.9997898. The three vacuum RHF runs
use plain SCF because LAPACK failed to diagonalize a nearly singular
DIIS matrix in some perturbed solves. All thresholds are unchanged.
The ground block was also checked against the separate `multipole` solver.
For 20 matched CPU and A100 cases, including PBE, TPSS and TPSSh, the
maximum full-matrix difference was 2.10e−9 a.u. No cross-geometry
or basis-set accuracy is inferred from these discretization tests.

```bash
python -m benchmarks.tda_response hf-s1-vac hf-s2-vac hf-t1-vac lda-s1-vac --fd full
python -m benchmarks.tda_response hf-s1-opt pbe0-s1-opt --fd full --point
python -m benchmarks.tda_response hf-t1-eq cam-t1-eq --fd full
python -m benchmarks.tda_response hf-s1-vac hf-s2-vac hf-t1-vac lda-s1-vac vwn-t1-vac pbe-s1-vac pbe0-t1-vac cam-s1-vac tpss-t1-vac tpssh-s1-vac --gpu
python -m benchmarks.tda_response hf-s2-opt pbe-t1-opt pbe0-s1-eq cam-t1-eq tpss-s1-opt --gpu
python -m benchmarks.tda_response hf-s2-eq pbe-t1-eq pbe0-s1-opt cam-t1-opt tpss-s1-eq --gpu --point
```

Omit `--gpu` to compare on CPU. Add `--records` for individual fields,
overlaps, energies and moment slopes.

## ORCA 7.0.0 electric fields

The [archive](../benchmarks/data/tda_response_orca7.json) contains
75 HF/def2-SVP calculations with conventional integrals and no frozen
core. Each of S₁, S₂ and T₁ has a zero-field `EnGrad` and two signed
[field steps](https://www.faccts.de/docs/orca/7.0/manual/contents/essentials/finEfield.html)
on each of six directions. The field origin is zero. The neutral molecule's
total dipole is independent of the origin used to print it. The comparison
uses ORCA's bohr conversion for the input coordinates.

The audit matches energies, multiplicities, selected gradient roots,
dominant configurations, the printed field and origin, and relaxed
dipoles. Default `orca_2json` exported the S₁ vector in the T₁ jobs.
The audit takes only the orbital coefficients from this JSON. It selects
the four vectors of the required multiplicity from `calc.cis`, checks
their energies, normalization and orthogonality, and computes determinant
overlaps including the occupied–occupied block. The minimum matching
overlap exceeded 0.99964, all alternatives were below 0.02657 and the
closest same-spin level was more than 0.01828 Eh away.

| Maximum absolute difference vs analytic response, a.u. | S₁ | S₂ | T₁ |
| --- | ---: | ---: | ---: |
| Zero-field relaxed dipole | 2.43e−7 | 4.19e−8 | 3.38e−7 |
| Dipole slope, two-step extrapolation | 2.30e−5 | 8.32e−6 | 1.81e−5 |
| Energy curvature, two-step extrapolation | 3.75e−5 | 1.94e−5 | 3.94e−5 |

The finite-field dipole and energy estimates themselves differ by up
to 4.18e−5 a.u. The archived energies come from `.engrad`. Replacing
them with `FinalEnergy` in the property file moves the extrapolated
energy curvature by up to 7.47e−6 a.u. The comparison retains the unsymmetrized dipole slopes,
which differ from their transposes by up to 2.33e−5 a.u.

```bash
python -m benchmarks.tda_response_orca
python -m benchmarks.tda_response --orca
python -m benchmarks.tda_response --orca --gpu
python -m benchmarks.tda_response_orca --inputs /path/to/new/tree
# In each directory run ORCA 7.0.0 on calc.inp, save calc.out, then run orca_2json calc.gbw.
python -m benchmarks.tda_response_orca --audit /path/to/new/tree
```
