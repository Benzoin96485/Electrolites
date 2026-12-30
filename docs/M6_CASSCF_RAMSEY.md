# I07 · Orbital relaxation of singlet CASSCF nuclear couplings

[The driver](../electrolites/casscf_ramsey.py) takes the mixed nuclear
moment derivative of a stationary, single-state **ground singlet**. It
relaxes the complete active-space CI coefficients and the nonredundant
orbitals, including the initially doubly occupied inactive orbitals.
It returns the fixed-orbital contribution and the orbital correction
separately. For multiplets at fixed common orbitals see
[CASCI spin response](M6_CAS_RAMSEY.md).

## Example

```python
from pyscf import gto, scf, mcscf
from electrolites import casscf_ramsey

mol = gto.M(atom="Li 0 0 0; H 1 -.2 2.8", unit="bohr", basis="sto-3g")
mf = scf.RHF(mol).run(conv_tol=1e-13, conv_tol_grad=1e-10)
mc = mcscf.CASSCF(mf, 2, 2)
mc.fcisolver.conv_tol = 1e-17
mc.fcisolver.conv_tol_residual = 1e-11
mc.fcisolver.lindep = 1e-22
mc.run(conv_tol=1e-13, conv_tol_grad=3e-9, max_cycle_macro=100,
       ah_lindep=1e-24, ah_conv_tol=1e-15)
q = casscf_ramsey.spin_spin(mc, [(0, 1)], details=True)
print(q["K_fixed"]["fc"][0, 0, 0], q["K_relax"]["fc"][0, 0, 0])
print(q["J_iso"]["total"][0], q["J"]["total"][0])
print(q["gradient_norm"], q["channels"]["spin"]["min_curvature"])
```

These tight settings are for small numerical controls. The driver
recomputes the lowest CAS root across spin sectors and checks its energy,
spin and orbital stationarity. Convergence of the outer CASSCF energy alone
does not bound the error of a response. Check the inner CI tolerance as
well as the orbital gradient. In this example $K_\mathrm{FC}$ changes from
24.666671 to 35.447383 when the orbitals respond.

* Use an exact-integral RHF calculation for the single-determinant limit.
  A stationary CASCI object can also describe a CASSCF solution in a
  different orbital gauge, or a full-active FCI limit. A generic CASCI
  calculation on unoptimized orbitals will generally fail the stationarity
  check.
* `pairs` gives ordered zero-based pairs, by default all distinct pairs.
  `terms` selects `fc`, `sd`, `pso` and `dso` (default all).
  Selecting both FC and SD includes both crossed products under
  `fc_sd`. `nquad` and `g_factors` have the same meaning as in CASCI.
* `J` (Hz) and `K` ($10^{19}$ T²/J) contain tensors indexed by
  [pair, first nuclear axis, second nuclear axis]. `J_iso` and `K_iso`
  contain one third of their traces. Each total tensor is the sum of its
  `_fixed` and `_relax` entries in the same units. `K_spin` gives the
  underlying scalar response matrix for FC followed by SD xx, yy, zz,
  xy, xz and yz (omitting components that were not requested).
* `orbital_pairs` lists the forward orbital indices. `details=True`
  adds the CI-eliminated `hessian`, the mixed orbital-field derivative
  `rhs` and, where applicable, the orbital `response` in
  `channels`. The latter two have one column per field in ascending
  `atoms` order, then `spin_operators` or Cartesian PSO order. Internal
  derivatives use atomic units with nuclear moment factors stripped off.
* The implementation requires a complete S-orthonormal real MO matrix,
  an isolated singlet and a positive orbital Hessian in each channel.
  It excludes excited states, state averages, open shells, frozen orbital
  constraints, density-fitted Hamiltonians, solvents, relativistic
  corrections and finite nuclei. Spin-orbit in the PSO and DSO names
  refers to the nuclear magnetic perturbations. No electron spin-orbit
  splitting, temperature weighting or ensemble response enters.

## Variational definition

For a common real reference let $P$ project onto determinants with
doubly occupied core, a complete active space and empty external orbitals
at $M_S=0$. After orbital rotation $U$ the energy is the lowest eigenvalue
of $P\hat U^\dagger H(\lambda)\hat U P$, with $\hat U$ the many-electron
representation of $U$. The orbital parameters vary to keep this eigenvalue
stationary. This construction permits different perturbed α and β orbitals
and complex coefficients. The unperturbed reference remains a singlet.

[Vahtras et al. (1992), pp. 6121–6122](https://trygvehelgaker.no/Publications/JChemPhys_096_06120_1992.pdf#page=2),
Eqs. (2)–(7), (12)–(24), (26)–(31), treat DSO as an expectation value,
PSO as a singlet perturbation and the spin terms as triplet perturbations.
The singlet Wigner–Eckart reduction permits a single $M_S=0$ triplet
component for each spatial operator. It supplies the full spin tensor
only under the singlet assumption. The use of orbital and CI variations
follows the operator space in
[Vahtras et al. (1992), pp. 9180–9181](https://trygvehelgaker.no/Publications/JChemPhys_097_09178_1992.pdf#page=3),
Eqs. (17)–(24), and the vacuum part of
[Åstrand et al. (1998), pp. 2529–2531](https://trygvehelgaker.no/Publications/JChemPhys_108_02528_1998.pdf#page=2),
Eqs. (2)–(8), (19), (27)–(33). The static real-coordinate reduction
below is derived directly from this energy. We use the
[CASCI operator and unit conventions](M6_CAS_RAMSEY.md#operators-and-spin-channels),
including $g_e=2$. The numerical prefactors on p. 6122 of the first
paper include the anomalous electron moment. For a different $g_e$ only
the FC, SD and FC–SD terms scale by $(g_e/2)^2$.

### Nonredundant coordinates

For each forward pair $a,p$ between core, active and virtual subspaces,
define $K=|a\rangle\langle p|-\tau |p\rangle\langle a|$. The one-electron
generator is $\eta K$ on α and $s\eta K$ on β, where $\eta^2=\tau$.
Intraspace rotations leave the complete CI manifold invariant.
Complex conjugation of the real zero-field Hamiltonian
and exchange of the two spin labels separate the following real blocks.

| Channel | $s$ | $\eta$ | Field |
|---|---:|---|---|
| real | +1 | 1 | ordinary singlet stationarity and stability |
| spin | −1 | 1 | FC, SD and their cross term |
| pso | +1 | $i$ | PSO |
| imag_spin | −1 | $i$ | stability check |

In particular, the PSO generator is imaginary **symmetric** in its spatial
indices. Its field matrix is imaginary **antisymmetric**. Both derivatives
of the CI vector carry the same phase so their real-coefficient resolvent
contraction has the same sign as in the spin channel. Spin and PSO fields
have no mixed term by spin and phase. DSO is already bilinear in the two
nuclear moments and uses the unperturbed density including the core.

### CI elimination

Let $|0\rangle$ be the stationary CI vector of energy $E$, let
$Q=P-|0\rangle\langle0|$ and $R=Q(E-H_\mathrm{CAS})^{-1}_Q Q$.
For an orbital coordinate or nuclear perturbation $i$ define
$b_i=Q H_i|0\rangle$ with the common phase removed. The second derivative
after relaxing CI is

```math
L_{ij}=\langle 0|H_{ij}|0\rangle+2 b_i^\mathrm{T} R b_j .
```

The CI block has positive curvature for the isolated ground state.
Partition $L$ into orbital-orbital $A$, orbital-field $B$ and field-field
$C$ blocks. Solving $A Z=-B$ gives $C+B^\mathrm{T}Z$. The second term
is the orbital increment. It contains the CI response to orbital rotations
as well as the direct field action. No numerical derivative enters these
equations. They reduce to [fixed CASCI](M6_CAS_RAMSEY.md) when there are
no orbital variables and to [RHF response](M3_NMR.md) when the entire
occupied space is doubly occupied and active.

### Integral derivatives

[The response code](../electrolites/_casscf_ramsey_response.py) uses the
one-electron integrals $h$ and real chemists' integrals $g_{pqrs}=(pq|rs)$.
Write $D$ for the spin-summed one-particle density and $G$ for the
spin-summed $\langle a_p^\dagger a_r^\dagger a_s a_q\rangle$ with
spins paired within $pq$ and $rs$. For a singlet the spin-resolved density
is a combination of direct and exchange spin deltas. Tracing the two
spin labels with equal and opposite weights therefore gives
$G^+=G$ and $G^-_{pqrs}=-(G_{pqrs}+2G_{psrq})/3$. The ordinary generalized
Fock contraction is $F_{ap}=h_{aq}D_{pq}+g_{aqrs}G_{pqrs}$ with repeated
indices summed. The stationary real-singlet gradient is
$2(F_{ap}-F_{pa})$.

Differentiate each creation and annihilation index in the rotated
Hamiltonian. For generators $K_i,K_j$ define

```math
M_{ap,kl}=h_{ak}D_{pl}+g_{akrs}G_{plrs}
 +g_{aqkr}(G^s_{pqrl}+\tau G^s_{pqlr})-\delta_{ak}F_{lp}.
```

The fixed-CI orbital Hessian is $K_{i,ap}M_{ap,kl}K_{j,kl}$ plus its
transpose, which symmetrizes the ordered derivatives in exponential
coordinates. The field gradient for the real coefficient $X$ is
$2 K_{i,ap} X_{aq}D_{pq}$. These contractions require only
$(\mathrm{all},\mathrm{all}|\mathrm{occ},\mathrm{occ})$ and
$(\mathrm{all},\mathrm{occ}|\mathrm{all},\mathrm{occ})$, where occ is
core plus active.

For the orbital CI source, differentiate the inactive Fock potential as
well as the active basis. With $C_c$ the one-spin core projector its
derivative, after factoring out the spin sign and phase, is
$\delta C_c=[K_i,C_c]$. The active one-body derivative $f'$ is the
active part of $[F_c,K_i]$ plus the change in core Coulomb and exchange
potentials. Exchange always contributes. The Coulomb derivative vanishes
for opposite spin signs or an antisymmetric density. For the active
two-electron part let $v_{pqrs}=g_{pkrs}K_{i,kq}-K_{i,pk}g_{kqrs}$.
The two equal electron contributions cancel the Hamiltonian factor
$1/2$. With $E^s=E^\alpha+sE^\beta$ the source before projection is

```math
\left[(f'_{ps}-\sum_q v_{pqqs})E^s_{ps}
  +v_{pqrs} E^s_{pq}E^+_{rs}\right]|0\rangle .
```

The subtracted one-body term follows from fermion anticommutation.
A derivative of the scalar core energy is parallel to the reference and
is removed by $Q$.

## Stability checks and computational cost

The zero-field real orbital gradient must have Euclidean norm at most
`grad_tol` ($10^{-6}$ Eh by default) and the reconstructed total energy
must match the reference within $10^{-7}$ Eh. A second state within
`gap_tol` ($10^{-7}$ Eh) or a failure of the spin ladder test stops
the calculation. All interspace rotations participate, even if a
point-group label was used in the optimization. A root selected by
symmetry must still be the lowest state across the complete CAS.

Each orbital generator has only its forward component when acting on
the reference. Its image lies outside the CI subspace. Its tangent
metric is therefore

$$
S_{ap,kl}=\delta_{ak}D_{pl}-\delta_{pl}D_{ak}.
$$

An active orbital of occupation zero or two can make this metric
singular if the corresponding empty or doubly occupied spectator space
exists. We require $\lambda_\mathrm{min}(S)>$ `metric_tol` ($10^{-9}$).
For **all four** orbital blocks the minimum eigenvalue of
$S^{-1/2} A S^{-1/2}$ must exceed `stability_tol` ($10^{-7}$ Eh).
These are local tests. They cannot certify a global minimum in the
nonlinear orbital variables. Even for a DSO-only request this driver
checks the complete stationary reference. The CI-resolvent and orbital
solves explicitly check residual norms divided by the larger of one and
the corresponding source norm, with `tol=1e-9` by default.

* `solver='dense'` diagonalizes the CI matrix. `'iterative'` uses
  direct CI products, Lanczos and projected MINRES, as in CASCI.
  `'auto'` first reserves the orbital workspace. It uses the dense CI
  path for at most 500 determinants when that fits in the remaining
  budget. For the H₂O (8,6) control with `max_memory=6` and one pair,
  the 8.51 MB dense estimate triggers the 3.82 MB iterative path on CPU.
  The same 6 MB control also selects iterative CI on the GPU.
* The orbital Hessian is always dense. For $m$ orbitals, $o$ core plus
  active orbitals, $n$ active orbitals, $D$ CI determinants, $r$ orbital
  parameters and $f$ fields, the main extra storage scales as
  $m^2 o^2+(r+f)^2+(r+f+n^2)D$ with batches of active transition rows.
  `memory_mb` estimates working arrays against `max_memory` (MB, by
  default the molecule's budget) and on GPU also 85% of free device
  memory. This estimate excludes allocator caches, process overhead and
  external library scratch.
* `backend='gpu'` uses CuPy for CI eigensolves and response, generation
  of orbital CI sources, density contractions, Hessian assembly and
  orbital response. The iterative CI products and active RDM contractions
  use the GPU kernels. AO and MO integral setup, dense CI matrix or
  iterative diagonal setup, determinant address generation, DSO quadrature
  and final tensor conversion use the host. Active RDM results pass through
  host memory. GPU4PySCF RHF and the exact-integral
  `casscf_gpu.CASSCF(..., density_fit=False)` are valid inputs. A fitting
  object used only for preconditioning by this direct driver is allowed.

## Reproducible checks

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m pytest -q tests/test_casscf_ramsey.py tests/test_cas_ramsey.py
python -m benchmarks.casscf_ramsey --ci-control --fields --gpu
```

The two suites passed 57 tests on an A100-SXM4-40GB. With CuPy and
GPU4PySCF imports disabled they passed 40 and skipped the 17 GPU tests.
Omit `--gpu` on CPU. [The benchmark](../benchmarks/casscf_ramsey.py)
specifies the geometries in bohr, uses 6-31G for H₃⁺ and STO-3G
otherwise, and takes the first two atoms. Values below use the reduced
$K$ units above. The first table shows the isotropic FC values before
and after orbital relaxation, and the isotropic sum after relaxation.

| System | CAS (electrons, orbitals) | CI size | Rotations per block | Fixed FC | Relaxed FC | Relaxed total |
|---|---|---:|---:|---:|---:|---:|
| H₃⁺ | (2,2) | 4 | 8 | −8.250158 | 12.592660 | 12.532525 |
| H₄ | (2,3) | 9 | 3 | 38.803323 | 39.054400 | 39.130904 |
| LiH | (2,2) | 4 | 11 | 24.666671 | 35.447383 | 35.474541 |
| LiH₂⁺ | (2,2) | 4 | 14 | 37.474560 | 46.670759 | 46.631650 |
| H₂O | (8,6) | 225 | 6 | −4.493877 | −8.474254 | −6.127906 |

The independent check enumerates all determinants at $M_S=0$ over
**all** orbitals, lifts the one- and two-electron operators into this
space and projects by products of α and β orbital minors. It computes
the orbital gradient by differentiating the exponential with divided
differences and applying the resulting one-body operators to the full
state. Every displaced calculation rediagonalizes the projected
Hamiltonian. Central differences at $4\times10^{-5}$ and $2\times10^{-5}$
of these gradients, extrapolated as $(4D_{h/2}-D_h)/3$, give the following
maximum absolute errors over every matrix element of the four Hessians
and the spin and PSO mixed gradients. Hessian errors are in Eh. The
mixed gradients use the unscaled field operators of the benchmark.

For each of the 49 spin and nine PSO operator pairs, the benchmark also
takes the four signed energies at each of two step sizes. Each field
starts at zero rotation and optimizes both the common real and the
field-induced orbital blocks. The independent numerical zero-field
Hessian serves as a preconditioner. Spin fields preserve a real
Hamiltonian and PSO fields preserve exchange of spin labels, so the two
remaining blocks have zero gradient by symmetry in each case. The largest
final orbital gradient norm was below $2\times10^{-11}$ Eh and the
minimum squared full-state overlap exceeded 0.99995. DSO is the same
density expectation tested in [fixed CASCI](M6_CAS_RAMSEY.md).

| System | Hessian | Mixed | Spin steps $h$, $h/2$ | Max spin error at $h$, $h/2$, extrapolated | Max PSO error at $h$, $h/2$, extrapolated |
|---|---:|---:|---|---|---|
| H₃⁺ | 3.57e−12 | 4.02e−12 | 5e−4, 2.5e−4 | 1.44e−4, 3.61e−5, 2.19e−8 | 7.73e−9, 2.03e−9, 1.38e−10 |
| H₄ | 7.00e−13 | 8.63e−13 | 5e−4, 2.5e−4 | 3.58e−4, 8.96e−5, 2.91e−9 | 8.22e−10, 1.75e−10, 1.58e−10 |
| LiH | 3.17e−12 | 3.90e−12 | 5e−4, 2.5e−4 | 8.60e−4, 2.15e−4, 2.81e−8 | 5.62e−8, 1.41e−8, 8.29e−11 |
| LiH₂⁺ | 8.67e−12 | 1.54e−9 | 6e−5, 3e−5 | 3.45e−3, 8.63e−4, 1.13e−6 | 7.35e−9, 2.02e−9, 8.11e−10 |
| H₂O | 2.58e−12 | 4.29e−12 | 8e−5, 4e−5 | 3.94e−4, 9.84e−5, 1.47e−7 | 2.47e−5, 6.16e−6, 2.50e−8 |

PSO steps are 2e−3 and 1e−3 except in water, where 2e−4 and 1e−4
kept the field optimizer convergent with the same preconditioner. A
preliminary 2e−3 water PSO run failed the independent orbital gradient
criterion. The spin comparison checks both orders of the FC–SD product.
The isotropic trace of that product vanishes because SD is traceless.
The full tensor is needed to test it.

### Controls and limits

* With the same outer CASSCF thresholds in LiH, the default inner CI
  settings (PySCF 2.13) and those in the example give total energies
  −7.88132215577643 and −7.88132215577848 Eh. The recomputed orbital
  gradient norms are 8.16e−7 and 1.19e−9 Eh. The FC errors against
  extrapolated fields are −2.31e−5 and −2.81e−8. Tightening the inner
  solve matters even for a reference that passes the default gradient
  check.
* Over the five cases the fixed-orbital tensors agree with the separate
  CASCI path to 1.32e−12. The full-active H₃⁺ (2,6) test gives zero
  orbital increment. For the four stable RHF references the largest
  difference from the separate SCF response is 6.72e−10. For LiH₂⁺ the
  minimum spin curvature is −0.56814 Eh at RHF and +0.81592 Eh at
  CASSCF. The former is rejected. Stretched H₂, a nonstationary CASCI
  and an exactly redundant interspace rotation also exercise rejection.
* [The tests](../tests/test_casscf_ramsey.py) additionally check
  transposition on pair reversal, isotope signs, rotations within each
  orbital subspace, total and component tensors after rigid translation
  and rotation, explicit response residuals and GPU kernel counters. For shared CPU orbitals, the largest component differences
  over all five systems relative to CPU dense were 5.04e−12 on GPU
  dense and 1.10e−9 on GPU iterative. Reoptimizing RHF and exact
  CASSCF(2,2) on GPU gave maximum differences of 1.28e−13 in H₃⁺ and
  1.30e−12 in LiH from the corresponding CPU-optimized CASSCF results.
  For the H₂O response on an A100-SXM4-40GB node one run took 0.064 s
  CPU dense, 0.128 s GPU dense and 0.861 s GPU iterative after earlier
  examples initialized the GPU. These small problems favor CPU.

### Direct CI beyond 500 determinants

```sh
python -m benchmarks.casscf_ramsey --cases h3 --gpu --larger
```

The `--larger` switch adds two STO-3G CASSCF(8,7) controls, each with
1,225 determinants and 21 rotations per block. Both start with three
doubly occupied inactive orbitals. The full external determinant
construction above is reserved for the five smaller controls. The
larger tests compare the CI algorithms at the same orbitals. On CPU the
estimated working storage drops from 197.20 MB dense to 54.03 MB
iterative. N₂ runs at `max_memory=70` and raises `MemoryError` for
the additional orbital workspace at `max_memory=20`.

The final three columns show maximum absolute differences in $K$ over
every component and term, relative to dense CI on CPU.

| System | CAS gap (Eh) | Isotropic total $K$ | CPU iterative | GPU dense | GPU iterative |
|---|---:|---:|---:|---:|---:|
| N₂ | 0.327238 | −33.14392127 | 1.16e−10 | 3.92e−12 | 9.05e−11 |
| CO | 0.260122 | −47.57990331 | 2.16e−10 | 4.14e−12 | 2.14e−10 |

Iterative N₂ and CO took 1972 and 2527 CI products on CPU and 2142 and
2686 on the A100-SXM4-40GB. The estimated GPU workspace dropped from
197.84 to 55.17 MB. After the N₂ example initialized GPU libraries,
the CO example took 0.402 s CPU dense, 0.834 s CPU iterative, 0.160 s
GPU dense and 2.406 s GPU iterative. The first dense GPU call in the
process (N₂) varied from 1.434 to 16.754 s in two runs, including
initialization. These are individual wall times.

Exploratory CASSCF(8,7) water and CASSCF(6,7) H₆ in 6-31G did not
reach the stringent reference convergence criteria with the initial
orbital choices. They are excluded from all response comparisons.

## ORCA 7.0.0 comparison

The [NMR manual, section 5.22.3](https://www.faccts.de/docs/orca/7.0/manual/contents/spectroscopyproperties/nmr.html)
describes the spin-spin flags for SCF methods. The [CASSCF response manual,
section 5.25.2](https://www.faccts.de/docs/orca/7.0/manual/contents/spectroscopyproperties/CASSCFresp.html)
describes an orbital hyperfine perturbation. This does not establish
availability of full CASSCF spin-spin response. We tested the same
H₃⁺ geometry as above using the [12-input driver](../benchmarks/casscf_ramsey_orca.py).

```sh
python -m benchmarks.casscf_ramsey_orca checks --orca /absolute/path/to/orca
python -m benchmarks.casscf_ramsey_orca checks
```

The first command uses a new directory. Use `--write` instead of
`--orca ...` to generate inputs only. The second checks each completed
input against its template and reads `r.out` and `r.property.txt`. One
example is

```text
! RHF 6-31G NoAutoStart VeryTightSCF Bohrs NoSym AutoAux
%casscf
 NEl 2
 NOrb 2
 Mult 1
 NRoots 1
end
* xyz 1 1
H 0 0 0
H 1.7 -.23 .3
H .2 1.9 .4
*
%eprnmr
 Ori 0.0, 0.0, 0.0
 Tol 1e-10
 PrintReducedCoupling true
 Nuclei = all H { ssdso }
end
```

For these inputs the ORCA 7.0.0 release executable gave the outcomes below.

* With the CASSCF block omitted, all five flags `ssall`, `ssfc`, `sssd`,
  `sspso` and `ssdso` produced all three pairs. The largest absolute
  differences in isotropic $J$ from our RHF limit were respectively
  9.35e−6, 5.58e−6, 1.96e−8, 3.68e−9 and 1.45e−5 Hz. This is an
  isotropic comparison only. The FC–SD trace vanishes.
* With the CASSCF block, `ssall`, `ssfc` and `sssd` failed the CASSCF
  triplet perturbation check in `main_input_check_casresp.cpp` line 148.
  The `sspso` request failed the SCF-only property check at line 155.
* The CASSCF `ssdso` run selected three nuclei and three pairs and
  terminated normally at −1.251261703441 Eh, within 2e−12 Eh of our
  ground-state energy. Yet the `NMR SPIN-SPIN COUPLING CONSTANTS`
  table and `&pairsTotalSSCIso` property were both absent. A second
  run with `ssdso,shift` still selected three pairs and produced the
  shielding summary, just as `shift` alone did, with no pair table or
  pair property. A shielding result is a different observable.

These runs give no numerical ORCA CASSCF coupling for this input.
The CASSCF tensor checks above therefore rely on independently
reoptimized field energies and the two analytic limits.
