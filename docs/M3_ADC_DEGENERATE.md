# First-order splittings at ADC(2) degeneracies

`electrolites.adc_degenerate.kernel` gives nuclear, static electric
field and one-electron response matrices in a complete isolated
group of equal-energy roots. A perturbation can select combinations
of the original eigenvectors. The eigenvalues of the corresponding
small matrix give the first-order slopes. If only the derivative of
the mean energy is needed, use `group_degenerate=True` in
[radc_grad](M3_RADC_GRAD.md) or [uadc_grad](M3_UADC_GRAD.md).
For a neutral CVS group that splits at second order on bending,
the [quadratic energy matrix](M3_ADC_CVS_QUADRATIC.md) includes
mixed nuclear derivatives and the effect of nearby tracked levels.

## An ionized pair in ammonia

```python
import numpy as np
from pyscf import gto, scf
from electrolites import adc_degenerate
from electrolites.adc_gpu import RADC

phi = np.arange(3)*2*np.pi/3
h = [("H", (.94*np.cos(t), .94*np.sin(t), -.38)) for t in phi]
mol = gto.M(atom=[("N", (0., 0., 0.)), *h], basis="sto-3g", verbose=0)
mf = scf.RHF(mol).run(conv_tol=1.e-13, conv_tol_grad=2.e-9)
ip = RADC(mf, frozen=[0, 1], method_type="ip", compute_properties=False)
ip.conv_tol, ip.tol_residual = 1.e-12, 1.e-9
ip.kernel(nroots=6)

r = adc_degenerate.kernel(ip, [1, 2])
d = np.random.default_rng(704).normal(size=(mol.natm, 3))
d /= np.linalg.norm(d)
print(r.indices, r.omega, r.gap)
print(r.directional_matrix(d))
print(r.slopes(d))
print(r.slopes(d, relative=True))
print(r.branch_gradients(d))
print(r.branching_plane()[0])
print(r.centroid.analyze()["lowdin"]["charges"])

f = np.array([.24, -.51, .16])
for b in r.branches(field=f):
    print(b.slope, -b.dipole @ f)
```

The two frozen orbitals and small basis make the example inexpensive.
The selected ionization energy is approximately 0.56308896 hartree.
The two total energy slopes along `d` are −0.20276985 and −0.06444738
in atomic units. The relative slopes are −0.17099146 and −0.03266899.
Both principal gap slopes are approximately 0.38201574 hartree/bohr.
The diagonal entries of the derivative matrix can
change under an arbitrary rotation of the computed eigenvectors.
The two slopes and their mean are invariant.

## Inputs and conventions

- Supply a solved real ADC(2) parent and the increasing zero-based
  indices of every member of one cluster. Use a higher buffer root.
  The allowed references and sectors follow the [RHF](M3_RADC_GRAD.md)
  and [UHF](M3_UADC_GRAD.md) gradient implementations. These include
  IP, EA, spin-conserving EE, CVS-IP and device CVS-EE. Conventional
  and fitted interactions, frozen orbital lists and CVS choices carry
  over from the solver. The eigenproblem can use energy-only settings.
- Choose `basis=Q` for a real orthogonal matrix acting on columns of
  the metric-orthonormalized eigenvectors. In the returned object
  `right` and `left` are rows of these vectors and their metric duals
  in full active coordinates, including the expanded CVS entries.
  `left @ right.T` is the identity. Every state matrix transforms as
  $Q^T B Q$.
- The cluster must agree with the group detected from consecutive
  energies within `degeneracy_tol` (default $10^{-8}$ hartree). Its
  full `spread` must also be within that tolerance and $10^{-7}$
  hartree. The computed `gap` to other states must exceed ten times
  both the spread and the largest recomputed residual. Individual
  roots and the entire block at its mean energy must pass `root_tol`
  (default $10^{-7}$). The block check maximizes the residual over
  all unit vectors in the computed span, using the same norms and CVS
  projection as the individual checks. This detects residuals amplified
  when nearly parallel roots are recombined. Obtain tighter eigenvectors
  for small separations. No finite computed window can rule out a
  missed root. Vary the root count and inspect the spectrum.
- The energy is $E_{\mathrm{HF}}+E_{\mathrm{MP2,corr}}+\omega$.
  For EA the sign of $\omega$ is $E(N+1)-E(N)$. `reference="solver"`
  keeps the solver's MP2 space. `reference="all-active"` restores MP2
  core pairs excluded by CVS while preserving the chosen secular
  matrix. Explicitly frozen orbitals stay frozen. A change of reference
  alters the scalar part of the response.
- `centroid` is the ordinary gradient result with averaged responses,
  atomic populations and diagnostics. The reported errors and residuals
  include all polarization solves. `mean_gradient`, `mean_dm1` and
  `mean_dipole` are the normalized state traces. The corresponding
  `reference_` attributes describe the matched MP2 calculation.
- The first two axes of each matrix are the two state indices.
  `gradient_matrix` has trailing shape `(natm,3)` in hartree/bohr.
  `dipole_matrix` has trailing shape `(3,)` in $e a_0$ and includes
  the nuclear term. `field_derivative_matrix` is its negative. Choose
  `origin` in bohr, `"mass"` or `"charge"`. For a charged cluster a
  change of origin adds the same dipole shift to all diagonal entries.
  Setting `gradient=False` skips the nuclear block.
- `dm1_matrix` holds symmetric relaxed AO energy derivatives, with
  trailing shape `(nao,nao)` for RHF and `(2,nao,nao)` in alpha, beta
  order for UHF. Off-diagonal responses here characterize a degenerate
  energy surface. For optical transition moments see [ADC optical
  properties](M3_ADC_OPS.md). These calculations give no derivative
  couplings between separated states.

For a Cartesian tangent $d$, electric field $f$ and symmetric AO
perturbation $v$, the call `r.directional_matrix(d, field=f, potential=v)`
forms

$$
 B_{ij} = G_{ij}:d-\boldsymbol{\mu}_{ij}\cdot f + D_{ij}:v .
$$

Any subset is valid. Inputs use atomic units without normalization.
An unrestricted calculation accepts a common spatial $v$ or separate
alpha and beta blocks. `relative=True` subtracts the reference scalar
times the identity to differentiate $\omega$. This matches the
`relative_gradient_matrix`, `relative_dipole_matrix` and
`difference_dm1_matrix` attributes.

`slopes` sorts the eigenvalues of $B$ in ascending order. At a positive
step these follow the local energy order. At a negative step that
order reverses for distinct slopes. `branches` returns the associated
state-space projector, slope, multiplicity and limiting gradient,
dipole and AO response. These limits can depend on the chosen tangent.
`branch_gradients` stacks the limiting nuclear derivatives when all
slopes are distinct.

If some slopes remain tied, use `branches(..., group_degenerate=True)`
to return one projector per tied group and its mean responses.
Adjacent slopes are grouped within the maximum absolute tangent entry
times the largest of $10^{-8}$, ten times the root residual and ten
times the Z residual. A spin-independent direction can preserve both
partners of a UHF closed-shell IP or EA pair. A spin-specific potential
can separate them.

## Why polarization gives the matrix

Let $S$ be the positive physical ADC metric and $M$ the secular
operator, with $SM=M^T S$. The metric is the identity in the packed
spin-resolved representation. In the restricted representation it
includes direct and exchange weights on the doubles. Restrict EE to
the physical pair-symmetric singlet space. For a computed block $V$
use $U=V(V^T S V)^{-1/2}$. Rank loss invalidates the group.

Within the isolated eigenspace $MU=\omega U$, projecting the
first-order eigenvalue equation cancels the derivatives of $U$.
This gives the eigenvalues of $U^T S M' U$ for the relative slopes.
A smooth change of orbital frame adds a commutator whose compression
vanishes here. The complementary space enters at second order for a
separated Hermitian cluster, as in [Carlsson, Theorem 1.3](https://arxiv.org/pdf/1809.09480#page=3).
The method treats a numerically unresolved cluster as exactly repeated.
An avoided crossing with a resolved gap needs ordinary isolated
derivatives.

The [restricted](M3_RADC_GRAD.md) and [unrestricted](M3_UADC_GRAD.md)
energy Lagrangians differentiate a normalized Rayleigh quotient,
including the MP1 amplitude, orbital, overlap and integral responses.
At a repeated eigenvalue every normalized vector in the eigenspace
is stationary. For any such vector $u$ denote the total response to
one perturbation by $F(u)$. The response is quadratic in $u$ plus
the common reference term, giving

$$
 B_{ii}=F(u_i),\qquad
 B_{ij}=F\left((u_i+u_j)/\sqrt{2}\right)-\tfrac12(B_{ii}+B_{jj}).
$$

The reference cancels from the cross term. In UHF charged manifolds
the entire group must be invariant under alpha projection. Individual
normalized combinations can have fractional alpha and beta electron
changes. Their density overlap traces are checked against the projected
weights of the actual trial vector.

The implementation prepares the root block once, then evaluates one
reference and $k(k+1)/2$ normalized responses for $k$ states. A centroid
alone needs one reference and one averaged response. The CPU/GPU
division is inherited from the scalar routines. Final matrices are
NumPy arrays. Storage includes $k^2$ AO responses and the full active
basis vectors. The conventional nonseparable ERI derivative uses the
host packed-AO contractor. The fitted GPU derivative uses device
three-center and metric contractions.

### Two-state gap axes

For two roots form a two-row matrix $A$ from the flattened Cartesian
gradients $G_{11}-G_{22}$ and $2G_{12}$. The squared first-order gap
is $\|A d\|^2$. `squared_gap_modes` returns the squared singular values
and unweighted Cartesian right singular vectors after discarding modes
at or below `max(atol, rtol*largest_weight)`. Defaults are $10^{-16}$
and $10^{-8}$. If exactly two modes survive, `branching_plane` returns
the positive gap slopes and their orthonormal axes. Equal slopes
permit arbitrary axes within that plane. See [Fdez. Galván et al.,
Eqs. 36–46](https://doi.org/10.1021/acs.jctc.6b00384) for the
two-state geometry. The gap slopes here include the factor of two
relative to half-gap conventions.

Both states must belong to one ADC secular problem. In particular,
the MP2 ground state has no row in the neutral EE matrix. The
ground-state crossing problem has a different topology, as discussed
by [Tuna et al.](https://doi.org/10.1021/acs.jctc.5b00022).
These gap modes give the local geometry of a repeated model root.
They provide no evidence by themselves for the accuracy of a particular
intersection or the stability of the underlying HF state.

## Reproducing the checks

Use one OpenMP, OpenBLAS and MKL thread per worker for these small
systems. The device commands below need CUDA. The molecular checks
also use adcc 0.17.0 and PySCF 2.13.0.

```sh
python -m pytest -q tests/test_adc_degenerate*.py tests/test_radc_grad*.py tests/test_uadc_grad*.py
python -m benchmarks.adc_degenerate --cpu-only
python -m benchmarks.adc_degenerate --cpu-only --fit
python -m benchmarks.adc_degenerate --cartesian
python -m benchmarks.adc_degenerate --fit --cartesian
python -m benchmarks.adc_degenerate_molecules --name NH3 --workers 4
python -m benchmarks.adc_degenerate_molecules --name CH3 --workers 4 --fit
python -m benchmarks.adc_degenerate_molecules --name NH3 --sector cvs-ip --workers 4
python -m benchmarks.adc_degenerate_molecules --name NH3 --audit-cvs
python -m benchmarks.adc_degenerate_molecules --name CH3 --fit --sector cvs-ee --step 1.5e-4
```

### Matrix elements and independent eigenvalue slopes

The small cases use NH₃ and CH₃ in STO-3G. Valence IP, EA and EE
freeze orbitals 0 and 1. CVS-IP and CVS-EE keep orbital 0 as the
core and freeze orbital 1. For CVS-EE both selected MP2 pairs and
double core holes are excluded. The methane IP test has three equal
eigenvalues and no frozen orbitals. Each calculation includes
a symmetry-breaking Cartesian displacement, a uniform field and a
symmetric AO potential. In CH₃ the two spins get distinct potentials.
The `--fit` flag chooses cc-pVDZ-RI for correlation. The SCF for
these benchmarks uses conventional integrals. Separate GPU tests
also fit each SCF with cc-pVDZ-JKFIT.

Two independent comparisons use freshly optimized HF orbitals at
every displaced point. An additional numerical solution of the HF
occupied-virtual stationarity equations brings the orbital residual
below $10^{-12}$. This refinement belongs to the benchmark.

1. Apply the PySCF CPU secular matrix between transported bra and
   ket states at each displacement. The transport uses the polar
   factors of the cross-geometry MO overlaps, separately for each
   occupied, virtual and selected core space. Like-spin packed pairs
   use the exterior square of the corresponding factor. A smooth
   transport fixes the orbital gauge. Differentiate each matrix
   element with a fourth-order centered stencil of step
   $5\times10^{-4}$.
2. Independently diagonalize determinant or spin-orbital matrices.
   Recover sorted slopes by reversing the negative-step order. If a
   first-order tie splits at second order, this reversal can introduce
   a term linear in the positive step size. For the paired quotient
   $D(h)$ use $4D(h/2)-6D(h)+4D(3h/2)-D(2h)$ to eliminate all powers
   through $h^3$. In ammonia CVS-IP, all four states split into two
   pairs at first order. Along the combined displacement, field and
   AO perturbation in the unit test, canceling only even powers gave
   a slope error of $1.85\times10^{-5}$ at $h=3\times10^{-4}$.

The tests also vary the state basis, rotate degenerate occupied and
virtual orbitals independently, translate and rotate the molecule,
and compare the resulting gradient and dipole tensors. For selected
NH₃ IP and CH₃ EA branches they check a transverse response by
differentiating the independently obtained slopes with respect to
the tangent. For a UHF closed-shell spin pair the potential
$(+S_{\rm AO},-S_{\rm AO})$ gives slopes $-1,+1$ even after mixing
the states by $45^\circ$. In a closed-shell UHF treatment of NH₃,
the two spatial IP or EA components and their spin partners form a
quartet. Arbitrary four-dimensional rotations leave the two
spin-averaged branch gradients and spin-summed densities equal to
their RHF counterparts. Adding opposite potential shifts of $0.01$
hartree makes all four slopes distinct in the test direction.

Across the three individual perturbations in 40 small cases, the
largest absolute errors in atomic units were as follows. Counts
include both total and relative derivatives and both symmetric
entries of off-diagonal matrix elements. The host cases use native
PySCF and omit CVS-EE. Its independent references are evaluated
on the host in the A100 tests.

| Backend | Correlation | Cases | Maximum matrix error | Maximum slope error |
| --- | --- | ---: | ---: | ---: |
| CPU | conventional | 9 | 2.18e−10 | 7.01e−10 |
| CPU | fitted | 9 | 2.22e−10 | 7.14e−10 |
| A100 | conventional | 11 | 2.24e−10 | 3.06e−9 |
| A100 | fitted | 11 | 2.31e−10 | 2.91e−9 |

This gives 1,368 matrix entries and 552 ordered slopes. In NH₃
CVS-IP the eight-root window can end partway through a higher
multiplet. The tested quartet at indices 3 through 6 remains complete
with a distinct buffer at 7. The additional independent root count
in the valence EE comparison below checks the cluster separately.

The `--cartesian` runs include every nuclear coordinate and every
field component in the transported matrix test. Including the original
probes gives 2,250 entries per integral choice over the 11 A100 cases.
The largest discrepancies were $2.24\times10^{-10}$ for conventional
integrals and $2.27\times10^{-10}$ for fitted integrals. The latter
run also used the updated spin-adapted restricted solver with guard
roots. Different solvers can return different state frames inside a
degeneracy. Tests compare the CPU and GPU matrices after alignment
by the overlap of the two metric-orthonormal frames.

### Larger orbital spaces

The cc-pVDZ calculations on NH₃ and CH₃ keep all orbitals active.
They use one tangent combining the nuclear displacement, field and a
seeded symmetric AO potential. The unrestricted perturbation has
separate alpha and beta matrices. Each point uses the same orbital
stationarity check as the small examples. The default step is
$3\times10^{-4}$. Only the small-basis matrix test transports a
state basis. These molecular checks use the displaced energies alone.

The charged valence spectra use independently refined PySCF roots.
The two EE spectra use adcc and, for a fit, explicitly supply every
MO block from the dense fitted AO tensor. A six-root solve includes
the selected pair and a distinct higher root. For CVS-EE the N or
C 1s orbital identifies the core. The matched MP2 reference excludes
pairs involving that orbital. For CVS-IP the MP2 energy includes all
pairs. Six roots are insufficient for this last sector. Run it
separately with `--sector cvs-ip`, which requests 16 roots and
diagonalizes an explicit spin-orbital operator for comparison. For
NH₃ a projection onto the null space of the spin-raising operator at
$M_s=1/2$ isolates physical doublets. The same four-radius stencil
used in the small benchmark accommodates first-order ties.

Twenty A100 cases give 88 total and relative slope comparisons.
The smallest separation from the surrounding computed roots was
0.005366 hartree, and the largest recomputed residual was below
$9.41\times10^{-10}$. Each entry below is the largest absolute
slope discrepancy for the combined tangent at the default step,
in atomic units.

| Molecule | Correlation | IP | EA | EE | CVS-IP | CVS-EE |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| NH₃ | conventional | 2.68e−10 | 9.23e−10 | 1.05e−9 | 2.07e−9 | 1.66e−9 |
| NH₃ | fitted | 2.62e−10 | 9.09e−10 | 1.06e−9 | 1.98e−9 | 1.59e−9 |
| CH₃ | conventional | 4.12e−11 | 8.31e−10 | 2.68e−9 | 3.11e−10 | 2.89e−8 |
| CH₃ | fitted | 5.48e−11 | 8.38e−10 | 2.45e−9 | 3.50e−10 | 2.92e−8 |

In the conventional CH₃ EE check, adcc 0.17.0 sometimes rejected
all remaining preconditioned corrections before convergence at
displaced points. The benchmark warns with the sector and step, then
retries only that point with `residual_min_norm=1e-13`. The $10^{-9}$
residual target, guesses, root count, Hamiltonian and orbital basis
are unchanged. A second failure stops the calculation. The largest
fitted CH₃ CVS-EE discrepancy fell from $2.92\times10^{-8}$ to
$1.55\times10^{-9}$ when the step was halved. The conventional
half-step result was $1.51\times10^{-9}$.

#### PySCF CVS-IP window check

The `--audit-cvs` command runs on a CPU. With or without `--fit`,
all 217 eigenvalues obtained by reconstructing the PySCF 2.13.0
IP-CVS action for NH₃ agree with the explicit spin projection within
$3.35\times10^{-13}$ hartree. The native 6, 8, 12 and 16-root
windows gave energies within $8.22\times10^{-12}$ hartree of the
dense spectrum. Their largest recomputed residual was
$6.22\times10^{-8}$.

In a separate experiment the benchmark restarted PySCF's
`davidson_nosym1` from those vectors with a tighter dependence
cutoff of $10^{-26}$ and a $10^{-10}$ residual target. This worked
for 6 and 8 roots. The 12-root trial lost one rank. None of the
16 roots converged in the final trial. The failed restarts supply
no reference values. The molecular CVS-IP test compares with
independent dense diagonalization at every
geometry. It uses the complete quartet at indices 3–6. Its 16-root
device solve can warn about a separate higher cluster spanning
indices 11–17.

### Six-singlet NH₃ comparison with ORCA 7.0.0

The selected pair has zero-based indices 1 and 2. It lies between
0.32016 and 0.42645 hartree. Counting eigenvalues of the shifted
singlet operator by a Schur complement gives 1 and 3 below the
respective cuts. For this comparison every geometry has a fresh
conventional RHF, all electrons, cc-pVDZ and the cc-pVDZ/C
correlation fit (cc-pVDZ-RI in PySCF). The direction is the Cartesian
tangent `d` of the opening example, without field or AO terms. All
seven ORCA runs used `NoFrozenCore NoRI` and the explicit correlation
auxiliary basis. All reported EOM convergence with a printed threshold
of $10^{-8}$, normal termination and exit status zero. The MP2 total
energies agree with the independently rebuilt fitted references
within $6.1\times10^{-11}$ hartree.

The Hermitian ADC energy is 0.36139067206 hartree. The two ORCA
values are 0.36139159384 and 0.36139159481 hartree. The analytic
total slopes are −0.11029769050 and −0.03460407085 hartree/bohr.
For the excitation energy alone they are −0.10597595583 and
−0.03028233619 hartree/bohr. The following discrepancies are maxima
over both branches and both energy conventions in hartree/bohr.

| Step in bohr | adcc finite difference vs analytic | ORCA finite difference vs analytic | ORCA vs ordered diagnostic |
| ---: | ---: | ---: | ---: |
| 0.0005 | 1.29e−10 | 1.15e−6 | 5.72e−8 |
| 0.0010 | 1.58e−10 | 1.11e−6 | 9.66e−8 |

Repeating the analytic calculation with the restricted solver that
also computes guard roots changed each slope by less than
$2.6\times10^{-11}$ hartree/bohr.

The [ordered product diagnostic](M1_ADC_RI_CONTROL.md#ordered-product-test)
adds $(Q-Q^T)/2$ only to the singles block of an independent
displaced CPU calculation. Across the six displacements its largest
energy discrepancy for this pair is $1.94\times10^{-9}$ hartree.
The closer agreement is evidence about these numerical spectra.
It does not identify ORCA's internal equations. The Electrolites
response and energy kernels use the Hermitian model throughout.

```sh
python -m benchmarks.adc_degenerate_orca --archive --orca-only
python -m benchmarks.adc_degenerate_orca --archive
python -m benchmarks.adc_degenerate_orca --audit-adcc
python -m benchmarks.adc_degenerate_orca --run NEW_DIR --orca /absolute/path/to/orca
```

The first command validates [the archived property records](../benchmarks/data/adc_degenerate_orca7.json)
against the generated input fingerprints, then recomputes the ORCA
finite differences on a CPU. The second adds the A100 analytic
calculation, independent adcc spectra and the ordered diagnostic.
The third counts singlet roots on the CPU and varies the adcc solve
settings. The final command regenerates all seven records from a
local ORCA installation.

#### A higher singlet can be missed

The six-state adcc 0.17.0 calculation at exactly this C₃ᵥ geometry
reported a sixth value of 0.57765499741 hartree. Independent CPU
Schur counts below 0.572, 0.573, 0.577 and 0.578 hartree were
5, 6, 6 and 8. Bisection places root six between 0.57290794384 and
0.57290794391. Using the same adcc matrix with 8, 10 or 12 requested
singlets, or 6 singlets and `n_guesses=24`, gave 0.57290794390.
The original six-state window included one component of a higher
pair instead. Only states 2 and 3 in one-based order enter the
slope comparison. Counts on both sides of this pair are correct.
The output of `--audit-adcc` includes the root lists so this issue
can be checked with different solver versions and initial bases.
