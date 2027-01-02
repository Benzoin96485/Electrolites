# Analytic sTDA and sTD-DFT nuclear gradients

`electrolites.stda_grad` differentiates the [implemented monopole
Hamiltonian](M6_STDA.md), including the optional second-order shifts and
the relaxation of the underlying molecular SCF. The result is local to
an isolated eigenvalue and a fixed configuration selection.

## Example

```python
from pyscf import dft, gto
from electrolites import stda_grad

mol = gto.M(atom='S 0 0 0; H .06 1.01 .89; H -.08 -1.05 .8', basis='def2-svp')
mf = dft.RKS(mol, xc='pbe0')
mf.grids.level = 3
mf.small_rho_cutoff = 0.
mf.run(conv_tol=1.e-12, conv_tol_grad=1.e-8)
r = stda_grad.analyze(mf, state=1, tda=False, ethresh=12., mo_window=28.8)
print(r['excitation'], r['energy'])
print(r['excitation_gradient'], r['gradient'], r['force'])
print(r['root_gap'], r['selection_margins'])
```

* `state` starts at one within the chosen spin sector, in ascending
  energy order. An explicitly requested root may lie above `ethresh`,
  just as when `stda.analyze` is passed `nroots`. Set `tda=True`
  (default) for sTDA or `tda=False` for the full X/Y equations. On
  RHF/RKS, `singlet=False` selects triplets. UHF/UKS use a joint
  spin-conserving alpha/beta space.
* `ethresh`, `ptlimit` and `mo_window` are in eV. `pthresh` is in Eh.
  `ethresh=float('inf')` with no MO window or PT limit gives all
  singles. `pt_shift=False` retains the pair selection and disables
  the energy correction. `hardness` and `parameters` are fixed
  throughout the derivative. See [model inputs and sources](M6_STDA.md#usage).
* `energy` is SCF plus `excitation` in Eh. `ground_gradient`,
  `excitation_gradient` and their sum `gradient` are NumPy arrays in
  Eh/bohr with one Cartesian row per atom. `force` is the negative
  total gradient. `stda_grad.kernel(mf, state, **options)` returns only
  `gradient`. The total includes nuclear repulsion. `gamma_gradient`
  and `grid_gradient` are the explicit distance and grid-motion terms
  already included in the total.
* `density` and `difference` are the relaxed AO density and its change
  from SCF, spin summed or stacked as alpha and beta. These are the
  derivatives of the respective energies with respect to an additive
  one-electron operator in a fixed AO basis. Each difference has zero
  trace against the AO overlap. Both stay on the SCF device.
* For CUDA, converge the SCF with GPU4PySCF, e.g. use `mf = mf.to_gpu()`
  before `mf.run(...)`. The arrays for charges, matrix construction and
  diagonalization, adjoints, Z-vector and derivative contractions use the
  SCF backend. Atom distances, branch diagnostics, index grouping and
  the final nuclear sums involve the host. The ground gradient uses the
  SCF driver's own gradient routine.

## Differentiated terms

Use the [sTDA and sTD-DFT definitions](M6_STDA.md) of Grimme
[2013](https://doi.org/10.1063/1.4811331) and Bannwarth and Grimme
[2014](https://doi.org/10.1016/j.comptc.2014.02.023), also described in
the [author guide](https://www.chemie.uni-bonn.de/grimme/de/software/stda/stda_manual.pdf/@@download/file/stda_manual.pdf).
The derivative below follows directly from the selected matrix and its
normalization in `stda.py`. No gradient data enter the parameters.

For $`X^T X-Y^T Y=1`$, differentiation of the symmetric generalized
eigenproblem gives

$$
d\omega=X^T(dA)X+Y^T(dA)Y+2X^T(dB)Y.
$$

Set $`Y=0`$ in sTDA. Both the forward exchange product and its reversed
virtual indices in B matter. We contract the two terms by reshaping X
and Y into occupied-by-virtual matrices, zero outside the selected pairs.
Only the direct monopole term joins different spins.

For a primary configuration $`p`$ and a weak configuration $`w`$
discarded after screening, let $`D`$ denote the unshifted A diagonal,
$`V=A_{pw}`$ and $`\Delta=D_w-D_p>0`$. The diagonal shift contributes

$$
(X_p^2+Y_p^2)
\left[-2\frac{V}{\Delta}\,dV+
\left(\frac{V}{\Delta}\right)^2(dD_w-dD_p)\right].
$$

Each term is accumulated over tiles of primary and weak pairs. For an
added configuration, its matrix row participates in the eigenproblem
and no discarded-pair shift is assigned to it. The screen itself is a
discrete decision. The calculation uses the original selection, including pairs with zero eigenvector elements.

With $`\gamma=(r^p+c^{-p})^{-1/p}`$ and fixed onsite parameter $`c`$,
the derivative is $`d\gamma=-\gamma^{p+1}r^{p-1}dr`$ for distinct
centers. Onsite terms are constant. In a zero-exchange model
$`\gamma^J=0`$ throughout. Atomic charges come from AO rows of
$`L=RC`$ where $`R=S^{1/2}`$. For the derivative with respect to R,
$`\bar R`$, solve the self-adjoint [Sylvester
equation](https://nhigham.com/2020/09/01/what-is-the-sylvester-equation/)

$$
R P+P R=\operatorname{sym}(\bar R).
$$

The explicit overlap contribution is $`\mathrm{Tr}(P\,dS)`$. Dividing
by sums of positive square roots of overlap eigenvalues avoids singular
differences at repeated eigenvalues.

### Canonical and occupied–virtual rotations

For a spin channel define $`T=C^T\partial\omega/\partial C`$ with the
orbital energies held fixed. The one-electron source D in the full
occupied and virtual blocks starts from $`-XX^T-YY^T`$ and
$`X^TX+Y^TY`$, with the diagonal terms from the shift added. Rotations
of orbitals with the same pair mask leave the unshifted problem
invariant. For inequivalent orbitals in either block use instead

$$
D_{ij}=\frac{T_{ij}-T_{ji}}{2(\epsilon_j-\epsilon_i)}.
$$

The diagonal PT2 denominators and pair weights depend individually on
the canonical orbitals. With nonempty weak and primary sets and an
enabled shift, each orbital that occurs in either set gets its own
rotation class. This conservative rule can reject a symmetry limit even
when a particular matrix element vanishes. All orbitals excluded by a
window still participate in the orbital response.

For $`O,V`$ the occupied and virtual coefficient matrices, occupation
factor $`n=2`$ (restricted) or $`1`$ (per unrestricted spin), and
the SCF response operator $`G`$, solve one static orbital adjoint per
root. The source and relaxed AO difference are

$$
\begin{aligned}
0 &= T_{vo}-T_{ov}^T+(\epsilon_v-\epsilon_o)\odot Z+
          2n V^T G[\Delta P]O,\\
\Delta P &= C D C^T+\operatorname{sym}(V Z O^T).
\end{aligned}
$$

Here $`\operatorname{sym}(M)=(M+M^T)/2`$. In the unrestricted case G
acts on both spin blocks together. The overlap term in the nuclear
gradient is $`-\operatorname{Tr}(W\,dS)`$, with $`P_0=nOO^T`$ per spin,

$$
W=\operatorname{sym}\sum_\sigma
\left[\tfrac12 CTC^T+(C\epsilon C^T)S(P_0+\Delta P)
                 +CC^TG[\Delta P]P_0\right]-P .
$$

The remaining SCF integral and XC derivatives use the shared relaxed
density contractions. The explicit monopole terms have already entered
T, D, P and the distance derivative. The exact TD transition-density
terms in those contractions are therefore zero.

## Smoothness and scope

* `root_gap` checks adjacent roots in the same sector, including the
  root just above the requested one. The first root is also checked
  against zero. `min_gap` defaults to 1e−6 Eh. The diagnostic residuals
  are `root_residual`, `rotation_residual`, `orbital_residual` and
  `scf_residual`. Full response requires positive definite A−B and
  positive squared excitation energies.
* `configurations` uses zero-based spin, occupied MO and virtual MO
  labels. `primary` marks the primary pairs. `pt_shift` reports the
  calculated diagonal shifts as in `stda.matrices`, even when disabled.
  `ncandidates` counts the secondary pool before screening and `nweak`
  its discarded part. `selection_margins` gives distances to the window,
  primary, PT-limit and PT-score cuts, **all converted to Eh**. Missing
  cuts have infinite distance. The default minimum margin is 1e−9 Eh
  (`selection_tol`) and the minimum primary–candidate denominator
  (`denom_tol`) is 1e−7 Eh.
* `gap_tol` defaults to 1e−7 Eh for the occupied–virtual gap and gaps
  between inequivalent canonical orbitals. No averaging over degenerate
  roots or differentiation through a configuration switch is implied.
  At a displaced geometry check root identity and selection again.
  Passing a local margin check cannot establish that a finite step
  stays on one branch.
* Use a tightly converged, complete, real canonical spherical molecular
  SCF with integer occupations. `canonical_tol` defaults to 1e−6 Eh.
  [Scalar ECPs](M6_STDA_ECP.md) include moving potentials.
  No density fitting, spin–orbit ECPs, X2C, dispersion correction, mixed
  quantum/classical charges or periodic reference. HF and semilocal
  XC or its supported hybrid combinations use the existing gradient
  drivers. These require third XC derivatives, no Laplacian dependence
  and no nonlocal correlation. `grid_response=True` moves the atomic
  quadrature by default. False fixes points and weights.
* For a single electron, PySCF 2.13.0's `scf.UHF(mol)` factory selects
  `HF1e`. Its core-Hamiltonian virtuals can fail the canonical Fock check
  (0.638 Eh residual for H₂⁺/6-31G at 1 Å). The explicit conventional
  `scf.uhf.UHF(mol)` solver defines a different virtual spectrum. For
  that reference with all pairs the H₂⁺ total bond derivative agrees
  with a 0.0001 bohr centered difference within 7e−10 Eh/bohr.
* `max_memory` in MB limits the estimated charges and dense matrices
  in the forward solve. Derivative arrays, grids and SCF workspace are
  additional. The static solvent path also checks the surface derivative
  workspace. `block_size` bounds configuration tiles on both axes,
  `grid_block` bounds XC batches. With a conventional SCF, derivatives
  require integral and orbital response work beyond the monopole solve.


## Static solvent polarization

For an additional field from the transition density, see
[optical response and its derivative](M6_STDA_OPTICAL.md). The
following equations describe `solvent='orbitals'`.

The [SCF-only polarization option](M6_STDA.md#solvent-polarized-orbitals)
also applies to gradients. With the same molecule as above,

```python
mf = dft.RKS(mol, xc='pbe0').PCM()
mf.with_solvent.set(method='C-PCM', eps=80.151, lebedev_order=17)
mf.run(conv_tol=1.e-12, conv_tol_grad=1.e-8)
r = stda_grad.analyze(mf, state=3, solvent='orbitals', tda=False,
                      ethresh=12., mo_window=28.8)
print(r['force'], r['surface']['gradient'])
```

Use a converged, unfrozen conventional C-PCM or COSMO reference, or the
Electrolites [point-potential C-PCM](M3_TD_POINT_POTENTIAL.md) driver.
Both SWIG and ISWIG are supported with stored conductor matrices. The
static dielectric, atomic radii and discretization settings stay fixed.
Changing the model requires rebuilding the surface and rerunning SCF.
The cavity moves with the atoms even under `grid_response=False`, which
only freezes the XC quadrature. When comparing finite displacements,
check that no point crosses the numerical exposure cutoff.

Write the surface matrix as $K$, the nuclear and SCF potential as
$V_0$, and the electronic surface potential from the **spin-summed
relaxed difference density** as $V_\Delta$. The [dielectric factors, ORCA 7 Eq.
(2.112)](https://www.faccts.de/docs/orca/7.0/manual/contents/essentials/solvationmodels.html)
are $f=(\epsilon-1)/\epsilon$ for C-PCM and
$f=(\epsilon-1)/(\epsilon+1/2)$ for COSMO. The explicit surface
contribution differentiates

$$
-\tfrac12 f V_0^T K^{-1} V_0 - f V_\Delta^T K^{-1} V_0
$$

at fixed AO densities. The SCF response G in the Z-vector equation
includes the static variation of the potential from the total charge
density. The `solvent['linear_response']=False` metadata concerns the
simplified excitation matrix. It has no optical dielectric or
transition-charge kernel. Neither an excited-state polarization energy
nor a correction to the monopole interaction is added.

The `surface` dictionary separates `potential_gradient` and
`matrix_gradient`, whose sum is its `gradient`. Equivalently the two
terms in the equation give `ground_gradient` and `difference_gradient`
inside `surface`. Its `transition_gradient` is zero. These are explicit
surface derivatives at fixed density, already in the total. The
top-level `ground_gradient` also includes the ordinary SCF integral and
overlap terms. The exposure scheme, point-potential flag, dielectric
factor and workspace estimate are returned as `surface['surface_method']`,
`surface['point_potential']`, `surface['factor']` and
`surface_workspace_mb`.

## Validation

Run `python -m pytest -q tests/test_stda*.py` to include the energy
regressions, CPU checks and optional GPU comparisons.

`tests/test_stda_grad.py` independently forms A and B from literal
double sums over atoms, applies the selection in a separate loop,
diagonalizes the nonsymmetric full response matrix, and reoptimizes
the SCF at displaced geometries. It covers RHF/RKS singlets and
triplets, UHF/UKS, pure and hybrid functionals, both response modes,
added pairs, weak-pair shifts, an energy window and a finite PT limit.
It also checks an isolated distance derivative, a nonlocal one-electron
field against the relaxed density, rigid translation and rotation,
orbital sign and ordering, the closed-shell spin limit and degenerate
LiH orbitals. The tests distinguish an invariant rotation in the full
space from a singular rotation when the shifts are orbital specific.

`python -m benchmarks.stda_grad --directional` checks the energy-only
driver in 72 additional centered differences. Neutral and singly ionized
distorted water use 6-31G, HF, PBE, PBE0 and CAM-B3LYP, full and selected
spaces, a fixed random direction and step 0.0004 bohr. The largest
discrepancies were 4.22e−8 Eh/bohr for the excitation and 4.25e−8
Eh/bohr for the total. The test driver verifies the primary and selected
labels at both displaced points. GPU tests check gradients and densities
on identical inputs and after independent GPU SCF convergence.

### External energy tests

On ORCA 7.0.0, H₂S PBE0/def2-SVP `EnGrad` with `NoRI NoFrozenCore
NoAutoStart VeryTightSCF DefGrid3` converged for the SCF alone. The
printed Cartesian gradient norm was 0.0343962287 Eh/bohr. Both
`%tddft IRoot 1 Mode sTDA` and `Mode sTDDFT` instead stopped at the
input check with `WARNING: sTDA/sTDDFT analytic gradient is not implemented!`.
These probes and the [documented energy
options](https://www.faccts.de/docs/orca/7.0/manual/contents/spectroscopyproperties/tddft.html)
motivate two separate energy comparisons.

`python -m benchmarks.stda_grad_orca` reads
`benchmarks/data/stda_grad_orca7.npz`. Its 35 vacuum and 10 water
single points displace the y coordinate of the final H atom by 0, ±0.002
and ±0.004 bohr. The archive includes inputs, SCF and printed excitation
energies, canonical orbitals exported by `orca_2json`, screening counts,
and the three `EnGrad` outcomes. The script also generates the decks
and extracts those records. All basis sets are def2-SVP, with PBE0
except RHF for SiH₂ and CAM-B3LYP for HOCl. The analytic calculation
uses independent PySCF orbitals, KS grid level 5, and the
[ORCA orbital window](M6_STDA.md#orbital-window).

The printed columns use centered differences of the native ORCA
absorption-table energies. The replay column reevaluates the same
Electrolites Hamiltonian on the external orbitals at each displacement
and extrapolates $`(4D_{0.002}-D_{0.004})/3`$. This second comparison
tests the external orbital response while sharing the model evaluation.
Values are excitation derivatives in Eh/bohr.

| System | Mode and root | Analytic | Printed 0.004 | Printed 0.002 | Replay |
|---|---|---:|---:|---:|---:|
| H₂S | sTDA S1 | 0.03168997 | 0.03171007 | 0.03161360 | 0.03169081 |
| H₂S | sTDA S3 | 0.05260645 | 0.05270312 | 0.05250559 | 0.05260731 |
| H₂S | sTD-DFT S1 | 0.03168997 | 0.03176520 | 0.03151254 | 0.03169081 |
| H₂S | sTD-DFT S3 | 0.05348828 | 0.05359429 | 0.05347026 | 0.05348915 |
| H₂S | sTDA T1 | 0.03168997 | 0.03172385 | 0.03167792 | 0.03169081 |
| H₂S | sTDA T3 | 0.05506955 | 0.05502292 | 0.05494942 | 0.05507042 |
| PH₂ | sTD-DFT UKS 1 | 0.01365733 | 0.01341810 | 0.01292657 | 0.01365736 |
| SiH₂ | sTDA S1 | 0.01022551 | 0.01025306 | 0.01008769 | 0.01022550 |
| HOCl | sTDA S1 | −0.01519109 | −0.01524178 | −0.01514072 | −0.01519123 |

The matching H₂S first-root slopes alone give little information on B.
On the exported orbitals the vacuum sTD-DFT backward amplitude norm is
6.67e−9 for S1 and 0.0275 for S3. The vacuum third-root slopes
distinguish sTDA from the full response. In water the H₂S sTD-DFT
S3 backward amplitude norm is 0.0258.

The largest absolute differences from the native printed slopes were
2.40e−4 and 7.31e−4 Eh/bohr at the two steps. The printed and replayed
energies on the same orbitals differ by up to 5.85e−5 eV. Taking differences
amplifies this discrepancy. Its origin is unresolved and exceeds the
last printed decimal place. With replay and extrapolation the maximum
difference was 8.75e−7 Eh/bohr for the excitation or 2.14e−6 Eh/bohr for
the total after adding the derivative of the ORCA SCF energy.

**Selection counterexample.** With PH₂ `EThresh 13 PThresh 1e-5 PTLimit
18`, ORCA retains 13 beta configurations at both negative displacements
and 14 at the center and positive displacements. All five retain 14
alpha configurations. The replay reproduces these counts. The benchmark
excludes this crossing from derivative comparisons. The PH₂ line above
uses the separately archived `PThresh 1e-3` without a PT limit, keeping
nine configurations per spin at all five geometries. For every system
the benchmark checks the primary, PT-candidate and final counts by
spin against ORCA and the actual configuration labels across the
displacements in the replay.

### Static water controls

Ten additional ORCA calculations use PBE0/def2-SVP, water at
ε = 80.151, 110 Lebedev points per atom before screening and the same
two displacements. H₂S uses `CPCM(Water)` and PH₂ uses
`CPCMC(Water)` with `PThresh 1e-3` and no explicit PT limit.
The [existing matched-cavity procedure](M6_STDA.md#orca-700-solvent-controls)
reuses the radii from the ORCA cavity file, point electron–surface
potentials and ISWIG. For PH₂, using C-PCM at
$(2\epsilon+1)/3$ reproduces the COSMO factor at the specified
dielectric. All five geometries retain 226 exposed points and 10 pairs
for H₂S, and 236 points and nine pairs per spin for PH₂.

| System | Mode and root | Analytic | Printed 0.004 | Printed 0.002 | Replay |
|---|---|---:|---:|---:|---:|
| H₂S | sTD-DFT S1 | 0.01013244 | 0.01019334 | 0.01007850 | 0.01013297 |
| H₂S | sTD-DFT S3 | 0.04067263 | 0.04069069 | 0.04068150 | 0.04067310 |
| PH₂ | sTDA UKS 1 | 0.01473045 | 0.01476863 | 0.01474567 | 0.01473036 |

These are excitation derivatives in Eh/bohr. Maximum absolute errors
against the printed slopes were 6.10e−5 and 5.40e−5 Eh/bohr. Against
the extrapolated replay the maximum was 5.36e−7 Eh/bohr, or 9.73e−7
Eh/bohr for the total including the derivative of the ORCA SCF energy.

`tests/test_stda_grad_solvent.py` also reoptimizes molecular SCF
solutions independently of ORCA. A separate check rebuilds the SWIG
surface on each displacement at fixed AO density. The symmetric
difference of the two quadratic surface energies at $P_0 \pm \Delta P$
isolates the relaxed cross term. This tests both signs and the
normalization of the explicit surface derivatives.

In separate GPU convergence probes for UHF H₂O⁺/6-31G, requesting
1e−13 Eh energy and 8e−9 orbital gradient convergence stalled with
solvation. The C-PCM and COSMO solutions converged at 1e−12 Eh and
5e−8. For point potentials the GPU SCF also needed a CPU density as
an initial guess in that probe. The largest subsequent GPU–CPU total
gradient difference across these three was 4.09e−8 Eh/bohr. Each
converged-reference Fock residual was below 4.2e−8 Eh. The gradient
driver rejects unconverged references and never restarts SCF itself.

### Synchronized execution times

`python -m benchmarks.stda_grad` times the full gradient call, including
the separate SCF gradient, after a common SCF solution. The SCF solve
and transfer of the reference are outside the timers. PBE0/def2-SVP,
grid level 1, full X/Y, one host thread per process, shared compute node,
one NVIDIA A100-SXM4-40GB, PySCF 2.13.0 and GPU4PySCF 1.8.1. Each
median uses two synchronized calls after one initial call per case.

| System | AOs | Selected | CPU median (s) | GPU first (s) | GPU median (s) | Max gradient difference (Eh/bohr) |
|---|---:|---:|---:|---:|---:|---:|
| H₂S | 28 | 11 | 0.557 | 23.77 | 10.08 | 7.93e−13 |
| PH₂ | 28 | 18 | 0.733 | 19.20 | 13.37 | 4.19e−12 |
| Pyridine, selected | 109 | 186 | 32.79 | 16.10 | 15.61 | 1.97e−11 |
| Pyridine, all pairs | 109 | 1848 | 34.58 | 15.58 | 15.40 | 1.97e−11 |

The smaller systems ran faster on the CPU. A separate profiled repeat
of the H₂S GPU call spent 8.61 of 10.40 seconds in orbital relaxation,
including 23 conventional Coulomb/exchange builds taking 8.37 seconds.
All four cases use the conventional SCF response. Reducing the selected
matrix leaves that part of the problem intact.
