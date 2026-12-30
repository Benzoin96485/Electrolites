# Analytic derivatives of weighted CIM coupled-cluster energies

The [CIM energy](M5_CIM.md) assigns a cluster's CCSD correlation to
central occupied orbitals and optionally to distant environmental pairs.
The new adjoint differentiates that assigned energy. A cluster with a
small central subset generally has a different right-hand side in its
Lambda equation from the isolated cluster.

```python
from pyscf import gto, scf
from electrolites.cim import CIM

mol = gto.M(atom='O 0 0 0; H 0 .76 .6; H 0 -.81 .57; He .6 2.49 .1',
            basis='6-31g', verbose=0)
mf = scf.RHF(mol).run(conv_tol=1e-13, conv_tol_grad=1e-10)
cc = CIM(mf, 'ccsd', doi_threshold=.013, virtual_threshold=.03,
         auxbasis='cc-pvdz-ri', distant='dipole')
r = cc.response()
print(r.result.e_tot, r.gradient())       # Eh and Eh/bohr, including HF
print(r.make_rdm1(), r.dip_moment())      # relaxed AO density and Debye
print(r.diagnostics['cc_clusters'])
```

`cc.nuc_grad_method().kernel(atmlst=[3, 1])` evaluates a fresh response
and returns the specified rows. Keep `r` to reuse the adjoint. The options
`with_mf=False` for the density and `unit='AU'`, `origin=...` (bohr) for the
dipole follow [the MP2 interface](M5_CIM_GRAD.md). The density contracts
with real symmetric one-electron perturbations. Nuclear gradients
require a field-free Hamiltonian.

## Cluster objective and transpose

Use a stationary real, molecular HF solution in vacuum. Discrete selections
and all conditions on the SCF, frozen core, Boys localization, PAO metric
and occupied labels follow [the orbital response](M5_CIM_GRAD.md#what-moves-and-what-stays-fixed).
In particular the derivative is local to fixed domain memberships,
retained columns, AO and auxiliary atom masks and integral pivots.
It need not be continuous when any of these change. Separate occupied
and virtual Fock blocks are allowed to vary fully inside each local
frame. The occupied–virtual Fock block is identically zero on the HF
solution manifold. The block rotations to the quasi-canonical basis are
held fixed at the evaluation point. Orbital changes inside either active
block are then included through the full Fock response and the projected
integrals, including at an internal degeneracy. A vanishing
occupied–virtual gap or a degenerate frozen boundary is outside this
model.

Let `w` contain a row of ones for each central LMO. For an environmental
pair $i,j$, add the central multiplicity divided by the pair's total
multiplicity at both $(i,j)$ and $(j,i)$. This differentiates the mean
[of Ni et al., Eqs. (4)–(5)](https://arxiv.org/pdf/2008.02057#page=8)
including merged domains. With `distant='dipole'` omit those entries
and add the [orbital dipole tail](M5_CIM_GRAD.md) once over the molecule.
For occupied transformation $U$, define the self-adjoint map on each
virtual slice by

$$
 {\cal A}_w(G)=U^\mathsf{T}[w\odot(UGU^\mathsf{T})]U.
$$

In RHF put $K_{ij}^{ab}=(ia|jb)$, $G_{ij}^{ab}=2K_{ij}^{ab}-K_{ji}^{ab}$
and $\tau_{ij}^{ab}=t_{ij}^{ab}+t_i^a t_j^b$.
The cluster objective $E_c=\langle \tau,{\cal A}_w(G)\rangle$ excludes
the diagnostic MP2 correlation in `result.parts`. Write $R(t,p)=0$
for all cluster CCSD equations in the fixed frame, with $p$ the orbital,
Fock and integral inputs. The [implementation](../electrolites/_cim_cc_grad.py)
evaluates

$$
 R_t^\mathsf{T}\lambda=-\partial_t E_c,\qquad
 \bar p=\partial_p E_c+R_p^\mathsf{T}\lambda .
$$

The residual reuses the ordinary [CCSD doubles contractions](../electrolites/cc_family.py)
with the [unit pCCSD coefficients](../electrolites/pccsd.py). The
$T_1$ similarity transform acts on the full Fock blocks and integral
factors. Both orientations of the dressed factors enter the
four-virtual ladder and its reverse sweep. The singles residual factors
through $Y_{iaP}=\sum_{me}t_{im}^{ae} B_{meP}$ including the other
spin. The transpose is projected onto the allowed pair symmetry, so
the full-array inner product can be used in the Krylov solve. The
solver checks the largest original CC residual against $10^{-8}$
and the unpreconditioned adjoint residual against $10^{-9}$.
`r.result` is freshly evaluated with cluster `conv_tol` and
`conv_tol_normt` capped at $10^{-12}$ and $10^{-10}$, respectively.
The energy driver's settings and `max_cycle` are preserved. The
response independently rebuilds the weighted energy from its orbital
and integral inputs and checks it against `r.result.e_corr`.

## Integral derivatives and resources

For RI let $X$ be the raw three-center integrals in the cluster orbitals
and $M=LL^\mathsf{T}$ the selected Coulomb metric. All terms involving
$B=XL^{-\mathsf{T}}$ depend on products $BB^\mathsf{T}$ with a common
auxiliary basis. Consequently the required sources are

$$
 \bar X=\bar B L^{-1},\qquad
 \bar M=-\tfrac12\operatorname{sym}[(B L^{-1})^\mathsf{T}\bar X].
$$

Sum over spin blocks. For `integrals='exact'` the energy uses pivoted
Cholesky with diagonal tolerance $10^{-11}$. With $A$ the AO pair
Coulomb matrix and $P$ the retained pivots, use the same formulas for
$X=C_{\rm pair}^\mathsf{T}A_{:,P}$ and $M=A_{P,P}$. The bars scatter
only to pivot rows and columns. This differentiates the rank-truncated
integrals, including the pivot metric. Both models include the orbital
terms from the pair transformation and all primitive integral centers.

PySCF references drive NumPy, and GPU4PySCF references drive CuPy,
including CC residuals, the matrix-free transpose solve and MO integral
bars. The GPU solver keeps the Arnoldi basis on device and solves the
small Hessenberg problem on the host. Primitive AO derivatives, orbital
response and Boys adjoints use the host. The response processes one
cluster at a time. A four-virtual block up to 64 MiB can be cached per
spin pair. Larger ones are rebuilt in slabs, down to one output
virtual. Memory also includes full cluster doubles and their reverse
graph, all selected MO pair products, and molecular RI or exact
integral accumulators. These are dense canonical cluster derivatives.
Inner DLPNO and projected PNO solvers remain outside this API.

## RHF checks

```sh
python -m pytest -q tests/test_cim_cc_grad.py
python -m benchmarks.cim_cc_grad --gpu --json /scratch/cim_cc_grad.json
```

The [benchmark](../benchmarks/cim_cc_grad.py) compares the analytical
result to **independently reconverged** ordinary host energies. A
standalone PySCF CCSD on H₂O–He/6-31G (one frozen core, complete domain,
exact integrals) differs by $2.84\times10^{-14}$ Eh. Our directional
derivative is −0.0030788987094 Eh/bohr. Three PySCF energy differences
at steps .0004, .0002 and .0001 bohr give −0.0030789011696,
−0.0030788997307 and −0.0030788996241. The maximum difference from
PySCF's analytic gradient is $7.87\times10^{-8}$ Eh/bohr. The external
CC solver uses unaccelerated iterations to converge the tight amplitude
thresholds on this control.

The five split-domain checks use the [MP2 displacement and label
matching protocol](M5_CIM_GRAD.md#independent-checks). All 60 displaced
graphs retained the matched domains and pivots. The RI chain has
`virtual_threshold=.075` and `ao_cut=.42`, removing whole atoms from
some AO contractions. Other cases use `virtual_threshold=.03`.
The table gives maximum absolute differences over both step sizes.

| Model | Geometry, Eh/bohr | Off-diagonal AO | Dipole, au | GPU–host gradient, Eh/bohr |
|---|---:|---:|---:|---:|
| He₄/cc-pVDZ, 1.95 Å average, RI | 1.31e−10 | 3.25e−9 | 1.06e−9 | 5.70e−14 |
| Same, exact | 1.10e−10 | 2.63e−10 | 8.75e−10 | 6.56e−14 |
| H₂O–He/6-31G, DOI .013, dipole, RI | 2.84e−9 | 6.96e−9 | 3.18e−8 | 3.30e−15 |
| Same, exact | 2.83e−9 | 7.91e−9 | 3.19e−8 | 3.28e−15 |
| DF-HF H₂O–He/6-31G, 1.95 Å dipole, RI | 2.43e−9 | 9.17e−9 | 1.90e−8 | 3.78e−14 |

The [full results](../benchmarks/data/cim_cc_grad.json) record both
step sizes, gradients, selection checks and primal and adjoint residuals.
The largest A100 versus host AO density difference on the same determinant
was $5.20\times10^{-13}$. The largest translation residual was
$2.07\times10^{-14}$ Eh/bohr. Additional tests check the two ladder paths
against direct multilinear contractions and compare both merged and split
evaluations of a distant pair with multiplicity three.

## UHF and unequal spin spaces

```python
from pyscf import gto, scf
from electrolites.ucim import UCIM

mol = gto.M(atom='N 0 0 0; H .03 .81 .63; H 0 -.79 .65; He .2 2.6 .3',
            spin=1, basis='6-31g', verbose=0)
mf = scf.UHF(mol).run(conv_tol=1e-13, conv_tol_grad=1e-10)
cc = UCIM(mf, 'uccsd', distance=1.95, virtual_threshold=.03,
          auxbasis='cc-pvdz-ri', distant='dipole', dipole_min_distance=.55)
r = cc.response()
alpha, beta = r.make_rdm1()
print(r.gradient(), r.dip_moment(unit='AU'))
```

[UCIM](M5_UCIM.md) has separate alpha and beta LMOs, frozen counts and
virtual spaces. Each spin block uses its own left and right occupied
rotations in $\mathcal A$. Like spins use
$G=(1-P_{ab})K$, $\tau=T_2+(1-P_{ab})T_1 T_1$ and
$w_{\sigma\sigma}/4$. Unlike spins use
$G=K$, $\tau=T_2+T_1^\alpha T_1^\beta$ and
$(w_{\alpha\beta}+w_{\beta\alpha}^\mathsf{T})/2$. The Lambda source
is antisymmetrized separately in the occupied and virtual indices of
each like-spin block. All blocks couple through the full UCCSD
residual and one coupled UHF adjoint. A cluster with no allowed doubles
has zero correlation and zero associated response. HF and the outer
tail are still included. The calculation uses separate UHF spin
orbitals throughout. No quasi-restricted or ORCA-specific domain
parameters are assumed.

```sh
python -m benchmarks.cim_cc_grad --unrestricted --gpu --json /scratch/ucim_cc_grad.json
```

The [UHF results](../benchmarks/data/ucim_cc_grad.json) include 96
displaced points on the [six UMP2 systems and settings](M5_CIM_GRAD.md#independent-uhf-results).
All matched selections were unchanged. The spin field couples with
opposite signs to alpha and beta. The fitted chain freezes one alpha
and zero beta orbitals. The last case contains only alpha electrons.

| 6-31G model | Geometry, Eh/bohr | Off-diagonal AO | Dipole, au | Spin field, au | GPU–host gradient, Eh/bohr |
|---|---:|---:|---:|---:|---:|
| He–H–He–He, RI, average | 8.70e−11 | 5.37e−10 | 1.78e−9 | 5.90e−10 | 1.14e−13 |
| Same, exact | 8.40e−11 | 5.28e−10 | 1.60e−9 | 5.69e−10 | 1.83e−13 |
| NH₂–He, RI, dipole | 1.58e−9 | 6.15e−9 | 1.13e−9 | 1.92e−9 | 2.17e−14 |
| Same, exact | 1.46e−9 | 6.39e−9 | 2.73e−9 | 1.77e−9 | 2.17e−14 |
| DF-HF chain, RI, average | 3.25e−9 | 1.60e−9 | 4.06e−8 | 1.88e−8 | 8.21e−15 |
| H₃ quartet, exact, dipole | 9.80e−12 | 4.20e−11 | 3.76e−11 | 7.44e−12 | 4.01e−15 |

The largest A100 versus host density difference was
$7.10\times10^{-12}$. The largest translation residual was
$9.09\times10^{-15}$ Eh/bohr. For a single complete domain on NH₂–He,
the exact, frozen-core UCCSD total differs from PySCF by
$5.04\times10^{-13}$ Eh. The directional derivative 0.0067651726780
Eh/bohr compares with 0.0067651708680, 0.0067651721203 and
0.0067651728486 from independently reconverged PySCF energies at steps
.0004, .0002 and .0001 bohr.

## Independent CCSD response solve

```sh
python -m benchmarks.cim_cc_grad --cphf --json /scratch/cim_cc_cphf.json
```

The two complete-domain examples above show a larger difference from
the PySCF 2.13.0 analytic gradients than from PySCF energy differences.
As in [the UMP2 check](M5_CIM_GRAD.md#full-domain-ump2-response-tolerance),
the [diagnostic](../benchmarks/data/cim_cc_cphf.json) changes only
the external (U)CPHF linear solver. It reuses converged CCSD and Lambda
amplitudes. The residual is $\|x+A(x)-b\|_\infty$ of the scaled equation
in `lib.krylov` called from `pyscf.grad.ccsd._response_dm1` or
`pyscf.grad.uccsd._response_dm1`. The last row assembles the same
matrix by applying the operator to unit vectors. Gradient differences
are maxima in Eh/bohr.

| Solve | RHF residual | RHF gradient | UHF residual | UHF gradient |
|---|---:|---:|---:|---:|
| PySCF default | 2.63e−7 | 7.86e−8 | 1.59e−6 | 1.24e−6 |
| `lindep=1e-17`, `tol=1e-12` | 1.13e−8 | 2.20e−9 | 1.14e−7 | 5.31e−8 |
| `lindep=1e-22`, `tol=1e-12` | 4.56e−11 | 8.14e−12 | 1.49e−9 | 3.85e−10 |
| Direct solve | 1.56e−17 | 8.91e−13 | 1.59e−17 | 1.34e−12 |

These controls identify the orbital response stopping criterion in
these examples. The production derivative does not change PySCF or
use the diagnostic dense solve.

## Central triples

Use `'ccsd(t)'` in the RHF example or `'uccsd(t)'` in the UHF example.
These are perturbative triples on the canonical cluster amplitudes.
The [central partition](M5_UCIM.md#cluster-uccsd-and-perturbative-triples)
is an Electrolites extension of the conventional
[Watts, Gauss and Bartlett expression](https://doi.org/10.1063/1.464480).
There is no extra environmental triple estimate. The distant CCSD
average or dipole correction keeps its CCSD definition. This interface
does not include projected PNO or DLPNO triples.

Use the connected and disconnected numerator tensors $W$ and $V$ of the
[energy expression](M5_UCIM.md#cluster-uccsd-and-perturbative-triples)
in a common spin-orbital notation for RHF and UHF. Let the projector
$P=U^\mathsf T\operatorname{diag}(\text{central})U$ act on the **first**
occupied slot, separately for each spin. In the fixed working frame
write $D=F_i+F_j+F_k-F_a-F_b-F_c$, with each operator acting only on
the indicated index. At the evaluation point $D$ is diagonal. Then

$$
 D A=W,\quad Z=W+V,\quad
 E_{(T)}=\tfrac1{36}\langle A,P Z\rangle.
$$

The [reverse calculation](../electrolites/_cim_cc_triples.py) uses

$$
 D\Lambda_T=P Z/36,\quad
 \mathrm dE_{(T)}=
 \langle\Lambda_T+P A/36,\mathrm dW\rangle
 +\langle P A/36,\mathrm dV\rangle
 -\langle\Lambda_T,(\mathrm dD)A\rangle.
$$

$P$ is constant in this description because the frame moves with
the localized orbitals. Those orbitals contribute their usual
localization and HF response. In general $P$ and $D$ do not commute.
Even when $A$ vanishes at repeated holes, the corresponding entries
of $\Lambda_T$ can contribute to off-diagonal Fock derivatives.
For $M_i=\operatorname{mat}_i(\Lambda_T)\operatorname{mat}_i(A)^\mathsf T$
with all other indices flattened into columns, the occupied source is
$-\operatorname{sym}(M_i+2M_j)$ and the virtual source is
$3\operatorname{sym}(M_a)$. Only $j,k$ are equivalent after projection.
The $W,V$ sources feed the same CCSD transpose solve used above,
including the singles and doubles amplitudes and all three integral
sectors. This avoids divisions by **internal** orbital splittings.
The code excludes spin-forbidden denominators before division.

The response streams one fixed $k$ at a time. The largest numerator
and denominator blocks scale as $O(n_o^2 n_v^3)$ in combined spin
dimensions. Additional storage includes the spin-expanded
$ooov$, $oovv$, $ovvv$ blocks and their adjoints. A memory estimate is
checked before this expansion. When less than three spin-conserving
excitations are possible the triples contribution is exactly zero.
`r.diagnostics['cc_clusters']` reports each cluster's central
`triples` scalar. Both the individual and summed values must agree
with the energy calculation within $2\times10^{-9}$ Eh. The summed
difference is `r.diagnostics['triples_error']`.

## Triples checks

```sh
python -m pytest -q tests/test_cim_triples_grad.py
python -m benchmarks.cim_cc_grad --gpu --triples --json /scratch/cim_triples_grad.json
python -m benchmarks.cim_cc_grad --gpu --triples --unrestricted --json /scratch/ucim_triples_grad.json
python -m benchmarks.cim_cc_grad --native --json /scratch/cim_cc_native.json
```

The independent complete-domain controls use exact integrals, one
frozen core and separately converged PySCF CCSD plus `ccsd_t()` at
each geometry. Total energy differences are below $5.1\times10^{-13}$
Eh and isolated triples differences below $3.4\times10^{-15}$ Eh.
The following directional derivatives are in Eh/bohr.

| Model | Analytic | .0004 bohr | .0002 bohr | .0001 bohr |
|---|---:|---:|---:|---:|
| H₂O–He, RHF | −.0025549778880 | −.0025549802807 | −.0025549788063 | −.0025549786642 |
| NH₂–He, UHF | .0071966083376 | .0071966065462 | .0071966077897 | .0071966085002 |

Across the [five RHF](../benchmarks/data/cim_triples_grad.json) and
[six UHF](../benchmarks/data/ucim_triples_grad.json) split geometries
above, all 156 nonzero displacements retained matched selections.
To resolve the small triples increment, the benchmark compares the
difference of the two analytic responses, CCSD(T) minus CCSD, to a
difference quotient of `result.parts['t']` alone. Each table entry
is the maximum absolute discrepancy over both step sizes.

| Quantity | Geometry, Eh/bohr | Off-diagonal AO | Electric field, au | Spin field, au |
|---|---:|---:|---:|---:|
| RHF total | 2.86e−9 | 9.41e−9 | 3.39e−8 | — |
| RHF (T) | 1.01e−11 | 3.75e−10 | 2.11e−9 | — |
| UHF total | 3.26e−9 | 6.50e−9 | 4.08e−8 | 1.92e−8 |
| UHF (T) | 1.29e−11 | 7.55e−11 | 1.54e−10 | 4.33e−10 |

With the RI He₄ chain's AO cutoff, the central (T) directional
derivative was $-8.396\times10^{-6}$ Eh/bohr, within $2.05\times10^{-12}$
of the displaced energies. For the alpha-only H₃ quartet, the
correction was $-3.51\times10^{-11}$ Eh and its slope
$-2.72\times10^{-11}$ Eh/bohr, within $2.61\times10^{-17}$ of the
differences. The maximum total translation residual was
$2.07\times10^{-14}$ Eh/bohr. On the same determinants A100 and host
gradients agreed within $1.88\times10^{-13}$ Eh/bohr and AO densities
within $5.44\times10^{-12}$. Separate tests rediagonalize exactly
degenerate occupied and virtual blocks under off-diagonal perturbations,
including a zero spin-forbidden gap. They also check the closed-shell
limit and the frozen-core (T) density against PySCF energy differences
in electric and opposite-spin fields.

The [eight independent GPU4PySCF SCFs](../benchmarks/data/cim_cc_native.json)
cover both CCSD and CCSD(T), RI and exact, on H₂O–He and NH₂–He with a
1.95 Å cutoff and dipole tail. The maximum GPU occupied–virtual Fock
residual was $3.55\times10^{-8}$ Eh. Relative to independently
converged PySCF determinants the total energies, gradients and relaxed
densities differed by at most $5.48\times10^{-11}$ Eh,
$4.67\times10^{-8}$ Eh/bohr and $1.54\times10^{-7}$, respectively.
These figures include reference differences as well as backend errors.

The [ORCA 7.0.0 He₂ control](M5_CIM_CC_GRAD_ORCA.md) compares analytic
and built-in numerical gradients with independently displaced ORCA
single points. Check that each route actually uses the requested
subsystems before comparing derivatives.
