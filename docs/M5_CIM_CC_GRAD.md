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
