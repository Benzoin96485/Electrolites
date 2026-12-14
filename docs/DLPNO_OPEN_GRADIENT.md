# Analytic gradients of high-spin DLPNO-MP2 and DLPNO-CCSD(T)

This is a small-system, dense CPU implementation for the spin-orbital
energy equations in [ref_uhf.py](../electrolites/dlpno/ref_uhf.py) and
[ref_uhf2.py](../electrolites/dlpno/ref_uhf2.py). It accepts a GPU energy
parent. The gradient replays the host equations and performs all adjoint
solves and nuclear contractions on the CPU. It returns the derivative of
the total energy in Hartree/bohr. Forces have the opposite sign.

## Getting started

The CPU reference needs NumPy, SciPy and PySCF. From the repository root,
run the following example with one BLAS thread for a small problem.

```python
from pyscf import gto, scf
from electrolites.dlpno.reference_cpu import CPUUDLPNO

mol = gto.M(atom="C 0 0 0; H .14 .97 .36; H -.09 -.85 .63",
            charge=1, spin=1, basis="sto-3g", verbose=0)
mf = scf.UHF(mol).run(conv_tol=1e-13, conv_tol_grad=1e-10, max_cycle=150)
settings = dict(pno="normal", triples="t1", frozen_core=True,
                E_CONVERGENCE=1e-11, R_CONVERGENCE=1e-10,
                T_CUT_ITER=0., MAXITER=150, LOCAL_CONVERGENCE=1e-12)
cc = CPUUDLPNO(mf, reference="qro", **settings)
energy = cc.kernel()
grad = cc.nuc_grad_method()
g = grad.kernel()
print(energy, g, grad.diagnostics)
```

For ROHF, use `scf.ROHF(mol)` and `reference="rohf"` together. For the
existing GPU driver the reference is selected from the mean field.
The UHF stability check or follow step belongs to the energy driver.
Verify that the same electronic state is followed along a geometry path.

```python
from electrolites.dlpno_ccsd_t import DLPNO_CCSD_T
from electrolites.dlpno_mp2 import DLPNO_MP2

cc = DLPNO_CCSD_T(mf, **settings)
cc.kernel()
g = cc.nuc_grad_method().kernel()
g_ccsd = cc.nuc_grad_method(level="ccsd").kernel(atmlst=[1, 0])
g_mp2 = cc.nuc_grad_method(level="mp2").kernel()

mp2 = DLPNO_MP2(mf, singles=True, **settings)
g_with_singles = mp2.nuc_grad_method().kernel()
```

| Requested level | Energy differentiated |
| --- | --- |
| `auto` | Parent total, including the parent's triples or standalone MP2 singles setting |
| `mp2` on a CC parent | Reference plus corrected doubles-only LMP2 |
| `ccsd` | Reference plus corrected CCSD |
| `t0` | Corrected CCSD plus the initial screened (T0) correction |
| `t1` or `t` | Corrected CCSD plus the iterative (T) correction |

The energy parent must have computed the requested level. Standalone
`DLPNO_MP2` supports `level="mp2"`. Its default includes singles. The
low-level CPU driver stops at doubles-only MP2 with `cc.stop_after = "mp2"`
set before `cc.kernel()`. The open-shell method accepts `method="auto"` or
`"adjoint"` with `backend="numpy"`. Atom indices are zero-based and the
returned rows follow the requested order.

## What is differentiated

[Open-shell DLPNO-CCSD](https://pubs.aip.org/aip/jcp/article/146/16/164105/195109/A-new-near-linear-scaling-efficient-and-accurate),
[high-spin Lagrangian densities](https://pubmed.ncbi.nlm.nih.gov/30037259/)
and [open-shell triples](https://pubmed.ncbi.nlm.nih.gov/31941297/) provide
background on the electronic structure model. The orbital and subspace
response follows the Lagrangian strategy of
[Pinski and Neese](https://doi.org/10.1063/1.5086544). The equations below
differentiate Electrolites' own spin-summed MP2 pair densities, placement of
the local projections, screening corrections and iterative triples.

### Stationarity and order of the reverse sweep

Let $p$ collect primitive AO data, $x_j$ the unknowns of stage $j$ and
$R_j(x_j,x_{<j},p)=0$ the converged equations. Introduce

$$
\mathcal L=E+\sum_j\lambda_j^T R_j,\qquad
R_{j,x_j}^T\lambda_j =
-\left(E_{x_j}+\sum_{k>j}R_{k,x_j}^T\lambda_k\right).
$$

For a displacement $X$, $dE/dX=\mathcal L_p^T p^X+E^X_{\rm explicit}$.
The implementation records the residual at the solution and applies
its transpose Jacobian through [reverse.py](../electrolites/dlpno/reverse.py).
The initial guess, DIIS, SCF cycles and early stopping decisions are
outside the differentiated equations. Each active implicit stage needs
one adjoint solve per scalar energy, independent of the number of atoms
requested. The preconditioned GMRES solves run in reverse dependency
order through iterative triples, CCSD, LMP2 and SCF, with the intervening
subspace and localization response included.

### Reference determinant and occupied orbitals

Write $d,s,v$ for the doubly occupied, singly occupied and empty spatial
blocks. The tangent of an orthonormal frame is

$$
\delta C=-\tfrac12 C(C^T\delta S C)+C\kappa,\qquad \kappa^T=-\kappa.
$$

For ROHF the independent stationary blocks are
$F^\beta_{sd}$, $(F^\alpha+F^\beta)_{vd}$ and $F^\alpha_{vs}$. A
DOMO–SOMO rotation changes only the beta occupied projector, while
a SOMO–virtual rotation changes only the alpha projector. Differentiating
these conditions includes the coupled spin Coulomb and exchange response.

For UHF, first solve the response of the two independent occupied–virtual
blocks $F^\sigma_{vo}=0$. Form quasi-restricted orbitals (QROs) from
the invariant subspaces of the spin-summed UHF density. In the transported
frame $A=C^T S(D^\alpha_{\rm UHF}+D^\beta_{\rm UHF})S C$, rotations between
blocks $r,c$ obey

$$
A_{rr}K_{rc}-K_{rc}A_{cc}=-\delta A_{rc}.
$$

Only gaps across occupation blocks enter. Degeneracy inside a block is
allowed. The frozen–active split in the doubly occupied block uses the same
equation with the spin-averaged Fock matrix, evaluated on the original UHF
densities for QROs. The subsequent determinant uses the common spatial
frame for both spins. Its energy can differ from the UHF energy. Its
derivative contains the generally nonzero orbital term

$$
\delta E_{\rm ref} = \delta E_{\rm nuc}
 + \tfrac12\sum_\sigma D^\sigma :
  \left(\delta h+\delta F^\sigma\big|_{D}\right)
 + \sum_\sigma F^\sigma:\delta D^\sigma .
$$

The fixed-density derivative of the original UHF Fock operator and
that of the QRO determinant are separate inputs. The implementation uses
PySCF's UHF Coulomb/exchange action and fixed-density Fock derivatives
for exact and density-fitted SCF, including motion of the fitting centers.

Boys stationarity is imposed independently in the active DOMO and SOMO
blocks. With $r^a_{ij}$ a dipole matrix in localized orbitals, the
condition is proportional to
$\sum_a(r^a_{ii}-r^a_{jj})r^a_{ij}=0$. A transpose localization Hessian
solve propagates the source into both the orbital frame and AO dipoles.
An unresolved source in a continuous null space raises an error.
See [open_orbitals.py](../electrolites/dlpno/open_orbitals.py).

### Pair spaces, MP2 and CCSD

The normalized projected AO basis is constructed from
$P_0=I-C^\alpha_{\rm occ}(C^\alpha_{\rm occ})^TS$. The retained spatial
PNOs are recanonicalized with each spin Fock matrix. The beta virtual
basis also contains the SOMOs. Its off-diagonal PAO–SOMO Fock blocks
and SOMO contributions to the pair overlaps and RI integrals all vary
with geometry. The reverse sweep includes PAO normalization, the retained
pivot columns, both generations of PNOs, the SOMO singles spaces, TNOs,
RI three-center tensors and the two-center fitting metric.

For each unordered occupied spin pair $I<J$, use independent allowed
entries $A<B$ of an antisymmetric virtual matrix and reconstruct the
permuted blocks by sign. With $S_{pq}$ the spin-resolved overlap and
$p=IJ$, the LMP2 equations in that representation are

$$
R_{IJ}=G_{IJ}+D_{IJ}\odot T_{IJ}
-\sum_K f_{KJ} S_{p,IK}T_{IK}S_{p,IK}^T
-\sum_K f_{KI} S_{p,KJ}T_{KJ}S_{p,KJ}^T ,
$$

where $D^{AB}_{IJ}=\epsilon_A+\epsilon_B-f_{II}-f_{JJ}$ and the sums
follow the energy driver's allowed pairs and Fock cutoff. The standalone
singles term can be evaluated without differentiating individual
semicanonical eigenvectors. For each spin solve
$A X-X B=V$ with $A=F_{oo}$ (active), $B=F_{vv}$ and $V=F_{ov}$.
The stationary expression
$2\langle V,X\rangle-\langle X,A X-X B\rangle$
gives both the singles energy and its explicit derivatives at fixed $X$.

In CCSD the unknowns are singles and strong-pair doubles. Weak-pair
doubles retain the derivative of the projected LMP2 solution. The
dressed integrals and spin residuals reuse the projection convention of
`RefUDLPNO2`. A CC source can flow through PNO generation, the weak
amplitudes and the energy lost at the PNO cuts to the LMP2 adjoint.
The distant dipole energy and the crude semicanonical energies of
eliminated pairs also receive their own derivatives.

### Triples and the final contraction

For each retained spin triple the diagonal solution is $T_3^0=W/D$,
with $D=\sum_i f_{ii}-\sum_a\epsilon_a$ and energy
$\langle T_3^0,W+V\rangle/6$. The iterative residual is

$$
R_3=W-D\odot T_3-\sum_{L,i} f_{Li}\,
 \operatorname{sgn}(\pi)\, S^{\otimes 3} T_{\pi(IJK\,;\,i\to L)} .
$$

The sum replaces one occupied index at a time, sorts the resulting
triple and projects all three virtual indices. The implemented correction is

$$
E_{(T)}=E_{\rm screened}+E_{\rm retained}^{(T0)}
       +E_{\rm scaled}^{\rm iter}-E_{\rm scaled}^{(T0)} .
$$

Both evaluations on the reclassified TNO spaces enter with opposite
signs. The prescreened energy of discarded triples remains differentiable.
The final contractions use relaxed derivatives with respect to overlap,
dipoles, both spin Fock matrices, RI tensors and the metric. See
[open_adjoint.py](../electrolites/dlpno/open_adjoint.py) and
[open_gradient.py](../electrolites/dlpno/open_gradient.py).

## Numerical checks

Energy baselines used the original `9fb8481` host equations with CPU
DOI and dipole evaluation and stationary Boys blocks. For each displaced
geometry the SCF, localization, domains, PNOs, amplitudes and triples
were rebuilt from scratch. Central differences used $h=10^{-4}$ bohr
on every Cartesian component. The table reports the maximum absolute
error over the **nine** components of each total gradient in Hartree/bohr.
The [validation data](../benchmarks/data/dlpno_open_gradient_validation_20261214.json)
contain the CCSD(T) gradients and both displaced total energies for every
component. The recorded pairs, domain lists, PNO and TNO ranks, triplet
classes and screening masks were stable at these displacements.

| System | Reference | Basis and SCF | LMP2 | MP2 with singles | CCSD | CCSD(T0) | CCSD(T) |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| CH₂⁺ | ROHF | STO-3G, exact | 1.59e-9 | 1.59e-9 | 1.60e-9 | 1.59e-9 | 1.58e-9 |
| CH₂⁺ | QRO | STO-3G, exact | 1.57e-9 | 1.58e-9 | 1.56e-9 | 1.55e-9 | 1.60e-9 |
| CH₂ | ROHF | STO-3G, exact | 1.69e-9 | 1.70e-9 | 1.70e-9 | 1.72e-9 | 1.68e-9 |
| CH₂ | QRO | STO-3G, DF | 1.60e-9 | 1.63e-9 | 1.63e-9 | 1.63e-9 | 1.61e-9 |
| CH₂⁺ | ROHF | 6-31G, DF, truncated | 1.96e-9 | 1.97e-9 | 1.97e-9 | 1.97e-9 | 1.94e-9 |
| CH₂⁺ | QRO | 6-31G, DF, truncated | 2.38e-9 | 2.38e-9 | 2.35e-9 | 2.36e-9 | 2.37e-9 |

CH₂⁺ is a doublet and CH₂ a triplet. Both use the geometry above. The
6-31G stress cases lowered the minimum ranks to one and disabled the
trace and energy criteria. Their final CC pair ranks span 2–9 and the
scaled TNO ranks span 2–6. The largest error in the isolated gradient
increment $g_{(T)}-g_{(T0)}$ was 7.29e-11 Hartree/bohr over the 54
components. The corresponding largest error for the standalone singles
increment was 9.26e-11. At $h=2\times10^{-4}$ bohr, ten additional
component checks gave a maximum total CCSD(T) error of 4.15e-9 or less.

A separate A100 check used the public GPU energy drivers for the two
displacements of atom 1 along $z$. ROHF/STO-3G and truncated
QRO/DF/6-31G CCSD(T) gave absolute errors of 5.05e-10 and 9.11e-10
Hartree/bohr. The standalone MP2 triplet ROHF with singles and doublet
QRO without singles gave 4.11e-10 and 2.30e-10. These are single-coordinate
checks of the GPU energy against the CPU gradient.

As a separate check on a neutral doublet, CH₃/STO-3G with carbon at the
origin and H atoms at $(0.1,0.17,1.078)$, $(0.9,0.02,-0.6)$ and
$(-0.94,-0.09,-0.49)$ Å gave errors of 1.98e-9 (ROHF) and 1.79e-9
(QRO) Hartree/bohr for the first H atom's $z$ component of CCSD(T).
The SCF iteration ceiling was raised to 200 to reach the same tolerances.

### Reproduce

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m pytest -q tests/test_dlpno_open_gradient.py
python -m benchmarks.dlpno_open_gradient_check --reference rohf --full --output /tmp/ch2plus.json
python -m benchmarks.dlpno_open_gradient_check --reference qro --spin 2 --df --full --output /tmp/ch2.json
python -m benchmarks.dlpno_open_gradient_check --reference qro --basis 6-31g --df --truncated --full --output /tmp/ch2plus-cut.json
```

The [benchmark](../benchmarks/dlpno_open_gradient_check.py) uses the
checked-out energy equations, records both displaced energies and
selections, and fails on changed selections or a maximum error above
2e-8 Hartree/bohr. Its `--level mp2` checks preparatory doubles.
The [tests](../tests/test_dlpno_open_gradient.py) also isolate standalone
singles, weak pairs, crude elimination and dipole screening.

## Scope and failure modes

- Use real, high-spin, occupied-first ROHF or UHF orbitals with integer
  occupations, stationary Boys orbitals and a converged molecular HF
  reference. The implemented model is all-electron, nonrelativistic and in
  vacuum. Open-shell DFT, broken-symmetry singlets, ECP, X2C, solvent,
  periodic and mixed DF-J/exact-K response are outside this scope.
- The gradient is a derivative on a smooth branch. Check for changes in
  SCF state, local minimum, domain membership, projected subspace,
  strong/weak classes and screening near cutoffs. No derivative is assigned
  to discrete switches. An energy agreement check alone cannot establish
  branch continuity.
- The replay tightens amplitude convergence and disables iterative triples
  skipping. It checks the selected pairs, available PNO ranks and triplet
  classes against the parent. A default total-energy discrepancy above
  2e-8 Hartree or a primal or adjoint residual above 1e-8 causes an error.
  Inspect `grad.diagnostics` and tighten the energy calculation first.
- Dense AO integrals, materialized spin tensors, a dense Boys Hessian and
  the reverse graph limit system size. Atom subsets reduce the final
  contractions only. The [closed-shell local GPU implementation](DLPNO_LOCAL_ADJOINT.md)
  has separate scaling and memory characteristics. Open-shell local
  linear scaling, GPU gradient throughput and multi-GPU speedup remain
  unverified.
