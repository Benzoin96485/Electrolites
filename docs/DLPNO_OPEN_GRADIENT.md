# Analytic gradients of high-spin DLPNO-MP2 and DLPNO-CCSD(T)

The gradient differentiates the spin-orbital energy equations in
[ref_uhf.py](../electrolites/dlpno/ref_uhf.py) and
[ref_uhf2.py](../electrolites/dlpno/ref_uhf2.py). It returns the derivative
of the total energy in Hartree/bohr. Forces have the opposite sign.
The dense CPU reference accepts a GPU energy parent. The experimental
local implementation can move three-center integrals, their derivatives
and repeated amplitude transpose products to one GPU. Validation so far
covers small systems.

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
`"adjoint"` with `backend="numpy"` or `"cupy"`. Atom indices are zero-based and the
returned rows follow the requested order.

## Local integrals and single-GPU execution

The three controls are independent. They apply to high-spin references.

| Setting | Effect |
| --- | --- |
| `integral_backend="local"` on the energy | Use host amplitudes and on-demand correlation RI blocks. The gradient inherits these settings. |
| `integral_backend="local"` on the gradient of an existing dense energy | Rebuild RI blocks with full coefficient supports. The energy driver keeps its original implementation. |
| `ri_backend="gpu"` with local RI | Generate, transform and differentiate the three-center blocks on the GPU. The metric and cache stay on the host. Defaults to the parent's RI device or CPU. |
| `backend="cupy"` on the gradient | Apply the LMP2, CCSD and iterative triples amplitude Jacobian transposes on the GPU. SciPy GMRES, the converged primal equations, final source sweep and orbital response run on the host. |

For example, with the converged UHF and settings above, the following
uses the same spatial and coefficient selections for the energy and
gradient. The low-level `CPUUDLPNO` also accepts these local options.

```python
local = DLPNO_CCSD_T(mf, integral_backend="local", ri_backend="gpu",
                    lmo_cut=1e-5, pao_cut=1e-5, local_screening_options={},
                    dipole_tail_options={}, **settings)
local.kernel()
method = local.nuc_grad_method(backend="cupy")
g = method.kernel()
print(method.profile["ri"], method.diagnostics["ccsd"])
```

For the exact local RI limit relative to the host equations, omit both
screening dictionaries and leave both coefficient cutoffs at zero. This
can still involve every AO. Positive cutoffs change the energy and its
derivative. Refine them against the target accuracy. The optional
hierarchical dipole tail replaces the all-pairs distant sum.
`local_screening_options={}` enables spatial DOI and population screening
and requires the hierarchical tail. The gradient checks the coefficient
supports against the parent and uses the same tree and exclusions.

The local reverse sweep stops at the LMO, PAO, reference and AO inputs.
The RI pullback contracts each auxiliary atom's density with both
three-center derivatives and adds the LMO and PAO coefficient derivatives
to the direct sources. Only then does the orbital sweep solve the
localization and reference responses. This avoids a global correlation
three-center tensor and keeps one solve per implicit stage.

LMP2 visits the union of occupied neighbors, since either replacement
pair can survive. The CCSD singles equation uses an inverted list of
pair domains. Triples replacements come from the common neighbors of
the two unchanged occupied orbitals. For each link the
[overlap transpose](../electrolites/dlpno/open_transpose.py) applies a
transposed overlap along each virtual axis. LMP2 subtracts the reversed
virtual ordering when extracting independent amplitudes. The
[CCSD device graph](../electrolites/dlpno/open_ccsd_gpu.py) differentiates
only independent amplitudes and checks its residual against the host
within 1e-9. All three solved adjoints are checked again with the original
host transpose to 1e-8. `DLPNO_ADJOINT_CUDA_GRAPH=1` opts into CCSD
capture and replay. Its preparation cost is paid once per gradient.
The default keeps capture off.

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

### Locality and device checks

The [probe](../benchmarks/dlpno_open_local.py) and
[recorded data](../benchmarks/data/dlpno_open_local_20261214.json) cover
two separate questions. All rows use iterative (T), one BLAS thread,
the spatial screen, a hierarchical tail and 1e-5 coefficient cutoffs.

First, add one through four H₂ molecules to doublet CH₂⁺ at successive
offsets along x, with ROHF/STO-3G. The counts include ordered spatial
pairs. The derivative count sums the actual sizes of all three-center
derivative arrays evaluated, including both center types, Cartesian
directions and cache regenerations. Peak block bytes refer to one
integral array, excluding the rest of the gradient.

| Spacing | Atoms | Pairs | Largest AO support | Largest block, bytes | Derivative elements |
| --- | --- | --- | --- | --- | --- |
| 9 Å | 5 / 7 / 9 / 11 | 10 / 11 / 12 / 13 | 9 / 9 / 9 / 9 | 56,448 throughout | 35,952 / 49,560 / 63,168 / 76,776 |
| 3 Å | 5 / 7 / 9 / 11 | 16 / 19 / 22 / 25 | 9 / 11 / 13 / 15 | 93,312 / 139,392 / 194,688 / 259,200 | 50,544 / 95,832 / 162,240 / 253,800 |

At 9 Å each extra H₂ added 13,608 derivative elements. At 3 Å the
auxiliary-atom unions still covered every AO. Both series retained
only ten spin triples, so these spectator tests provide little information
about triples scaling in a connected molecule. At five atoms the terminal
H z derivative agreed with fresh central differences at 1e-4 bohr to
6.71e-9 and 1.26e-9 Hartree/bohr for 9 and 3 Å respectively.

Second, on one A100-SXM4-80GB, the truncated DF-UHF/QRO CH₂⁺/6-31G case
used the same local CPU energy for all modes. Each row is one full
gradient timed after the energy, including device preparation. The runs
were executed in the order shown without averaging. Each CCSD solve
took 17 GMRES iterations.

| RI and amplitude transpose mode | CCSD operator setup, s | CCSD Krylov, s | Gradient, s |
| --- | ---: | ---: | ---: |
| Host | <0.001 | 1.89 | 6.39 |
| GPU with CCSD CUDA Graph | 3.81 | 0.84 | 11.46 |
| GPU with eager CCSD | 0.82 | 10.22 | 15.26 |

GPU gradients agreed with the archived dense gradient to 1.13e-14 and
with all nine archived finite differences to 2.38e-9 Hartree/bohr.
A fresh local energy difference along the first H z coordinate agreed
to 1.24e-9 Hartree/bohr. The largest amplitude adjoint residual was
below 2.55e-12. Capture
reduced the CCSD iteration time, but preparation and the remaining
host work kept the CPU gradient faster on this case.

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m pytest -q tests/test_dlpno_open_local.py
python -m benchmarks.dlpno_open_local --dimers 1 2 3 4 --spacing 9
python -m benchmarks.dlpno_open_local --dimers 1 2 3 4 --spacing 3
python -m benchmarks.dlpno_open_local --dimers 1 --spacing 3 --fd
python -m benchmarks.dlpno_open_local --fd
DLPNO_ADJOINT_CUDA_GRAPH=1 python -m benchmarks.dlpno_open_local --backend cupy --ri-backend gpu
```

For a timing comparison with a shared energy, call `driver()` from the
probe once and run `d.kernel()`. Reuse `d` and pass `backend` and
`ri_backend` to each `d.nuc_grad_method(...)` call. Synchronize the
current CUDA stream on both sides of the timed section. The CLI also
applies `--ri-backend` to its energy. The probe's small explicit ROHF
Newton refinement only helps converge the disconnected reference and
is excluded from the gradient measurement.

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
- The reference still uses global AO and orbital matrices and a dense
  Boys Hessian. The spin tensors and host reverse graph limit system
  size. All SOMOs enter the beta virtual space. Their count and the
  union of AO supports can grow. Atom subsets reduce only part of the
  final contraction. The [closed-shell local GPU implementation](DLPNO_LOCAL_ADJOINT.md)
  has separate scaling and memory characteristics. No open-shell
  multi-GPU gradient or connected-system linear scaling has been validated.
