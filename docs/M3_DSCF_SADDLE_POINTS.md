# ΔSCF excited states as saddle points

[Roadmap A08](Electrolites_Next_Development_Plan.md). An excited SCF solution is
usually a saddle point of the energy. `electrolites.dscf_saddle` counts its negative
Hessian eigenvalues, converges to a saddle point of a chosen order (generalized mode
following, GMF), and prepares the start by a minimization with the orbitals of the
excitation fixed (freeze-and-release). MOM/IMOM is described in
[M1_DELTA_SCF.md](M1_DELTA_SCF.md), spectra in [M3_AUTO_DELTA_SCF.md](M3_AUTO_DELTA_SCF.md).

```python
from pyscf import gto, scf                       # or GPU4PySCF
from electrolites import auto_dscf, dscf_saddle

mol = gto.M(atom='C 0 0 0; O 0 0 1.2; H 0 .94 -.55; H 0 -.94 -.55', basis='def2-svp')
mf = scf.RHF(mol).run()
r = dscf_saddle.excite(mf, [('a', 7, 8)], method='freeze-gmf')   # alpha HOMO -> LUMO
r['converged'], r['status'], r['omega_ev'], r['overlap_ground']
r['order'], r['eigenvalues'], r['residuals'], r['gradient_norm']
r['mf']                                          # SCF object with the solution

dscf_saddle.saddle_order(mf)['order']            # any converged RHF/UHF/RKS/UKS: 0 here
auto_dscf.spectrum(mf, 6, solvers=('imom', 'newton', 'freeze-gmf'), orders=True)
```

| function | purpose |
|---|---|
| `saddle_order(mf)` | Order, lowest eigenvalues with residuals, gradient norm. |
| `excite(mf, excitations, method, order=None, estimate=None)` | Solution from a ground state. `(spin, i, a)` gives an unrestricted determinant, `(i, a)` moves a pair in a closed shell. |
| `gmf(mf, mo_coeff, mo_occ, order)` | Mode following from any determinant. |
| `freeze`, `freeze_and_release` | Constrained minimization, and the same followed by GMF or Newton steps. |
| `estimate_order(mf, mo_coeff, mo_occ, method)` | Estimate of the order at a start. |

| `method` | search |
|---|---|
| `'gmf'` | GMF from the ground-state orbitals |
| `'freeze-gmf'` | constrained minimization, then GMF |
| `'freeze-newton'` | constrained minimization, then Newton steps to the next stationary point of any order |
| `'newton'`, `'imom'` | the two attempts that `auto_dscf` makes by default |

In `auto_dscf.spectrum`, `solvers` is the list of attempts. The default
`('imom', 'newton')` and its results are unchanged. `orders=True` adds the order of
each determinant to the records. Both are for determinants, not for the scheme `'csf'`.

## Equations

With rotations $x$ between orbitals of different occupation
([TRAH](M1_TRAH_SCF.md), the source of all Hessian products),

$$E(x)=E_0+2\left(g^Tx+\tfrac12x^THx\right)+O(x^3).$$

**Order.** The number of eigenvalues of $\partial^2E/\partial x^2=2H$ below
$-10^{-5}$ Eh at a stationary point, the threshold of the PySCF stability analysis. A block Davidson
iteration converges all negative eigenvalues and at least one more to residuals of
$10^{-4}$ Eh, and further if the residual is larger than the distance to the
threshold. The start vectors have random parts, so modes of any symmetry are
found, and the count must survive three new random vectors. If a sign stays uncertain, `order`
is `None`. Only rotations inside the reference are counted: a restricted solution
can have more negative directions as an unrestricted one.

**GMF.** For the target order $n$ the gradient is reflected along the $n$ lowest
eigenvectors $v_i$ of $H$,

$$g_\mathrm{mod}=g-2\sum_{i=1}^nv_iv_i^Tg .$$

This is Eq. (11) of Schmerwitz, Levi and Jónsson (2023), Eq. (18) of the 2024 paper and
the formula of the ORCA manual. A minimization with $g_\mathrm{mod}$ ends at a saddle
point of order $n$.

The published method uses L-BFGS steps and a finite-difference Davidson.
Here the exact products allow a second-order step. In the basis of the Ritz vectors
$u_i$ of the trial space, with eigenvalues $w_i$ and $b_i=u_i^Tg$,

$$\min_{\lVert z\rVert\le h}\ \sum_is_i\left(b_iz_i+\tfrac12w_iz_i^2\right),\qquad
s_i=-1\ (i\le n),\ +1\ (i>n).$$

The step climbs along the $n$ modes and descends along all others. It also
handles a target mode with $w_i>0$, for which the 2023 paper has a separate rule
(Eq. 12), and a negative curvature outside the target modes. Near the solution it is the
Newton step. There is no objective function, so a step is accepted if the energy differs from the
quadratic model by at most half of $\sum_i|2(b_iz_i+\tfrac12w_iz_i^2)|$. The initial and
largest radii are 0.2 and 0.5. These limits are choices of this implementation.

At $\lVert g\rVert<$ `conv_tol_grad` ($10^{-6}$) the full order is determined. If it is not $n$, the
search leaves the point along the wrong modes (`kicks`).
`converged` needs both the gradient and the order. Otherwise `status` is
`cycle limit`, `no acceptable step` or `order not resolved`, `converged` is false and no excitation
energy is given.

**Freeze-and-release.** The orbitals whose occupation differs from aufbau, per spin and with the
ground-state energies, stay fixed while all others minimize the energy (Algorithm 1
of Schmerwitz, Selenius and Levi, and the ORCA manual). Then all orbitals are released. The
authors use L-BFGS and then L-SR1 or GMF. Here the
minimization is TRAH with `frozen`, and the release is GMF or Newton steps.

**Estimate of the order**, if `order` is not given:

| `estimate` | definition |
|---|---|
| `'orbital'` (default of `gmf`) | Number of pairs with an occupied orbital above a virtual one. At the start the ground-state energies are used, after the constrained step the diagonal of the new Fock matrix. |
| `'hessian'` (default of `freeze-gmf`) | Number of negative eigenvalues of the Hessian at the start of the mode following. |

ORCA documents the same two estimates. It counts only eigenvalues below -1 eV
and replaces the estimate by the count in the first Davidson run.

## How good are the estimates?

216 excitations of H₂CO, H₂O, NH₃, C₂H₄, CH₃OH, HCOOH, acrolein and NH₃···F₂ (def2-SVP, the lowest
orbital gaps) for which IMOM, Newton and freeze-Newton agree. The Kohn–Sham lists of acrolein and
NH₃···F₂ and two others are incomplete because of a time limit. Fraction
of the estimates equal to the order of that solution:

| estimate | HF | PBE | PBE0 |
|---|---|---|---|
| orbital energies, ground state | 47/73 | 61/74 | 62/69 |
| Hessian, unrelaxed start | 41/73 | 44/74 | 45/69 |
| orbital energies after the constrained step | 5/73 | 61/74 | 28/69 |
| Hessian after the constrained step | **64/73** | **63/74** | **66/69** |

With the targets of the first, third and fourth row, from both starts, 750 of 760 GMF searches converged. All 415
with the right order gave the IMOM state, and none of the others did. Exchange lowers an occupied orbital relative to an empty one, so
orbital energies fail for HF after relaxation.

A wrong estimate is the main weakness of GMF. For formaldehyde (HF) the orbital
estimate exchanges the states 5 → 8 and 6 → 8. If `freeze-newton`
converges to the intended character, its order is the better target. The character is checked by
`auto_dscf`, not by `excite`.

## Cases

**Methanol, HF/6-31G, α 7 → 13** (in the tests). IMOM does not converge. Newton steps, also after
the constrained step, collapse to the excitation 7 → 10.

| method | order | E (eV) | largest component |
|---|---|---|---|
| Newton, freeze-Newton | 3 | 12.3786 | 7 → 10 (0.72) |
| GMF, freeze-GMF | 6 | 13.6560 | 7 → 13 (0.49) |

**Twisted N-phenylpyrrole**, PBE/aug-cc-pVDZ with density fitting, geometry and excitation
(HOMO → LUMO) of the ORCA manual, on a GPU:

| method | order | E (mEh) | dipole (D) |
|---|---|---|---|
| IMOM | 6 | 190.2 | 4.64 |
| Newton, freeze-Newton | 9 | 193.9 | 9.674 |
| freeze, GMF with order 9 | 9 | 193.9 | 9.674 |
| GMF, estimate 1 | 1 | 168.7 | 3.55 |
| freeze-GMF, Hessian estimate 12 | 12 | 231.8 | 5.98 |
| ORCA manual, without constraints | | 168 | 3.604 |
| ORCA manual, freeze-and-release | | 194 | 9.676 |

IMOM collapses partly. Both estimates after the constrained step (10 and 12) are
too large here, because several eigenvalues are close to zero, and the default `freeze-gmf` misses the
charge-transfer state.

**Acrolein, HF/def2-SVP with density fitting, gaps below 17 eV.** 14 → 17 does not converge with IMOM,
Newton or freeze-Newton. `freeze-gmf` finds an order-3 solution with the
intended dominant component (weight 0.57) and a triplet with $p=0.61$, which gives a purified
energy of 8.966 eV. As third attempt, `solvers=('imom', 'newton', 'freeze-gmf')`, it leaves the
other five states unchanged. The pure `gmf` attempt finds another order-3 solution (weight 0.42) and
no triplet. These states are strongly mixed. With exact integrals the mixed determinant
has -190.28998359 Eh. ORCA 7 gives -190.28998360 Eh with freeze + GMF and the order 3 in the
input. Its own estimate is 1.

## Validation

`tests/test_dscf_saddle.py`:

- **Order.** Equal to a full diagonalization of the matrix of products
  (eigenvalues to 10⁻⁷ Eh) and of a Hessian from central differences of PySCF's
  orbital gradient (2 × 10⁻⁵ Eh), for UHF, UKS/PBE0, RHF, RKS/PBE and a cation.
- **Ground state.** Order 0 for HF and PBE. GMF with order 0 returns to it.
- **Same solution.** All five methods agree to 10⁻⁸ Eh for three states of H₂CO (orders 1, 2 and 4).
- **Collapse.** The methanol case above.
- **Other orders.** Started at a converged second-order saddle point, GMF leaves it
  and reaches solutions of order 1 and 3.
- **Failure.** Too few cycles give `converged=False` in all methods and a dropped record.
- **Constraint.** Frozen orbitals are unchanged, the other gradient elements vanish.

CPU and GPU agree to 3 × 10⁻¹² Eh, with the same orders and eigenvalues to 1.4 × 10⁻⁷ Eh,
for seven excitations (UHF, UKS with PBE and PBE0, RHF, RKS, H₂O⁺), and to
7 × 10⁻¹² Eh for a purified spectrum. This was a manual check. Small molecules are much
slower on the GPU.

## Comparison with ORCA 7.0.0

`python -m benchmarks.dscf_saddle` repeats GMF, freeze + GMF and freeze + L-SR1 for eleven
excitations of H₂CO, H₂O, NH₃ and CH₃OH (def2-SVP, HF; PBE from LibXC for the first three). No
ORCA files are needed. The comparison uses the same stationary point.

| | HF | PBE |
|---|---|---|
| ground state | 6 × 10⁻¹⁰ Eh | 1.5 × 10⁻⁷ Eh |
| freeze + L-SR1 against freeze + Newton | 3.1 × 10⁻⁹ Eh | 8.1 × 10⁻⁷ Eh |
| GMF | 1 × 10⁻⁷ Eh, one 4.1 × 10⁻⁵ | 1.9 × 10⁻⁶ Eh |
| Hessian eigenvalues, 2 × ORCA | 5 × 10⁻⁴ Eh (CH₃OH 2.5 × 10⁻³) | 1 × 10⁻³ Eh |

- **Convention.** ORCA prints half of $\partial^2E/\partial x^2$. Its Davidson tolerance is 10⁻².
- **Convergence of GMF.** ORCA stops when the energy is stable. The largest
  gradient is then up to 10⁻⁴ although the tolerance is 2 × 10⁻⁶. This explains the GMF row: the L-SR1
  energies of the same states agree better. With `SCFCheckGrad` 30 of 40 GMF jobs
  reached the limit of 300 iterations.
- **Order of the result.** ORCA does not check it. For H₂O 3 → 5 (HF) the target was set to 1, and
  the solution has the order 2. It has a second negative eigenvalue (-0.196 Eh) in another
  symmetry.
- **Target 0.** For HF the estimate after the constrained step is too low in all ten jobs without a
  given order, as in the table above. In six of them
  it is 0 and ORCA stops with an error. In two others the result is a lower state.
- **Given order.** For CH₃OH 8 → 13 freeze + L-SR1 collapses to 10.420 eV in both programs. With the
  order 5 in the input freeze + GMF gives 11.172 eV in both (2 × 10⁻⁹ Eh).

## Limits

- Real orbitals, integer occupations, molecules. ROHF, solvent in `excite`, periodic systems and
  complex orbitals are not supported. Nuclear gradients were not examined.
- The order does not identify a state. Several solutions of one order exist.
- Mode following is expensive, about 10 Hessian products per cycle and more for a high order.
  N-phenylpyrrole/def2-SVP took 507 s with `freeze-gmf` (order 7) and 113 s with IMOM on the same CPU threads.
- The published L-BFGS, L-SR1 and finite-difference variants are not implemented.
- Tested with HF, PBE and PBE0. Meta-GGA, range-separated functionals and ECPs were not.

## Sources

The arXiv versions were read. Equation numbers refer to them.

- Y. L. A. Schmerwitz, G. Levi and H. Jónsson, *J. Chem. Theory Comput.* **19**, 3634 (2023),
  [10.1021/acs.jctc.3c00178](https://doi.org/10.1021/acs.jctc.3c00178), [arXiv:2302.05912](https://arxiv.org/abs/2302.05912):
  GMF (Eqs. 11 and 12), diagonal Hessian and its count (Eq. 7).
- Y. L. A. Schmerwitz, N. Urgell Ollé, G. Levi and H. Jónsson, *Proc. PASC Conf.* (2024),
  [10.1145/3659914.3659933](https://doi.org/10.1145/3659914.3659933), [arXiv:2402.16601](https://arxiv.org/abs/2402.16601):
  Eq. (18), estimate after a constrained minimization.
- Y. L. A. Schmerwitz, E. Selenius and G. Levi, *J. Chem. Theory Comput.* **22**, 3571 (2026),
  [10.1021/acs.jctc.5c01974](https://doi.org/10.1021/acs.jctc.5c01974), [arXiv:2501.18568](https://arxiv.org/abs/2501.18568):
  freeze-and-release (Algorithm 1).
- [ORCA 7 manual](https://www.faccts.de/docs/orca/7.0/manual/), section 5.35.
