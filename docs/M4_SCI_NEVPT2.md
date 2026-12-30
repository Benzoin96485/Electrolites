# M4 NEVPT2 on selected-CI references (H02)

`electrolites.sci_nevpt2` computes FIC- and SC-NEVPT2 energies for a
[selected-CI](M4_SELECTED_CI.md) reference. It works directly with the
determinant list and stores no four- or five-particle density matrix.

```python
from pyscf import gto, mcscf, scf
from electrolites.sci_nevpt2 import SCINEVPT2
from electrolites.selected_ci import SelectedCI

mol = gto.M(atom='N 0 0 0; N 0 0 1.4', basis='cc-pvdz')
mc = mcscf.CASCI(scf.RHF(mol).run(), 16, 10)
mc.fcisolver = SelectedCI(mol, tgen=1e-4, tvar=1e-7)
mc.kernel()

pt = SCINEVPT2(mc)            # nfrozen=, root=, density_fit=, gpu=True
pt.kernel()
pt.e_tot, pt.e_tot_sc         # FIC and SC
pt.e_class, pt.e_class_sc     # classes A-H of fic_nevpt2_gpu
pt.lowest                     # smallest H_act - E0 in each class
```

The reference may be a CASCI or a CASSCF object. As in the article of Guo and
co-workers, a small `tvar` suits the orbital optimization and a larger one,
about $10^{-3}\,T_\mathrm{gen}$, the reference of NEVPT2.

## An approximate reference

With $P, Q$ the excitation operators of a class and $H$ Dyall's Hamiltonian,
the method needs

$$K_{PQ}=\langle 0|P^\dagger (H-E_0)\,Q|0\rangle
 =\langle 0|P^\dagger [H,Q]|0\rangle+R_{PQ},\qquad
 R_{PQ}=\langle 0|P^\dagger Q\,(H-E_0)|0\rangle .$$

Conventional programs evaluate the commutator only, which lowers the rank of
the density matrices by one. $R$ vanishes if $|0\rangle$ is an eigenfunction
of $H$ in the active space. A selected-CI vector is not. Without $R$ the
matrix $K$ is not symmetric and its eigenvalues are not bounded: they can
become small or negative although no state of the ion lies there (*false
intruder states*). The *full-rank* form keeps $R$. Its eigenvalues are
expectation values of $H-E_0$ and are bounded from below by the lowest state
with the changed electron number.

| `rank` | form |
|---|---|
| `'full'` (default) | $K$ with $R$, valid for any vector |
| `'reduced'` | the commutator, made symmetric; for comparison only |

$E_0=\langle 0|H|0\rangle$ belongs to the vector in use. `tcut` drops
configurations up to a weight and then uses the $E_0$ and the reference energy
of the shortened, normalized vector. `e0` sets another value in the
denominators, for tests. The core energy, active Hamiltonian and right-hand
side use the same exact or density-fitted integrals even when `density_fit`
overrides the underlying CASCI or CASSCF. This matters for the reported
total energy. `tcut` is a strict threshold on each configuration's sum of
squared amplitudes in the normalized input. The implementation consistently
uses that truncated vector for every class. There is no separate screening
of selected high-order densities or cumulant approximation.

## Method

`fic_nevpt2_gpu` needs the vector only through strings of at most six free
active indices. They are sums over the determinants $J$ of the interacting
space, which $\hat E_{rs}\hat E_{pq}$ reaches from the reference:

$$W_J^{rs,pq}=\langle J|\hat E_{rs}\hat E_{pq}|0\rangle,\quad
T_J^{kl}=\langle J|\hat E_{kl}|0\rangle,\quad Z_J=\langle J|H|0\rangle,$$

$$\langle J|H\hat E_{kl}|0\rangle=\sum_K\langle J|\hat E_{kl}|K\rangle Z_K
+\langle J|[H,\hat E_{kl}]|0\rangle,\qquad
S_V^{rs,pq,kl}=\sum_J W_J^{rs,pq}\,V_J^{kl}.$$

$V$ is $T$, $H\hat E_{kl}|0\rangle$ and the integral-contracted vector
$\sum_{ywz}(wz|fy)\hat E_{xy}\hat E_{wz}|0\rangle$ that replaces the
four-particle density matrix. The commutator and the last vector are
contractions of $W_J$ with the integrals, done for each $J$. The sums are
exact for the given vector. Memory: $Z$ for all $J$, and one array of
$3n^6$ numbers per CPU thread (`max_memory` limits the threads).
The work grows as the number of nonzero $W_J$ elements times $n^2$.

`gpu=True` moves the sum over $J$ and the later linear algebra to the GPU. The
elements $W_J$ and $V_J$ are always made on the CPU.

The active orbitals are not rotated, because a selected CI is tied to its
orbitals. Dyall's Hamiltonian does not require canonical ones. The vector must
contain complete spin partners and have finite nonzero norm. For a multiroot
reference select a zero-based `root`. Each solve uses a single state's
density and energy.

An optional `pair_basis='spin'` expresses the distinct-external B and F
pairs as symmetric and antisymmetric combinations of the two ordered
active indices, with a factor $1/\sqrt{2}$ on each sum or difference.
The diagonal active pair belongs to the symmetric sector and carries a
$\sqrt{2}$ factor relative to the ordered function. A finite absolute
overlap cutoff can retain different directions in the two conventions.
`pair_basis='ordered'` is the original default. [The audit](M4_SCI_AUDIT.md)
derives the convention and compares both metrics with the full 2-RDM
and ORCA 7.0.0 outputs. Both choices retain every residual in `rank='full'`.


## Validation

The original 19 tests in `tests/test_sci_nevpt2.py` remain. New tests cover
the pair metric and its GPU evaluation, root and norm validation, a selected
excited state against an explicit determinant solve, and exact versus fitted
reference energy when the integral setting changes.

| check | largest difference |
|---|---|
| every string of random vectors, also those of `'reduced'`, against dense operator matrices | below $10^{-10}$ relative |
| FIC classes of truncated references (singlet, doublet, triplet) against explicit functions in the full determinant space | below $10^{-10}$ Eh |
| SC classes against $P_eH\|0\rangle$ as explicit vectors, without a metric | below $10^{-10}$ Eh |
| `'reduced'` SC classes against explicit $\langle P\|[H,Q]\rangle$ | below $10^{-8}$ Eh |
| zero thresholds: full = reduced, and SC against PySCF | below $10^{-8}$ Eh |
| GPU against CPU, exact and fitted integrals; against `FICNEVPT2` for a full CI vector | below $10^{-9}$ Eh |

### Threshold and form

Anthracene (idealized geometry), $\pi$ space CAS(14,14), cc-pVDZ with density
fitting, C 1s frozen, singlet, RHF orbitals. Differences in mEh from the
complete active space (CASCI −536.159290, FIC −537.834687, SC −537.832197 Eh,
`fic_nevpt2_gpu`):

| $T_\mathrm{gen}$ / $T_\mathrm{var}$ | determinants | CI | FIC full | SC full | FIC reduced | SC reduced | lowest $K$ of `Vm1_a`, full / reduced (Eh) |
|---|---:|---:|---:|---:|---:|---:|---|
| $10^{-2}$ / $10^{-5}$ | 1 590 | 17.27 | 1.20 | 1.29 | 30.14 | −2.00 | 0.237 / −16.4 |
| $10^{-3}$ / $10^{-6}$ | 23 835 | 6.37 | 0.23 | 0.19 | 30.38 | −1.24 | 0.243 / −6.9 |
| $10^{-3}$ / $10^{-10}$ | 69 687 | 2.54 | −0.43 | −0.45 | −14.24 | −1.12 | 0.243 / −1.8 |
| $10^{-4}$ / $10^{-7}$ | 93 641 | 1.44 | −0.46 | −0.49 | −4.88 | −0.90 | 0.244 / −1.4 |

The full-rank energies stay within 1.3 mEh while the CI energy misses up to
17 mEh, and they do not approach the limit monotonically. The article reports
the same behaviour, for other geometries and orbitals: its table II has CI
errors of 1 to 23 mEh and full-rank errors of 1 to 2.5 mEh for the singlet.
Most of the recovery is in `V0_ia`. The reduced FIC energies are useless here.
The strongly contracted average hides the negative eigenvalues but is still
less accurate than its full-rank form.

### Size consistency

Two BeH2 molecules, CAS(4,5)/6-31G each, 1000 Å apart. The reference of the pair is
the product of the truncated fragment vectors ($T_\mathrm{gen}=10^{-2}$):

| E(pair) − 2 E(fragment) / Eh | FIC | SC |
|---|---:|---:|
| full | $-8\times10^{-7}$ | $-5\times10^{-13}$ |
| reduced | $-4.9\times10^{-3}$ | $3\times10^{-6}$ |

SC in the full-rank form is exactly additive for a product reference. FIC is
not, because excitations of one fragment multiplied by active excitations of
the other relax the non-stationary reference. With complete references all
four values are below $10^{-12}$. The selection itself is a larger
source of error: selecting for the pair at the same threshold gives a total
energy 0.77 mEh above the sum.

### Beyond the full-CI limit

Tetracene, $\pi$ space CAS(18,18) with $2.4\times10^9$ determinants, same
basis and settings, full rank, energies in Eh:

| $T_\mathrm{gen}$ / $T_\mathrm{var}$ | determinants / interacting space | CI | FIC | SC | time, CPU / GPU |
|---|---:|---:|---:|---:|---:|
| $10^{-2}$ / $10^{-5}$ | $2.3\times10^3$ / $3.9\times10^6$ | −688.812521 | −690.990089 | −690.986324 | – / 88 s |
| $10^{-3}$ / $10^{-6}$ | $4.8\times10^4$ / $5.7\times10^7$ | −688.827588 | −690.992108 | −690.988586 | 395 / 250 s |
| $10^{-4}$ / $10^{-6}$ | $1.1\times10^5$ / $9.7\times10^7$ | −688.832675 | −690.992959 | −690.989480 | – / 364 s |

The CI energy changes by 20 mEh and the FIC energy by 2.9 mEh. No exact value
is available, and the last step still changes the FIC energy by 0.9 mEh. In
the reduced form the first row gives −690.871 Eh. CPU and GPU agree within
$2\times10^{-12}$ Eh. The article treats the same active space with
another geometry and other orbitals, so the total energies are not comparable.

## Comparison with ORCA 7.0.0

`benchmarks/sci_nevpt2.py orca` repeats this from stored energies. Water
CAS(8,8) and formaldehyde, 6-31G, canonical RHF orbitals, no orbital
optimization, $T_\mathrm{var}=10^{-3}T_\mathrm{gen}$, `CASCI_Approx true`,
`D3TPre` and `D4TPre` 0.

**Complete active space.** Water: FIC and SC agree within 1 nEh.
Formaldehyde CAS(10,10): singlet within 45, triplet within 73 nEh.

**The same wavefunction.** ORCA prints its configurations with `TPrint 0`, but
one fewer than it counts. The missing one was found by adding each candidate
in turn and comparing the CI energy. In this space, FIC, all differences in Eh:

| case | configurations | $E_\mathrm{CI}$ | $E_2$ |
|---|---:|---:|---:|
| water, $10^{-2}$ | 33 | $-7\times10^{-10}$ | $6\times10^{-7}$ |
| water, $10^{-3}$ | 60 | $1\times10^{-10}$ | $9\times10^{-10}$ |
| H2CO singlet CAS(10,10), $10^{-2}$ | 63 | $8\times10^{-10}$ | $-4\times10^{-8}$ |
| H2CO triplet CAS(10,10), $10^{-2}$ | 86 | $8\times10^{-9}$ | $-1\times10^{-8}$ |

For water at $10^{-2}$, class `Vm2_ab` accounts for the $5.55\times10^{-7}$
Eh difference. Resolving the active pair into symmetric and antisymmetric
sectors explicitly moves one direction across the default metric cutoff.
On this reconstructed space, `pair_basis='spin'` brings the difference
in that class below $10^{-9}$ Eh. Details and a threshold sweep are in
[the audit](M4_SCI_AUDIT.md). A close match on a reconstructed space does
not determine every implementation detail of either program.

**Matched thresholds.** The spaces differ, as `tvar` is now large enough to
matter. Differences here − ORCA in mEh, FIC:

| case | $T_\mathrm{gen}$ | configurations, here / ORCA | $E_\mathrm{CI}$ | $E_\mathrm{CI}+E_2$ |
|---|---|---:|---:|---:|
| H2CO CAS(10,10) singlet | $10^{-2}$ | 76 / 63 | −0.40 | −0.30 |
| | $10^{-3}$ | 165 / 132 | −0.13 | −0.10 |
| | $10^{-4}$ | 465 / 368 | −0.04 | −0.04 |
| H2CO CAS(10,10) triplet | $10^{-2}$ | 103 / 86 | −0.53 | −0.23 |
| | $10^{-3}$ | 208 / 156 | −0.44 | −0.26 |
| | $10^{-4}$ | 503 / 362 | −0.05 | −0.05 |
| H2CO CAS(12,14) | $10^{-2}$ | 228 / 181 | −1.4 | −1.3 |
| | $10^{-3}$ | 587 / 371 | −0.87 | −0.74 |
| | $10^{-4}$ | 2537 / 1349 | −0.47 | −0.45 |
| H2CO CAS(12,16), $6.4\times10^7$ determinants | $10^{-2}$ | 360 / 266 | −2.8 | −2.7 |
| | $10^{-3}$ | 848 / 533 | −1.5 | −1.2 |

The spaces here are larger at the same thresholds and the energies lower. The
differences become smaller with the threshold, and vanish in the same space. They
come from the selection. With the default $T_\mathrm{var}=10^{-7}T_\mathrm{gen}$ the
two programs differ much less ([M4_SELECTED_CI.md](M4_SELECTED_CI.md)). ORCA at
$10^{-4}$ for CAS(12,16) was not completed.
The two original ICE-CI articles specify a contracted generator solve.
[The audit](M4_SCI_AUDIT.md) compares it with the earlier projected
selection without assuming ORCA's configuration scoring details.

**SC-NEVPT2.** The full-rank SC energies here differ from ORCA's for an ICE reference
by $-1.2\times10^{-4}$ Eh for water at $10^{-2}$ and
$-2.2\times10^{-5}$ at $10^{-3}$. In ORCA's space at $10^{-2}$ PySCF's
rank-reduced SC formulas give ORCA's energy within $3\times10^{-10}$ Eh in every
class, if ORCA runs with `CASCI_Approx true`. With `false` its classes `Vm1_a` and
`V1_i` move by $3\times10^{-5}$ and $-1\times10^{-8}$ Eh, independent of
`D4Step`. Both observations concern the tested inputs. They do not establish
the internal residual expression used by ORCA. The FIC energies show no
dependence on `CASCI_Approx` in these archived cases, so the option alone
does not provide a comparison with the reduced FIC expression.

**Reduced forms.** For this reconstructed reference PySCF and the ORCA
output with `CASCI_Approx true` agree with
$\langle P_e|[H,P_e]\rangle$ for the true operators in the classes `V2_ij`,
`V1_ija`, `Vm2_ab` and `Vm1_iab` but not in `V1_i`, `Vm1_a` and `V0_ia`.
`rank='reduced'` here uses the coefficients in the independent functions and
gives a third value (up to $3\times10^{-4}$ Eh apart). All are equal for an eigenfunction.

## Time

Seconds for NEVPT2 without the CI, on a shared node:

| case | determinants / interacting space | strings, CPU / GPU | total, CPU / GPU |
|---|---|---|---|
| N2 CAS(10,16), $10^{-3}$ | $1.7\times10^4$ / $4.8\times10^6$ | 13 / 10 | 141 / 56 |
| N2 CAS(10,16), $10^{-4}$ | $7.9\times10^4$ / $8.7\times10^6$ | 51 / 26 | 182 / 72 |
| anthracene CAS(14,14), $10^{-3}$ | $2.4\times10^4$ / $3.7\times10^6$ | 14 / 9 | 81 / 25 |

16 to 24 CPU threads, one A100. The GPU mostly helps after the strings, in
the assembly and diagonalization of the matrices.

## Limits

- Real orbitals. For [multiple roots, QD coupling and ORMAS references](M4_ORMAS_NEVPT2.md)
  use `SCIQDNEVPT2`. No gradients, densities (`nevpt2_density` needs a full CI
  vector) or level shifts.
- The $n^6$ arrays limit the active space. The largest run has 18 orbitals.
- The FIC metric threshold is that of `fic_nevpt2_gpu` ($10^{-6}$).
- The optimized-orbital control uses two singlet roots of CH₂.
  Transition metals, extended manifolds and more than 18 active orbitals
  still lack coverage. The results of
  the article for FeP and the larger acenes were not reproduced.
- For reliable relative energies compare at least two thresholds.

## Sources

- Y. Guo, K. Sivalingam, V. G. Chilkuri, F. Neese, *J. Chem. Phys.* 162,
  144110 (2025), [10.1063/5.0262473](https://doi.org/10.1063/5.0262473):
  full-rank form, residuals, $E_0$ of the truncated vector, thresholds.
- C. Angeli and co-workers, *J. Chem. Phys.* 114, 10252 (2001),
  [10.1063/1.1361246](https://doi.org/10.1063/1.1361246), and 117, 9138 (2002),
  [10.1063/1.1515317](https://doi.org/10.1063/1.1515317): NEVPT2.
- [ORCA 7.0 manual, section 3.18](https://www.faccts.de/docs/orca/7.0/manual/contents/modelchemistries/NEVPT2.html).
- [Kollmar et al. (2021)](https://doi.org/10.1063/5.0072129),
  Eqs. (13)–(14) and (21), residuals and resolution over the interacting
  space. The explicit `H|0>` intermediate carries the residual here.
- [Guo et al., part I (2021)](https://doi.org/10.1063/5.0051211),
  Eqs. (11)–(14) and (17), conditions for rank reduction and the
  configuration-weight prescreen.
- [Guo et al., part III (2025)](https://doi.org/10.1063/5.0262473),
  Eqs. (2)–(7) and (8)–(10). Seven nontrivial residuals are required for a
  non-eigenstate reference. The energy must be recomputed on truncation.

The [public supplement to part II](https://pure.mpg.de/rest/items/item_3338543_1/component/file_3338544/content)
contains numerical tables for N₂ and O₂. We could not obtain the
[main text of part II](https://doi.org/10.1063/5.0051218).
The full-rank implementation uses the explicit matrix elements above
and can be checked against direct determinant algebra independently
of that paper. No claim is made to reproduce its detailed implementation,
prescreening options or individual benchmark tables.
