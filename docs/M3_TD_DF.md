# Density-fitted parents for CIS(D) and double-hybrid excitations

Choose the integrals for SCF and response together, then choose a
separate fitting basis for the doubles correction. Both
[HF CIS(D)](M3_CIS_D.md) and [double hybrids](M3_DH_TD.md) take these
options on the CPU and GPU. The default parent uses conventional
integrals. The result preserves the bare root indices.

| Parent option | Coulomb J | Exchange K | Result `parent_fit` |
|---|---|---|---|
| Neither | Exact | Exact | `conventional` |
| `jfit='def2-universal-jfit'` | Fitted | Exact | `ri-j` |
| `jkfit='def2-universal-jkfit'` | Fitted | Fitted | `ri-jk` |

Choose one of the two keywords when using density fitting. A Coulomb-only
basis such as def2/J is intended for `jfit`. For `jkfit` use an exchange
fitting basis such as def2/JK. The correlation basis, e.g. def2-SVP/C,
belongs in `analyze(auxbasis=...)`. These roles follow
[ORCA 7, §2.10](https://www.faccts.de/docs/orca/7.0/manual/contents/essentials/ri.html)
and [§5.7.10](https://www.faccts.de/docs/orca/7.0/manual/contents/spectroscopyproperties/tddft.html).

## Examples

```python
from pyscf import gto
from electrolites import cis_d, dh_td

water = gto.M(atom='O 0 0 0; H .05 .76 .60; H 0 -.81 .56',
              basis='def2-svp', verbose=0)
hf = cis_d.reference(water, jkfit='def2-universal-jkfit')
hf.run(conv_tol=1e-11, conv_tol_grad=1e-8)
td = hf.TDA().set(singlet=False, nstates=3, conv_tol=1e-9)
roots = cis_d.solve_frozen(td, ncore=1, solver='dense')
a = cis_d.analyze(roots, auxbasis='def2-svp-ri')
print(a['parent_fit'], a['jkfit'], a['parent_residual'], a['excitation'])

radical = gto.M(atom='N 0 0 0; H 0 .80 .62; H .05 -.79 .60',
                spin=1, basis='def2-svp', verbose=0)
ks = dh_td.reference(radical, 'B2PLYP', jfit='def2-universal-jfit')
ks.grids.level, ks.small_rho_cutoff = 5, 0.
ks.run(conv_tol=1e-11, conv_tol_grad=1e-8)
td = ks.TDDFT().set(nstates=3, conv_tol=1e-9)
roots = dh_td.solve_window(td, occupied=([4, 2, 1], [3, 1]),
                           virtual=([5, 9, 8], [6, 7, 11, 4]))
b = dh_td.analyze(roots, 'B2PLYP', auxbasis='def2-svp-ri')
print(b['parent_fit'], b['jfit'], b['root_residual'], b['excitation'])
```

Set `gpu=True` in either builder to run on the GPU. For RI-J the builders
apply [fastdfj](README_fastdfj.md) before SCF. For long-range corrected
(LC) models the GPU builder also sets
[the semilocal exchange range](M3_TD_WINDOWS.md#device-range-separation).
The two builders return unrestricted parents for nonzero `mol.spin`.
A native PySCF or GPU4PySCF molecular `density_fit()` parent also works.
Apply the relevant GPU fixes before solving. The fitted operator must
already be present when converging SCF and response.

The keys `jfit` and `jkfit` record the corresponding parent basis, with
`None` for the unused option. Automatically chosen bases are reported
when the backend exposes them. The independent `auxbasis` and `naux`
describe only the doubles fit. Reweighting retains both choices.

## Operators and checks

For an interaction kernel $g$, the four-center approximation is

```text
Vg[pq,rs] = sum_{P,Q} (pq|g|P) M_g^(-1)[P,Q] (Q|g|rs)
M_g[P,Q]  = (P|g|Q)
```

See [Lee and Head-Gordon, Eqs. (12)–(13)](https://doi.org/10.1021/acs.jctc.8b00731)
for the Coulomb fit and [Rhee and Head-Gordon, Eqs. (11)–(16) and
(21)–(26)](https://digital.library.unt.edu/ark:/67531/metadc925761/m2/1/high_res_d/949213.pdf)
for RI-CIS(D) and its spin channels. The parent uses the same J and K
operators throughout SCF and linear response. With LC exchange, the
RI-JK backend combines the full Coulomb exchange with coefficient
$a_x$ and long-range exchange with coefficient $1-a_x$. The latter
uses $g(r)=\mathrm{erf}(\omega r)/r$ in **both** three-center and
two-center integrals. Each backend handles metric rank independently.
Changes to an auxiliary basis or a rank threshold can change the answer.

The doubles step builds new, full-Coulomb factors in the requested
correlation basis. The four spin coefficients, denominator formulas
and response normalization stay the same. The fitted orbital energies
and bare excitation enter the denominators, so their numerical values
can change. For full TDDFT,
`projection='x'` and `'x+y'` both use the residual of the full X,Y
solution. The empirical [ORCA 7 NoRI convention](M3_DH_TD_LC.md) is
restricted to conventional LC parents.

A converged SCF object can retain its convergence flag after changing the
fit. For fitted parents each analysis therefore builds one extra Fock
matrix on the original device. It checks every entry of
$C^T F C - \operatorname{diag}(\epsilon)$, including inactive MOs and
both spins, against 1e-5 Eh. `parent_residual` gives the maximum absolute
entry, or `None` for conventional parents. This numerical test can miss
a change smaller than its threshold. Reconverge after changing the
operator. The usual independent TD eigenvector residual check always
runs against the actual response action, including
[frozen cores](M3_FROZEN_TD.md), [explicit windows](M3_TD_WINDOWS.md)
and [singles pair masks](M3_TD_PAIR_MASK.md).

The scope is real molecular RHF/UHF TDA and hybrid RKS/UKS TDA or full
X,Y response in vacuum. The [existing restrictions](M3_CIS_D.md#scope-and-failure-modes)
on the orbital basis, Hamiltonian, spin, active spaces and denominators
still apply. The fitted options cover excitation energies. Corrected
transition moments, excited-state gradients, selection of individual doubles,
COSX and independent changes of the response fit after SCF remain outside
these interfaces.

## Independent validation

[The small controls](../benchmarks/td_df_control.py) reconstruct the
parent AO interaction from raw three-center integrals and the metric.
For RI-J they use exact four-center exchange. They build spin-resolved
transition densities, add a separately integrated UKS XC kernel for
both spin cases and assemble the entire projected response matrix.
Explicit diagonalization gives the two lowest positive roots.
[Determinant projections](../benchmarks/td_window_fci.py) use a separate
correlation fit to verify all four doubles terms. For the device runs
these independent host controls read the actual device orbitals and
amplitudes. The solver and doubles evaluation stay on the GPU.

The runs used PySCF 2.13.0, NumPy 2.3.5 and SciPy 1.16.3, with
GPU4PySCF 1.8.1 and CuPy 14.0.1 on A100. The 30 cases per backend
use H₂O singlets and triplets and doublet NH₂ in 6-31G with nonconsecutive occupied and virtual indices. They cover
RI-J and RI-JK for HF TDA and B2PLYP and WB2PLYP TDA/full response.
The NH₂ windows differ between spins. The 60 roots include 24 full
response roots, checked with both projections. Errors are maximum
absolute differences in Eh.

| Quantity | CPU | A100 |
|---|---:|---:|
| Explicit canonical Fock residual | 4.05e-9 | 4.80e-9 |
| Entire response matrix | 5.33e-10 | 5.33e-10 |
| Bare excitation | 4.92e-11 | 4.92e-11 |
| TD residual against the backend action | 5.37e-15 | 5.11e-15 |
| Unscaled T/U channels, X+Y | 1.29e-16 | 7.19e-14 |
| Unscaled T/U channels, X alone in full response | 9.37e-17 | 6.88e-14 |

A separate RI-JK full singlet check traverses the ten distinct KS
parents of the 24 model names. For two roots per parent on each backend
the largest matrix difference was 5.33e-10 Eh. For either projection
and any of the four unscaled channels the largest differences were
1.81e-16 Eh on CPU and 6.14e-14 Eh on A100.

## ORCA 7 controls

[The archive](../benchmarks/data/td_df_orca7.json) pairs DCorr 0 with
DCorr 4 for HF and B2PLYP, or DCorr 1 for WB2PLYP. It uses all electrons
in def2-SVP, def2-SVP/C for correlation, def2/J or def2/JK for SCF,
and the AO response action for the matched controls. The H₂O indices are
S1–S3 and T1–T3. Doublet NH₂ contributes roots 1–3. The double hybrids
include TDA and full TDDFT with X+Y. The ORCA DFT inputs use AngularGrid 7
and GridXC 7. PySCF and GPU4PySCF use grid level 5 with no small-density
pruning. Each shift is a difference of two excitations extracted from
`$CIS_Energies`, preserving the original root indices.

The table shows maximum absolute differences from ORCA 7.0.0 over CPU
and A100 in Eh. Each entry includes the two spin references.

| AO fit | Model | Roots | Bare | Shift | Corrected |
|---|---|---:|---:|---:|---:|
| RI-J | CIS(D) | 9 | 7.07e-9 | 1.52e-7 | 1.50e-7 |
| RI-JK | CIS(D) | 9 | 3.68e-9 | 1.49e-7 | 1.49e-7 |
| RI-J | B2PLYP | 18 | 3.61e-7 | 1.17e-7 | 3.76e-7 |
| RI-JK | B2PLYP | 18 | 3.62e-7 | 1.17e-7 | 3.77e-7 |
| RI-J | WB2PLYP | 18 | 4.18e-6 | 2.10e-7 | 4.39e-6 |

The 72 matched roots exclude WB2PLYP with RI-JK. Including that
independent extension, all 90 roots per backend converged with the
iterative solver. The maximum CPU/A100 differences were 2.56e-9 Eh
for bare roots, 2.52e-9 Eh for corrected excitations and 5.14e-10 Eh
for individual unscaled components. The largest response residual
was 5.31e-10 Eh and the smallest shifted denominator magnitude was
0.4133 Eh. A separate dense CPU replay reproduced the iterative CPU
results within 7.51e-11 Eh for the bare roots and 7.35e-11 Eh after
correction.

### Diagnostics and limits

[ORCA 7, §5.7.13](https://www.faccts.de/docs/orca/7.0/manual/contents/spectroscopyproperties/tddft.html)
limits range-separated TD response to AO RIJONX, RIJCOSX and NoRI.
**LC RI-JK here is an independently tested Electrolites extension.**
Although ORCA 7.0.0 accepted the AO RIJK input for WB2PLYP and printed
RIJK in the response iterations, its bare roots differed from the
explicitly fitted long-range approach by up to 0.08101 Eh. The archive
retains these runs for diagnosis. The replay omits an ORCA error metric
for this combination.

The `--archive-lc` control reconstructs the entire def2-SVP A and B
matrices using independent AO contractions at grid level 5. The
excitation spaces have 95 pairs per H₂O spin sector and 175 pairs for
NH₂. For the 18 TDA and full response roots, explicit diagonalization
agreed with the iterative solver within 2.18e-10 Eh on both CPU
and A100. This check tests the specified RI-JK operator. The cause
of the ORCA difference remains open.

The 120 input decks comprise 32 matched calculations and 88 diagnostic
calculations. The collector checks the program version, input, SCF
operator and response route. For completed jobs it also checks the
input echo, orbital bounds, modes, multiplicities, DCorr values and
printed state energies. It checks the reported failure for each
of the 24 expected terminations. A successful shell exit alone can
miss the CIS failures.

* `j` requests RIJONX. `jk` requests RIJK **without** NoCOSX.
  [Table 2.71 in §2.10.8](https://www.faccts.de/docs/orca/7.0/manual/contents/essentials/ri.html)
  specifies that NoCOSX activates RIJONX. In the `missing` controls
  combining NoCOSX, RIJK and def2/JK, ORCA rejected all 20 inputs because
  the /J basis was missing. Supplying def2/J as well (`mixed`) gave RIJONX in
  SCF and response and reproduced every `j` energy.
* `three` and `four` add `RI3IndexMO(CIS)` or `RI4IndexMO(CIS)` to
  `mixed`. These options change the response integral representation
  independently of the SCF fit. Both printed a transformation with
  76 auxiliary functions (/C), distinct from the 71-function J and
  113-function JK bases. The two representations agreed within 1.43e-14 Eh
  on the 18 completed pairs. Even for HF and B2PLYP the bare roots
  differed from the AO RIJONX controls by up to 6.40e-5 Eh.
* With unsupported transformed WB2PLYP response, the NH₂ TDA first
  excitation was negative (−0.060256 Eh before correction). Both full
  TDDFT transforms failed for NH₂ at DCorr 0 and 1 with a printed
  A−B eigenvalue of −0.019711. These four failures and the negative
  roots are preserved as diagnostics.

## Reproduction

Run from the repository root. The first commands use only PySCF,
GPU4PySCF as applicable and the checked-in data. Add `--gpu` to either
benchmark for device execution. The default small control uses dense
diagonalization. The default archive replay uses iterative response.
Both expose `--solver` for an explicit choice.

```bash
python -m benchmarks.td_df_control
python -m benchmarks.td_df_control --families
python -m benchmarks.td_df_control --archive-lc
python -m benchmarks.td_df
python -m benchmarks.td_df --solver dense
python -m pytest -q tests/test_td_df.py
python -m pytest -q tests/test_td_df_gpu.py
```

To regenerate [the reference data](../benchmarks/td_df.py), use a
fresh directory on a machine with an authorized ORCA 7.0.0 installation.
Set `ORCA` to the absolute path of its executable. Each deck runs in
its own directory. The collector verifies all the expected outcomes.

```bash
python -m benchmarks.td_df --write runs
for run in runs/*; do
    (cd "$run" && "$ORCA" calc.inp > calc.out 2>&1) || echo "Check $run/calc.out"
done
python -m benchmarks.td_df --collect runs > regenerated.json
```
