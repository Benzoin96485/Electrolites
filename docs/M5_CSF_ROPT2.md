# Restricted open-shell perturbation theory for one CSF

`electrolites.csf_ropt2.kernel` evaluates a CSF-ROPT2 single-point energy for
any genealogical spin path that fits the local determinant spaces in memory.
The input is a real, stationary [CSF-ROHF](M1_CSF_ROHF.md) solution for a
molecule. The implementation follows [ORCA 7.0 §3.11](https://www.faccts.de/docs/orca/7.0/manual/contents/modelchemistries/ropt2.html),
Eqs. 3.109–3.119 and Table 3.44. The reference orbitals and spin coupling
follow [Leyser da Costa Gouveia, Maganas and Neese (2024)](https://doi.org/10.1021/acs.jpca.4c00688).

```python
from pyscf import gto, scf
from electrolites import csf_rohf, csf_ropt2

mol = gto.M(atom='N 0 0 0; N 0 0 2.2', basis='def2-svp', spin=6, verbose=0)
mf = scf.ROHF(mol).run(conv_tol=1.e-12)
c = csf_rohf.fragment_orbitals(mf, [(0, 3), (1, 3)])
r = csf_rohf.scf(mf, '+++---', mo_coeff=c, conv_tol_grad=1.e-8)
pt = csf_ropt2.kernel(mf, r)
print(pt['e_tot'], pt['e_cisd'], pt['e_class'], pt['cisd_weight'], pt['min_gap'])
ri = csf_ropt2.kernel(mf, r, auxbasis='def2-svp-ri', nfrozen=2, cisd_density=True)
```

Here the high-spin calculation supplies the starting orbitals. The path
`+++---` couples two quartets to a singlet. The initial localization matters.
For this N₂ example we find a CSF energy near −108.625905740 Eh, a reference
weight of 0.92245 and an all-electron CSF-ROPT2 energy near −108.81561209 Eh.
The localized solution has positive real intershell curvature. The
[orbital Hessian checks](M5_CSF_ROPT2_ANALYTIC.md#coupled-orbital-equations)
give +0.54108116 Eh for the lowest eigenvalue.
A different initial guess in ORCA gave −107.637039888 Eh at the same geometry
and a maximum weight of only 0.45746. Check the state before interpreting
relative energies.

## Definition and conventions

The reference has doubly occupied orbitals `i,j`, one electron in each open
orbital `t,u,v` and empty orbitals `a,b`. A sign in the path adds spin 1/2
with the indicated increment of the intermediate spin. `csf_rohf.ci_vector`
gives the spin-pure state at $M_S=S$ in PySCF determinant order. We rebuild
the energy and orbital gradient from the spin coupling and check the
overlap metric. The default maximum gradient element is 1e−5 Eh. The closed
and virtual blocks separately diagonalize

$$
F^C=h^\mathrm{eff}+\sum_t(J_t-\tfrac12 K_t),\qquad
h^\mathrm{eff}=h+\sum_i(2J_i-K_i).
$$

`nfrozen` excludes the lowest closed eigenvalues from external excitations.
The potential of every closed orbital remains in $h^\mathrm{eff}$. The active
Hamiltonian $H_A$ contains its open block and all open-space two-electron
interactions. The scalar in the inactive Dyall Hamiltonian cancels in
energy differences.

**Internal energy.** In the open orbitals, form the span of the CSF, all
$E_{tu}|0\rangle$ and $E_{tu}E_{vw}|0\rangle$, with
$E_{pq}=\sum_\sigma a^\dagger_{p\sigma}a_{q\sigma}$. The resulting CISD
matrix is $Q^T H_A Q$ for an orthonormal basis $Q$. The root of largest
squared reference overlap is selected by default. At a degeneracy within 1e−11 Eh,
the reference projection into the degenerate subspace defines the vector
and the total weight is assigned to its first root. `cisd_thresh` defaults
to 0.90. Failure raises `ValueError` unless `cisd_fallback='lowest'` was
explicitly requested. That setting warns and repeats the observed ORCA
fallback, which can select a state with essentially zero CSF weight.

To follow a particular isolated state, `cisd_root=i` selects its
zero-based energy index and retains the weight threshold. See
[explicit root selection](M5_CSF_ROPT2_ROOTS.md) for checks against
independent triplet spectra and the gradient at a weight crossing.

`e_cisd` is the internal correction, with `cisd_energies` giving all shifts
relative to the active CSF expectation. The optional RI transformation
changes that expectation. Following Eq. 3.117, `cisd_offset` adds the
difference between the closed-plus-active CSF expectation and the SCF
energy to the selected shift. For example the open-shell singlet CH₂
has a zero internal shift by symmetry and a −2.65035e−6 Eh RI offset.
Maximum-spin CSFs skip the internal step entirely.

Alternatively `internal='cepa0'` solves the unshifted linear amplitude
equations in the reference-orthogonal singles and doubles space.
See [internal CEPA(0)](M5_CSF_CEPA0.md) for the derivation, singularity
checks and evidence of an ORCA 7.0.0 `DoCEPA` discrepancy.
`e_internal` gives the chosen correction for either method.

**External energy.** For each fixed set of holes and particles, a small
determinant space contains all open orbitals and only those closed and
empty orbitals appearing in that set. A repeated external index forms a
separate case. The remaining filled spectators contribute the closed
potential. For each case the following strings generate the coupling
columns. Each adjacent pair denotes one $E_{pq}$ and the rightmost pair
acts first.

| Class | Columns in $H\lvert0\rangle$ |
| --- | --- |
| Vijab | `aibj`, evaluated by the spin-summed closed-pair MP2 formula |
| Viab | `aibt`, `biat` |
| Vab | `atbu` |
| Vija | `aitj`, `ajti` |
| Vij | `tiuj` |
| Via | `ai`, `aitu`, `tiau` |
| Va | `at`, `uvat` |
| Vi | `ti`, `tiuv` |

The coefficients are $h^\mathrm{eff}_{pq}$ and chemists' integrals $(pq|rs)$.
For Viab and Vija only one ordering remains when the external pair is
equal. The repeated pair terms in Vab and Vij have a factor of 1/2.
For Va the commutator in $E_{uv}E_{at}=E_{at}E_{uv}-\delta_{tu}E_{av}$
accounts for the one-body subtraction. Explicit singles lie in the same
span as products containing the active number operator.

The squared singular values of the column matrix are the eigenvalues
of the unscaled overlap metric. We retain values above `metric_thresh`
(default 1e−10). $H_A$ conserves the spin occupations of the spectators,
so its projection is a sum of small active FCI matrix products. For
each orthonormal eigenvector $|\mu\rangle$ of the projection we add

$$
-\frac{|\langle\mu|H|0\rangle|^2}{
\lambda_\mu-\langle0|H_A|0\rangle+
\sum_{\text{particles}}\epsilon_a-\sum_{\text{holes}}\epsilon_i}.
$$

The CSF need not be an eigenvector of $H_A$. `cisd_density=True` uses the
selected CISD vector for both the external basis and the active expectation.
The inactive Fock matrix stays that of the CSF. `gaps` gives the smallest
signed denominator per class. Empty classes have infinite gaps. Negative
values call for inspection. A denominator within `gap_tol` (1e−10 Eh by
default) of zero raises an error. `e_ext` sums all eight terms and
`e_tot = e_ref + e_internal + e_ext`.

## Sparse projection

`projector='auto'` uses the dense determinant algorithm for up to six
open orbitals and the sparse algorithm from seven. Explicit `'dense'`
and `'sparse'` choices are available for comparison. The result records
the actual `projector`. Both implementations retain the same unscaled
metric, spin-adapted span, full internal spectrum and external denominators.

For a single CSF every raw column has a definite spatial occupation. The
creation and annihilation labels determine the change from one electron
in each open orbital. A pair of masks identifies doubly occupied and
nonempty orbitals. Different pairs have zero overlap. We orthogonalize
each such block by SVD and collect the resulting columns in sparse form.
For CEPA(0) the reference projection affects only the block of the starting
occupation. The Hamiltonian still couples different occupations.

For `cisd_density=True` the selected state can span many spatial
occupations. In this case the external columns are stacked over all
spectator spin sectors allowed by the class. One joint SVD preserves
the relative amplitudes and phases between these sectors.

In each spectator spin sector the active Hamiltonian is

$$
H_A = H_\alpha\otimes I + I\otimes H_\beta
    + \sum_{pqrs}(pq|rs) E^\alpha_{pq}\otimes E^\beta_{rs}.
$$

The two like-spin matrices include the one-body terms. Each acts on
one spin string. The two orderings of the mixed-spin term cancel the
factor 1/2. Pairs of signed single-string links give the last term
directly. Row blocks of this operator contract with $Q$ to accumulate
$Q^T H_A Q$. The sparse algorithm never stores a square matrix over the
full product of alpha and beta determinants.

## Scope and cost

* Exact HF orbitals from PySCF or GPU4PySCF. An explicit `auxbasis` requests
  fitting of the PT two-electron integrals. The defaults here use exact
  integrals and correlate all closed orbitals. The archived ORCA inputs
  set `%mp2 RI` and the frozen-core convention explicitly.
* The four-index array holds only (open + virtual, open + correlated
  closed) pairs squared. `batch_size` bounds the external label batches,
  with at least a single first-virtual slice for Vijab. `mf.max_memory`
  guards a workspace estimate in MB. Integral libraries also allocate
  their own buffers. The spin strings, determinant vectors and dense
  reduced eigenproblems still grow quickly, especially at low spin.
  A CISD density can require a much larger external SVD than a CSF.
* GPU references use device J/K, inactive diagonalization, fitted
  three-center integrals and batched external contractions. Exact ERI
  transformation and the local spin and determinant problems run on the
  host. The returned MO array follows the input device.
* [Analytical gradients](M5_CSF_ROPT2_ANALYTIC.md) are available via
  `csf_ropt2.gradient` on a complete orbital basis. GPU4PySCF uses
  [shell-sliced integral derivatives](M5_CSF_ROPT2_ANALYTIC.md#shell-sliced-integral-derivatives).
  PySCF accepts `blocked=True` for the same algorithm on CPU. Both
  retain dense orbital response.
  `csf_ropt2.numerical_gradient` provides a separate
  [state-checked numerical derivative](M5_CSF_ROPT2_GRADIENT.md).
  Density-fitted SCF references, solvent and QM/MM are outside this scope.

## Larger active spaces

[Five ORCA inputs and compact reference data](../benchmarks/data/csf_projection_orca7.json)
cover C₂ and N₂ at 3.0 Å with def2-SVP, all electrons and exact integrals.
[The replay](../benchmarks/csf_projection.py) uses identical occupied orbitals.
The high-spin cases have unit reference weight. The low-spin cases use the
lowest root only after an explicit warning and opt-in to the ORCA fallback.

| System | Open path | CISD rank | Selected weight | Minimum external gap (Eh) | Absolute total difference (Eh) |
| --- | --- | ---: | ---: | ---: | ---: |
| C₂ | `++++++++` | 1 | 1 | 0.961 | 1.14e−10 |
| C₂ | `++++----` | 330 | 0.31562 | 0.641 | 1.13e−10 |
| C₂, CISD density | `++++----` | 330 | 0.31562 | 0.862 | 4.86e−8 |
| N₂ | `++++++++++` | 1 | 1 | 0.471 | 2.92e−11 |
| N₂ | `+++++-----` | 827 | 0.00874 | −0.363 | 1.91e−10 |

The low-spin N₂ case tests capacity and the fallback convention only.
The largest available weight is 0.11095 and a negative denominator
makes an energetic interpretation unsafe. For this case the dense
workspace estimate exceeds 244 GB. The sparse estimate is below 0.8 GB.

For C₂ with a CISD density the Va class accounts for 4.84e−8 Eh of the
difference. The same `metric_thresh=1e-6` sensitivity check as for the
six-orbital N₂ comparison below drops 90 of 8928 Va directions, leaving
a total difference of 7.75e−11 Eh. No ORCA cutoff is inferred from this
agreement. On two Perlmutter CPU threads, using the same C₂ occupied
orbitals in separate processes, the dense CISD-density calculation took
23.35 s and 1.51 GiB peak RSS. Sparse projection took 4.07 s and
242 MiB. Their eight class energies agreed to 1e−14 Eh. Timings include
the PT kernel and vary with the node and library configuration.

A separate series uses stretched H₂ pairs with a distant He atom,
6-31G, and the alternating singlet path. No root fallback is needed.
As an independent check the benchmark applies the full active
Hamiltonian with PySCF `contract_2e` and evaluates the residual against
the reference and all spin-free singles and doubles with `trans_rdm12`.
For CISD the residual is $(H_A-E)|\Psi\rangle$. For CEPA(0) it is
$(H_A-E_0)(|0\rangle+|t\rangle)-\Delta E|0\rangle$. Only the projection
of the residual must vanish.

| Open orbitals | CISD / CEPA(0) rank | CISD weight | Minimum gap (Eh) | Largest projected residual (Eh) |
| ---: | ---: | ---: | ---: | ---: |
| 8 | 675 / 674 | 0.95522 | 1.00653 | 4.6e−15 |
| 10 | 2081 / 2080 | 0.94659 | 1.00272 | 8.9e−15 |
| 12 | 5038 / 5037 | 0.93880 | 0.99927 | 2.7e−14 |

```sh
python -m pytest -q tests/test_csf_projection.py
python -m benchmarks.csf_projection
python -m benchmarks.csf_projection --gpu
python -m benchmarks.csf_projection --dense
python -m benchmarks.csf_projection --hydrogen 8 10 12
```

To regenerate the ORCA archive, run `python -m benchmarks.csf_projection
--write-inputs DIR`. Start with `c2high` and `n2tenhigh`. In each
directory run ORCA on `calc.inp`, save `calc.out` and export
`orca_2json calc.gbw`. Then run `python -m benchmarks.csf_projection
--seed DIR`. This inserts the original starting coefficients into the
corresponding high-spin orbital files. Run `orca_2json seed.json -gbw`
in each remaining directory before the calculation and export. Finish
with `python -m benchmarks.csf_projection --collect DIR --output data.json`.

## Checks and ORCA 7.0.0 evidence

```sh
python -m pytest -q tests/test_csf_ropt2.py
python -m benchmarks.csf_ropt2
python -m benchmarks.csf_ropt2 --gpu
```

[The tests](../tests/test_csf_ropt2.py) include deliberately nonstationary
tiny systems to expose all singles terms. They build the full molecular
determinant Hamiltonian, all spin-free products and the Dyall metric in
`mrpt2_ref.Reference`, independently of the local reduction and coupling
formulas. Each class is solved as one matrix. Further checks cover the
active-only three-electron FCI limit, zero correlation for one electron,
inactive rotations, frozen cores, degenerate roots and input guards. For a
single open orbital each fixed inactive set has one Dyall energy, so
strong contraction gives the same result. OH/6-31G agreed with PySCF
SC-NEVPT2 to 2e−16 Eh. The A100 run passed all 23 tests.

[The replay script](../benchmarks/csf_ropt2.py) uses [27 stored inputs and
compact reference data](../benchmarks/data/csf_ropt2_orca7.json) from
ORCA 7.0.0, def2-SVP. The occupied coefficients came from `orca_2json`,
were reordered to PySCF conventions and rounded to 12 decimal places.
Completing the virtual space and freezing the occupied orbitals isolates
the PT comparison from SCF stopping criteria. CPU and A100 replays agree
on the following classifications.

| Inputs | Outcome |
| --- | --- |
| 20 | Total energy within 2e−10 Eh, including two explicitly requested lowest-root fallbacks |
| 2 | Localized N₂ with CISD density, maximum total difference 1.25e−8 Eh, concentrated in Va |
| 2 | HCN root selection differs, as analyzed below |
| 2 | H₃ failed inside ORCA before a PT energy was produced |
| 1 | Internal CEPA probe, excluded from the energy comparisons |

**HCN root selection.** The N, C, H coordinates in Å are (0,0,0), (0,0,2)
and (0,0.9,2.4), with `+-++` and an exact transformation. A separate
full CASCI(4,4) diagonalization in the $M_S=1$ sector includes 15 triplets
and one quintet. Two triplets exceed 40% overlap weight. In the triplet
ordering, root 0 has weight 0.4651760 and shift −0.05209727351 Eh.
Root 4 has weight 0.4530643 and shift +0.03984799646 Eh.

| `CISDThresh` | ORCA internal shift (Eh) | Identified root |
| --- | ---: | ---: |
| 0.40 | +0.039847996463 | 4 |
| 0.45 | +0.039847996463 | 4 |
| 0.46 | −0.052097273498 | 0 |

The occupied orbitals coincide across these runs and the largest external
class difference is 4.2e−12 Eh. The 0.09194527 Eh discrepancy is therefore
consistent with selection of a lower-weight qualifying root by ORCA.
The manual specifies maximum weight. Electrolites follows that prescription
for all three thresholds. This example provides evidence of a discrepancy
in ORCA 7.0.0 when multiple roots qualify. It does not establish the exact
internal selection algorithm.

**Metric sensitivity.** For localized N₂ with the CISD density the Va
contribution changes from −0.006328701686 to −0.006328689580 Eh as the
metric threshold increases from 1e−10 to 1e−6. ORCA gives −0.006328689408
Eh. The larger threshold discards 72 of 3636 directions. This accounts for
most of the residual without establishing ORCA's internal cutoff. The
default keeps the additional directions and the replay tests both settings.

**Other limits.** The `h3_exact` and `h3_ri` decks have no doubly occupied
orbitals. Both ORCA runs reported a zero-column `TMatrix::CopyBlock` failure
in `orca_mp2` even though the shell return code was zero. Collection checks
the termination banner. In `hnos_cepa`, ORCA gives −0.002916388645 Eh for
the internal CEPA correction. Solving the complementary unshifted
linearized CI equation $Q(H-E_0)Qx=-QH|0\rangle$ for the same CAS(4,4)
gives −0.010337089017 Eh. The [independent CEPA(0) investigation](M5_CSF_CEPA0.md)
isolates a representation dependence in one- and two-dimensional
controls. The HNO case remains a higher-dimensional discrepancy.

## Regenerating the comparison

`python -m benchmarks.csf_ropt2 --write-inputs DIR` creates a directory per
case. Run ORCA on `calc.inp` inside each one, saving `calc.out`, and run
`orca_2json calc.gbw` after normal termination. Start with `n2bare_default`.
For the four `n2loc_*` decks, run `python -m benchmarks.csf_ropt2 --seed DIR`
after the first JSON is ready. Run `orca_2json seed.json -gbw` in `DIR` and
copy `seed_copy.gbw` as `seed.gbw` to each localized directory before
running it. The helper uses the archived localized occupied space to
reproduce the same stationary point. Initially it was obtained by the
fragment construction shown above. Finally use
`python -m benchmarks.csf_ropt2 --collect DIR --output data.json`.
