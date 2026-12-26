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
This stationary solution is a saddle point of the reference optimization.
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
squared reference overlap is selected. At a degeneracy within 1e−11 Eh,
the reference projection into the degenerate subspace defines the vector
and the total weight is assigned to its first root. `cisd_thresh` defaults
to 0.90. Failure raises `ValueError` unless `cisd_fallback='lowest'` was
explicitly requested. That setting warns and repeats the observed ORCA
fallback, which can select a state with essentially zero CSF weight.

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

## Scope and cost

* Exact HF orbitals from PySCF or GPU4PySCF. An explicit `auxbasis` requests
  fitting of the PT two-electron integrals. The defaults here use exact
  integrals and correlate all closed orbitals. The archived ORCA inputs
  set `%mp2 RI` and the frozen-core convention explicitly.
* The four-index array holds only (open + virtual, open + correlated
  closed) pairs squared. `batch_size` bounds the external label batches,
  with at least a single first-virtual slice for Vijab. `mf.max_memory`
  guards an estimate of the dense workspace in MB. Integral libraries
  also allocate their own buffers. Active determinant counts still grow
  combinatorially, especially at low spin. An eight-open-orbital `++++----`
  calculation on C₂ at 3.0 Å with def2-SVP took about 18 s and 1.6 GiB
  peak process memory on four Perlmutter CPU threads. Its internal
  dimension was 330. For ten open orbitals coupled to a singlet the
  estimated workspace already exceeds 200 GB.
* GPU references use device J/K, inactive diagonalization, fitted
  three-center integrals and batched external contractions. Exact ERI
  transformation and the local spin and determinant problems run on the
  host. The returned MO array follows the input device.
* Energy only. Density-fitted SCF references, solvent and QM/MM are
  outside the supported scope.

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
