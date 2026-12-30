# Selecting the orbitals for CIS(D) and double-hybrid response

A window specifies a list of occupied orbitals and a list of virtual
orbitals. Use it when valence and core states need different response
spaces, when cutting high virtuals, or when the active spaces differ by
spin. By default the same lists define the singles and the doubles.
An optional [pair mask](M3_TD_PAIR_MASK.md) further restricts the
single excitations. All ground-state orbitals still contribute to the
SCF reference.

## Examples

```python
from pyscf import gto, scf
from electrolites import cis_d, dh_td

m = gto.M(atom="O 0 0 0; H .05 .76 .60; H 0 -.81 .56",
          basis="def2-svp", verbose=0)
mf = scf.RHF(m).run(conv_tol=1e-11)
td = mf.TDA().set(nstates=3, singlet=False, conv_tol=1e-9)
w = cis_d.solve_window(td, occupied=[2, 3], virtual=list(range(7, 14)))
d = cis_d.analyze(w, auxbasis="def2-svp-ri")
print(w.solver_used, d["cis"], d["excitation"])   # Hartree

rad = gto.M(atom="N 0 0 0; H 0 .80 .62; H .05 -.79 .60",
            basis="def2-svp", spin=1, verbose=0)
ks = dh_td.reference(rad, "B2PLYP", gpu=False)
ks.grids.level = 5
ks.small_rho_cutoff = 0.
ks.run(conv_tol=1e-11, conv_tol_grad=1e-8)
td = ks.TDDFT().set(nstates=3, conv_tol=1e-9)
w = dh_td.solve_window(td, occupied=([1, 2, 3], [2, 3]),
                       virtual=(list(range(6, 13)), list(range(5, 14))))
d = dh_td.analyze(w, "B2PLYP", auxbasis="def2-svp-ri")
print(d["occupied"], d["virtual"], d["components"], d["excitation"])
```

For the GPU use `scf.RHF(m).to_gpu()` before the HF kernel or pass
`gpu=True` to `dh_td.reference` before the KS kernel. For the ORCA
[`OrbWin` convention](https://www.faccts.de/docs/orca/7.0/manual/contents/spectroscopyproperties/tddft.html)
the UKS example corresponds to `OrbWin[0] = 1,3,6,12` and
`OrbWin[1] = 2,3,5,13`. The end points there are inclusive. In Python
both lists contain **absolute, zero-based MO indices** in the requested
order. A virtual index is counted from the first MO. Lists can have gaps,
and may be permuted. `None` selects the entire corresponding space, also
within a spin pair. For instance `virtual=([7], None)` keeps all beta
virtuals. Each spin must have at least one occupied and one virtual MO.
By default each Cartesian product contains all its pairs. To retain only
specific transitions, pass `pair_mask` as a boolean matrix in the order
of the lists, or an (α, β) pair of matrices for UHF and UKS. For example,
`pair_mask=([[True, False], [False, True]], None)` selects the two
diagonal pairs in a 2 × 2 α window and all pairs in the β window.

Pass a converged real molecular reference and a fresh, unfrozen TD object.
Choose `td.nstates` no larger than the active singles dimension.
The returned object contains `e`, `xy`, `converged`, `gen_vind()` and
the selections. It is intended for the two analysis functions above.
`xy` uses the input orbital order, with zeros at any masked positions.
Use [`pack`](M3_TD_PAIR_MASK.md#inputs-and-results) to supply the compact
vectors required by `gen_vind()` when a mask is active.
`ncore` is `None` in the analysis result because a core count cannot describe general windows. The
[leading-core interface](M3_FROZEN_TD.md) is unchanged.

## Projecting the equations

For spin σ let the columns of P be full occupied–virtual pair unit
vectors, with the selected occupied position outermost. Concatenate the
two spin sectors for UHF/UKS. With a mask, keep only the columns for
the allowed pairs. The response action is PᵀAP in TDA and
diag(P,P)ᵀ L diag(P,P) in the full X,Y problem, where
L = [[A,B],[−B,−A]]. The code scatters trial vectors before calling the
parent response action and gathers the result. This keeps the reference
orbital energies, density, exchange operator and XC kernel intact. For
[RI-J and RI-JK](M3_TD_DF.md) the action retains the SCF fit in the
projected equations and residual. Applying
a mask after solving the unprojected response generally gives different
roots.

In [CIS(D)](M3_CIS_D.md), every occupied and virtual sum in CTss, CTos,
CUss and CUos uses those same lists, including every orbital whose
single excitations were excluded by `pair_mask`. The AO three-center factors are
transformed in that order. See [Rhee and Head-Gordon, equations 3–10 and
21–24](https://digital.library.unt.edu/ark:/67531/metadc925761/m2/1/high_res_d/949213.pdf).
For [double hybrids](M3_DH_TD.md) the metric is always the original
X,Y metric, even when the doubles projection is `'x+y'`. The residual
check includes both equations even for `projection='x'`. TDA ⟨S²⟩ uses
the full occupied spaces in the spin overlap, including inactive orbitals
of the opposite spin.

`solver='auto'` uses a dense solve through 512 active pairs. Above that,
the block Davidson solver builds A and B in a common orthonormal trial
space. It starts with small orbital gaps and reproducible distributed
probes. The latter sample response sectors disconnected from the lowest
gap guesses. Restart retains the Ritz amplitudes, including Y for full
response. The residual is tested in the full **selected** space. Use
`solver='dense'` or `'iterative'` to override. A residual certifies an
eigenpair. To check the order of very close or disconnected roots compare
against a dense solve where feasible and inspect the amplitudes.

The restrictions of [CIS(D)](M3_CIS_D.md) and
[the LC models](M3_DH_TD_LC.md) still apply. Full TDHF can be solved as
a response check. CIS(D) requires TDA. These interfaces cover energy
corrections in vacuum. They exclude selection of individual doubles, spin flips,
complex orbitals, symmetry selection, response in a solvent, derivatives
of the selected corrections and corrected transition moments.

## Validation

[Projection and determinant tests](../tests/test_td_windows.py) compare
the entire action with PySCF's independently frozen complement and
reorder both axes. They check RHF singlet/triplet and UHF, TDA and full
hybrid response, a single occupied–virtual pair, the complete space,
reversed lists, unequal spin dimensions and explicit FCI ⟨S²⟩. Other
controls change the Y sign at fixed metric and force restarts with a
lowest root disconnected from all low-gap guesses.
[Device tests](../tests/test_td_windows_gpu.py) compare the two
algorithms on identical orbitals, including a range-separated model.
All energy errors below are in Eh.

| ORCA 7.0.0 controls, def2-SVP and def2-SVP/C | Jobs | Normal | Aborted |
|---|---:|---:|---:|
| H₂O singlet and triplet, NH₂, two windows, HF CIS and B2PLYP TDA/full, DCorr 0 or 4 | 24 | 21 | 3 |
| NH₂ UHF, 2⁵ combinations of ends and starts, DCorr 4 | 32 | 16 | 16 |
| NH₂ UHF, 4 × 4 occupied starts, DCorr 0 and 4 | 32 | 20 | 12 |

The [archive](../benchmarks/data/td_windows_orca7.json) uses
`CIS_Energies.totalEnergy - e0` and preserves the uncorrected root order.
The primary comparisons contain 54 uncorrected and 45 corrected roots.
With both solvers on the host and A100, maximum absolute differences
were 3.52 × 10⁻⁷ (uncorrected), 3.62 × 10⁻⁷ (corrected) and
1.11 × 10⁻⁷ (shift). The additional 64 jobs cover 46 distinct windows.
For those with values the maxima were 1.16 × 10⁻⁸ and 1.78 × 10⁻⁷ for
DCorr 0 and 4.

In the 4 × 4 scan **all** uncorrected jobs completed. For DCorr 4,
all four diagonal and none of the twelve off-diagonal jobs completed.
Every failure occurred at `Doing v(i,a)*T(i,a) terms (RI)`. This is
a reproducible sensitivity to different starts in the two spin channels
for this version and input. No inference about the internal cause or
other versions follows. The archive records a missing correction for
each such job. For the three primary NH₂ cases with missing values,
[explicit determinant contractions](../benchmarks/td_window_fci.py)
independently reproduce the four unscaled components for all nine roots
to 2 × 10⁻¹⁶ or better across source and installed runs. The control uses Hamiltonian matrix elements
and a reference Fock counterterm. Unused spectator orbitals pad the
smaller spin space with zeros.

Two larger cases select 532 pairs in NH₂·H₂O/def2-SVP and 584 in
(H₂O)₂/def2-TZVP. The four lowest CIS and TDHF energies agree with the
dense roots within 3 × 10⁻¹³, the active residual norms are below
10⁻⁹ and CIS(D) components agree within 2 × 10⁻¹¹.

### Device range separation

On GPU4PySCF 1.8.1 with device libxc in a fresh process, a direct
transfer of the wB2PLYP parent for NH₂/6-31G left the short-range ITYH
exchange at ω = 0.2 while the exact exchange used 0.3. With identical
orbitals the first two TDA energies differed from the host by up to
0.00146030 Eh. Constructing the GPU reference with matching ω reduced
this to 1.7 × 10⁻¹³. See the [existing SCF fix](M2_DH_MGGA_RSH_GRAD.md).
The response checks the actual device parameter and rejects a mismatch.
Rebuild and reconverge the parent if its SCF used a different ω.

## Reproduction

Run the cold transfer test in a fresh process, before installing global
patches. Each large-system invocation takes optional `--gpu`, `--uhf`
and `--full` switches. The main and scan replays accept `--gpu` as well.

```bash
python -m benchmarks.td_window_omega
python -m benchmarks.td_windows --write "$SCRATCH/td_windows"
# Run ORCA 7.0.0 as orca calc.inp > calc.out in each input directory.
python -m benchmarks.td_windows --collect "$SCRATCH/td_windows" > "$SCRATCH/windows.json"
cmp "$SCRATCH/windows.json" benchmarks/data/td_windows_orca7.json
python -m benchmarks.td_windows --solver dense
python -m benchmarks.td_windows --solver iterative --gpu
python -m benchmarks.td_windows --scan
python -m benchmarks.td_windows --determinants
python -m benchmarks.td_window_large --full --uhf
python -m pytest -q tests/test_td_windows.py tests/test_td_windows_gpu.py
```

The collect step checks the input echo, version, printed spin windows,
termination stage, DCorr, root counts and multiplicities. For a new
installation compare numerical values within tolerance. Binary-identical
JSON is expected only when recollecting the same output files.
