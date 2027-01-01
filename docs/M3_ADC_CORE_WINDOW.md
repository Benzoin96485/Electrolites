# Checking the intermediate states in a mixed ADC(2) spectrum

Use [`adc_ops.core_states`](../electrolites/adc_ops.py) after freezing
the selected holes in the valence calculation. For a CPU RHF singlet
or spin-conserving UHF parent this computes **exactly the requested
number** of mixed-transition roots. It verifies their ranks and the
next energy group before returning. This guards [core–valence
spectra](M3_ADC_CORE_VALENCE.md) and [resonant scattering](M3_ADC_RIXS.md)
against a missed low intermediate state or incomplete degenerate group.

```python
from pyscf import gto, scf
from electrolites import adc_ee, adc_ops, adc_rixs

mf = scf.RHF(gto.M(atom="Li 0 0 0; H 0 0 1.6", basis="sto-3g", verbose=0))
mf.run(conv_tol=1.e-13)
a = adc_ee.solve(mf, 4, frozen=1)
b = adc_ops.core_states(a, (0,), 2)
print(b.E, b.guard_energies)             # [2.07213083 2.13444804] [2.13444804]
print(b.guard_rank_check["observed"])    # [[0 1], [1 3]]
if b.truncated_multiplet:
    b = adc_ops.core_states(a, (0,), len(b.E) + len(b.guard_energies))
r = adc_rixs.analyze(a, b)
print(r["core_groups"])                  # ((0,), (1, 2))
```

The first two core roots cut a $\Pi$ pair. The three-state check
passes while `radc_count.audit(b)` on the original two published roots
reports an incomplete group. A line or RIXS calculation selecting that
pair requires both members. One may still select the isolated first
root alone. The guard contributes no scattering amplitude or line
strength. Increasing the window can change the spectrum even after
the first groups have been certified.

## Scope and diagnostics

- `E`, `U` and `residual` give excitation energies in hartree, full
  active columns and projected residual norms for the requested roots.
  `dimension` counts independent configurations. `gram_error` is the
  largest absolute error in the final trial window's physical overlap
  matrix, including any extra roots tested for convergence.
- `guard_energies` and `guard_residuals` cover the rest of the
  group containing the first omitted member, beginning with that
  member. `next_energy` is the first of these energies or positive
  infinity when the full physical space was requested.
  `truncated_multiplet` compares the last published and first omitted
  energies at $10^{-8}$ hartree. Larger grouping tolerances supplied to
  the line or RIXS analysis are checked there.
- `window_sizes` records the numbers of trial roots. The final
  `guard_rank_check` brackets groups in the **combined** energies
  `np.r_[b.E, b.guard_energies]`. Its `order` indices apply to this
  array. `expected` and `observed` contain the two cumulative counts
  for each group. `counts` includes the thresholds, pole clearances and
  Schur eigenvalue clearances. `edge_count`, when present, checks the
  next gap. These diagnostics cover the core projection only.
- To obtain [rank-checked valence states](M3_ADC_EE.md), use
  `adc_ee.solve` for the first solve. It can also supply a separate
  full CVS parent with optical properties. That driver completes the
  final group of its public window by default. For GPU and RHF
  triplet parents, `core_states` continues to use the respective
  native solvers. For an explicit count use `radc_count.audit`
  for RHF singlets or `uadc_count.audit` for UHF and triplet states.

## How the window is certified

The [projected host solve](../electrolites/_adc_core_valence.py)
inherits the common MP reference and spectator orbitals of the valence
state. It pads the MP1 doubles and MP2 singles with zero selected-hole
rows. A mixed solve needs no four-virtual ladder. In RHF it identifies
simultaneous pair exchange and uses the doubles metric $1-P_{ab}/2$.
In UHF it keeps independent like-spin pairs and all allowed opposite-spin
pairs. In this orthonormal basis the strict ADC(2) matrix has a singles
block $A$, coupling $C$ and diagonal doubles block $D$.

Through dimension 512, [the symmetric solver](../electrolites/_adc_symmetric.py)
builds the dense matrix from the singles columns, symmetry and $D$.
Above that it uses restarted Davidson with low diagonal coordinates in
each spin and excitation block, plus independent mixed probes. For
**every** trial root the original projected action is applied again.
Residual norms must be below $10^{-9}$ hartree and all entries of
$U^\dagger G U-I$ below $10^{-8}$ in absolute value. A small residual
alone can occur even for a nearly zero vector.

For a real shift $z$ separated from poles and roots, block elimination
by congruence preserves the number of negative eigenvalues. This gives

$$
N_{<z}=n_-(D-zI)+n_-\left[A-zI-C^\dagger(D-zI)^{-1}C\right].
$$

The [RHF](M1_RADC_LOWEST.md) and [UHF](M1_UADC_COUNT.md) counters
reconstruct the coupling from the integrals and check the MP1
amplitudes. They need no Ritz vectors or eigenvalues for a given
threshold. The in-solve sweep reuses the core integral transform.
A later call to the public counter transforms afresh. The count
workspace is additional to the eigensolver. The existing counter
and Davidson memory checks apply.

Start with $r+2$ roots for $r$ requested, capped by the physical
dimension. Count on both sides of each group through root $r+1$
when available. The default half-width is $5\times10^{-9}$ hartree.
Overlapping enclosures are grouped. A further cut one half-width
above the last upper bound checks for another neighbour. If a cut
approaches a doubles pole or a zero eigenvalue of the Schur complement
within $10^{-10}$ hartree, retry with half-widths $7.5\times10^{-9}$
and $10^{-8}$ hartree, retaining the same clearance requirement.
The accepted half-width is `guard_rank_check["margin"]`.

A rank mismatch enlarges the trial window by about half or to the
observed count, whichever requires more roots. Ordinary retries stop
at $\max(2k,k+8)$ with $k=r+1$, capped by the dimension. If all
earlier groups and the last lower count match and the last group
extends past the entire trial window, its measured upper count can
raise that limit. Failure to certify the expanded window raises an
exception. For Ne/6-31G with four requested roots, the next group has
multiplicity 24. The trial sizes are 6 and 28. An independent
spin-projected determinant diagonalization gives the same three
groups with boundaries 0, 3, 4 and 28.

## Direct PySCF controls

The [executable control](../benchmarks/adc_core_window.py) requires
no ORCA installation. The first two commands also need no adcc or GPU.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m benchmarks.adc_core_window --native
python -m benchmarks.adc_core_window --determinants
python -m benchmarks.adc_core_window --adcc
python -m benchmarks.adc_core_window --large
python -m benchmarks.adc_core_window --adcc --gpu
python -m benchmarks.adc_core_window --large --gpu
python -m pytest -q tests/test_adc_core_window.py
```

For neutral H₂O₂/STO-3G with one frozen O 1s orbital, `--native`
uses the direct PySCF `RADCEE.matvec` action in the earlier 75-dimensional
projection and calls
[`lib.linalg_helper.davidson1`](https://github.com/pyscf/pyscf/blob/v2.13.0/pyscf/lib/linalg_helper.py)
with the previous seeds and thresholds. These were `lindep=1e-26`,
`tol=1e-13`, `tol_residual=1e-9`, `max_space=64` and `max_cycle=180`.
The following values were observed with PySCF 2.13.0 and NumPy 2.3.5
on a single Perlmutter CPU thread. They describe this combination
of projection, guesses, thresholds and linear algebra libraries.
The harness records the current behaviour so other versions can differ.

| Requested + guard | All flags converged | Largest norm | Gram error | Largest residual (Eh) |
|---|---|---:|---:|---:|
| 3 + 1 | yes | 1.20e−15 | 1.00 | 2.73e−14 |
| 4 + 1 | yes | 1.00 | 2.37e−14 | 3.01e−10 |
| 5 + 1 | yes | 1.11e−15 | 1.00 | 2.64e−14 |

The old mixed solver rejected the first and last cases on the Gram
test. The new solve agrees within $1.8\times10^{-14}$ hartree with
the spectrum obtained by applying the direct action to **every**
coordinate. Its first three roots and next energy are 20.0234103247,
20.3348971569, 20.3612036191 and 21.6047961923 hartree.

A separate direct `UADC.kernel` call uses H₂O₂⁺/STO-3G with two
frozen 1s orbitals per spin. The PySCF 2.13.0
[amplitude code](https://github.com/pyscf/pyscf/blob/v2.13.0/pyscf/adc/uadc_amplitudes.py)
receives packed `OVvv` of shape `(6,4,6)`. In this example
[`unpack_eri_1`](https://github.com/pyscf/pyscf/blob/v2.13.0/pyscf/adc/radc_ao2mo.py)
expanded the first axis to `(3,3,4,6)`. Last-axis unpacking gives
`(6,4,3,3)`. The raw call failed with a broadcasting error **in the
valence step**. The existing [local binding](../electrolites/_uadc_ee.py)
in `adc_ee.solve(mf, 3, frozen=2)` handles this layout without changing
PySCF globally. The checked core solve then gives 19.7389377629,
19.7394417150 and 19.8930320399 hartree.

## Independent spectra and scattering

The determinant command enumerates all 486 levels in 16 calculations
for water and NH₂/STO-3G. It uses conventional or independently fitted
integrals, both choices of the double-core sector, nonprefix holes,
unequal spin selections and frozen virtuals. All 498 cuts agree with
counts computed after removing both energies and vectors from the
solver passed to the counter. Maximum errors were $5.0\times10^{-14}$
hartree in energy and $2.9\times10^{-15}$ in the physical Gram matrix.

The two adcc 0.17.0 controls compare both spectra and the [coherent
scattering tensor](M3_ADC_RIXS.md) with independent signed moments.
They include one and two selected 1s orbitals for neutral and cationic
peroxide plus H₂O/6-31+G* and H₂O⁺/cc-pVDZ. The latter core dimensions
are 1,173 and 3,953. There are 76 valence–core pairs per backend. One
sign per valence state aligns all poles, spin channels and frequencies.
The elastic amplitude has no fitted sign. The final column is the
maximum relative difference normalized by the peak intensity after
using a common set of physical constants.

| Backend | Energy (Eh) | Signed residue (a.u.) | Complex tensor (a.u.) | Relative map |
|---|---:|---:|---:|---:|
| CPU | 7.9e−14 | 5.4e−12 | 3.91e−9 | 4.8e−10 |
| A100 | 2.3e−13 | 5.4e−12 | 3.91e−9 | 4.8e−10 |

A further CPU comparison to a full-property CVS solve placed the
first omitted energy within $3.6\times10^{-14}$ hartree. The largest
reapplied residual including these guards was $4.1\times10^{-10}$
hartree. The [regression tests](../tests/test_adc_core_window.py)
also remove a valid first or guard eigenvector, inject zero or
duplicate vectors and incorrect energies, force cut collisions and
verify rejection of a persistent omission.
