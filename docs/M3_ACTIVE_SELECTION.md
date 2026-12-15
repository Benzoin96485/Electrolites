# Selecting a CAS with DMET and APC-N

[H03](Electrolites_Next_Development_Plan.md) extends the existing
[AVAS and orbital tracking](M1_ACTIVE_SPACE.md) interface with two
selectors. Both return a full orbital matrix `mo` ordered as core,
active and external. The result also has `ncore`, `ncas`, `nelecas`
(total active electrons), `nelec` (active alpha and beta counts) and
`backend`. The chemical choice of active orbitals still needs inspection.

```python
from pyscf import gto, scf, mcscf
from electrolites.active_select import apc, dmet_cas

mol = gto.M(atom='O 0 0 .1173; H 0 .7572 -.4692; H 0 -.7572 -.4692',
            basis='def2-svp')
mf = scf.RHF(mol).run()
x = dmet_cas(mf, ['O 2p'])
y = apc(mf, (4, 5), n=2, fixed=True)
print(x['bath_occ'], x['nbath'], x['occupation_error'])
print(y['active_idx'], y['entropies'], y['boundary'])
mc = mcscf.CASCI(mf, x['ncas'], x['nelec']).run(x['mo'])
```

For a GPU4PySCF reference use the same selectors, also available from
`electrolites.active_space`. They return CuPy orbitals compatible with
`active_space.track`. The PySCF-based CAS driver takes a host MO matrix.

```python
import cupy as cp
from electrolites import active_space, casscf_gpu, local_spin

gpu = mf.to_gpu()
x = active_space.dmet_cas(gpu, 'O 2p')
mc = casscf_gpu.CASCI(gpu, x['ncas'], x['nelec'])
mc.kernel(cp.asnumpy(x['mo']))
spins = local_spin.from_cas(mc, backend='gpu')
```

## DMET-CAS

The [PySCF DMET-CAS reference](https://pyscf.org/_modules/pyscf/mcscf/dmet_cas.html)
uses a density partition to construct an active-space guess. The
impurity is a list of AO label patterns or unique zero-based AO indices.
Both `meta_lowdin` (default) and `lowdin` use ANO pre-projection. The
code diagonalizes the impurity and environment blocks of the total
density in this orthonormal basis. Environment occupations closest to
one rank first. A bath cut must leave a near-integer active occupation,
a doubly occupied core and enough active electrons to carry the spin.
A candidate tail starts where occupations are within `threshold` of
zero or two. `occ_cutoff` excludes numerical zeroes and twos.

The default threshold is 0.05 and the numerical cutoff is 1e-6.
`boundary` gives the last retained and first excluded environment
occupations. `occupation_error` is the signed fractional remainder.
The selector raises if no acceptable integer cut exists. Passing
`freeze_imp=True` canonicalizes the impurity and bath separately.
Otherwise the default canonicalization rotates the active block as a
whole. For unrestricted input it uses the alpha orbital energies and
orbitals for these rotations. This changes the basis within a block.
It leaves its span unchanged. No point-group classification is applied.

## APC-N

The [ranked-orbital approach](https://doi.org/10.1021/acs.jctc.1c00037)
and [APC-N](https://doi.org/10.1021/acs.jctc.2c00630) assign a score to
each orbital. The implementation follows the
[PySCF APC conventions](https://pyscf.org/_modules/pyscf/mcscf/apc.html).
For a doubly occupied orbital i and virtual a, define Δ = Faa − Fii,
k = Kaa/2 and c = −k/(Δ + √(Δ²+k²)). The code evaluates the squared
coefficient with a rationalized branch for inverted gaps. Given the
sum t of these squares involving an orbital, its entropy is the binary
entropy of t/(1+t) in natural log units.

For APC-N, the N highest-scoring virtuals are temporarily removed
from the occupied scores and assigned priority ranks. Each remaining
virtual's score depends only on its own column. Thus the implementation
selects the columns in one pass. The returned `entropies` include
the priority offsets used by PySCF. `promoted` records the virtuals.
All singly occupied orbitals are pinned. UHF uses alpha orbitals,
summed occupations, averaged Fock and summed exchange. Alpha and beta
occupations must be nested in the input ordering. The Fock and exchange
operators are obtained from the supplied SCF object.

* With `fixed=True`, the tuple fixes the requested electron and orbital
  counts exactly. Incompatible spin or size requests raise.
* With `fixed=False`, a tuple caps the minimum-spin configuration state
  function count. An integer caps the number of orbitals. The selector
  removes low-scoring orbitals while retaining the spin and keeping
  the space neither empty nor completely filled.
* The two boundary values per channel are the lowest retained and the
  highest excluded score. Near ties deserve inspection across geometries.
  APC-N needs at least one doubly occupied orbital and more than N
  virtuals. Fractional occupations are unsupported.

## Validation and performance

[The benchmark](../benchmarks/active_selection.py) compares both
implementations to PySCF 2.13 on identical converged orbitals. The GPU
case transfers the CPU SCF solution and performs the selection on
device. The ANO projections, ranking of small spectra, bath cut and
active-space size decisions are host operations. All cases use def2-SVP.
The APC column uses fixed targets with N=2. DMET uses the meta-Löwdin
default. Each CAS is written as (electrons, orbitals).

| Reference | Impurity | DMET | APC | Warm GPU DMET (s) | Warm GPU APC (s) |
|---|---|---|---|---:|---:|
| RHF water | O 2p | (6,5) | (4,5) | 0.047 | 0.730 |
| ROHF OH | O 2p | (5,4) | (5,5) | 0.040 | 0.807 |
| UHF OH | O 2p | (5,4) | (5,5) | 0.040 | 0.817 |
| UHF CuCl₂ | Cu 3d | (11,6) | (9,9) | 0.052 | 4.861 |
| RHF CuCl₂⁻ | Cu 3d | (10,6) | (10,8) | 0.056 | 4.779 |
| UHF FeCl₄⁻ | Fe 3d | (11,8) | (11,10) | 0.052 | 4.839 |

For all 12 selections on both backends, dimensions matched and every
singular value of the corresponding core, active and external overlap
blocks differed from one by at most 2.51e-13. The largest difference
in APC scores was 5.67e-12. Extra tests cover flexible budgets,
zero promotions, separate impurity rotations and a full impurity.
Independent water tests use the selected orbitals for CI energies.
The end-to-end GPU tests run RHF, selection, GPU CASCI and fragment
spin analysis. These checks validate the implementation and the driver
interface. They do not establish that any particular CAS is sufficient
for a metal complex.

Times are for the second selection on one A100 80 GB with four CPU
threads, excluding the reference SCF. The process peak resident size
was 1,029 MiB. The largest sampled CuPy pool reservation was 5.31 MiB,
which excludes other CUDA allocations. APC includes fresh Fock and
exchange builds. PySCF on the same node took 0.004–0.081 s for these
small APC cases. CPU selection was faster here.

```bash
python benchmarks/active_selection.py
python benchmarks/active_selection.py --gpu --repeats 2
python -m pytest -q tests/test_active_select.py
python -m pytest -q tests/test_active_select_gpu.py
```
