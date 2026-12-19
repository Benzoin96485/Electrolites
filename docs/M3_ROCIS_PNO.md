# Core PNO-ROCIS

Use `rocis.CorePNO` to compress the virtual space of [high-spin ROCIS](M3_ROCIS.md)
for core excitations. All roots and spin sectors share one space.
Omitting `pno` uses the full requested window. **Converge the states of
interest against that full window.** Small discarded populations can
still move higher roots by several eV. See [the tests below](#validation)
and the [ORCA normalization and orbital controls](ORCA7_DISCREPANCIES.md#core-pno-rocis).

## Example

```python
import numpy as np
from pyscf import gto, scf
from electrolites import rocis

mol = gto.M(atom='N 0 0 0; H 0 .802 .614; H 0 -.803 .617',
            basis='def2-tzvp', spin=1, verbose=0)
mf = scf.ROHF(mol).run(conv_tol=1.e-12, conv_tol_grad=1.e-9)
opts = dict(nroots=8, orbwin=(0, 0, 0, -1))
full = rocis.analyze(mf, **opts)
virtual = np.flatnonzero(mf.mo_occ == 0)
for count in (0, 8, 12):
    selection = rocis.CorePNO(atoms=(0,), cutoff=1.e-11, include_virtual=virtual[:count])
    result = rocis.analyze(mf, pno=selection, **opts)
    p = result['pno']
    diff = abs(result['energy_ev']-full['energy_ev'])
    print(p['pno_rank'], p['retained'], diff[0], diff.max())
```

For a GPU calculation use `from gpu4pyscf import scf` and get the
occupation array on the host before calling `np.flatnonzero`. The
`rocis` feature also exposes the selector through `electrolites.enable`.

- `atoms=(0,)` selects the first atom. `core=(0,1)` selects two
  doubly occupied **spatial MOs** instead. Both are zero-based.
  Supply exactly one selection. These orbitals generate the density.
  The donor range in `orbwin` separately controls which electrons
  can be excited. For example, use all five inner orbitals of P to
  construct the PNOs even if exciting only 2p.
- `orbwin` first restricts the candidate virtual MOs. A finite upper
  bound thus changes the density. Singly occupied spectators and
  acceptors are untouched. `rocis.matrices`, `rocis.analyze`,
  [`rocis_soc.analyze` and `l_edge`](M3_ROCIS_SOC.md) and
  [`rocis_rixs.analyze`](M3_ROCIS_RIXS.md) accept the same selector.
  Both RIXS donor windows use this one set of virtuals. Converge the
  final states as well as the intermediates.
- For a [ROKS reference](M3_ROCIS_DFT.md) pass `dftcis='default'` or
  explicit coefficients. S−1 requires [contracted closed-donor
  excitations](M3_ROCIS_LOWER.md).
  Set `virtual_fock='reference'` to use KS throughout. The default
  `'hf'` follows the observed ORCA convention and can change DFT/ROCIS
  results even if **all** virtuals survive, because the parameterized
  diagonal depends on the chosen orbitals.
- `include_virtual` optionally adds the span of named input virtual
  MOs inside the window. This Electrolites extension can protect
  diffuse or low-energy acceptors that have little core exchange.
  Check MO energies and characters before choosing them. In the
  example the first few virtual MOs are low in energy.

## Construction

Follow [Maganas, DeBeer and Neese (2018), pp. 1217–1218](https://doi.org/10.1021/acs.jpca.7b10880),
Eqs. 9–11. For real shared orbitals and a diagonal core pair $ii$ use

$$
T^{ii}_{ab}=\frac{(ia|ib)}{\epsilon_a+\epsilon_b-2F_{ii}},
\qquad
D=\frac{2a_\mathrm{core}}{N_\mathrm{core}}
  \sum_i T^{ii}(T^{ii})^\mathsf{T}.
$$

These quasi-amplitudes select a common particle space for singles.
They contribute no MP2 correlation energy. The reference spin-average
Fock gives $F_{ii}$. Use the **diagonal** of the chosen virtual Fock
in the input orbitals for $\epsilon_a$. On ROKS the HF Fock uses
the same KS determinant without another SCF solve. The density
normalization is linear in `scale`. The paper specifies 1000 and
the ORCA 7.0.0 data give an effective 2. The latter is the API default.
To use the literal paper normalization set `scale=1000.` and specify
a corresponding cutoff.

Retain $n_i > \mathrm{cutoff}$ in descending population order.
`cutoff=0` explicitly keeps all virtuals, including null directions.
For an optional union with input MOs, project them into the discarded
PNO space. Add the left singular vectors with singular values above
$10^{-9}$. This removes linear dependencies even when a requested MO
is already spanned. Diagonalize the selected virtual Fock in the
combined space. For an untruncated reference Fock keep the original
gauge to recover the full calculation. The selection never changes the SCF object.

**Atomic selection.** Project doubly occupied MOs onto orthonormalized
MINAO inner s and p shells. The default requires a majority projection
and checks the smallest squared singular value against 0.5. There are
1, 5 and 9 inner functions for Li–Ne, Na–Ar and K–Kr. Table 1 prints
Li–Be for its first row. Using 1s for B–Ne extends that row, supported
by the C, N and O controls. For other elements supply explicit cores
under the same all-electron restrictions as ROCIS.

For equivalent centers the default assignment may be ambiguous.
`CorePNO(atoms=(0,), localize=True)` identifies the joint molecular
core space across all non-H/He atoms (through Kr). It projects
the atomic functions into this space and uses the orthogonal polar
factor of the projected rows to define local cores. Only the requested
centers enter the average. This is an explicit localization convention
for the density. The original occupied orbitals still define the CI
donors. An atom-local PNO density alone does not impose a localized
core hole. Within a degenerate p shell the diagonal-pair approximation
can depend on the choice of axes.

## Output and cost

`result['pno']` contains host diagnostics, also for GPU calculations.

| Field | Meaning |
|---|---|
| `core`, `core_rotation`, `atoms`, `core_energies` | Input closed MO indices, optional transformation to selected local cores, requested centers and the resulting $F_{ii}$ in Hartree |
| `virtual`, `occupations` | Input virtual MO indices and the descending spectrum of $D$. These arrays label different bases. |
| `pno_rank`, `include_virtual`, `retained` | Rank from the cutoff, additionally requested input MOs and final rank after removing linear dependencies |
| `slots`, `rotation`, `energies` | Virtual labels in `active` and CSFs, input-to-final coefficients and final virtual energies in Hartree |
| `discarded_weight` | Trace of $D$ outside the final space. There is no error bound on excitation energies from this trace. |
| `scale`, `cutoff`, `virtual_fock`, `workspace_mb` | Density conventions and estimated selection workspace in MB |

On the host, form the final virtual columns with
`mf.mo_coeff[:, p['virtual']] @ p['rotation']`. Column `j` carries
the label `p['slots'][j]`. Indexing the original SCF coefficients by
`slots` alone gives the wrong orbitals. Use the same mapping for
transition densities. For localized cores multiply the input `core`
columns by `core_rotation`.

Batched exchange builds form $(ia|ib)$ without a four-virtual
integral tensor. `block_size` bounds the number of cores per batch.
The SCF backend supplies conventional or fitted K. The dense density
eigenproblem scales cubically with the original virtual count.
The resulting smaller CI problem still uses dense matrices.
`max_memory` checks estimates for both stages, excluding external
integral caches and library workspaces. Atomic projections, input
checks and diagnostics use the host. The pair contractions, density
diagonalization, orbital rotations and Hamiltonian use the SCF device.

## Validation

The [540 distinct ORCA 7.0.0 decks](../benchmarks/data/rocis_pno_orca7.json)
include 449 selections and 91 full-space controls. Independent SCF
calculations yielded 478 comparisons (389 PNO and 89 full). The
62 exclusions comprise 17 invalid or coreless absorbers, 12 general-spin
runs, 10 RI controls, 10 unconverged Cu²⁺ references, six omitted
absorbers, four incompatible window conventions and three ambiguous
N₂⁺ assignments. They remain visible in the audit.

- 386 of 389 PNO ranks match. All three exceptions refer to CuF₂.
  Among 4,142 reference-spin and 4,033 higher-spin gaps the maximum
  discrepancy was 0.001007 Hartree. In 475 of 478 comparisons all
  gaps differed by less than $10^{-4}$ Hartree. The maximum grouped
  length-strength difference was $8.30\times10^{-5}$.
- The 48 SOC cases cover 2,532 magnetic levels, including 36 PNO
  runs. Maximum differences were $4.25\times10^{-6}$ Hartree in
  levels, 0.000386 in grouped strengths and 0.0000246 in the sum.
  A new group starts when either adjacent gap exceeds $10^{-6}$
  Hartree. The largest strength differences at loose thresholds
  remain unresolved. These tests do not establish experimental accuracy.

### Errors against full windows

ROHF/def2-TZVP, fixed SCF orbitals and the first eight reference-spin
excitations in energy order. The table reports absolute changes in eV.
The last columns include the first 12 virtual MOs in addition to
the PNOs at $10^{-11}$, using the same cutoff as the middle columns.

| System | Full rank | PNO rank | First gap | Max of eight | Combined rank | Combined max |
|---|---:|---:|---:|---:|---:|---:|
| NH₂ | 38 | 21 | 0.0631 | 8.798 | 33 | 0.0221 |
| HCO | 60 | 41 | 0.2286 | 8.416 | 53 | 0.0214 |
| PH₂ | 40 | 35 | 0.0077 | 2.344 | 40 | <1e−9 |

For NH₂ even $10^{-16}$ kept only 35 virtuals and moved the first
gap by less than 0.000008 eV while the largest shift was 2.604 eV.
Adding eight input virtuals at $10^{-11}$ gave rank 29 and a maximum
shift of 0.066 eV. These are sorted spectra. States may reorder or
exchange intensity. The number of extra MOs needed depends on the
system. Compare intensities and assignments as well as gaps.
For B3LYP/def2-SVP at full rank, just switching to the HF virtual
gauge moved the first eight gaps by up to 0.321 eV on NH₂ and
0.375 eV on HCO. The convergence script also reports differences
against the zero-cutoff calculation in the same gauge convention.
To keep the parent operator fixed while retaining PNOs or adding
selected virtuals, use `CorePNO(..., project_dft=True)` on ROKS.
[Projection and state overlaps](M3_ROCIS_PROJECTION.md) show how to
distinguish truncation, rebuilding and changes in root character.

### CPU and GPU checks

On the same three def2-TZVP geometries, direct CPU and GPU ROHF
references gave identical virtual counts for the full window,
$10^{-11}$ and $10^{-7}$. Over eight S and six S+1 excitations the
largest CPU/GPU gap difference was below $4.0\times10^{-9}$ Hartree
and the largest length-strength difference below $3.0\times10^{-9}$.

With three CPU threads the median post-SCF wall times over three
warm runs for the full window and $10^{-11}$ were 32.5 and 20.8 ms
for NH₂, 276 and 181 ms for HCO, and 159 and 137 ms for PH₂.
These include PNO construction when requested. Synchronized GPU
runs took longer for these small windows. They shared a node with
other tests and serve only as diagnostics. GPU tests also cover
density fitting, ROKS, spin-orbit interaction and projected local
cores with additional virtuals.

### Reproduction

```bash
python -m pytest -q tests/test_rocis_pno.py
python -m pytest -q tests/test_rocis_pno_gpu.py
OMP_NUM_THREADS=1 python -m benchmarks.rocis_pno --workers 4
OMP_NUM_THREADS=3 python -m benchmarks.rocis_pno_convergence
python -m benchmarks.rocis_pno_orca --write new-inputs
```

Run each regenerated `calc.inp` in its own directory with ORCA 7.0.0.
Save `calc.out` and `calc.err`. Use `python -m benchmarks.rocis_pno_orca --read new-inputs`
to extract observations. For the 13 [orbital diagnostics](../benchmarks/rocis_pno_replay.py)
export the converged SCF `calc.gbw` with `orca_2mkl calc -molden` and
run `python -m benchmarks.rocis_pno_replay new-inputs`. Only numerical
observations and inputs are stored in the repository.
