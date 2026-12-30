# Spin-traced DMRG-NEVPT2 densities

[DMRGNEVPT2](M4_DMRG_NEVPT2.md) exposes unrelaxed one-body
expectation values for SC and FIC and state and transition densities
for the Van Vleck problem. These are fixed-orbital properties. They
exclude the response of the orbitals, the MPS and the amplitudes to a
field. For spin-resolved results from a determinant reference, see
[the spin-string implementation](M4_NEVPT2_DENSITY.md).

## Use

With a converged two-root `mc` as in the
[energy example](M4_DMRG_NEVPT2.md#example), run

```python
from electrolites import dmrg_density
from electrolites.dmrg_nevpt2 import DMRGQDNEVPT2

qd = DMRGQDNEVPT2(mc, contraction="sc", backend="cpu",
                  keep_rdm4=True, h_class="store")
qd.kernel()
p = qd.pts[0]
d = dmrg_density.density(p, kind="fic")
print(d.dipole(), d.norm, d.occupations)
print(dmrg_density.density(p, kind="sc").dm1_ao)

ref = dmrg_density.state_densities(qd)
print(ref.e_tot, ref.dipole()[0, 1])
print(ref.natural_orbitals(1)[0])
pt = dmrg_density.state_densities(qd, order="full")
print(pt.gram, pt.dm1_ao[0, 1])
```

The energy example uses a closed shell. The same calls support an
open shell in one spin sector. Dipoles use e bohr and include the
nuclear term on the diagonal. Matrices use the convention
`dm1[i,j,p,q]` $=\langle i|E_{qp}|j\rangle$. The two directions of a
transition are transposes. Individual transition signs depend on the
state phases.

`backend="gpu"` uses device contractions, while block2 generates the
active densities on the CPU. `keep_rdm4=True` retains the ordered
four-body tensor for each root on the host between the energy and
property steps. By default the energy releases it and a subsequent full
property calculation regenerates it. A full transition needs one
additional four-body tensor at a time. Include this cost in the
[active-size budget](M4_DMRG_NEVPT2.md#resource-limits-and-derivation).
For the revised CAS vectors alone the class H energy can be processed
in blocks. The other choices require stored amplitudes.

## Definition

For each external pattern $P$ let $O_P$ be its ordered product of
spin-free generators. The first-order vector is
$|1_i\rangle=\sum_P t_{Pi}O_P|0_i\rangle$. The amplitudes follow the
same SC or FIC subspace solve as the energy. Each term in
$\langle 0_i+1_i|E_{qp}|0_j+1_j\rangle$ has at most four free active
generators after contracting the filled core and empty virtual spaces.
The implementation uses [spin-free reductions](../electrolites/mrpt2_sym.py)
and the ordinary or transition MPS densities. No cumulant approximation
is used. All external indices in the amplitudes rotate to the first
root's orbital frame. The active orbitals stay fixed. Closed frozen
orbitals contribute two electrons apiece to each diagonal state density.

For `density` the default is the normalized expectation value in
$|0_i\rangle+|1_i\rangle$. `normalization="expanded"` retains terms
through second order in that vector. `order="first"` keeps just the
reference and linear terms. See the
[state-specific definitions](M4_NEVPT2_DENSITY.md#definition).

For `state_densities` let $U$ contain the Van Vleck eigenvectors,
$X$ the columns $|0_i\rangle$, $Y$ the columns $|1_i\rangle$, and
$G=Y^\mathsf T Y$. All $X^\mathsf T Y$ elements vanish by external
occupations. The code evaluates $G$ by an independent overlap
contraction, checking its diagonal against the first-order norms.

| `order` | Operators before the rotation by $U$ |
|---|---|
| `reference` | $D_0=X^\mathsf T E X$. This default uses the revised CAS vectors. |
| `first` | $D_0+X^\mathsf T E Y+Y^\mathsf T E X$ |
| `full` | $S^{-1/2} D S^{-1/2}$ with $D=(X+Y)^\mathsf T E(X+Y)$ and $S=I+G$ |
| `expanded` | $D-(G D_0+D_0 G)/2$ |

Every row then uses $U^\mathsf T D_\mathrm{row} U$. Normalizing
individual columns alone would leave nonzero transition traces. For
the two-root H₄ example with two active electrons the SC
$G_{01}$ magnitude was $1.78\times10^{-4}$. In tests an independent
singular-value decomposition of the explicit full vectors gives the
same orthonormal frame, up to phases. The full density is an expectation
in a normalized truncated wavefunction. Even the expanded result omits
terms involving the second-order wavefunction. Only `reference` is used
in the comparisons to ORCA's QD population analysis.

The definitions use [ORCA 7 `3.18.10 and the QD section](https://www.faccts.de/docs/orca/7.0/manual/contents/modelchemistries/NEVPT2.html)
for the reference checks, and [Hayashi et al.](https://doi.org/10.26434/chemrxiv-2024-7zqx1)
for the Van Vleck Hamiltonian. The other three choices are explicit
expectations or truncations defined here.

## External controls

The [archive](../benchmarks/data/dmrg_density_orca7.json) uses
distorted H₄ to H₈ chains in 6-31G. Each chain has four active orbitals,
with three electrons for doublets and four for singlets. All calculations
for a chain read the same converged HF orbitals at fixed geometry with
`NoIter MORead`. ORCA 7.0.0 accepts the QD calculation with CSFCI and
SC. On these inputs it rejects QD with DMRGCI and QD with FIC during
option checking. The local solver checks both contractions against
explicit determinant wavefunctions, including the signed off-diagonal
matrix in a common orbital frame.

For the two-root SC problem at `order="reference"`, the largest energy
difference over ten states was 2.72e−10 Eh. Permanent dipole components
differed by at most 1.67e−8 e bohr. Maximum differences in transition
components after matching one phase per state pair and in natural
occupations were 4.47e−6 e bohr and 4.99e−6, respectively. Both are
printed to five decimal places. For state-specific FIC, the first-order
dipoles and occupations agreed within 6.1e−9 e bohr and 5.1e−9.

### A two-hole diagnostic

In class `E` the operators are $E_{ti} E_{aj}$, with $i,j$ correlated
inactive orbitals, $t$ active and $a$ virtual. Interchanging the
two holes only in the amplitude tensor changes the first-order
wavefunction if the inactive orbitals are distinct. With zero or one
inactive orbital (H₄–H₆), full density dipoles differ from the CSFCI
archive by at most 9.3e−10 e bohr. H₇ and H₈ each have two inactive
orbitals. The following maximum absolute differences compare the spin-free
MPS result to the ordinary spin-string calculation and a diagnostic with
the hole indices interchanged. The last two columns compare each
determinant calculation to ORCA.

| Case | Class E order | AO density vs MPS | Dipole vs ORCA (e bohr) | Occupations vs ORCA |
|---|---|---:|---:|---:|
| H₇ | ordered | 3.7e−15 | 4.11e−4 | 7.28e−5 |
| H₇ | swapped | 1.22e−3 | 4.43e−9 | 4.93e−9 |
| H₈ | ordered | 9.2e−15 | 2.16e−4 | 5.12e−5 |
| H₈ | swapped | 3.35e−4 | 7.68e−9 | 5.00e−9 |

This extends the [water and methylene tests](M4_NEVPT2_DENSITY.md).
Both correct operator contractions retain the two labels. The
diagnostic agrees with the external values for two more spin sectors,
consistent with the earlier hypothesis about the density. A match
cannot establish the internal implementation of the external program.

### BLOCK and the full density

For each of H₄, H₅ and H₆, the [probe inputs](../benchmarks/dmrg_density.py)
use `StartM=MaxM=nevpt2_MaxM=64` and sweep tolerance 1e−12. The
single-keyword comparison `min` versus `fo` requests `Density Unrelaxed`
or `Density FirstOrder` inside `PTSettings`. Each row summarizes three
independent ORCA 7.0.0 runs.

| Label | Density | Other controls | Successful exits |
|---|---|---|---:|
| base | none | energy only | 3 |
| fo | first | defaults | 3 |
| min | full | defaults | 0 |
| foNat | first | `NatOrbs`, `KeepDens`, zero D3/D4 thresholds, extra printing | 3 |
| plain | full | same settings as foNat except `NatOrbs` | 0 |
| nat | full | same settings as foNat | 0 |

Each unsuccessful run returned status 11. The last progress message
was `Incorizing ADC` after the BLOCK contractions. The first-order
runs completed this stage and the full CSFCI controls succeeded.
These observations locate the combination that triggers the exit.
They do not determine a cause. The archive records termination and
last stage without making a crash a requirement for future runs.

## Reproduction

```sh
python -m pytest -q tests/test_dmrg_density.py tests/test_nevpt2_density.py
python -m benchmarks.dmrg_density
python -m benchmarks.dmrg_density --gpu
```

The following optional commands reproduce the external controls, including
the exit probes. Use a fresh scratch folder. Disable core dumps on a
shared filesystem. Collection verifies the decks and HF seeds before
updating the archive.

```sh
ulimit -c 0
python -m benchmarks.dmrg_density --run "$SCRATCH/dmrg-properties" --orca /path/to/orca
python -m benchmarks.dmrg_density --collect "$SCRATCH/dmrg-properties"
```
