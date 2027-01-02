# Spin-orbit ROCIS and L₂,₃ absorption

[High-spin ROCIS](M3_ROCIS.md) supplies the spin-free states. The
`rocis_soc` module mixes their spin projections with the existing
[spin-orbit mean-field operator](M2_CAS_QDPT.md). It computes
electric dipole spectra with initial-state populations. See
[ORCA 7 §5.8](https://www.faccts.de/docs/orca/7.0/manual/contents/spectroscopyproperties/rocis.html)
for the reference state-interaction approach and
[Roemelt et al. (2013)](https://pubmed.ncbi.nlm.nih.gov/23742448/)
for the parameterized DFT/ROCIS application. The default spin-free
Hamiltonian is the ab initio ROHF projection. For high-spin ROKS,
pass `dftcis` as in [DFT/ROCIS](M3_ROCIS_DFT.md). The S−1 option
requires [contracted spin flips](M3_ROCIS_LOWER.md) for closed donors.
The same SOMF operator acts on the resulting states.

## Example

The three Cu 2p orbitals in this particular CuF₂ calculation are
MOs 2 through 4, inclusive, counting from zero. Inspect the donor
orbitals again after changing geometry, charge, basis or reference.

```python
import numpy as np
from pyscf import gto, scf
from electrolites import rocis_soc

mol = gto.M(atom='Cu 0 0 0; F 0 0 1.74; F 0 0 -1.74',
            basis='def2-svp', spin=1, verbose=0)
mf = scf.ROHF(mol).run(conv_tol=1.e-12, conv_tol_grad=1.e-9, max_cycle=150)
r = rocis_soc.l_edge(mf, (2, 4), nroots=8, higher=9, temperature=300.)
lines = rocis_soc.group_lines(r)
bright = lines['f_length'] > 1.e-4
print(np.stack([lines[k][bright] for k in ('energy_ev', 'f_length', 'l3_hole', 'l2_hole')], axis=1))
curve = rocis_soc.spectrum(r, np.linspace(925., 990., 2601), fwhm_ev=.4)
```

For this example the bright groups near 939.07 and 957.95 eV have
about 99.95% L₃ and 99.70% L₂ hole character respectively. These
are unshifted model results. Absolute edge positions, convergence
with the number of retained states and the effects of core relaxation
need separate assessment. Use `from gpu4pyscf import scf` for the GPU
backend. The features interface also supports `electrolites.enable('rocis_soc')`.

## State selection and outputs

* For ordinary absorption use `rocis_soc.analyze(mf, nroots=5, higher=6)`.
  The lowest reference-spin CI root participates in state interaction
  in addition to `nroots` excitations. `higher` and `lower` select
  numbers of roots at $S+1$ and $S-1$, starting with the first in each
  sector. Both default to zero. The reference must be a converged,
  stationary, real high-spin ROHF or ROKS determinant in vacuum. Conventional
  and density-fitted integrals are supported under the
  [ROCIS restrictions](M3_ROCIS.md#example).
* Use the same `orbwin` and `lower_space` as ROCIS. For a 2p window
  `l_edge` selects only the three specified closed donors. It includes
  every singly occupied MO as an acceptor and allows virtuals through
  `acceptor_stop` (last by default). Its optional lower sector requires
  one core hole and allows at most one virtual particle. The ROHF
  default `lower_space='core'` includes all compatible occupations.
  Choose `'contracted'` to keep one projected flip per pair on ROHF
  or ROKS. See the [fixed-orbital L edges](M3_ROCIS_LOWER.md).
  It excludes valence-only excitations. Use smaller windows for many
  open shells. The dense lower block can be much larger than the others.
* By default a cutoff that splits spin-free roots less than $10^{-8}$
  Hartree apart raises an error. Use `complete_multiplets=True` to
  extend each cutoff to the end of that group. Each sector reports
  `requested_roots` and `retained_roots`. The lowest reference-spin
  state is extra. Check [root convergence](M3_ROCIS_ROOTS.md) on the
  same absorption grid as the number of retained roots grows.
* `sectors` is indexed by spin change in the order 0, +1, −1,
  omitting unrequested sectors. Its `coeff` rows use the CSF order of
  `rocis.matrices` and retain the phases used to build SOC. Row zero in
  sector 0 is the mixed spin-free ground state. `root_energy` concatenates
  the sectors relative to that root. `spin_free` repeats each root for
  $M=S,S-1,\ldots,-S$ in `labels` order. Each label is `(root, S, M)`.
* `magnetic=True` adds `magnetic`, the Zeeman operators of all levels for
  g values, magnetization and [MCD and XMCD spectra](M3_ROCIS_MCD.md).
* `hamiltonian` is `diag(spin_free) + soc`. Columns of `vectors` are
  its eigenstates with energies `energies`. Each row of `weights` sums
  the squared amplitudes over $M$ for one spin-free root.
  `ground_shift` is the spin-free lowering relative to ROHF.
  `ground_energy` also includes the shift of the lowest mixed level.
  Energies are in Hartree except `levels_cm` (relative to the lowest
  mixed level) and `energy_ev` (transition energies). Returned arrays
  are on the host.
* `initial` defaults to the lowest $2S+1$ mixed levels. Specify a count
  explicitly if the spin-free reference root is degenerate or a
  different spin lies lower. The boundary must leave at least one
  final level and cannot split a degenerate subspace. The population
  is normalized within this set at `temperature` in kelvin (default 10).
  At zero kelvin the lowest levels within $10^{-10}$ Hartree share
  equal weight. Inspect the boundary before increasing temperature.
* `initial` and `final` in the result index the two mixed levels of
  each transition. The final levels start above the populated set.
  `dipoles` contains all three mixed-state dipole matrices relative
  to the ROHF permanent dipole, including excited-to-excited elements.
  Each `dipole` row is the complex vector for one line. `f_unweighted`
  gives $\frac23(E_j-E_i)\sum_k|\mu^k_{ij}|^2$ and `f_length` includes
  the initial population. `spectrum` gives a Gaussian density per eV
  with an optional plotting shift. `group_lines` separately groups
  adjacent initial and final levels within `tol_ev`, summing strengths
  and reporting gaps between mean energies. Individual lines within
  a degenerate group depend on the eigenvector basis.


## Matrix elements

Use `method='exact'` for full Breit–Pauli SOMF, `'1e'` for the nuclear
term alone or `'ri1x'` for fitted Coulomb and one-center exchange.
The SOMF density is the full spin-summed ROHF density. Frozen
closed orbitals enter this density. Their contribution to the spin
operator between the selected states vanishes. Their contribution
to the electric dipole is a common constant. The SOMF approximation
is independent of density fitting in the spin-free Hamiltonian.

For each spatial component $z_k$, real and antisymmetric with the
relativistic prefactor included, use $i z_k s_k$ with the spin
one-half matrices. Let $D^{ab}_{pq}$ denote a transition density
for creating $p,a$ and removing $q,b$ between highest weights.

* Within one spin $S>0$, contract $z_k$ with
  $(D^{\alpha\alpha}-D^{\beta\beta})/(2S)$ and multiply by $iS_k$.
  Within the singlets this block vanishes. For the dipole, use the
  spin sum and the identity on spin projections.
* For adjacent spins, contract the higher-spin bra and lower-spin ket
  via $D^{\alpha\beta}$. Match the spectator determinants left after
  removing an alpha and a beta electron respectively. The existing
  [CAS state-interaction](M2_CAS_QDPT.md) spin tensors reconstruct all
  projections from these three components. The relative phase for
  mapping ascending mask indices to descending PySCF CI strings is
  $(-1)^{N-1}$ for the spin flip, with $N$ active electrons. The
  reverse block follows by Hermitian conjugation. Larger spin changes
  vanish for this one-body operator.

This builds selected determinant matrices directly. The production
path never allocates a full CI array. Diagonalize the sum of the
spin-free energies and SOC, including the initial CI state. Transform
the entire electric dipole matrix with the same eigenvectors. Setting
`soc_scale=0` recovers spin-free energies and absorption after summing
degenerate components.

## Core spinors and hole character

In a spherical 2p shell the $j=1/2$ and $j=3/2$ electrons define the
L₂ and L₃ channels. Multiplets can redistribute intensity between
the edges ([de Groot et al.](https://research-portal.uu.nl/en/publications/differences-between-lsub3sub-and-lsub2sub-x-ray-absorption-spectr-2/)).
For a molecular diagnostic, diagonalize the **unscaled** six-spinor
core SOC matrix in the three specified spatial orbitals. Use the
lowest two and remaining four electron spinors as the two projectors.
A closed shell has zero holes. In a mixed state $I$, the count for
projector $P$ is

$$
 n_h(P,I)=\mathrm{Tr}\,P-\langle I|\sum_{pq}P_{pq}a_p^\dagger a_q|I\rangle .
$$

Decompose the time-reversal invariant projector into a real scalar
and three spin components and reuse the contractions above.
`core_spinor_energy` gives the six one-body eigenvalues. `l2_hole`
and `l3_hole` sum to `core_hole` for every mixed level. The total can
be fractional when the reference mixes with core excitations.
`group_lines` averages hole character over each final subspace. These
counts describe wavefunction character. They do not provide a unique
partition of oscillator strength. Verify the shell independently.
A gap below $10^{-10}$ Hartree between the second and third spinors
is rejected. Use `resolve_core=False` for energies and absorption alone.

In the special case of a filled 2p shell and a single valence s
electron, stop the acceptor window at that s orbital. The six excited
states form a $2p^5s^2$ configuration with the electron SOC sign
reversed for a hole. For $\zeta=\|z\|_F/\sqrt6$ the shifts are
$-\zeta/2$ four times and $+\zeta$ twice. The two groups have
a 2 to 1 ratio in summed dipole strength $f/\Delta E$. Tests verify
both statements and the hole assignments with both SOC operators.
The unshifted def2-SVP splittings using exact SOMF are 0.14555 eV (Na),
0.24028 eV (Mg⁺), 0.37837 eV (Al²⁺) and 21.84638 eV (Zn⁺).

## Checks and computational cost

Run `python -m pytest tests/test_rocis_soc.py` and, on a GPU node,
`python -m pytest tests/test_rocis_soc_gpu.py`. Six small determinant
calculations embed the computed roots in full CI strings, construct
every $M$ component by spin lowering and explicitly apply the spin
operators. They check every SOC matrix element and the mixed dipoles.
The [ORCA 7 comparison](ORCA7_DISCREPANCIES.md#rocis-spin-orbit-coupling-and-l-edge-absorption)
documents the 220 executable controls and the separate diagnostic
cases. The test suite also checks thermal populations, orbital rotations,
the zero-coupling limit and complete multiplet boundaries.

The SCF device handles the spin-free solve, operator contractions,
complex eigensolve and moment transformation. Determinant enumeration,
spin tensors, the small 2p spinor decomposition and thermal averaging
use the host. `somf_device='auto'` selects the exact two-electron
backend separately, using the host below 200 AOs. The dense workspace
estimate includes quadratic storage in the total number of magnetic
sublevels. SCF and SOMF integral caches, Python objects and solver
buffers require additional memory. [Core PNOs](M3_ROCIS_PNO.md) can
reduce the virtual rank in every sector. X2C, ECPs and spin-dependent
transition operators remain outside this interface. For general-spin
references use [`gs_rocis_soc`](M3_ROCIS_GENERAL_SOC.md). The [RIXS module](M3_ROCIS_RIXS.md)
uses the complete dipole matrix from this state interaction.

### Two small timings

Use `python -m benchmarks.rohf_cis_cost ph2 --soc` or replace `ph2`
with `ch2`. Add `--gpu`, `--gpu --fast`, `--fit` or `--gpu --fit`.
Each process performed two SCF plus SOC runs after imports and device
initialization, synchronizing the GPU at stage boundaries. The node
had AMD EPYC 7763 CPUs (four threads per run) and NVIDIA A100-SXM4-40GB
GPUs (one per GPU run). PH₂/def2-SVP uses 118 and 57 CSFs and 72 mixed
levels for 2p absorption. CH₂/def2-TZVP uses 653, 114 and 541 CSFs and
57 mixed levels for valence absorption including the complete lower
sector. The table gives seconds and process-level peak memory in MiB.
The first two timings are end to end. All stages use the second pass.

| System | First | Second | SCF | Prepare | Roots | SOMF and dipole integrals | Mix | Holes | Host RSS | GPU |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| PH₂ CPU | 1.186 | .191 | .074 | .007 | .030 | .073 | .004 | .003 | 120 | — |
| PH₂ GPU | 10.201 | 6.411 | 5.707 | .575 | .036 | .071 | .011 | .009 | 1286 | 1608 |
| PH₂ GPU fast | 3.834 | .819 | .497 | .190 | .036 | .073 | .013 | .009 | 1279 | 2160 |
| PH₂ CPU DF | .507 | .203 | .088 | .004 | .029 | .074 | .004 | .003 | 128 | — |
| PH₂ GPU DF | 2.180 | .499 | .300 | .076 | .035 | .069 | .011 | .008 | 1271 | 612 |
| CH₂ CPU | 1.724 | 1.503 | .109 | .039 | 1.101 | .193 | .062 | — | 191 | — |
| CH₂ GPU | 21.878 | 19.498 | 16.445 | 1.991 | .856 | .175 | .031 | — | 1290 | 1724 |
| CH₂ GPU fast | 6.338 | 2.678 | .792 | .818 | .859 | .177 | .032 | — | 1350 | 2282 |
| CH₂ CPU DF | 1.639 | 1.357 | .095 | .011 | 1.011 | .178 | .061 | — | 185 | — |
| CH₂ GPU DF | 2.955 | 1.528 | .329 | .139 | .850 | .177 | .033 | — | 1286 | 656 |

Preparation includes spin-free integrals. Roots includes Hamiltonian
assembly and diagonalization. Mix includes all spin projections, SOC
diagonalization and dipole transformation. Thermal averaging took less
than 0.2 ms. Device memory was sampled by PID every 20 ms. These timings
predate retaining a host copy of the selected CSF coefficients.
The CPU was faster overall on both systems. In the paired second passes
with matching integral approximations the largest transition energy
difference was $1.12\times10^{-9}$ Hartree. The largest strength
difference after summing initial levels and pairing the final Kramers
partners of PH₂ was $1.21\times10^{-10}$. Individual PH₂ lines differed
by up to 0.00227 from rotations within degenerate pairs. Switching
the SCF and ROCIS integrals on CPU from conventional to fitted changed
the gaps by up to $2.89\times10^{-4}$ Hartree.
