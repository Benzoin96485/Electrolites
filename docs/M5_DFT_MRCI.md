# DFT/MRCI

Roadmap item G13 in the [development plan](Electrolites_Next_Development_Plan.md).
ORCA 7.0.0 manual §5.36, pp. 1252–1253, describes a serial exporter for
a separate DFT/MRCI program. The ORCA comparison below covers that exporter.
The manual recommends a restricted BHLYP calculation with a correlation
fitting basis and flags this interface as unmaintained.

Electrolites also provides an [independent R2016
solver](../electrolites/dftmrci.py). It accepts the imported files or a
native BHLYP calculation. The independent numerical comparison for that
model uses GRaCI. For a perturbative alternative with a rectangular
external-to-reference block, see [DFT/MRCI(2)](M5_DFT_MRCI2.md).
[p-DFT/MRCI](M5_DFT_MRCI_PRUNED.md) uses that block for importance
estimates, then diagonalizes a smaller variational Hamiltonian.

## Exchanging the ORCA 7 files

```python
from pyscf import gto, dft
from electrolites import dftmrci_io as io

mol = gto.M(atom='O 0 0 0; H 0 -.757 .587; H 0 .757 .587', basis='def2-svp')
mf = dft.RKS(mol, xc='bhandhlyp').run(conv_tol=1e-11)
data = io.from_rks(mf, 'def2-svp-ri')
text, binary = io.write_interface('water', data)
restored = io.read_interface(text)  # also accepts the prefix 'water'
assert restored.max_eri_error() < 1e-10
```

The [interface module](../electrolites/dftmrci_io.py) uses PySCF AO conventions
in memory. Give it a converged canonical BHLYP RKS result, with occupied orbitals
first, and specify the RI-C basis separately from any SCF density fitting.
`backend='gpu'` uses CuPy for the two AO-to-MO contractions. PySCF on the CPU
constructs the three-centre integrals and Coulomb metric in both modes.
All file I/O and the returned arrays are on the host.

Supported files have a complete, real, closed-shell C1 orbital set, point
nuclei, all-electron spherical basis sets through g, and an empty ECP section.
The optional `$AUXBASIS` section records the RI-C expansions. ORCA includes
it in the default RIJCOSX cases tested below and omits it with `NoRI` even
though a separate RI-C transformation still runs. Use `include_aux=False` to
write that variant. The writer expands general contractions into separate
shells and uses the primitive factors of $1,x,xy,xyz,xxyz$ for s through g.
Coordinates are in bohr and energies are in hartree.

| File field | Observed convention |
|---|---|
| `$MOLECULAR_ORBITAL_COEFFICIENTS` | Five columns per block, rows indexed by AO, p in x,y,z order |
| `$OVERLAP_MATRIX` | AO indices on both axes, six columns per block, p in z,x,y order |
| d, f, g in both matrices | $m=0,+1,-1,+2,-2,\ldots$, phases opposite to PySCF for $\lvert m\rvert=3,4$ |
| `$ONE_ELECTRON_MATRIX` | $C^T(T+V_\mathrm{nuc})C$ in the MO basis, six columns per block |
| `$INDEX_ENERGY_OCC_IRREP` | Zero-based indices, orbital energies, occupations, irrep 0 |
| `*.bkji` | Two little-endian int32 values $n_\mathrm{MO},n_\mathrm{aux}$, then little-endian float64 with auxiliary index fastest |

For $i\ge j$, row $i(i+1)/2+j$ of `bkji` is the vector $B_{ij}$.
The physical comparison is $(ij|kl)_\mathrm{RI}=B_{ij}B_{kl}^T$ since a
rotation of the auxiliary basis leaves this quantity unchanged.
Reading checks dimensions, finite values, electronic occupations, nuclear
repulsion, AO overlap, $C^TSC$ and the one-electron matrix. The binary header
alone cannot detect two different calculations of equal size. Use
`data.max_eri_error()` for a separate blocked check of **every** fitted
integral against a new PySCF fit. Pass an explicit basis such as
`data.max_eri_error('def2-svp-ri')` when the text omits auxiliary shells.
The comparison costs $O(n_\mathrm{MO}^4 n_\mathrm{aux})$.

## Evidence from ORCA 7.0.0

[Seven original runs](../benchmarks/data/dftmrci_orca7.json) include two
hydrogen atoms at 0.74 Å, water, formaldehyde, and a hydrogen fluoride bond
off every Cartesian axis. The latter tests discriminate p order and high
angular momentum phases. All maximum errors below are absolute. The first
column of errors shows the consequences of multiplying the two stored
matrices directly. The second uses the documented index transformations.
The last column compares the ORCA pair Gram matrix against a new PySCF RI-C
fit using the orbitals from that file.

| Molecule | Orbital basis | RI-C basis | Raw $C^TSC-I$ | Mapped $C^TSC-I$ | RI error (Eh) |
|---|---|---|---:|---:|---:|
| H₂ | def2-SVP | def2-SVP/C | 15.803 | 4.89e-15 | 1.19e-11 |
| H₂O, default and NoFrozenCore | def2-SVP | def2-SVP/C | 6.862 | 9.77e-15 | 2.29e-11 |
| H₂CO | def2-SVP | def2-SVP/C | 11.270 | 8.89e-15 | 3.24e-11 |
| HF | def2-SVP | def2-SVP/C | 0.909 | 1.04e-14 | 1.34e-11 |
| HF | def2-TZVP | def2-TZVP/C | 2.072 | 8.89e-15 | 5.03e-11 |
| HF | def2-QZVP | def2-TZVP/C | 77.336 | 1.90e-13 | 1.15e-9 |

Both water files, text and binary, are byte-identical between the two core
settings. No frozen-core shift is evident for this interface. The different
p orders explain the large raw metric errors without assuming an ORCA
physics error. All rewritten numerical matrix and orbital table rows match
the original ORCA rows after trimming whitespace at the ends, and the
rewritten binary files match byte for byte. The independent $h_\mathrm{core}$
check differs by at most $3.68\times10^{-9}$ Eh. Verification covers the
files and their contents. The separately distributed Marian-group executable
has not been exercised.

The native replay makes new PySCF BHLYP orbitals using its default grid
and conventional four-centre SCF integrals. Across the seven runs, absolute
SCF energy differences reach $4.64\times10^{-5}$ Eh and HOMO/LUMO energy
differences reach $1.12\times10^{-4}$ Eh. These include SCF grid, RIJCOSX,
basis input precision and convergence differences. The same-orbital checks
above isolate the transformation and file conventions.

```bash
python -m pytest -q tests/test_dftmrci_io.py
python benchmarks/dftmrci_orca7.py
# Optional fresh ORCA comparison in a new directory
python benchmarks/dftmrci_orca7.py --inputs "$scratch"
for folder in "$scratch"/*; do
    (cd "$folder" && "$ORCA_PATH/orca" calc.inp > calc.out)
done
python benchmarks/dftmrci_orca7.py --extract "$scratch"
```

## Selected, spin-adapted DFT/MRCI

```python
import numpy as np
from electrolites import dftmrci

# Use the 'data' object above, or io.read_interface('calc') after an ORCA run.
singlet = dftmrci.kernel(data, 4, 4, nroots=4)
triplet = dftmrci.kernel(mf, 4, 4, nroots=4, spin=1, auxbasis='def2-svp-ri')
print(singlet.e_tot, singlet.excitation_ev, singlet.oscillator_strength())
print(triplet.e_tot[0] - singlet.e_tot[0])  # T1-S0, hartree
print(singlet.rdm1(1), singlet.dipole(0, 1), singlet.reference_weight)
curve = singlet.spectrum(np.linspace(0., 15., 3001), fwhm=.15)
```

The two positional arguments after the input are the number of active
orbitals and the number of active electrons. Use integer `spin` equal to
$S$. By default the CAS spans the highest occupied and lowest virtual
orbitals. Supply `refs` for a list of active-space spatial occupations,
for example `[[2, 0], [1, 1]]` for a two-orbital, two-electron reference.
The first `frozen` occupied orbitals and orbitals at or above the
zero-based index `nmo` cannot change occupation. Orbitals fixed in all
selected configurations at their anchor occupations cancel algebraically
in the normal-ordered Hamiltonian. They still contribute to state
densities and permanent dipoles.

The returned `e_tot` and `e_ref` include the BHLYP anchor energy.
`excitation_ev`, the absorption oscillator strengths, and the Gaussian
spectrum refer to the lowest root **of the requested spin** by default.
An optional `initial` selects a different root for absorption. The
spin-summed MO density is $D^{ij}_{pq}=\langle i|E_{pq}|j\rangle$.
Dipoles use the molecular coordinate origin, are in atomic units and
include nuclear charges on the diagonal. The length-gauge stick strength
is $2(E_j-E_i)|\boldsymbol\mu_{ij}|^2/3$. Each Gaussian integrates to
the corresponding strength. All root indices start at zero.

### Hamiltonian

The equations are those of [Lyskov, Kleinschmidt and Marian, J. Chem. Phys.
144, 034104 (2016)](https://doi.org/10.1063/1.4940036), Eqs. (6)–(10).
An [author's reprint](https://www.theochem.hhu.de/fileadmin/redaktion/Fakultaeten/Mathematisch-Naturwissenschaftliche_Fakultaet/Chemie/Theo_Chem/Abschlussarbeiten/Lyskov.Igor_Diss.pdf#page=63)
contains the derivation and Table II. The constants below retain the
additional digits in the [public parameter table in GRaCI](https://github.com/schuurman-group/graci/blob/255e2c06196709bf2f69bd7557465f32bbea2b4d/graci/dep/bitci/src/common/include/dftmrci_param.f90).

| `model` | $p_J$ | $p_F$ | $p_1$ | $p_2$ (Eh⁻¹) | Window (Eh) |
|---|---:|---:|---:|---:|---:|
| `r2016` | 0.507894 | 0.355895 | 0.568168 | 1.788 | 1.0 |
| `r2016_short` | 0.503506 | 0.368122 | 0.579809 | 2.187 | 0.8 |

Let $n^0$ be the closed-shell anchor, $\Delta=n-n^0$, $h=\max(-\Delta,0)$
and $a=\max(\Delta,0)$. The fitted MO integrals yield $J_{ij}=(ii|jj)$
and $K_{ij}=(ij|ji)$. Form a Slater–Condon Hamiltonian using

$$
h^\prime_{pq}=\delta_{pq}\epsilon_p-\sum_i n_i^0
\left[(pq|ii)-\tfrac12(pi|iq)\right].
$$

Subtract the expectation at the anchor. This replaces the full HF Fock
matrix of the normal-ordered problem by the diagonal KS energies, including
zeroing the off-diagonal Fock contribution. Each determinant receives the
diagonal correction

$$
-\frac{p_J}{2}\left[\Delta^T J\Delta-\sum_i|\Delta_i|J_{ii}\right]
-p_F\left[\tfrac12 h^T K a+
\sum_{i\in O_\alpha,j\in O_\beta}K_{ij}\right].
$$

Here $O_\alpha$ and $O_\beta$ are singly occupied orbitals. For these
orbitals the structural factor $E_{ij}E_{ji}$ equals one minus the spin
permutation. It contributes one on opposite-spin determinant diagonals.
Off-diagonal spin couplings of the same spatial occupation are multiplied
by $1-p_F$. We project each occupation block from $M=S$ onto the exact
$S(S+1)$ eigenspace. The interaction of two **different** occupations
is damped by

$$
f(\Delta E)=\frac{p_1}{1+x\arctan x},\qquad
x=(p_2\Delta E)^5 ,
$$

where $\Delta E$ is the difference of corrected CSF means, each the
trace of a spin-projected diagonal block divided by its dimension.
This definition is invariant to CSF rotations within that block.

### Configuration selection and scope

We diagonalize the reference space first. Keep every reference occupation
and add spin-allowed single and double promotions from each reference
when $\Delta\cdot\epsilon < E^\mathrm{ref}_\mathrm{highest}
-E_\mathrm{BHLYP}+\delta E_\mathrm{sel}$. This test occurs before
building the correlated CI matrix. With `ddci2=True` the sum of holes
in always-doubly-occupied reference MOs and particles in always-empty
reference MOs may not exceed two. The default uses the SD union.
`window` overrides the fitted energy cutoff for convergence studies.
`window=np.inf` recovers the full chosen promotion space. A finite window
requires at least as many reference CSFs as requested roots. Holding
the other parameters fixed yields nested spaces as the window grows.
Changing to `r2016_short` changes **both** the fit and the window.

The default is a single pass from a specified CAS or list. The optional
`max_rank` counts electrons promoted above the occupied KS space,
including in the reference. The reference builder groups each spin
string by its virtual occupation count before forming compatible
products. For instance, `max_rank=1` reduces a singlet CAS(20,20)
from $\binom{20}{10}^2$ determinants to 201 before any SD generation.
The SD builder visits each distinct one-hole or two-hole occupation
once, with possible particle additions sorted by orbital energy.
Moving back into a fully occupied site requires a compensating removal,
so the resulting configuration was already covered at lower order.
The strict energy test is repeated on the final occupations with
accurate summation for near-boundary cases.

### Larger spaces and reference refinement

Install the `selected-ci` extra for the Numba kernels. For example,
the following computes the six lowest singlets of a slightly distorted
hexatriene. The benchmark provides geometries and settings for each
chain length.

```python
from benchmarks.dftmrci_polyenes import geometry

mol = gto.M(atom=geometry(6), basis='def2-svp')
mf = dft.RKS(mol, xc='bhandhlyp').density_fit(auxbasis='def2-svp-ri')
mf.diis_space = 14
data = io.from_rks(mf.run(conv_tol=1e-11), 'def2-svp-ri')
settings = dftmrci.Refinement(max_cycles=2, criterion='csf', amplitude=.055)
states = dftmrci.kernel(data, 6, 6, nroots=6, engine='links', max_det=100_000,
                       nmo=int((data.mo_energy < 1.).sum()), max_rank=8,
                       refinement=settings)
for step in states.history:
    print(step.nref, step.ncsf, step.reference_weight, step.matched_weight)
print(states.stop_reason, states.excitation_ev, states.oscillator_strength())
```

`Refinement()` selects a new reference occupation if its amplitude
reaches the threshold in any requested root. The default amplitude
is the Euclidean norm over all CSFs of the occupation, invariant to
rotations among those CSFs. `criterion='csf'` uses the largest individual
coefficient magnitude in a genealogical basis and requires the links
engine. It depends on spin coupling order. If necessary the threshold
falls to the largest value that retains enough reference CSFs. All
occupations retain their complete target-spin block. The new reference
is diagonalized and the energy window applied again. `nested=True`
keeps all previous references and selected configurations as well,
including any beyond the new selection limit. Only this nested option
guarantees nonincreasing ordered Ritz energies between refinements.

After at least one reference update, `target_weight` checks the smallest
**squared** norm projected onto the current reference among all roots.
The default is 0.9. `stop_reason` distinguishes reaching this target,
unchanged or repeated reference lists, exhausting `max_cycles` and the
default single pass. A stationary list can miss the target. The returned
roots always follow energy order. Each step records the signed overlap
matrix between successive determinant expansions and the one-to-one
assignment maximizing the sum of squared overlaps. Embedding both
expansions in the full MO basis accounts for signs from inserting a fixed
occupied orbital between changing ones. `left.overlap(right)` also works
across engines for two results with the same spin and same `Interface`
instance. Individual eigenvectors have arbitrary phases. Inspect the
whole overlap submatrix for a degenerate manifold. The assignment
diagnoses changes among the computed roots and cannot recover states
that leave that set.

### Hamiltonian construction and cost

`engine='residue'` uses common $N-1$ and $N-2$ strings, a full four-index
MO tensor and the numerical spin eigenspace. It supports 32 changing
orbitals. [`engine='links'`](../electrolites/_dftmrci_links.py) supports
128 changing orbitals. It couples the ordered unpaired sites sequentially
using spin one-half Clebsch–Gordan coefficients, rephases the determinants
to alpha-then-beta order and uses one spin tree per number of open sites.
The default `auto` prefers this engine above 1,500 determinants or 32
changing orbitals. To exceed the default `max_det=8000` safety bound,
raise it explicitly.

The links engine stores two-electron integrals as an orbital-pair Gram
matrix of dimension $m(m+1)/2$ for $m$ changing orbitals. Same-spin
replacements hold the other string fixed. Opposite-spin doubles use
the intersection of the single-replacement lists for both spins with
the actual determinant list. This includes the exchange between two
open-shell assignments of the same occupation. Signed one-electron
links survive even when the Hamiltonian coupling vanishes. They are
reused for every state and transition density. The algorithm uses
the [shared determinant](../electrolites/_determinant_bits.py) bit operations and
thread pool with multiword occupation strings.

Rows are processed in slabs of complete occupations, normally up to
256 determinants per slab. The two spin projections are applied before
retaining a slab. If the reference comprises at least one third of
the final determinants and both builds use links, its spin-adapted
matrix and transition lists are reused. The orbital ordering and
frozen-pair phases are updated. The missing reference-to-external
block follows from the transpose of the new external rows.

The selected CSF matrix remains in memory in CSR form. With 32-bit
indices it needs about $12\,\mathrm{nnz}+4(N_\mathrm{CSF}+1)$ bytes.
Transient slabs, the packed Gram matrix, projectors and transition lists
add to this. String-neighbour discovery is quadratic in the numbers of
distinct alpha and beta strings. Large single-occupation spin blocks
are also expensive and a dense tree above eight million entries is
rejected. These limits matter independently of the determinant guard.
For up to 400 CSFs or when at least a third of all roots are requested,
the solve is dense. Otherwise the CPU uses Lanczos with threaded
nonzero-balanced row slabs for large matrices. `backend='gpu'`
offloads the Gram product and the dense or sparse solve to CuPy, in
addition to the native AO-to-MO transform. Host residuals are checked
for all returned eigenpairs. Selection, spin adaptation, row construction
and density contractions use the CPU. There is no perturbative external
correction, spin-orbit mixing or open-shell KS anchor here.

### Validation

1. Feeding all seven ORCA files to the Electrolites solver and replacing
   only the RI-C factors by a new PySCF fit changes the four lowest
   singlet energies by at most $1.86\times10^{-12}$ Eh and the oscillator
   strengths by $8.62\times10^{-13}$. The [file archive](../benchmarks/data/dftmrci_orca7.json)
   labels these **Electrolites** results explicitly. Water gives singlet
   energies of 8.25660, 10.15457 and 10.63129 eV above the ground state.
2. [CPU tests](../tests/test_dftmrci.py) check the two-orbital analytic
   singlet and triplet formulae for both parameter sets. Switching off the
   empirical terms in asymmetric H₄ reproduces spin-classified PySCF FCI
   energies and densities for the same normal-ordered Hamiltonian. A
   pair of inequivalent H₂ fragments separated by 30 Å gives a degenerate
   triplet-pair manifold for $S=0,1,2$ within $2\times10^{-10}$ Eh.
   Other tests cover nested windows, reduced reference lists, DDCI2,
   orbital phases, auxiliary rotations, trace identities and spectra.
3. [CUDA tests](../tests/test_dftmrci_gpu.py) compare formaldehyde CPU
   and A100 energies within $10^{-10}$ Eh for both spin sectors and
   exercise an actual GPU4PySCF water calculation, export and readback.
4. [GRaCI at revision 255e2c0](https://github.com/schuurman-group/graci/tree/255e2c06196709bf2f69bd7557465f32bbea2b4d)
   supplied [12 independent double-precision calculations and three
   screening controls](../benchmarks/data/dftmrci_graci.json). Each uses
   a single unpruned reference iteration and a C1 BHLYP/def2-SVP reference.
   Here the SCF also uses def2-SVP-RI for density fitting, as in the
   independent program. The two solvers share PySCF SCF and integral
   machinery. They use separate CSF construction, Hamiltonian, diagonalization
   and property routines. Across H₂O, H₂CO, twisted ethene and H₄ all
   27–564 CSF dimensions agree. The maximum total energy difference is
   $1.15\times10^{-10}$ Eh and the maximum oscillator-strength difference
   is $7.72\times10^{-9}$.

Two selection controls are significant. The [GRaCI backend](https://github.com/schuurman-group/graci/blob/255e2c06196709bf2f69bd7557465f32bbea2b4d/graci/dep/bitci/src/ci/init/initci.f90#L176-L185)
freezes virtuals at 1 Eh even with a higher transformation cutoff.
Raising `mo_cutoff` from 1 to 2 Eh transforms 9 versus 17 water MOs
and retains the same 35 triplet CSFs and roots. Explicit `nmo` in
Electrolites permits including both additional allowed CSFs. The DDCI2
option reduces the formaldehyde singlet dimension from 202 to 185 and
the ethene triplet dimension from 564 to 556. We match it explicitly.

The largest difference in absolute transition dipole components is
$6.56\times10^{-6}$ a.u. for twisted ethene. A separate build changed
only the [GRaCI threshold for storing off-diagonal matrix elements](https://github.com/schuurman-group/graci/blob/255e2c06196709bf2f69bd7557465f32bbea2b4d/graci/dep/bitci/src/common/include/bitglobal.f90#L159)
from `epshij=1e-6_dp` to `epshij=1e-12_dp`. With the same three ethene
inputs, the maximum difference falls to $1.31\times10^{-12}$ a.u. and the
energy difference to $2.14\times10^{-13}$ Eh. This isolates the effect of
screening. Electrolites keeps the couplings within its selected space.

```bash
python -m pytest -q tests/test_dftmrci.py tests/test_dftmrci_gpu.py
python benchmarks/dftmrci_graci.py
# Fresh independent comparison with the pinned GRaCI environment
python benchmarks/dftmrci_graci.py --inputs "$graci_cases"
for folder in "$graci_cases"/*; do
    (cd "$folder" && graci calc.inp > calc.out)
done
python benchmarks/dftmrci_graci.py --extract "$graci_cases"
# Optional second GRaCI build with the epshij change above
python benchmarks/dftmrci_graci.py --inputs "$tight_cases"
for folder in "$tight_cases"/ethene*; do
    (cd "$folder" && graci calc.inp > calc.out)
done
python benchmarks/dftmrci_graci.py --extract-tight "$tight_cases"
```

### Polyene controls

The [polyene archive](../benchmarks/data/dftmrci_polyenes.json) contains
12 six-root runs and five separate GRaCI controls. All use C1,
def2-SVP, def2-SVP-RI for both fits and the same BHLYP
convention as above. The [benchmark](../benchmarks/dftmrci_polyenes.py)
places the last hydrogen 0.04 Å out of plane to avoid exact symmetry.
All 17 GRaCI runs use the `epshij=1e-12_dp` change above.
The benchmark applies the 1 Eh virtual cutoff, `max_rank=8` and
the individual CSF amplitude rule for two-pass calculations.

| Molecule | Initial CAS | Spin | Pass | Reference occupations | Determinants | CSFs | Lowest reference weight |
|---|---|---:|---:|---:|---:|---:|---:|
| Butadiene | (6,6) | 0 | 1 | 141 | 7,171 | 2,695 | 0.0143 |
| Butadiene | (6,6) | 0 | 2 | 31 | 6,461 | 2,426 | 0.9749 |
| Butadiene | (8,8) | 0 | 1 | 1,107 | 10,860 | 3,981 | 0.9558 |
| Butadiene | (10,10) | 0 | 1 | 8,927 | 68,599 | 21,289 | 0.9729 |
| Hexatriene | (6,6) | 0 | 1 | 141 | 24,932 | 8,950 | 0.5682 |
| Hexatriene | (6,6) | 0 | 2 | 39 | 24,554 | 8,805 | 0.9519 |
| Hexatriene | (6,6) | 1 | 1 | 121 | 13,554 | 10,529 | 0.5754 |
| Hexatriene | (6,6) | 1 | 2 | 32 | 14,803 | 11,484 | 0.9511 |
| Octatetraene | (6,6) | 0 | 1 | 141 | 72,223 | 24,934 | 0.4094 |
| Octatetraene | (8,8) | 0 | 1 | 1,107 | 70,165 | 24,372 | 0.7100 |

The largest differences across the 12 primary comparisons were
$7.4\times10^{-13}$ Eh for total energies, $4.7\times10^{-11}$ for
oscillator strengths and $1.4\times10^{-10}$ a.u. for absolute transition
dipole components. All CSF and reference occupation counts agree.
All four second passes have minimum assigned squared overlaps above
0.9984 with their first-pass states. The small one-pass reference
weights signal that the initial reference misses important configurations
despite good solver agreement. Replacing the reference and recomputing the
window can reduce the selected space even when the initial CAS is larger.

The largest case changes occupations in 76 MOs. The stored sparse
matrix takes about 444 MiB for 38.8 million entries, compared with
4.63 GiB for a dense 24,934 by 24,934 float64 matrix. These are matrix
sizes alone. On a Perlmutter CPU node using four library threads, the
measured time for selection, assembly and diagonalization was 10.1 s
for octatetraene (6,6) and 11.9 s for butadiene (10,10). This was a
single run with warmed Numba kernels, excluding SCF, the initial RI
transform, I/O and properties. Use `--measure FILE` for per-case counts,
times and residuals on the current host.

Three implementation details affect reproduction.

* [GRaCI's limits](https://github.com/schuurman-group/graci/blob/255e2c06196709bf2f69bd7557465f32bbea2b4d/graci/dep/bitci/src/common/include/bitglobal.f90#L40-L46)
  include an excitation rank of eight relative to the base determinant
  and ten open shells. The [reference generator](https://github.com/schuurman-group/graci/blob/255e2c06196709bf2f69bd7557465f32bbea2b4d/graci/dep/bitci/src/ci/conf_ref/refconf.f90#L234-L245)
  applies both. In (10,10) the rank limit removes one rank-ten occupation
  and 25 rank-nine occupations. The latter each choose one remaining
  electron in five occupied orbitals and one vacancy in five virtuals.
  Electrolites leaves rank unrestricted by default. Removing
  `max_rank=8` in the butadiene calculation produces 8,953 reference
  occupations and 21,315 CSFs. The six low energies still agree with
  the rank-limited GRaCI values within $3\times10^{-13}$ Eh.
* [GRaCI's iterative reference solve](https://github.com/schuurman-group/graci/blob/255e2c06196709bf2f69bd7557465f32bbea2b4d/graci/dep/bitci/src/ci/diag_ref/ref_diag.f90#L172-L207)
  sets its residual tolerance to $10^{-4}$ for reference dimensions above
  1,200. Across four controls, changing only this tolerance to $10^{-10}$
  reduces the largest reference energy discrepancy from $1.59\times10^{-8}$
  to $8.0\times10^{-13}$ Eh. The selected dimensions stay fixed.
* [The second pass of GRaCI](https://github.com/schuurman-group/graci/blob/255e2c06196709bf2f69bd7557465f32bbea2b4d/graci/interfaces/bitci/mrci_diag.py#L168-L182)
  uses $10^{-3}$ when deflation is disabled, even with `diag_tol=1e-10`.
  For butadiene (6,6) the final logged maximum residual is
  $8.75\times10^{-4}$ and the maximum differences are $1.51\times10^{-6}$
  Eh in energy and $1.36\times10^{-3}$ in oscillator strength.
  Changing only `diag_deflate=True` in the input brings the residual
  to $8.68\times10^{-11}$ and the respective differences to
  $4.55\times10^{-13}$ Eh and $6.82\times10^{-12}$. Both runs have the
  same 31 second-pass reference occupations and 2,426 CSFs by count.

[Coefficient selection in GRaCI](https://github.com/schuurman-group/graci/blob/255e2c06196709bf2f69bd7557465f32bbea2b4d/graci/dep/bitci/src/ci/conf_ref/ref_refine.f90#L934-L1015)
uses individual CSFs. Our default configuration norm can select different
references. Using `criterion='configuration'` for the hexatriene triplet
gives 39 updated references and 11,023 CSFs. The minimum reference
weight reaches 0.9627 and the maximum energy change relative to the
individual-CSF comparison is $2.37\times10^{-4}$ Eh. Neither selection
is a subset of the other in general after the window is recomputed.
The 0.055 threshold, coupling order and two passes suffice
for the four iterative comparisons here. Automatic threshold relaxation
and stopping criteria need separate matching in other cases.

[Tests](../tests/test_dftmrci_links.py) verify the genealogical spin
projectors against the explicit spin operator through ten open sites.
They compare both Hamiltonian constructions for $S=0,1,2$, embed a
seven-orbital Hamiltonian across a 64-bit boundary, enumerate SD spaces
independently and verify the signs when reinserting a fixed occupied MO.
The GPU regression exercises sparse singlet and triplet solves with
large dense conversions disabled. On A100, octatetraene (6,6),
butadiene (10,10) and the second-pass hexatriene triplet (6,6) agreed
with the six GRaCI total energies within $4.6\times10^{-13}$ Eh.
The largest host-evaluated residual was $7.9\times10^{-11}$ Eh.

```bash
python -m pytest -q tests/test_dftmrci_links.py tests/test_dftmrci_gpu.py
python benchmarks/dftmrci_polyenes.py
python benchmarks/dftmrci_polyenes.py --case c8_6_0_1 --case c4_10_0_1 --case c6_6_1_2 --gpu
# Write inputs into three separate groups under a fresh directory
python benchmarks/dftmrci_polyenes.py --inputs "$tmp"
# Use the pinned epshij=1e-12_dp build for standard and no_deflation.
# For reference_tight set tol=1e-10_dp in ci/diag_ref/ref_diag.f90 too.
# Run graci calc.inp > calc.out in each case folder, then extract.
python benchmarks/dftmrci_polyenes.py --extract "$tmp"
```
