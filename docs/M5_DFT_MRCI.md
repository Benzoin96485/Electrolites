# DFT/MRCI

Roadmap item G13 in the [development plan](Electrolites_Next_Development_Plan.md).
ORCA 7.0.0 manual §5.36, pp. 1252–1253, describes a serial exporter for
a separate DFT/MRCI program. The ORCA comparison below covers that exporter.
The manual recommends a restricted BHLYP calculation with a correlation
fitting basis and flags this interface as unmaintained.

Electrolites also provides an [independent small-space R2016
solver](../electrolites/dftmrci.py). It accepts the imported files or a
native BHLYP calculation. The independent numerical comparison for that
model uses GRaCI.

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

This is a single reference-selection pass from a specified CAS or list.
It has no iterative reference refinement, perturbative external-space
correction, spin-orbit mixing or open-shell KS anchor. The implementation
is intended for small systems, with up to 32 orbitals changing occupation
and a default `max_det=8000` safety bound. It builds the selected
Slater–Condon matrix and spin projector on the CPU, and materializes
the fourth-rank ERI tensor of the changing orbitals. CPU solves use
dense diagonalization or sparse Lanczos for larger low-root problems.
`backend='gpu'` offloads the fitted Gram product and a dense symmetric
eigensolve in addition to the native AO-to-MO transform. Density
contractions use the host. No timing advantage is assumed.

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
