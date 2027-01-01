# Spin-square matrices for unrestricted ADC(2)

A spin-conserving excitation preserves $M_S$. Its total spin can
differ substantially from the UHF reference. Use
`electrolites.uadc_spin.analyze` after a [valence EE](M3_ADC_EE.md)
or [CVS-EE](M3_UADC_CVS_EE_WINDOW.md) solve to obtain the effective
$S^2$ in each complete spectral group.
For [IP, EA and CVS-IP](M3_UADC_ION_SPIN.md) the same function
also reconstructs the spin projection from the charged channels.

```python
from pyscf import gto, scf
from electrolites import adc_ee, uadc_spin

mol = gto.M(atom="N 0 0 0; H 0 .76 -.5; H .1 -.8 -.45",
            spin=1, basis="sto-3g", verbose=0)
mf = scf.UHF(mol).run(conv_tol=1.e-13)
adc = adc_ee.solve(mf, 4, ncvs=1)
for g in uadc_spin.analyze(adc):
    print(g.indices, g.mean, g.excess(.5))
```

Here `g.excess(.5)` measures the departure from the doublet value
$S(S+1)=0.75$. The reference determinant has
$\langle S^2\rangle=0.75518272$. Values for this example follow.

| Root | Excitation, Eh | Bare | First-order change | Second-order change | Effective |
|---:|---:|---:|---:|---:|---:|
| 0 | 14.62676028 | 0.75231041 | −0.00027435 | −0.00062738 | 0.75140867 |
| 1 | 15.22027682 | 2.83074716 | −0.00559301 | −0.00143661 | 2.82371754 |
| 2 | 15.27534953 | 0.76131256 | −0.00175042 | −0.00110272 | 0.75845943 |
| 3 | 15.29746865 | 2.70113359 | −0.00485016 | −0.00163221 | 2.69465123 |

The two more contaminated states illustrate the risk of assigning
a spin multiplicity from the ground-state expectation alone. A
truncated effective operator can give a small negative excess even
for the intended spin. The method reports the signed difference.
It performs no spin purification or automatic assignment.

## Inputs and results

- Use a real, molecular, canonical UHF determinant with a complete
  orthonormal set of occupied and virtual orbitals in each spin.
  Use the same frozen, correlation fit, core-pair and double-core
  choices as the original solve. The solver needs full second-order
  property amplitudes. An [RHF triplet projection](M3_RADC_TRIPLET.md)
  also uses this spin-orbital representation. Spatial RHF singlets
  have fixed spin and a different vector layout.
- `indices` defaults to all solved roots. Use zero-based indices.
  Selecting any member includes the entire group once, in order of
  first request. The [configuration checks](M3_ADC_CONFIGURATIONS.md)
  validate the spectral count, orbital labels, amplitudes and residuals.
  A truncated degenerate group fails. Solve a larger window.
- `indices` and `energies` give the group labels and excitation energies
  in hartree. `reference_s2` refers to the HF determinant including
  frozen orbitals. `projection` is the $S_z$ matrix.
  `bare`, `first` and `second` are additive real symmetric matrices in
  the ordered basis of solver columns. `matrix` is their sum. Its
  diagonal gives the spin expectations of those columns.
- `eigenvalues` gives the principal values of `matrix` and `mean`
  its normalized trace. Both are invariant under orthogonal rotations
  within a group. `excess(S)` subtracts the chosen $S(S+1)$ from each
  principal value. Choose a compatible integer or half-integer $S$.
  For a numerically grouped set of distinct energies, diagonalizing
  the spin matrix can mix energy eigenvectors. The principal values
  then describe the chosen span.
- `by_projection` maps each conserved spin projection to its principal
  spin-square values. Neutral spin-conserving roots share a projection.
- The low-level GPU `get_spin_square()` and the CPU PySCF excited-state
  solver already provide diagonal values. The full spin matrix here is
  obtained directly from the amplitudes, independently of those density
  routines. Its contraction path uses the ADC solver backend. The
  returned small matrices are NumPy arrays.

## Why the whole subspace matters

At 25 bohr separation the two helium atoms below have degenerate
charge-transfer states in a model with only singles. The first four
roots are two pairs of local excitations.

```python
mol = gto.M(atom="He 0 0 0; He 0 0 25", unit="Bohr",
            basis="6-31g", verbose=0)
mf = scf.RHF(mol).run(conv_tol=1.e-13).to_uhf()
adc = adc_ee.solve(mf, 5, ncvs=2)
g, = uadc_spin.analyze(adc, indices=(4,))
print(g.indices, g.matrix.diagonal(), g.eigenvalues)
```

The requested window expands to eight roots. Group `(4, 5, 6, 7)` at
2.27398596 Eh has principal values $0,0,2,2$ and mean 1. An orthogonal
rotation can make all four diagonal elements equal to one. Another
choice gives the four spin eigenvalues directly. The complete matrix
transforms as $Q^T S^2 Q$ under a rotation $Q$ of the solver columns.

## Operator

Use the [effective Liouvillian prescription of Stahl and Sokolov,
Eqs. (10)–(13)](https://arxiv.org/pdf/2403.06241v2#page=3).
In the original complete spin MO spaces the ladder is

```math
 D=C_\alpha^T S_{\rm AO}C_\beta,\qquad
 S_+=\sum_{pq}D_{pq} a^\dagger_{p\alpha} a_{q\beta},\qquad
 S^2=M_S(M_S+1)+K,\quad K=S_-S_+ .
```

The squared norm of the occupied overlap block enters the UHF
determinant value $M_S^2+(N_\alpha+N_\beta)/2-\|D_{oo}\|_F^2$.
Frozen occupied orbitals are present in the spin ladder. The
amplitudes vanish on frozen indices. The CVS projector applies to the
initial and final ADC vectors. Intermediate spin-flipped states in $K$
span the full space.

For a canonical UHF reference the anti-Hermitian generators are
$A=T_2^{(1)}-T_2^{(1)\dagger}$ and
$B=T_1^{(2)}+T_2^{(2)}-\mathrm{h.c.}$. Expand the similarity transform
of $K$ through second order,

```math
 K^{(0)}=K,\qquad
 K^{(1)}=[K,A],\qquad
 K^{(2)}=[K,B]+\tfrac12 [[K,A],A].
```

Between ADC vectors, use orders through 2 for singles–singles,
through 1 for singles–doubles, and 0 for doubles–doubles.
$S_z$ commutes with the generators. The diagonal $M_S(M_S+1)$
contribution therefore belongs entirely to the bare matrix.
The first-order and second-order labels describe the **operator**.
The same converged ADC eigenvectors enter all three orders.

The [contraction generator](../electrolites/_uadc_spin.py) expands
the ladder product into its occupied and virtual blocks. With holes
treated as quasiparticle creations, pair each annihilator with every
later creator in the same space. Crossing each intervening fermion
changes the sign. Contractions inside a spin-flip factor vanish.
Combine equivalent permutations using antisymmetry of the two holes
and two particles. The rank-two excitation prefactor is $1/4$.
The resulting tensor network needs no determinant lists, explicit
triples or full two-particle density matrix. The shared binary
contraction planner limits each contraction result to the size of
the largest input. The contraction batches up to eight states with
16 MiB of doubles, and preserves a whole group when it exceeds either
threshold. For $o,v$ original spin orbitals and batch size $k$,
the leading amplitudes occupy $O((k+2)o^2v^2)$ real entries. This
storage count excludes the original solver, transpositions and
temporary work arrays.

## Reproducing the checks

The [benchmark](../benchmarks/uadc_spin.py) has separate determinant,
closed-shell, K-edge and valence tests.

```sh
python -m pytest -q tests/test_uadc_spin.py
python -m pytest -q tests/test_uadc_spin_gpu.py
python -m benchmarks.uadc_spin --tiny
python -m benchmarks.uadc_spin --closed
python -m benchmarks.uadc_spin --edges
python -m benchmarks.uadc_spin --published
python -m benchmarks.uadc_spin --alternate
python -m benchmarks.uadc_spin --diagnose
```

Add `--gpu` to run ADC and spin contractions on CUDA, except for
`--diagnose` which requires the host PySCF density routines.
The independent determinant calculations run on CPU.

### Explicit determinants

The small NH₂ cases use STO-3G and construct MP amplitudes directly
from Slater–Condon matrix elements of the fluctuation potential.
In the full fixed-projection determinant basis, build a rectangular
matrix of $S_+$ into the next spin sector, multiply by its transpose
to form $K$, and evaluate both commutators as sparse matrix products.
The validation eigenvectors come from a separate
[determinant ADC calculation](../benchmarks/uadc_xas.py).

There are 26 cases and 104 roots per backend. They cover valence and
core spectra, both core switches, conventional and fitted integrals,
different J/K and ADC fitting choices, unequal spin selections and
frozen occupied and virtual orbitals. Some core selections extend into
the valence space to test the partition. The largest absolute errors
for principal values follow.

| Backend | Bare | First | Second | Combined within each group | Linear combinations over all four roots |
|---|---:|---:|---:|---:|---:|
| CPU | 2.49e−13 | 6.76e−16 | 1.29e−16 | 2.33e−13 | 2.52e−13 |
| A100 | 2.93e−13 | 1.37e−15 | 4.02e−16 | 2.61e−13 | 2.94e−13 |

The last column tests the relative signs of the matrices with
coefficients $(1,1,1)$ and $(0.3,-0.7,0.5)$. Another test rotates
three nondegenerate vectors and compares the quadratic forms with
independent PySCF spin expectations. Reversing the NH₂ spin flips
the sign of $S_z$ and preserves all three contributions.

At the closed-shell limit, UHF water reproduces separate singlet
and triplet spectra with conventional and fitted interactions, in
both the valence and O K-edge spaces. The largest error in $S^2$
from 0 or 2 is $7.55\times10^{-15}$ on CPU or A100. Corrections
through second order vanish within $3.13\times10^{-17}$.

### Core examples in cc-pVDZ

The conventional UHF results use the
[radical geometries](../benchmarks/uadc.py) and CO⁺ at 1.13 Å.
The C and O calculations leave the other 1s orbital active.
Both CO⁺ spectra expand from four requested roots to five to retain
the last pair.

| Edge | HF | Principal values in successive groups |
|---|---:|---|
| NH₂, N | 0.755990 | 0.754632, 2.408171, 1.136869, 2.297774 |
| CH₂, C | 2.012864 | 2.006873, 2.009628, 3.669670, 3.635623 |
| CO⁺, C | 1.008491 | 0.872864, 2.621433 (×2), 1.120165 (×2) |
| CO⁺, O | 1.008491 | 0.847755, 1.966023 (×2), 1.668886 (×2) |

Including the four corresponding RI calculations gives 36 roots
per backend. Diagonal values agree with the existing density routines
in PySCF 2.13.0 and the device solver within $1.47\times10^{-14}$.
Between CPU and A100 the principal values differ by at most
$6.85\times10^{-11}$ and energies by $1.94\times10^{-11}$ eV.

### Valence numbers and the 2026 erratum

The original [2024 article](https://doi.org/10.1063/5.0207684)
has a [2026 erratum](https://pubmed.ncbi.nlm.nih.gov/42170879/).
The full text of the [erratum](https://doi.org/10.1063/5.0340079)
and the journal supplementary data were unavailable for this check.
The comparisons below use the [preprint, Tables I and III](https://arxiv.org/pdf/2403.06241v2#page=6)
and [Stahl's dissertation, Tables 3.1 and 3.3](https://etd.ohiolink.edu/acprod/odb_etd/ws/send_file/send?accession=osu1714582551456691&disposition=inline#page=71).
The diagnostic in the last column is our independent calculation.
It cannot establish the contents or numerical results of the erratum.

Use the lowest doublet excitation of each radical, the
[Loos et al. coordinates, S4.2.3, S4.2.4 and S4.2.19](https://ndownloader.figshare.com/files/22743086#page=12)
in bohr, all-electron UHF and aug-cc-pVTZ. The ADC fit uses
def2-QZVPP-RI for BeH and aug-cc-pVTZ-RI for BH₂ and NH₂. The
reported spin excess is $\Delta S^2=\langle S^2\rangle-0.75$.
Both degenerate components of the BeH excitation give the same
values to the digits shown.

| Molecule | Energy, eV | 2024 energy, eV | Full excess | 2024 excess | Excess omitting odd sectors |
|---|---:|---:|---:|---:|---:|
| BeH | 2.59668519 | 2.60 | 0.00259738 | 0.01 | 0.00852139 |
| BH₂ | 1.30604755 | 1.31 | 0.00567461 | 0.02 | 0.01913644 |
| NH₂ | 2.22245816 | 2.22 | 0.00545785 | 0.04 | 0.03786213 |

The full values agree with density contractions within
$1.24\times10^{-14}$ on each backend and between CPU and A100 within
$2.42\times10^{-10}$. Switching to def2-TZVPP-RI for BeH and
def2-QZVPP-RI for the other molecules changes the excess by at most
$2.01\times10^{-5}$. With that smaller BeH fit the energy is
2.59298846 eV. These choices assess sensitivity to the auxiliary
basis. The precise auxiliary sets of the original calculation remain
unverified.

An [upstream PySCF implementation note](https://github.com/pyscf/pyscf/blob/307b0c86bafa740dd23e4630170beb429a759ce7/pyscf/adc/uadc_ip.py#L3221-L3228)
points to density sectors with one or three occupied indices.
To isolate them, let $D'$ equal $D$ with both occupied–virtual
blocks sign reversed. Keep every amplitude and ADC vector fixed.
Completeness gives $D'^TD'=D^TD=I$, so the one-body term in
$S_-S_+$ remains $N_\beta$. Each two-body contraction has two
ladder factors. Only those with one or three occupied indices
reverse sign. The odd part is therefore
$[K(D)-K(D')]/2$ at each order, with the same formula for its
transformed matrix elements.

For NH₂ the odd terms contribute −0.01014724, −0.01870346 and
−0.00355357 at orders zero, one and two. Omitting the odd terms
reproduces the rounding of all three 2024 spin excesses. The
benchmark checks the decomposition separately with the PySCF
two-particle density. The STO-3G tests also build the interference
between the two determinant ladder maps explicitly, with and
without frozen orbitals. The public operator always retains all
sectors. There is no adjustable correction to $S^2$.

The [ORCA 7 ADC2 manual](https://www.faccts.de/docs/orca/7.0/manual/contents/spectroscopyproperties/excitedstates.html#excited-states-with-adc2)
describes a closed-shell treatment. The unrestricted spin matrices
here use the Hermitian intermediate-state representation.
