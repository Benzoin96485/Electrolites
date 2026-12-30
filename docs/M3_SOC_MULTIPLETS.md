# Open-shell TDA state interaction across spin multiplicities

This extension of [SOC response](M3_SOC_RESPONSE.md) combines a real
high-spin UHF or UKS reference with selected spin-conserving and spin-flip
TDA states. It gives complex spin-orbit couplings, spin-free and mixed
length-gauge dipoles, fine-structure levels and oscillator strengths.
All selected wavefunctions use one set of unrestricted spin orbitals.

## Inspect the roots before mixing

```python
from pyscf import gto, scf
from electrolites import soc_response

mol = gto.M(atom="C 0 0 .1058; H 0 .991 -.3174; H 0 -.991 -.3174",
            basis="def2-svp", spin=2, verbose=0)
mf = scf.UHF(mol).run(conv_tol=1.e-12, conv_tol_grad=1.e-8)
space = soc_response.multiplet_space(mf)
for change, sec in space.sectors.items():
    print(change, sec.spin, sec.energy[:6], sec.s2[:6], sec.residual.max())

# Include the reference, triplet 1, singlets 2 and 3, quintet 1.
out = space.mix(states=1, lower=[2, 3], higher=1, somf_device="cpu")
print(out.roots, out.labels, out.s2)
print(out.metadata["max_raising_norm2"])
print(out.socc_cm, out.levels_cm)
print(out.oscillator_strengths(ground=3))
```

For a known set of roots, use
`soc_response.multiplets(mf, states=1, lower=[2, 3], higher=1)`.
The latter solves only the requested sectors. Both calls use a complete
dense eigensolution within each requested sector. An existing
`soc_response.open_shell(td, states)` call keeps its original behaviour,
including support for selected converged spin-conserving TDA vectors from
an iterative solver.

Let the reference have $M=S_0=(N_\alpha-N_\beta)/2>0$.
The reference itself is always included once and has key `(0, 0)`.
`multiplet_space` accepts a subset of `changes=(0, -1, 1)`. The default
uses all three sectors for $S_0\ge1$ and omits the lowering sector for
doublets.

| Selection | Change in $M$ | Excitation | Required highest weight $S=M$ |
|---|---:|---|---|
| `states` | 0 | $\alpha\to\alpha$ and $\beta\to\beta$ together | $S_0$ |
| `lower` | −1 | $\alpha\to\beta$ | $S_0-1$ |
| `higher` | +1 | $\beta\to\alpha$ | $S_0+1$ |

Root numbers are **one-based within each channel** in ascending signed
energy relative to the same SCF determinant. Count every raw eigenvalue,
even when a root fails the spin test. The first spin-flip root may be
a spin-lowered partner of the reference. For methylene, the first
SF-CIS root has $\langle S^2\rangle\simeq2.04$ at $M=0$. It fails the
singlet test. An actual lower-spin state can be below the reference,
so the SF sectors retain negative energies. Selected spin-conserving
roots must have positive energy. No thresholding or renumbering by
oscillator strength occurs. Each selection must contain entire
degenerate groups within its sector, using adjacent gaps up to
`degeneracy_tol` (default $10^{-7}$ Eh).

## Model and checks

Spin-conserving TDA uses the ordinary unrestricted action. For a flip
from occupied $i$ to opposite-spin virtual $a$, the collinear model
(`collinear="col"`, the default) uses

$$
 A_{ia,jb}=\delta_{ij}\delta_{ab}(\epsilon_a-\epsilon_i)
          - (ij|w_{\rm x}|ab).
$$

The exchange interaction includes the functional's global and
range-separated coefficients. A pure semilocal functional here gives
orbital gaps only. In `collinear="mcol"` the additional transverse XC
kernel is

$$
 2\int_0^1
   \frac{\delta^2 E_{\rm xc}^{\rm col}[n,\tilde m]}
        {\delta\tilde m\,\delta\tilde m'}\bigg|_{\tilde m=t m}\,dt .
$$

Here $n=\rho_\alpha+\rho_\beta$ and $m=\rho_\alpha-\rho_\beta$.
Both density and density-gradient components of the magnetization
are scaled. The spin derivative at fixed $n$ is
$(\partial_\alpha-\partial_\beta)/2$. The Gauss–Legendre quadrature
uses `samples=20` by default. Check its convergence along with the
ordinary DFT quadrature. See [Zhang et al., Eqs. 5–7](https://arxiv.org/pdf/2505.17766)
and [the earlier multicollinear TDDFT work](https://doi.org/10.1021/acs.jctc.3c00059).

Each real TDA column is interpreted as a CIS-like wavefunction
$c_0|0\rangle+\sum_{ia}X_{ia}a^\dagger_a a_i|0\rangle$ in spin orbitals,
with the **same reference phase** in every sector. The spatial orbitals
can differ between spins. Require orthonormal columns with a common
spatial span and canonical SCF matrices within `canonical_tol` ($10^{-5}$
Eh). Test the dense eigenvector residual norm against `root_tol`
($10^{-7}$ Eh).

For a normalized state at $M\ge0$,

$$
 \lVert S_+\Psi\rVert^2=\langle S^2\rangle-M(M+1) .
$$

This nonnegative test detects admixtures from every larger $S$.
The raising operator has the alpha/beta MO block
$C_\alpha^\mathsf{T} S_{\rm AO} C_\beta$. For an arbitrary one-body
operator $L$ normal ordered relative to the reference, the reference
and singles components after application are

$$
 r=\sum_{ia} X_{ia}L_{ia},\quad
 Y=c_0 L_{vo}^\mathsf{T}+X L_{vv}^\mathsf{T}-L_{oo}^\mathsf{T}X .
$$

For the spin test also include the doubles obtained by antisymmetrizing
$X_{ia}(L_{vo}^\mathsf{T})_{jb}$ in both pairs of indices. The code
contracts their Gram matrix without storing doubles. In each selected
sector the largest eigenvalue of
$G_{IJ}=\langle S_+\Psi_I|S_+\Psi_J\rangle$ must be at most `s2_tol`
(default and upper bound 0.05). This includes the reference in the
spin-conserving block and protects *every normalized linear combination*
of the selected roots. A contaminated combination can fail even when
each printed diagonal passes. Reduce the tolerance for stricter
spin purity. A finite tolerance gives an approximate spin assignment
and cannot replace spin adaptation.

## Matrix elements and units

Use the reference spin-summed density in the [SOMF operator](M3_SOC_RESPONSE.md).
`method="exact"` evaluates the SOMF contractions by exact integrals.
The same one-body presets as `open_shell` are available, including
`method="1e"`. Write $z_k$ for its real antisymmetric AO matrices, so
the physical interaction is $i\sum_k z_k s_k$, with $s_k=\sigma_k/2$.
The components $r,Y$ above suffice for all contractions against other
reference and singles states.

* Within one spin $S>0$, the highest-weight alpha-minus-beta element
  of $z_k$ multiplies $i S_k/(2S)$. The singlet–singlet block is zero.
* Between adjacent spins the highest-weight element uses
  $C_\alpha^\mathsf{T} z_k C_\beta$ for
  $\langle S+1,S+1|a^\dagger_\alpha a_\beta|S,S\rangle$.
  Keep its diagonal in the two MO labels. Expand with the rank-one
  Clebsch–Gordan coefficients of [QDPT](M2_CAS_QDPT.md). The
  stretched $\Delta M=1$ coefficient is unity. The reverse block
  is the Hermitian conjugate. No $\Delta S=2$ or $|\Delta M|>1$
  element occurs.
* An **electric dipole** is a spin scalar. In the spin-free basis it
  requires both $\Delta S=0$ and $\Delta M=0$. The relative electronic
  operator is $-\mathbf r$ after subtraction of the common reference
  expectation. Spin-orbit mixing can lend intensity between different
  spin manifolds.

See [Pokhilko, Epifanovsky and Krylov](https://doi.org/10.1063/1.5108762)
for the general tensor formula and
[Kotaru, Pokhilko and Krylov](https://doi.org/10.1063/5.0130868) for
TDA spin-orbit state interaction and the spin-orbit coupling constant.
A common-$M$ extraction from the spin-conserving component requires
a nonzero Clebsch–Gordan coefficient. The highest weights here avoid
a division by zero for equal-spin $M=0$ pairs.

`out.roots` contains the chosen `(change, root)` keys and `out.s2`
one value per key. `out.labels` is ordered by root, then descending
$M=S,\ldots,-S$, with triples `(root, S, M)`. `spin_free`, `soc`
and `energies` are in Eh. The columns of `vectors` diagonalize
`diag(spin_free) + soc`. `unmixed_dipoles` and `dipoles` have the
three Cartesian components first, in atomic units. Reversing a root
phase reverses its rows and columns in **both** operators. Arbitrary
orthogonal rotations inside complete degenerate subspaces act by
the same change of basis on every $M$ component.

`socc_cm` is the Frobenius norm over all $M,M'$ per spin-free root
pair in cm⁻¹, without averaging. `levels_cm` is relative to the lowest
mixed level. `oscillator_strengths(ground=n)` gives the dimensionless
length strengths for each remaining level with equal populations on
the lowest $n$ mixed levels, using $2\Delta E|\boldsymbol\mu|^2/3$.
By default only the lowest degenerate group is populated. Explicit
choices must preserve complete degeneracies. Sum over a full degenerate
final group for a basis-independent strength. Neither convention
implements a thermal ensemble.

## Scope

Real, converged molecular UHF/UKS in vacuum, occupied before virtual,
both spins with occupied and virtual orbitals, all electrons, no
symmetry selection, no frozen window. LDA, GGA and their hybrids are
supported without nonlocal correlation. This is a truncated state
interaction, with no full $X,Y$ response, orbital relaxation, or
two-body Breit–Pauli transition density. Converge the chosen state
space and check the stability of the SCF reference separately.
For spin-adapted common-orbital CI see [ROCIS SOC](M3_ROCIS_SOC.md).
The spin-screened unrestricted amplitudes differ from the explicitly
spin-adapted X-TDA and XSF-TDA model of
[Zhang et al.](https://arxiv.org/abs/2612.05313).

Calling with `mf.to_gpu()` runs the dense TDA actions, eigensystems,
spin tests and transition contractions on the GPU. The spin-flip GPU
action uses GPU4PySCF `SpinFlipTDA.gen_vind`. On CPU the action uses
the SCF exchange builder plus the optional transverse XC kernel.
The small final diagonalization and returned observables are on the
host. The separate `somf_device` controls exact SOMF contractions.
Keep enough memory for dense pair-space matrices and eigenvectors,
plus a stack of transition densities. The cost grows quadratically
in pairs for storage and cubically for diagonalization.

## Independent validation

Run from the repository root with one BLAS thread. The timing mode needs
a CUDA device and synchronizes the current stream. The replay reads
the stored spectra and orbital data without an ORCA installation.

```bash
python -m pytest -q tests/test_soc_multiplets.py tests/test_soc_response.py
python -m benchmarks.soc_multiplets
python -m benchmarks.soc_multiplets --timing
python -m benchmarks.soc_multiplets_orca
```

The determinant benchmark uses every four-electron determinant in ten
spin orbitals (210 determinants). A constructed Be/STO-3G orbital space
has two singlets, three triplets including the reference and two quintets.
Independent real rotations of the spatial orbital bases make the
alpha/beta overlap nontrivial. Explicit annihilation and creation,
repeated normalized spin lowering and all three Pauli matrices provide
an independent 21-level comparison. The benchmark uses the same AO
integrals and bypasses the TDA transition-density contractions,
Clebsch–Gordan formulas and production spin expansion. With both the
one-electron and exact-integral SOMF operators, the maximum discrepancies
were below $2\times10^{-20}$ Eh for the complex SOC elements,
$8\times10^{-16}$ a.u. for the dipole matrices and
$5\times10^{-16}$ Eh for the energies.

Additional tests compare the full raising Gram matrix on arbitrary
states, independent four-index transformations for HF, PBE, PBE0 and
CAM-B3LYP, the LDA transverse kernel against the divided difference
of the two spin potentials and the convergence of GGA magnetization
quadrature. They cover phase changes, rotations within exactly
degenerate groups, molecular rotation and translation, odd-electron
Kramers pairs, negative flip energies and the original single-sector API.

### Sensitivity to accepted spin contamination

Repeat the complete-determinant calculation on triplet methylene in
STO-3G with `states=2, lower=2, higher=1` and exact SOMF. Here the
four accepted $\langle S^2\rangle$ values including the reference are
2.018865, 2.012869, 0.019253 and 6.000000. The benchmark separately
removes all higher spins from each highest weight using the polynomial
projector on 3003 determinants,

$$
  P_S = \prod_{J=S+1}^{S_{\rm max}}\left(1-\frac{S_- S_+}{J(J+1)-S(S+1)}\right).
$$

It then orthonormalizes each projected block symmetrically and keeps
the original spin-free energies fixed to isolate the effect of the
operator change. The largest changes are $2.40\times10^{-6}$ Eh
(0.53 cm⁻¹) in the SOC matrix, $5.78\times10^{-4}$ a.u. in the
unmixed dipole and $7.10\times10^{-10}$ Eh in a level. This is a
sensitivity test. Passing `s2_tol` does not bound the errors of
individual couplings or dark-line intensities. The screened `space.mix()`
retains the original states. Use [`space.project()`](M3_SOC_PROJECTION.md)
to project the generators and choose the spin-free energy model.

### Native ORCA 7.0.0 controls

Use the [manual methylene geometry](https://www.faccts.de/docs/orca/7.0/manual/contents/spectroscopyproperties/tddft.html#collinear-spin-flip-tda-sf-td-dft)
from §5.7.6.1. The six-root jobs use def2-SVP without RI, VeryTightSCF,
no symmetry and DefGrid3. The unrestricted calculations start from a
triplet reference. The tests below refer specifically to its CIS/TDA
module. They imply no restriction on SOC in other ORCA modules.

* With `SF true` and `DoSOC true`, the executable stops at input check
  line 4427 with “SpinFlip is not compatible with DOSOC=TRUE!”.
* With `SF false` and `DoSOC true`, it stops at line 4561 with
  “Spin-orbit coupling only implemented for Mult 1 reference”.
* Both controls without SOC finish normally. Energy and spin comparisons
  refer to spin-free roots. ORCA 7 does not supply a matching mixed
  spectrum for these inputs.

The active window matters. For the default frozen core and all four
`OrbWin` entries set to −1, the preliminary alpha internal window
reports 0–4. The CIS solver subsequently uses occupied orbitals 1–4
with beta virtuals 3–23, giving 84 pairs and SF-CIS root 1 at
0.0054571068 Eh. Either `NoFrozenCore` alone or the explicit windows
`OrbWin[0] = 0,4,5,23` and `OrbWin[1] = 0,2,3,23` restores all 105
pairs. The matched all-electron control gives 0.0053943206 Eh.
Use the actual CIS operator ranges and dimension when comparing
implementations.

The archive in `benchmarks/data/soc_multiplets_orca7.npz` includes
the 17 input decks, native spectra, orbital windows, export controls
and, for the three open-shell models at two tolerances, both spin
blocks of the orbitals and six signed CI columns. For a fresh run
point `ORCA_PATH` at the 7.0.0 binary directory and use a new
directory on the compute node.

```bash
python -m benchmarks.soc_multiplets_orca --run soc-check
python -m benchmarks.soc_multiplets_orca --collect soc-check --archive local.npz
```

Compare (i) ordinary independent SCF and TDA in Electrolites, with
PySCF grid level 4 for PBE0, and (ii) an explicit four-index
construction of each response matrix from ORCA's orbitals, independent
of the production action. For the first comparison, rerun SCF on the
same geometry and basis. For the second, read the signed roots and
vectors from `calc.cis`, check their dimensions, order, normalization
and agreement with the printed energies, then evaluate the raising
norm from those amplitudes. Across all 36 roots the largest deviation
from the printed $\langle S^2\rangle$ is $4.81\times10^{-7}$ using
the native amplitudes. The six frozen-core SF-CIS numbers are reproduced
to $8.69\times10^{-9}$ Eh by omitting the 21 pairs with the first
occupied donor.

| Native job, six roots | Max ΔE after independent SCF, Eh | Max ΔE on exported MOs, Eh | Max ΔE on exported MOs, tighter run, Eh |
|---|---:|---:|---:|
| SF-CIS | 6.63e−8 | 1.48e−8 | 1.18e−10 |
| Collinear SF-PBE0/TDA | 1.56e−7 | 3.32e−9 | 3.68e−11 |
| Spin-conserving UHF-CIS | 6.75e−8 | 6.43e−9 | 3.17e−10 |

The first two numeric columns use the standard `VeryTightSCF` decks.
The last column uses added `ETol 1e-12`, `RTol 1e-9` and `MaxDim 16`.
The independent PBE0 ground-state energies differ by
$7.20\times10^{-6}$ Eh. The matched-orbital reconstruction isolates
the response matrix from SCF and grid differences.

### Reading the ORCA residual

In all six calculations the number headed `Maximum residual norm`
agrees, to within $5.0\times10^{-13}$, with
$\max_i\lVert A X_i-\omega_i X_i\rVert_2^2$ reconstructed from the
stored vectors. This is the **squared Euclidean norm**. The distinction
matters when comparing residual tolerances to Electrolites'
unsquared `root_tol`. The measurements below are for the final
FN-2001 iteration of these six-root jobs.

| Calculation | Printed | Max absolute component, Eh | Max Euclidean norm, Eh | Max squared norm, Eh² |
|---|---:|---:|---:|---:|
| SF-CIS | 4.2257e−8 | 1.2620e−4 | 2.0556e−4 | 4.22565e−8 |
| SF-CIS, tighter | 4.8e−11 | 4.3783e−6 | 6.9056e−6 | 4.76878e−11 |
| SF-PBE0 | 7.806e−9 | 3.3788e−5 | 8.8351e−5 | 7.80591e−9 |
| SF-PBE0, tighter | 3.1e−11 | 3.1442e−6 | 5.5801e−6 | 3.11371e−11 |
| UHF-CIS | 1.8454e−8 | 6.2744e−5 | 1.3585e−4 | 1.84539e−8 |
| UHF-CIS, tighter | 4.48e−10 | 1.3082e−5 | 2.1158e−5 | 4.47677e−10 |

The setup block reports Euclidean, then the CIS module reports
maximum. [ORCA 7 Table 5.11](https://www.faccts.de/docs/orca/7.0/manual/contents/spectroscopyproperties/tddft.html)
(PDF page 994, printed page 974) lists `NormType` in the excitation
block. Adding any of `NormType Maximum`, `NormType Euclidean` and
`NormType Taxicab` to the working SF-CIS `%tddft` deck yields
`Unknown identifier in CIS block` at line 7, with last token
`NORMTYPE`. The `%cis` alias gives the same error for `Maximum` and
works when that line is removed. The separately documented
`Z_normtype` pertains to the coupled-perturbed equations. This audit
only characterizes the displayed values and the 7.0.0 parser.
It does not infer which internal criteria govern other solvers.

### Export with and without the CIS file

For each successful standard all-electron case, run
`"$ORCA_PATH/orca" calc.inp > calc.out`. Then run
`"$ORCA_PATH/orca_2json" calc.gbw` in each of three directories,
capturing both output streams and the exit status. Use the original
directory, an empty directory with a byte-identical `calc.gbw` only,
then a fresh directory with that same GBW and the original
`calc.cis`. No JSON configuration is present. The controls use the
same ORCA 7.0.0 installation and basename throughout.

| Reference and calculation | Original | GBW only | GBW + restored CIS | First size error, original and restored |
|---|---:|---:|---:|---|
| UHF SF-CIS | 92 | 0 | 92 | 105 elements, matrix 5 × 19 = 95 |
| UKS SF-PBE0/TDA | 92 | 0 | 92 | 105 elements, matrix 5 × 19 = 95 |
| UHF-CIS | 92 | 0 | 92 | 158 elements, matrix 5 × 19 = 95 |
| RHF-CIS, singlet reference | 0 | 0 | 0 | none |

The failed exports stop on the first CI vector at
`orca_tools/qcmat1.cpp`, line 1139. The target shape is the alpha
occupied by alpha virtual block. A downward spin flip has $5\times21$
amplitudes and spin-conserving UHF-CIS has $5\times19+3\times21$.
The successful isolated GBW export supplies the orbitals only.
Read the original binary CIS file separately for the vectors.

Each row has one GBW SHA-256 digest common to all three directories.
The archive records each individual digest, the CIS digests,
the version, the exit statuses and first size errors. Newly generated
binary files can differ, so compare the three copies within a run.

| Job | GBW SHA-256 in all three directories |
|---|---|
| SF-CIS | `3e60a645a90e443612c3dffd62c5de56c54806a2009d7d1116df1f964af3de1a` |
| SF-PBE0 | `c439413c47c8ba4a44e751207f9f960d5394197231a062e7eb284d31483b96eb` |
| UHF-CIS | `49f7eeca3d29d1ce7ba1a9bab923cadbd1a23e3958104976f29fcdf03218855f` |
| RHF-CIS | `57fe11a11501e49b39d8309ea721f22e1e9fb7cdf6fb7e0cf8e1c28f460e9bd8` |

## CPU and GPU measurements

Shared A100, one host thread, PySCF 2.13.0 and GPU4PySCF 1.8.1.
Each row starts from identical CPU-converged methylene orbitals. Exclude
SCF and the object conversion. Include the canonical Fock check, the
three dense eigensolutions, all spin diagnostics and the final state
interaction for `states=1, lower=[2,3], higher=1`. Timings are single
wall times in seconds. Synchronize before and after each stage. The
two GPU columns use the same object in sequence, with the first run
for each case in a shared Python process and the second after caching.
They do not measure a fresh-process startup. The last column is the
larger CPU to GPU difference over both runs and all 13 mixed levels.

| Model and basis | AOs | Pairs at ΔM = 0, −1, +1 | CPU, s | A100 first, s | A100 repeat, s | Max ΔE, Eh |
|---|---:|---|---:|---:|---:|---:|
| UHF def2-SVP | 24 | 158, 105, 57 | 0.166 | 7.068 | 6.408 | 5.93e−13 |
| UKS PBE0 def2-SVP | 24 | 158, 105, 57 | 2.238 | 7.309 | 7.402 | 6.34e−14 |
| DF-UHF def2-TZVP | 43 | 310, 200, 114 | 2.768 | 3.525 | 0.206 | 7.17e−14 |
| DF-UHF def2-QZVP | 117 | 902, 570, 336 | 128.993 | 0.488 | 0.360 | 8.17e−14 |

The first two rows use conventional response and exact-integral SOMF,
with the two-electron SOC contractions on the indicated device.
PBE0 uses multicollinear SF, 20 samples and grid level 1. The larger
runs use density fitting with def2-universal-jkfit and the one-electron
SOC operator. Their CPU and GPU response libraries have different
exchange and batching implementations. Small conventional cases were
faster on CPU. The last two rows show the potential of a warm GPU
for dense fitted response. These timings do not compare the integral
approximations with each other or a single GPU with a whole CPU node.
Across all four rows the largest SOCC difference was
$1.18\times10^{-11}$ cm⁻¹ or less and the largest change in total
oscillator strength from the three lowest levels was below
$1.74\times10^{-13}$.
