# Testing both dipole factors in ORCA 7.0.0 RIXS files

An ORCA-only check explains the large interference differences in the
[Ti and NH₂](M4_CAS_XRAY.md) and [MnO₄⁻](M4_CAS_XRAY_E2.md#two-photon-legs)
controls. It uses the length-gauge absorption vectors in `*.property.txt`
and the inelastic two-dipole products in `*.inel.casscf.rixssoc` from
**the same run**. The numerical evidence is consistent with one missing
complex conjugation in the exported products. It does not locate a
particular instruction in the program. Separate [plotting tests](M4_CAS_XRAY_MAPSPC.md)
examine how `orca_mapspc` uses the original products and the signed
scalar that follows each product.

The test is confined to the [benchmark](../benchmarks/cas_xray_rixs.py).
The native [CAS and RAS implementation](../electrolites/cas_xray.py)
uses the complex dipoles of its own states. It needs no external
correction. The comparison covers E1–E1 scattering and makes no claim
about E2 scattering or the separate
[velocity quadrupole column](M4_CAS_XRAY_E2.md#soc-velocity-quadrupole-discrepancy).

## Which phase can affect the spectrum?

For initial state $i$, intermediate $v$ and final $f$, the Cartesian
product in the scattering amplitude is

$$
A_{ivf}^{ab}=\sqrt{p_i}\langle v|D_a|i\rangle\langle f|D_b|v\rangle .
$$

The first tensor index refers to absorption. Rephasing each ket by
$e^{i\phi_k}$ multiplies this product by $e^{i(\phi_i-\phi_f)}$.
It is common to all intermediate states. Taking a squared norm after
summing over $v$ removes it. Reversing the first matrix element inserts
a phase depending on $2\phi_v$. A test of single-path strengths cannot
detect this error. For a degenerate intermediate space the corresponding
condition is invariance of the coherent sum under unitary basis changes.

## Two checks before any comparison to Electrolites

1. In the sampled path files the imaginary xx entry repeats its real
   part. A product of two three-vectors has rank one. For each path
   choose the largest pivot $T_{jk}$ with $j,k\ne x$ and recover
   $T_{xx}=T_{xk}T_{jx}/T_{jk}$. The printed real part provides a
   separate check. This step needs a nonzero pivot. We retain the raw
   data and report the spectrum after this step alone.
2. Read the SOC length form from `$CASSCF_Absorption_Spectrum`.
   Match the `States` pair $(i,v)$, since equal-energy rows can be
   reordered. Take the three complex pairs in columns 5 through 10
   (zero based) of `ExcitationEnergies` as $d$. Check the transition
   energy and the squared norm in column 4. Set $u=d/\|d\|$ and
   $b=u^\dagger T$. Compare $T$ with $u b$ and, independently, with
   $u^*(u^\mathsf{T}T)$. Both are rank-one least-squares projections.
   This tests which direction is actually present in the file. The
   norm and population factors stay in $b$.

The first projection matches the recorded products. To test reversal
of the incoming factor, form $T'=u^*b$ using the **same** $b$. No phase,
energy, rotation or scale is adjusted to a target spectrum. For printed
zero dipoles we preserve the rank-one-restored paths and report their
count and peak magnitude separately. The script rejects inconsistent
file pairs. Neither projection alone can discriminate the conventions
for an exactly real vector.

A further test uses time reversal. For each final energy level form

$$
G_{rs}=\sum_{i,f,a,b}
\left(\sum_{v\in r}A_{ivf}^{ab}\right)
\left(\sum_{w\in s}A_{iwf}^{ab}\right)^* .
$$

The sums include complete initial and final partners with equal
populations within the initial multiplet. A time-even electric dipole
and a Hamiltonian with no applied field make $G$ real. Time reversal
conjugates each term and merely changes basis within the summed
multiplets. The diagnostic uses the Frobenius norm of the imaginary
part divided by that of all the matrices. It requires no SCF, CI or
SOC calculation outside ORCA.

## A second determination without the absorption phases

In tetrahedral MnO₄⁻ the spin-free K-edge spectrum has three bright
singlets, roots 18, 19 and 20, with equal strengths. Their real dipoles
are orthogonal by tetrahedral symmetry. The printed spin-free lines
at 6537.123148 eV each have strength 0.000757784. Let $c_v$ be the
three complex singlet coefficients of intermediate level $v$ from
the `TPrint 1e-12` output. They predict the incoming vector to leading
order, up to a common scale and a real orthogonal transformation.
This omits small spin admixtures of the ground state and uses only
six printed decimal places.

For each $v$, stack the 60 final states and three outgoing components
into a $3\times180$ matrix. Its principal left singular vector $z_v$
gives the common incoming direction, with an arbitrary phase. Define

$$
h(t)=t^\mathsf{T}t/(t^\dagger t),\qquad
\eta_v=\frac{h(z_v) h(c_v)^*}{|h(z_v) h(c_v)^*|}.
$$

The modulus of $h$ is independent of an overall phase or a real
orthogonal transformation. Compare the moduli first. In the rank-one
factorization $T=z_v b$ for this matrix, $T'=\eta_v z_v^* b$
now tests the reversed incoming factor. The arbitrary singular-vector
phase cancels. This procedure requires nonzero self-products. We
apply it only to the nine bright intermediates whose singular value
exceeds $10^{-6}$ times the peak. The other products are retained.
The procedure uses neither the Cartesian phases in the property file
nor the native dipoles. It gives a second test of the phase change.

Four rotations stay within the original RAS subspaces. Indices are
zero based and angles in degrees. The first three mix acceptors, the
fourth mixes donor orbitals. The earlier swaps that select the active
space are unchanged.

| Rotation | First pair | Second pair |
|---|---|---|
| R1 | 29,30 by 37° | 31,32 by 24° |
| R2 | 31,32 by 17° | 32,33 by 14° |
| R3 | 29,32 by 32° | 30,33 by 62° |
| R4 | 26,27 by 47° | 27,28 by 29° |

## Measurements

The [numerical report](../benchmarks/data/cas_xray_rixs_orca7.json)
contains 10 runs with 204,480 products in total. The largest error
in the real xx cross-check is below 4.4e−13 of the peak product.
Across the five orbital choices the largest relative second singular
value of the stacked matrices is below 3.5e−14. The largest mismatch
of the two self-product moduli is 0.000260, including the weak lines.
The property file has 2,340 paths with a zero printed absorption
vector. Their peak amplitude relative to the largest product in the
same run is below 4.7e−10. No value is reconstructed by division by
one of these zeros.

The first two columns measure the projection residual and the residual
with the opposite direction, relative to the largest absolute element
of the restored products. The last two show the relative imaginary norm
before and after conjugating the incoming factor. All four columns are
obtained from ORCA outputs alone.

| System | Projection | Opposite | Im G after xx | Im G after conjugation |
|---|---:|---:|---:|---:|
| [Ti(H₂O)]³⁺ K | 5.23e−14 | 0.173 | 0.3365 | 1.80e−11 |
| [Ti(H₂O)]³⁺ L | 4.48e−14 | 0.687 | 0.3196 | 5.00e−11 |
| NH₂ K | 1.78e−11 | 0.00281 | 0.04824 | 2.78e−13 |
| Distorted MnO₄⁻ L | 1.02e−11 | 3.42e−10 | 4.37e−9 | 9.69e−10 |
| Distorted MnO₄⁻ K | 5.74e−10 | 5.72e−8 | 1.33e−6 | 6.91e−9 |
| Tetrahedral MnO₄⁻ K | 4.89e−10 | 0.163 | 0.01102 | 5.78e−11 |

The difference between the two projections is especially clear in Ti.
In the distorted MnO₄⁻ L-edge run the two directions give nearly the
same products. That result alone would offer very little discrimination.

### Independent maps

The native calculation reads the exported SCF orbitals, solves RASCI
and constructs the SOC eigenstates and dipoles. Each table entry is the
largest absolute difference from its angle-integrated intensity,
divided by the native peak. The columns use the raw path file, the xx
repair alone, the additional property-vector conjugation, and the
alternative singlet projection after the xx repair. All columns retain
ORCA's original pole energies.

| System | Raw | After xx | Property vector | Singlets |
|---|---:|---:|---:|---:|
| [Ti(H₂O)]³⁺ K | 0.10340 | 0.10308 | 4.70e−7 | — |
| [Ti(H₂O)]³⁺ L | 0.10810 | 0.12426 | 3.06e−8 | — |
| NH₂ K | 0.007945 | 0.007654 | 3.40e−10 | — |
| Distorted MnO₄⁻ L | 0.01713 | 2.169e−7 | 2.168e−7 | — |
| Distorted MnO₄⁻ K | 0.13829 | 2.428e−7 | 5.08e−8 | — |
| Tetrahedral MnO₄⁻ K | 0.06358 | 0.03272 | 6.16e−8 | 6.18e−8 |
| R1 | 0.14936 | 0.02074 | 6.16e−8 | 6.28e−8 |
| R2 | 0.09282 | 0.03495 | 6.16e−8 | 6.10e−8 |
| R3 | 0.15103 | 0.01404 | 6.16e−8 | 6.60e−8 |
| R4 | 0.14677 | 0.02734 | 6.16e−8 | 5.55e−8 |

A separate comparison uses the eight incident energies, 0.4 eV
core-hole width and individual final energy levels from the
[original checks](M4_CAS_XRAY.md), without final-state broadening.
The Ti L-edge discrepancy falls from 0.15296 to 3.64e−8 and the NH₂
discrepancy from 0.005800 to 1.99e−10. These numbers measure a different
array from the two-dimensional maps in the table.

The largest discrepancy between the native total and a direct
Cartesian sum with one pole per state is below 2.2e−15 of peak when
both use `direct='state'`. The default groups levels within 1e−10 Eh,
which changes the total by less than 7.5e−10. Exported and native
excitation energies differ by less than 9.7e−8 eV using a common
conversion. On identical pole energies the largest map difference
for the property-vector check is below 2.7e−7. The corresponding
complex Gram matrices agree to 3.5e−7 of peak. Raw and restored map
errors can vary between reruns because the bases of degenerate
eigenspaces and the phases of individual states can vary.

All ten native calculations were repeated on an NVIDIA A100 using
the same input orbitals. The largest absolute CPU–GPU difference,
normalized by the CPU peak, was 9.89e−11 (distorted MnO₄⁻ L edge).
The largest difference from the conjugated ORCA products, normalized
by the GPU peak, was 4.70e−7 (Ti K edge). The archived `gpu` fields
come from this paired run.

## Reproduction

From the repository root use an empty scratch path. The input generator
uses the archived [dipole](../benchmarks/data/cas_xray_orca7.json)
and [quadrupole](../benchmarks/data/cas_xray_e2_orca7.json) decks, with
explicit `XASMOs 25` in the Mn K runs. In the distorted geometry, removing
this line led to normal termination with no inelastic path file. The
explicit setting produced 60 ground-final pairs with 20 intermediates
each. The script requires both normal termination and the actual data
for each spectrum. Use only an absorption file from the very same run
as the paths, even if a second run gives identical energies.

```bash
python -m benchmarks.cas_xray_rixs --run "$SCRATCH/legs" --orca "$ORCA_PATH/orca"
python -m benchmarks.cas_xray_rixs --collect "$SCRATCH/legs" --output "$SCRATCH/legs.json"
python -m pytest -q tests/test_cas_xray_rixs.py
```

Append `--case ti`, `--case nh2`, `--case mno4` or `--case mno4d` to
both benchmark commands for one molecule. Add `--gpu` to `--collect`
for the paired CPU and CUDA run. The [tests](../tests/test_cas_xray_rixs.py)
also include synthetic products with independent state phases, a
singlet projection in rotated coordinates, dark lines, scrambled
transition labels and mismatched-file checks.

The [grid definitions](../benchmarks/cas_xray_rixs.py) specify all
energies and widths in eV. Mn K uses 21 incident points from 6529 to
6539 and 47 loss points from 654 to 677, with widths 1.15 and 0.55.
Mn L uses 21 points from 656 to 676 and 21 from 3 to 8. Ti K uses
37 incident points from 4975 to 4984. Ti L and NH₂ K use their eight
archived incident energies. The Ti loss grid has 41 points from 0
to 4 and NH₂ has 201 points from 0 to 100. All grids other than
Mn K use widths of 0.4 and 0.35.
