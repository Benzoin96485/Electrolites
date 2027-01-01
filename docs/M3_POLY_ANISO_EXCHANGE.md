# Effective pair exchange and the local spin basis

`electrolites.aniso_exchange.project` takes an ordered pair of
[magnetic centers](M3_ANISO.md#several-centers). It returns the
bilinear exchange and magnetic dipole tensors in a prescribed basis,
the decomposition of each tensor and access to the complete interaction.
For the two cobalt fragments below the sign of one printed isotropic
term can change under a local change of basis with all physical
energies fixed. Report the basis with the tensor.

```python
from benchmarks.aniso_zeeman import model, replay
from electrolites import aniso, aniso_exchange as ex

archive, co = replay()
a = aniso.Center(model(co), 2, [0., 0., 0.])
b = aniso.Center(model(archive['cobalt']), 2, [3., 4., 5.])  # bohr
p = ex.project(a, b, -2.2, dipolar=True)
print(p.left.axes, p.left.axes_resolved, p.left.phase_defined)
print(p.exchange.matrix_cm, p.dipolar.matrix_cm)
print(p.total.isotropic_cm, p.total.dm_cm, p.total.weights_percent)
print(p.lab.matrix_cm, p.lab.dm_cm)
print(p.rank_norms_cm, p.bilinear_fraction)

# Same exchange, with raw SOC level order and phases.
raw = ex.project(a, b, -2.2, basis='input')
print(raw.exchange.isotropic_cm)
```

These two independently computed centers provide a numerical test of
the analysis. Their combination and the illustrative separation above
do not model a specific chemical dimer.

## Model, source conventions and projection

The [ORCA 7 POLY_ANISO manual, sections 5.34.1 and 5.34.3.2](https://www.faccts.de/docs/orca/7.0/manual/contents/spectroscopyproperties/poly_aniso.html)
specifies the Lines Hamiltonian and the addition of a dipolar
interaction. The Lines model approximates exchange for general
spin–orbit states. Here $Q_i$ is the projected physical spin or
`Center.exchange`, $A_i=L_i+g_e S_i$ and $J$ is the user-supplied
scalar, diagonal or general real 3×3 tensor in cm⁻¹. Positions are in
bohr. With $\hat r$ the unit intersite direction, use

$$
H_{12}=-Q_1^T J Q_2+A_1^T D A_2,\qquad
D=\frac{\alpha^2 E_h}{4hc\,r^3}(I-3\hat r\hat r^T).
$$

The dipole term is optional. Products between sites denote tensor
products, with the second site varying fastest. The reported
interaction excludes both single-site Hamiltonians, which are
needed to obtain physical levels. `aniso.couple` uses the same dipole
tensor. Local truncations must leave complete degenerate levels.
The method analyzes the retained product basis. It does not include
virtual exchange through discarded states or infer microscopic
exchange parameters from the SOC files.

For the default `basis='magnetic'` each local basis is defined by
[`aniso.pseudospin`](M3_ANISO.md) with the magnetic operator. Use its
principal axes or specify `axes=(frame1, frame2)`, where each frame is
a right-handed rotation with axes in columns or `None` for automatic
selection. The lab-frame Gram matrix of the moment fixes the principal
axes up to signs and degeneracies. See [Chibotaru and Ungur,
J. Chem. Phys. 137, 064112 (2012), Eq. (15)](https://ungur.org/assets/publications/2012/Chibotaru_JCP_2012.pdf#page=6).
The local basis columns in `site.basis` order the eigenstates of
the selected Z component from largest to smallest. The transverse
matrix elements fix the relative phases where possible.

Inspect `axes_resolved` before interpreting directions. A true entry
identifies an axis parallel to a nondegenerate principal direction
(relative tolerance 1e−7 and absolute tolerance 1e−8 in the principal
values). For tied principal values only the spanned space is intrinsic.
A false `phase_defined` entry indicates an undetermined adjacent-state
phase. A convention-dependent tensor can still be evaluated. Where
the Z component itself is degenerate, select a different frame or
use the input basis for a purely algebraic expansion.

For `basis='input'` the retained SOC states are taken consecutively
as $M=+s,\ldots,-s$ without diagonalizing any operator or adjusting
phases. This is useful for reproducing output or using an already
specified pseudospin. The raw SOC labels alone supply no physical
spin axes. `lab` is unavailable in this mode.

For $n=2s+1$ levels write $S_b$ for a standard spin matrix. The
following calculation is a direct Hilbert–Schmidt projection in each
chosen basis. It uses the orthogonality underlying the
[operator expansion, Eqs. (38)–(41)](https://ungur.org/assets/publications/2012/Chibotaru_JCP_2012.pdf#page=15).
For the Cartesian components of either lab vector $V$,

$$
T(V)_{ab}=\frac{3\,\mathrm{Re\,Tr}(V_a S_b)}{n s(s+1)},
\qquad K=T(Q_1)^T J T(Q_2)-T(A_1)^T D T(A_2).
$$

Thus the rank-(1,1) interaction is $-S_1^T K S_2$.
`site.operators` and `site.projection` stack the three Q rows and
then the three A rows in lab coordinates. The pseudospin columns
are local. `pair.lab` uses $F_1 K F_2^T$, where $F_i$ holds the
selected axes. This common frame is important for comparing sites.

## Coupling components and higher ranks

For any real $K$ define $j=\mathrm{tr}(K)/3$,
$G=(K+K^T)/2-jI$ and $W=(K-K^T)/2$. The
`isotropic_cm` scalar multiplies the identity, `symmetric_cm`
gives $G$ and `antisymmetric_cm` gives $W$.
`dm_cm` is $(W_{zy},W_{xz},W_{yx})$, giving
$+\mathbf d\cdot(\mathbf S_1\times\mathbf S_2)$ in the sign
convention of `aniso.exchange_tensor`. Swapping sites transposes
$K$ and reverses this vector. Under independent rotations of the
two spin frames the singular values of K are unchanged. The three
parts can change. Even isotropic physical exchange between two
standard spins can acquire an antisymmetric part in distinct local
frames. That alone is insufficient evidence for a microscopic
Dzyaloshinskii–Moriya interaction.

The printed weights are reproduced by $100\|X\|_F/\|K\|_F$ for
$X=jI,G,W$ in this order. These orthogonal components have **squared**
percentages summing to 10,000 for nonzero K. Electrolites returns
three zeros for zero K. This numerical convention was checked
against the native tables below.

`operator_cm()` returns the complete pair interaction in the selected
basis. `operator_cm(bilinear=True)` keeps only rank (1,1). For two
traceless doublet operators the two agree because the three Pauli
matrices span the traceless Hermitian space. Larger manifolds can
contain higher ranks. The use of products of Stevens operators is
discussed by [Chibotaru and Iwahara, Eqs. (6)–(7)](https://arxiv.org/pdf/1504.00784#page=4).
Here the coefficients come from the supplied pair Hamiltonian,
using the real extended Stevens normalization of `aniso.stevens`.

`stevens_cm(k,l)` returns coefficients **of H**, including the sign,
ordered by $q=-k,\ldots,k$ and $r=-l,\ldots,l$. For each local
operator replace the linear projection above with
$\mathrm{Tr}(V_a O_k^q)/\|O_k^q\|_F^2$ and contract the same
couplings. `rank_norms_cm[k,l]` uses unit-normalized operators and
gives the Frobenius norm of that rank block. This includes rank zero
to expose any scalar or one-site terms in arbitrary user operators.
`bilinear_fraction` is the squared norm of rank (1,1) divided by
the squared norm of the complete interaction, or NaN if it vanishes.
The rank analysis avoids materializing the dense pair matrix.
The dense `operator_cm` method defaults to at most 4,096 product states.

## ORCA 7.0.0 basis controls

The `FIRST-ORDER ANISOTROPIC MAGNETIC COUPLING` table identifies
the spin components with the main magnetic axes. In the tests below
the values follow the **raw input basis**. The local header separately
reports principal g values and axes. On both anisotropic doublets
these directions agree up to signs with the computed magnetic axes.
The component differences cannot be resolved by choosing axis signs.

For `af` the CoH₂ and CoCl₄²⁻ fragments contribute two states each.
The only exchange input is `PAIR` with $J=-2.2$ cm⁻¹. The four
absolute energies in cm⁻¹ are −3.444377450029, −3.419466137426,
3.428539399379 and 3.435304188076. In copies of the electronic inputs
we changed the first doublet on one site by a unitary $U$.
We used $V'=U^\dagger V U$ on the spin, magnetic and electric dipole
matrices and $C'=CU$ on the SOC eigenvectors, extending U with the
identity on all other levels. The two input energies agree exactly
at file precision. The physical system and the POLY_ANISO input text
stay fixed.

| Changed doublet | Unitary | Printed j (cm⁻¹) | Magnetic basis j (cm⁻¹) |
|---|---|---:|---:|
| None | Identity | 2.601440 | 4.566355 |
| Left | diag(i, 1) | 2.926693 | 4.566355 |
| Right | diag(i, 1) | 2.379938 | 4.566355 |
| Left | Real rotation below | −1.295121 | 4.566355 |
| Right | Real rotation below | −0.396438 | 4.566355 |

One can check the change using **only native tables**. For the phase
and the rotation respectively, $U^\dagger\sigma_a U=\sum_b R_{ab}\sigma_b$
gives

$$
R_{\rm phase}=\begin{pmatrix}0&1&0\\-1&0&0\\0&0&1\end{pmatrix},
\quad
U_{\rm rot}=\begin{pmatrix}0.6&-0.8\\0.8&0.6\end{pmatrix},
\quad R_{\rm rot}=\begin{pmatrix}-0.28&0&0.96\\0&1&0\\-0.96&0&-0.28\end{pmatrix}.
$$

All seven doublet matrix comparisons follow $K'=R_1^T K R_2$ within
6.29e−12 cm⁻¹. The two site g tables, including their signed axes,
and all printed zero-field energies are identical before and after
each change. Across the eight basis controls, including a four-state
site, the Zeeman levels along z and (1, −2, 3) change by at most
1.01e−13 cm⁻¹ at six fields from 0.25 to 5.75 T.
The effect concerns the interpretation of the tensor printout.
The energy spectra pass this invariance check.

For four states on a site, a general unitary need not induce a
three-dimensional rotation. Even the share of rank (1,1) in the
complete operator can change with a raw basis convention.

| CoH₂ × CoCl₄²⁻ retained dimensions | Input basis fraction | Magnetic basis fraction |
|---|---:|---:|
| 2 × 2 | 1.000000 | 1.000000 |
| 4 × 2 | 0.170371 | 0.759767 |
| 4 × 2, phase on first state | 0.182077 | 0.759767 |
| 4 × 2, rotation within first doublet | 0.077122 | 0.759767 |
| 4 × 4 | 0.008421 | 0.646664 |

The 18 controls comprise both signs of scalar exchange, LIN3, reversed
sites, two analytic doublets, mixed analytic and SOC sites, dipole
interactions, enlarged local bases and the eight changes above.
All exited 0 with the success marker. The ab initio controls also
emit floating-point underflow and sometimes denormal flags. The
maximum absolute deviations using `basis='input'` are as follows.

| Native quantity | Scope | Upper bound |
|---|---|---:|
| Lines full matrix and three parts | 18 × 36 components | 8.77e−10 cm⁻¹ |
| Dipolar full matrix and three parts | 2 × 36 components | 1.52e−7 cm⁻¹ |
| Relative norms | 60 percentages | 4.85e−4 percentage points |
| Absolute levels with local energies and all ranks | 96 levels | 2.36e−7 cm⁻¹ |

The independent tests also project full complex Hamiltonians by
least squares on nine spin products, reconstruct all ranks, check a
pure rank-(3,1) correction and verify site interchange and rotation
of the lab frame. General nonsymmetric lab tensors are covered by
these tests. See the [LIN9 input limitation](M3_POLY_ANISO_LOCAL.md#input-controls-and-reproduction).

## Reproduction

Run `python -m benchmarks.aniso_exchange` for offline replay and
`python -m pytest -q tests/test_aniso_exchange.py` for independent
controls. The compact [archive](../benchmarks/data/aniso_exchange_orca7.json)
contains all native inputs, references to their electronic files,
basis changes, exit statuses, component tables and spectra.

For a fresh run put the unmodified [CoH₂](M3_ANISO_ZEEM_SPECTRUM.md#orca-700-parser-control)
and [CoCl₄²⁻](M3_ANISO_ABCC_ORCA.md) electronic files
`co.CASSCF.anisofile` and `cobalt.CASSCF.anisofile` in `SRC`.
Use an absolute `ORCA_PATH` pointing to the ORCA 7.0.0 Linux x86-64
AVX2 distribution. The tested `otool_poly_aniso` SHA-256 was
`dad896bd4b5ef19049f1e2c0ceac807b5c4da040d608ee925f0959f64f18097a`.
Preparation verifies the electronic file hashes and writes a fresh
directory for each control, leaving the sources unchanged.

```bash
python -m benchmarks.aniso_exchange --prepare DIR --sources SRC
ulimit -s unlimited
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
for d in DIR/native/*
do
    (cd "$d" && "$ORCA_PATH/otool_poly_aniso" <poly.in >poly.out 2>poly.err
     echo $? >poly.status)
done
python -m benchmarks.aniso_exchange --collect DIR
```
