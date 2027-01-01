# Spectra of high-spin multiplets

A rank-two zero-field tensor and a linear g matrix can miss different
parts of a spectrum. `electrolites.aniso_giant_spin` accepts the full
even-rank zero-field Hamiltonian and odd-rank magnetic moment of one
multiplet. Vary the two rank limits separately. A second diagnostic
measures sensitivity to the choice of electronic states.

```python
import numpy as np
from benchmarks.aniso_zeeman import replay, model
from electrolites import aniso, aniso_giant_spin as gs, aniso_cw_epr as cw

archive, co = replay()
soc = model(co)
p = aniso.pseudospin(soc, size=8)
full = gs.from_pseudospin(p)
reduced = full.truncated(zfs_rank=2, moment_rank=1)
B = np.array([[0., 0., 0.], [1., -2., 3.]])
print(full.g_matrix)
print(full.gap_error_bound(reduced, B))
print(gs.isolation(soc, 0, 8, B).level_error_bound_cm)
print(cw.lines(full.model(), 5.125, 4.5, orientation=[1, -2, 3]).frequency_ghz)

# S = 3/2. A cubic magnetic operator drives a delta-M = 3 transition.
m = gs.from_coefficients(1.5, {}, {
    (1, 0): [0, 0, 2], (1, 1): [2, 0, 0], (1, -1): [0, 2, 0],
    (3, -3): [.2, 0, 0]})
print(cw.lines(m.model(), 1., 5., orientation=[0, 0, 1],
               polarization=[1, 0, 0]).strength_mu_b2)
```

## Conventions and scope

[Chibotaru and Ungur, JCP 137, 064112, Eqs. 38–39 and Table VII](https://ungur.org/assets/publications/2012/Chibotaru_JCP_2012.pdf#page=14)
give the tensor decomposition and time-reversal parity. In descending
pseudospin $M$ order and with field $B$ in tesla we use

$$H(B)=\sum_{k\ {\rm even},q} b_{kq}O_k^q+
\mu_B B^\mathsf{T}R\sum_{k\ {\rm odd},q} a_{kq}O_k^q.$$

The scalars $b$ are in cm⁻¹ and the local three-vectors $a$ represent
$A=-\mu/\mu_B$. Reverse the sign of the printed SINGLE_ANISO magnetic
moment. $R$ is a proper rotation with the local axes in its columns,
default identity. A scalar, diagonal or full local `g=` can replace
the odd-rank expansion. `g_matrix` has laboratory rows and local spin
columns, obtained by projecting all three laboratory $A_i$ on $S_j$
under the trace. The principal values computed from traces of $A_i A_j$
include the higher ranks and can differ from singular values of `g_matrix`.

Use signed $(k,q)$ with $|q|\le k\le 2S$. Negative $q$ means sine.
`normalization='stevens'` uses the [primitive extended Stevens operators](M3_ANISO.md#operators).
`normalization='ito'` uses the real irreducible tensors of the article.
For `from_pseudospin` the mean energy drops out. Time reversal conjugates
the matrix, reverses both indices and multiplies entry $ij$ by
$(-1)^{i+j}$. We reject undefined relative phases and wrong parity above
`tolerance` in relative Frobenius norm with an allowance for floating-point
roundoff. We remove the residual by symmetrization. A weak matrix element
that sets a phase can make the coefficients sensitive to numerical noise.
Use another axis choice or check invariant observables first.

`model()` gives a `SpinOrbitModel` for [Zeeman levels](M3_ANISO_ZEEM_SPECTRUM.md),
[CW-EPR](M3_ANISO_CW_EPR.md) and magnetic thermodynamics. Its spin field
is the pseudospin and its orbital field encodes $A-g_e\tilde S$.
Use the original electronic matrices for microscopic spin, orbital,
spin-only exchange and contact observables. The model keeps operators
linear in field. Mixing with the rest of the electronic spectrum can
produce higher powers in field.

## Error diagnostics derived here

For two expansions in the same basis each ordered eigenvalue shift is
bounded between the least and greatest eigenvalues of the Hamiltonian
difference by the min-max principle. Subtracting shifts gives
`gap_error_bound`, their spectral span, in cm⁻¹. This controls transition
frequencies by sorted indices. A near crossing can change intensities
even if this span is small.

`isolation` treats the multiplet $P$ and the rest $Q$ at each Cartesian
field. A cut through a degeneracy at zero field is rejected. Write
$g$ for the smaller of the gaps to the highest of the prescribed number
of lower $Q$ levels and the lowest remaining upper $Q$ level, using the
spectra of $H_{PP}$ and $H_{QQ}$. A missing boundary gives infinity.
Let $v=\|H_{PQ}\|_2$. The off-diagonal perturbation has norm $v$,
so $g>2v+\epsilon$ guarantees separation all the way from uncoupled
to coupled blocks, with `degeneracy_cm` giving $\epsilon$.

For $g>\epsilon$, `level_error_bound_cm` gives
$2v^2/(\sqrt{g^2+4v^2}+g)$ for each absolute ordered level error.
For a projected eigenvalue $p_j$, use the trial space of all lower
$Q$ states together with the $P$ states through $j$. The Rayleigh quotient
there is bounded by the largest eigenvalue of the two by two matrix with
diagonal $p_j,p_j-g$ and coupling $v$. The upper $Q$ states and the $P$
states starting at $j$ give the reverse inequality. If the boundary
closes we report infinity. The tests cover an interior multiplet and
an uncoupled exact crossing where the lowest pair changes identity.
These are sufficient pointwise diagnostics. Check a finer field grid
near a small gap and assess thermal populations separately.

A counterexample uses the archived 40-state CoCl₄²⁻ data. Select eight
states, keep all ranks and increase laboratory $B_y$. Errors compare the
first eight ordered levels with and without the other 32 in the same
zero of energy. All tabulated values apart from field are in cm⁻¹.

| T | Signed gap | Coupling norm | Guaranteed separation | Largest level error |
|---:|---:|---:|:---:|---:|
| 10 | 72.801 | 14.157 | yes | 1.455 |
| 20 | 55.611 | 28.313 | no | 6.251 |
| 50 | 1.984 | 70.783 | no | 39.350 |
| 60 | −16.492 | 84.939 | no | 53.742 |

## Native SINGLE_ANISO controls

The [ORCA 7 manual](https://www.faccts.de/docs/orca/7.0/manual/contents/spectroscopyproperties/single_aniso.html)
describes `MLTP`, `NCUT` and `ZEEM`. The [archive](../benchmarks/data/aniso_giant_spin_orca7.json)
contains both printed decompositions, axes and 2,800 energies. Each run
used `MLTP` and `NCUT` equal to 4, 6, 8, 10 or 12. The five directions
were x, y, z, (1,−2,3) and (2,1,−1), normalized, at 0.125 through
15.125 T in 2.5 T steps. For the printed axes we used the nearest
orthogonal frame by polar decomposition. The same frame was used for
both coefficient tables. The CoH₂ six-state pseudospin has adjacent
X links as small as $5.6\times10^{-5}$ in μB. The independent SOC
reconstruction uses a checked reversal tolerance of $10^{-5}$ here.
The comparison uses spectra invariant under changes of phases.

Each entry below is a maximum absolute level error in cm⁻¹ versus the
SOC model restricted to the selected states. All curves use their own
zero-field ground level for the energy origin. The last three columns
keep only rank two in $H_0$, only rank one in $A$, or both, starting
from the complete printed ITO expansion.

| Center | States | Native ZEEM | ITO | Printed Stevens | D only | g only | D and g |
|---|---:|---:|---:|---:|---:|---:|---:|
| CoH₂ | 4 | 3.10e−5 | 9.43e−6 | 9.43e−6 | 9.43e−6 | 16.06 | 16.06 |
| CoH₂ | 6 | 3.10e−5 | 6.09e−6 | 0.270 | 317.41 | 23.42 | 317.43 |
| CoH₂ | 8 | 3.10e−5 | 6.35e−6 | 0.951 | 97.58 | 17.10 | 94.61 |
| CoH₂ | 10 | 3.10e−5 | 5.06e−6 | 4.572 | 747.76 | 18.84 | 746.15 |
| CoH₂ | 12 | 3.10e−5 | 6.80e−6 | 1.735 | 435.10 | 20.49 | 427.52 |
| CoCl₄²⁻ | 4 | 2.05e−5 | 3.69e−6 | 3.69e−6 | 3.69e−6 | 0.081 | 0.081 |
| CoCl₄²⁻ | 6 | 2.06e−5 | 5.39e−6 | 0.901 | 901.90 | 13.05 | 902.88 |
| CoCl₄²⁻ | 8 | 2.06e−5 | 4.50e−6 | 1.249 | 1139.4 | 16.39 | 1145.0 |
| CoCl₄²⁻ | 10 | 2.06e−5 | 1.00e−5 | 0.269 | 1830.5 | 18.37 | 1834.0 |
| CoCl₄²⁻ | 12 | 2.06e−5 | 7.64e−6 | 1.326 | 2138.5 | 19.95 | 2141.5 |

These are chosen consecutive SOC states. Combining distinct electronic
terms can give a deliberately poor low-rank spin model. The independent
`from_pseudospin` energies differ by at most $9.16\times10^{-7}$ cm⁻¹
from the SOC restriction. The largest effect of including all 40 states
on these grids is 3.464 cm⁻¹.

Both zero-field coefficient tables give the same matrix to
$2\times10^{-11}$ cm⁻¹. Correcting just these five magnetic conversion
factors, for both signs of $q$, brings all laboratory magnetic matrices
within $3\times10^{-12}$ of the ITO reconstruction. The first two
also occur in [the previous control](M3_ANISO.md#coh₂-moment-conversion-in-orca-700).

| $k$ | Order magnitude | Printed $K^2$ | Primitive $K^2$ |
|---:|---:|---:|---:|
| 5 | 3 | 3.750 | 8.750 |
| 7 | 7 | 107.250 | 53.625 |
| 11 | 4 | 9009.000 | 18018.000 |
| 11 | 5 | 321.750 | 160.875 |
| 11 | 6 | 911.625 | 1823.250 |

As a separate calculation, the unweighted transverse CW-EPR strengths
at 5.125 T along (1,−2,3) for CoH₂ with ten states differ by up to
$1.42\times10^{-7}$ μB² for the ITO expansion and 1.238 μB² for the
printed Stevens coefficients against the same SOC projection. ORCA
supplied the coefficients and energy files. Electrolites computed the
strengths. The native ZEEM tables agree with direct diagonalization.

## Independent Mn₁₂-acetate spectrum

[Bircher et al., Eq. 1 and Table I](https://arxiv.org/pdf/cond-mat/0407239#page=3)
give two fits to neutron scattering on fully deuterated Mn₁₂-acetate.
For $S=10$ use $B_{20}=D/3$, $B_{22}=|E|$, $D=-0.0570$ and
$B_{40}=-2.78\times10^{-6}$ meV. Sets I and II give $(B_{44}, |E|)$
of $(−3.2\times10^{-6}, 0.00068)$ and $(5.1\times10^{-6}, 0.00053)$
meV. Convert meV to cm⁻¹ using $10^{-3}e/(100hc)$. With $g=2$ and
transverse polarization at 2.1 K the mean frequency, weighted by the
population difference times the squared dipole, from the lowest two
states into the next two is 300.928 or 300.933 GHz. Removing fourth
rank without refitting gives 261.847 or 261.855 GHz. Explicit angular
momentum polynomials independently check the matrix elements.

[Parks et al., Fig. 2](https://arxiv.org/pdf/cond-mat/0110658#page=2)
report 300.6 GHz at 2.1 K. [Zhong et al.](https://arxiv.org/pdf/cond-mat/9809133#page=5)
observed the corresponding 1.24 meV peak. This compares the position of
one band across samples. The two fits remain indistinguishable at the
scale of these observations. No line broadening or sample disorder
parameters were fitted.

## Reproduction

Run `python -m benchmarks.aniso_giant_spin` offline and
`pytest -q tests/test_aniso_giant_spin.py` for the analytic checks.
For a fresh run use ORCA 7.0.0, SINGLE_ANISO v1.0.0 compiled `04-12-26`,
[the same utility binary and CoH₂ input](M3_ANISO_ZEEM_SPECTRUM.md#orca-700-parser-control)
and the [CoCl₄²⁻ input](M3_ANISO_ABCC_ORCA.md#second-pair-at-a-measured-triclinic-geometry).
Place `co.CASSCF.anisofile` and `cobalt.CASSCF.anisofile` together under
`SOURCES`. The collector checks their SHA-256 hashes against the original
SOC replay. Regenerating on another machine may change those binary files.
Use an absolute `ORCA_PATH` and a fresh directory `RUN`.

```bash
python -m benchmarks.aniso_giant_spin --prepare "$RUN" --sources "$SOURCES"
ulimit -s unlimited
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
for d in "$RUN"/*
do
    (cd "$d" && "$ORCA_PATH/otool_single_aniso" <co.anisoinp >utility.out 2>utility.err
     echo $? >utility.status)
done
python -m benchmarks.aniso_giant_spin --collect "$RUN"
```

All ten utilities returned 0 with `SINGLE_ANISO ENDED  OK` and five
energy tables each. Repeating the preparation, utility executions
and collection produced a byte-identical numerical archive.
