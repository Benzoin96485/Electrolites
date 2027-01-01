# Three-shell SOC matrices and ligand-field constants (H14)

[`ailft_three_soc`](../electrolites/ailft_three_soc.py) constructs the
spin-orbit operator and fits two shell constants in the same orbitals and
occupation blocks as [three-shell CASCI](M4_AILFT_THREE.md). The model has
one real s, p and d shell on the same atom. Each selected spin includes
every magnetic sublevel. The default `three_shell` call remains spin-free.

## Calculate a matrix or a spectrum

```python
import numpy as np
from electrolites import ailft_three_soc as so

v = np.diag([0.] + [15.]*3 + [30.]*5)
zeta = {'2p': 1., '3d': .25}
e = so.spectrum(v, {}, zeta, 17)
print(e - e[0])  # eV in this example

z = so.model_integrals(zeta)
fit = so.fit(z, 17, spin_free=(v, np.zeros((9,)*4)))
block, = fit.blocks
print(fit.zeta, fit.rank, block.reference.shape)   # 2, (18,18)
print(block.states[:2])
assert np.allclose(block.energies, e)
```

The one-electron input `z` has three **real antisymmetric** 9×9 matrices.
The order is s, px, py, pz, dxy, dyz, dz², dxz, dx²−y². The same energy
unit must be used for every integral, matrix and constant. `so.spinor(z)`
returns the Hermitian 18×18 matrix in alpha then beta order. In a real
spatial basis the factors of $i$ and $1/2$ follow from the Pauli matrices,

$$
 h_{\rm so} = i\sum_k z_k \otimes s_k
 \quad\Longrightarrow\quad
 [h_{\rm so}]_{\alpha,\beta} = \frac{i}{2}
 \begin{pmatrix}z_z&z_x-i z_y\\z_x+i z_y&-z_z\end{pmatrix}.
$$

Here the tensor product on the left is written orbital first and the
matrix on the right spin first. The charge convention is for electrons,
including when the convenient interpretation is a hole. The spherical
model uses $z_k=\zeta_p a^p_k+\zeta_d a^d_k$, where $L_k=i a_k$ acts on
just its own shell and $[L_x,L_y]=i L_z$. Since $L_s=0$, there is no
adjustable $\zeta_s$. General input matrices retain inter-shell terms,
including s–p and s–d, whenever both configurations survive the projection.

## Fit a supplied orbital space

```python
from pyscf import gto, scf
from electrolites import ailft, ailft_shells, ailft_three

mol = gto.M(atom='Ni 0 0 0; F 1.85 .1 .2; F -.6 1.7 .1', spin=2,
            basis={'Ni': 'def2-svp', 'F': '6-31g'}, verbose=0)
mf = scf.ROHF(mol).newton().run(conv_tol=1e-12)
assert mf.converged
one = ailft.ailft(mf, 8, conv_tol=1e-11)
mo, columns, n = ailft_shells.add_shell(mf, one, '2p')
columns['1s'] = [0]
r = ailft_three.three_shell(mf, mo, columns, n+2, core_holes=1, soc='exact')
print(r.occupations, r.zeta, r.zeta_rms)
print(r.soc.zeta, r.soc.rank, r.soc.matrix_rms)
b, = r.soc.blocks
print(b.energies + r.ecore, b.fitted_energies + r.ecore)
```

These quantities are in hartree except for occupations and dimensionless
diagnostics. The calculation uses the supplied orbitals and the same
real polar alignment of each shell as the spin-free fit. This fixes
column permutations, phases and independent rotations within each shell.
A physical rotation of a molecule generally changes the matrix entries.

- `soc='1e'` uses the nuclear Breit–Pauli operator. `'exact'` adds the
  unapproximated Coulomb and exchange **integrals for the mean field**.
  `'ri1x'` uses a fitted Coulomb term and one-center exchange. In all
  cases the many-electron operator used here is a sum of one-body terms.
  The explicit two-body SOC operator and spin-spin coupling are absent.
- The default spin-summed density is $2C_c C_c^T+\sum_b n_b C_b C_b^T/(2l_b+1)$.
  Within each selected spin, each spin-free multiplet counts once. Those
  spin averages have equal weight. For a fixed occupation the multiplicity
  count is the difference of determinant counts at $M=S$ and $S+1$.
  In this example the d⁸, p-hole and s-hole classes have 10/15/5 triplets
  and 15/15/5 singlets, giving populations 1.845238, 5.535714 and 8.619048.
  `occupations={'1s':2, '2p':6, '3d':8}` instead selects an explicit
  density. Counts must respect shell capacities and sum to `nelec`.
- `r.somf` contains the full reduced operator. `r.zeta` and `r.zeta_rms`
  describe the separate least-squares projections of its two diagonal
  shell blocks onto $a^p$ and $a^d$, as in [one](M4_AILFT.md) and
  [two shells](M4_AILFT_SHELLS.md). `r.soc` carries the many-electron
  result. This distinction matters when a selected space cannot measure
  one of the constants.

## Spin basis, projection and fit

For each occupation block form the spin-adapted highest weights at $M=S$.
For equal nonzero spins the alpha minus beta spatial contractions at the
highest weight multiply $i\,{\bf S}/(2S)$. Singlet–singlet elements vanish.
Between $S+1$ and $S$ contract $a^\dagger_\alpha a_\beta$ and restore all
projections with the rank-one Clebsch–Gordan coefficients used by
[QDPT](../electrolites/qdpt.py). Higher spin differences vanish. The reverse
block is the conjugate transpose. Sparse links match common spectator
strings inside the restricted spaces. Relative to ascending spin-orbital
masks, reversal within each spin in the PySCF convention contributes
$(-1)^{N-1}$ to the spin-flip contraction. Eigenvalues alone would miss a
sign change of an entire off-diagonal block.

`block.states` lists $(S,i,M)$ in the requested spin order, zero-based
spin-adapted configuration index and descending $M$. `block.highest_weights[S]`
returns alpha and beta bit strings and a sparse coefficient matrix whose
rows are the highest weights. Subsequent states are
$|S,M-1\rangle=S_-|S,M\rangle/\sqrt{(S+M)(S-M+1)}$.
`block.reference` and `block.fitted` contain only the complex SOC matrices.
For externally supplied matrices in these precise CSFs and phases, call
`so.fit_matrices([block.reference], 17)` for the first 17-electron example.
An independent state basis requires transforming **both** the target and
model to a common basis before comparison.

Write $A^b_k$ for the projected unit SOC matrix of shell $k$ in occupation
block $b$, and $B^b$ for its target. The real fit minimizes

$$
 \sum_b \left\| B^b-\sum_{k=p,d}\zeta_k A^b_k\right\|_F^2 .
$$

Every complex entry counts once. Real and imaginary components are stacked
before QR and the two-column rank is determined with an SVD. `matrix_rms`
divides the residual norm by $\sqrt{\sum_b \dim(b)^2}$. `residual` divides
by the target norm. `soc_fixed` in the orbital API or `fixed` in the SOC
API can hold selected constants at explicit values. A non-identifiable
constant is NaN, with `nullspace` and the minimum-norm `representative`
available. Filling both inner shells leaves only $\zeta_d$ visible, and
selecting singlets only leaves neither. Separate `limits` dictionaries
define uncoupled blocks. A single bound `core_holes=1` keeps the subspaces
with a hole on either inner shell coupled.

The spin-free matrix fit retains its established one-weight-per-multiplet
convention. For the spin-mixed energies its scalar blocks are replicated
over $M$. The reference and model use their respective spin-free integrals
and respective SOC matrices. The energies are ordered within each
occupation block. `energies=False` on `three_shell` skips both sets of
diagonalizations. Standalone `so.fit` or `so.fit_matrices` computes
energies when given `spin_free=(h1,h2)` and optionally a different
`fitted_spin_free`. Only the specified subspace is diagonalized. Omitted
multiplets cannot contribute through virtual SOC mixing.

`dense_limit` caps the determinant count at each spin projection.
`soc_max_memory` (`max_memory` in the SOC module) defaults to 2000 MB and
checks an estimate of the dense all-$M$ arrays before building them.
The estimate omits allocator and library overhead, host AO work, and the
separate spin-free fit. The full half-filled space would have 48,620 rows,
so restrictions are essential there. The implementation supports the
same nonrelativistic, real, all-electron orbital references as the
spin-free module. See the separate modules for [orbital
optimization](M4_AILFT_ORBITAL.md) and [E1 and E2 absorption of the
SOC levels](M4_AILFT_INTENSITIES.md). Dynamical correlation is omitted.


## Independent checks

[Tests](../tests/test_ailft_three_soc.py) contract Pauli operators by
explicit annihilation from determinants at **all** projections, then
apply the spin-lowering ladder to the highest weights. This checks the
complex matrix entries, including the cross-spin phases for 1, 2, 3, 16
and 17 electrons. The three-electron test restricts d to zero occupation
and includes doublets and quartets. Additional tests solve a direct
two-particle or two-hole Hamiltonian with no spin adaptation. For holes
the one-body term is $-h^T-(2J-K)$, including the negative transpose of
the spinor SOC matrix and a separate filled-shell scalar. The tests
compare arbitrary Coulomb and SOC matrices and radial models with the
three-shell transfers, including one-hole and no-hole projections.

The NiF₂ tests check the d and p+d limits using the same density and
orbitals, random independent within-shell rotations and reflections, and
a rigid rotation of the molecule followed by a fresh SCF and one-shell
optimization. The rotated relative energies agree within $2\times10^{-6}$
Eh and the two orbital constants within $5\times10^{-8}$ Eh. Artificial
targets test complex least squares, fixed and hidden parameters,
inter-shell couplings and disjoint occupation blocks. With CuPy disabled,
`so.fit(so.model_integrals({'2p':1., '3d':.25}), 12, core_holes=1)` had
2,226 rows, rank two, RMS $3.9\times10^{-17}$ and peak process RSS
1,119,344 KiB on the test host. The returned CPU reference matrix owns
its storage so retaining it does not retain the two design columns.

## ORCA 7.0.0 forward controls

The [benchmark](../benchmarks/ailft_three_soc.py) supplies each complete
numerical deck. The [archive](../benchmarks/data/ailft_three_soc_orca7.json)
records 25 sets of spin-free roots, the lowest SOC eigenvalue in hartree
and all printed SOC spacings in cm⁻¹. Every archived job reported normal
termination. Extraction checks the version, input echo, electron count,
parameter and field tables, spin-free roots, the SOC-only QDPT marker,
the complete level indices and the two printed spacing units. Here the
conversion is 27.2113834 eV and 219474.63107 cm⁻¹ per hartree as used by
this ORCA executable. The 0.01 cm⁻¹ print step allows differences of
about $6.2\times10^{-7}$ eV. These checks address `orca_lft -sim` for
the particular inputs below. They cannot establish the behavior of other
versions, CASSCF parameter extraction, or the general ORCA SOC operator.

### Odd-electron three-shell spectrum

A free one-hole example provides an analytic test without radial integrals.
In `spd`, Ni⁺ has 17 active electrons, all nine doublet roots, a diagonal
field of 0 eV on s, 15 eV on p and 30 eV on d, all F/G/R integrals zero,
$\zeta_p=1$ eV and $\zeta_d=0.25$ eV. For an electron the shifts are
$\zeta [j(j+1)-l(l+1)-3/4]/2$. Each one-hole energy equals the filled
energy minus one spinor eigenvalue. The independent prediction in eV
is therefore $0$ (six), $0.625$ (four), $14.75$ (four), $16.25$ (two)
and $30.25$ (two). Removing the inactive and uncoupled s spectator
removes only the last pair.

ORCA's `pd` control without that spectator agrees for all 16 levels.
With the spectator ORCA prints 0.0000, 0.0562, 0.0562, 0.1517 eV for
the **first four** spacings. For a field-free spin orbital, time reversal
$T=i\sigma_y K$ changes the signs of $i$ and spin together. It commutes
with this Hamiltonian. On the odd-electron space $T^2=-1$, so $T\psi$
is orthogonal to $\psi$ at the same energy. Thus each sorted adjacent
pair must be degenerate even in an anisotropic electric field. This
constraint is independent of orbital phases and a common energy offset.

| Control | Maximum difference in spin-free roots (eV) | Maximum difference in SOC gaps (eV) | Largest ORCA adjacent pair splitting (eV) |
| --- | ---: | ---: | ---: |
| `spd` spherical | 3.45e−10 | 0.556186 | 0.500000 |
| `spd-aniso` diagonal, inequivalent components | 1.26e−9 | 0.390056 | 0.297990 |
| `spd-p` only p SOC | 3.45e−10 | 0.500001 | 0.500001 |
| `spd-d` only d SOC | 3.45e−10 | 0.318814 | 0.249999 |
| `spd-electron` formal one-electron model | 6.55e−10 | 1.000000 | 0.707107 |
| `pd`, `pd-aniso`, `pd-p`, `pd-d` | ≤1.23e−9 | ≤5.76e−7 | 0 |

The spherical set was reproduced exactly on rerunning the input, replacing
`LFTCase 1s2p3d` with `Shell_PQN= 1, 2, 3, 0`, and using Cu²⁺ at the
same active electron count. The first pair in the anisotropic case still
splits by 0.016445 eV. Spin-free agreement and full doublet counts rule
out missing roots and an incorrect scalar zero as explanations of the
pair splitting. Its internal cause is unknown. We retain the Hermitian,
time-reversal-invariant spinor model.

The 16-electron `spd-holes` full CI also differs in SOC gaps by up to
0.871424 eV. With the [spin-free benchmark](M4_AILFT_THREE.md) numerical
parameters, `all_drop` (153 levels), `ras_drop` (125) and `orig_drop` (125)
give differences of 9.394141, 8.013010 and 6.909662 eV respectively.
These three set $F^0_{dd}=0$ **in both programs**. Together with the
other controls, all 24 such decks had spin-free errors below
$1.37\times10^{-9}$ eV. The remaining `orig` control includes the
template $F^0_{dd}=23.31$ eV. Its ORCA roots and SOC table match
`orig_drop` exactly, despite an expected spin-free change of up to
839.16 eV. Keeping that test separate avoids attributing the monopole
discrepancy to SOC.

### Single-shell scaling control

For a single hole in a spherical shell the interval must be
$(l+1/2)|\zeta|$. We used the `-p_case -soc` and `-d_case -soc`
conventions with `Shell_PQN`, zero radial integrals, complete doublet
roots, and all parameters in eV. These are formal operator tests.

| Input constant (eV) | Predicted p⁵ gap (eV) | ORCA p⁵ gap (eV) | Predicted d⁹ gap (eV) | ORCA d⁹ gap (eV) |
| ---: | ---: | ---: | ---: | ---: |
| 0.036749324 | 0.055124 | 40.817076 | 0.091873 | 0.091874 |
| 0.25 | 0.375 | 40.817076 | 0.625 | 0.625001 |
| 1.0 | 1.5 | 40.817076 | 2.5 | 2.500000 |

The p⁵ SOC tables remain identical despite different printed `ZETA_P`.
`LFTCase 2p` at 0.25 eV gives the same result. The p¹ test reverses the
multiplicities and retains the same interval. The constant 329211.95 cm⁻¹
is consistent with using $\zeta_p=1$ **hartree** independently of these
inputs. A simple unit rescaling of the requested parameter cannot account
for the absence of any response. The d⁹ controls follow the specified
constants within $5.61\times10^{-7}$ eV. The two-shell p+d controls above
also follow the requested p constant. The single-shell observation does
not explain the three-shell loss of Kramers degeneracy.


## Physical fits and CPU/A100 comparisons

`--systems --gpu` used the same def2-SVP orbitals on both backends,
an optimized d shell with the other two shells added in the given MOs,
and `soc='exact'`. The [geometries and guesses](../benchmarks/ailft.py)
are fixed. Each occupation space uses its own default mean-field density.
The p+d rows close 1s, and the d rows close both inner shells. Columns in
cm⁻¹ give orbital constants and the all-$M$ SOC matrix RMS. The final
column is the RMS difference in ground-referenced levels, **including**
the separate scalar fit.

| System | Space | Levels | SOC rank | $\zeta_p$ | $\zeta_d$ | SOC RMS | Gap RMS |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Ni²⁺ | full | 153 | 2 | 87167.053 | 698.334 | 1.10e−5 | 0.000312 |
| | ≤1 inner hole | 125 | 2 | 86836.170 | 687.955 | 1.01e−5 | 0.000318 |
| | p+d | 120 | 2 | 86205.395 | 692.856 | 1.30e−5 | 0.000257 |
| | d | 45 | 1 | 86077.085 | 664.145 | 1.04e−6 | 0.000054 |
| Ni(H₂O)₂²⁺ | full | 153 | 2 | 87161.939 | 690.361 | 45.581 | 228.015 |
| | ≤1 inner hole | 125 | 2 | 86831.065 | 680.096 | 41.704 | 229.341 |
| | p+d | 120 | 2 | 86200.327 | 684.935 | 53.769 | 219.025 |
| | d | 45 | 1 | 86072.002 | 656.547 | 0.472 | 150.914 |

For both systems the absolute errors of the **reduced operators** against
the independent one- and two-shell runs were below $2.8\times10^{-16}$ Eh
at matching density. The d-only p value in the table can be measured
in the orbital projection but is NaN in the many-electron fit. The large
molecular residuals illustrate the limits of two isotropic shell constants
and a spherical radial model in a ligand environment. The full reference
matrix preserves anisotropy and inter-shell terms.

On an A100-SXM4-40GB with six host threads, CPU/GPU maxima across these
eight fits were $7.8\times10^{-16}$ Eh for the reduced integrals,
$4.5\times10^{-16}$ Eh for the projected or fitted complex matrices,
and $3.5\times10^{-12}$ Eh for the mixed levels. Across the 25 archived
inputs the largest CPU/GPU difference was $2.19\times10^{-10}$ **eV**.
The allocation also ran host checks. Indicative wall times per fit,
excluding the orbital optimization, were 0.34–0.39 s CPU and 14–15 s
GPU for the atom, 2.76–2.82 s CPU and 16.5–17.2 s GPU for the complex.
The CPU was faster for these small problems.

The GPU path uses the existing active-integral transformation, exact
SOMF two-electron builds, CuPy magnetic-sublevel expansion, QR, scalar
matrix addition and Hermitian diagonalization. The AO nuclear term and
`ri1x` treatment, spin adaptation, sparse determinant projections and
small final SVD use the host. Public results are host arrays. No fitting
or diagonalization of individual degenerate orbital eigenvectors is
required for the spin expansion.

## Reproduction and provenance

From the project root with the project on `PYTHONPATH`, omit `--gpu` on
a host without a CUDA device.

```bash
python -m pytest -q tests/test_ailft_three_soc.py tests/test_ailft_three.py tests/test_ailft_three_gpu.py
python -m benchmarks.ailft_three_soc --gpu
python -m benchmarks.ailft_three_soc --systems --gpu
```

For an independent ORCA replay, use ORCA 7.0.0 in a new scratch directory.
`spd/calc.inp` and `pd/calc.inp` give the smallest paired witness above.

```bash
work=$(mktemp -d "$SCRATCH/ailft-soc.XXXXXXXX")
python -m benchmarks.ailft_three_soc --decks "$work"
for job in "$work"/*; do
    (cd "$job" && orca_lft calc.inp -sim > calc.out 2>&1)
done
python -m benchmarks.ailft_three_soc --extract "$work" --data "$work/results.json"
```

- [Rao et al., Inorg. Chem. 63 (2024), 24672–24684](https://doi.org/10.1021/acs.inorgchem.4c03893),
  p. 24674, Eq. (1) and surrounding discussion, describe the linear
  many-particle matrix model and the possible inclusion of $\zeta$.
  The [original AILFT fit](https://doi.org/10.1007/430_2011_57), Eq. (9),
  and orbital alignment are discussed in [single-shell AILFT](M4_AILFT.md).
- [Neese, Lang and Chilkuri, Effective Hamiltonians in Chemistry](https://www.cond-mat.de/events/correl20/manuscripts/neese.pdf#page=7),
  Eq. (18), pp. 4.7–4.8, supplies the imaginary spatial SOMF convention
  and spin projections.
- The [ORCA 7 CASSCF manual](https://www.faccts.de/docs/orca/7.0/manual/contents/modelchemistries/CASSCF.html)
  Section 3.15.16 discusses effective SOC constants and lists `ZETA_P` and
  `ZETA_D` in eV. The [utility manual](https://www.faccts.de/docs/orca/7.0/manual/contents/utilitiesvisualization/utilities.html#orca-lft)
  Section 9.2.15 lists the `-soc` template option. The three-shell projected
  complex least-squares fit and its rank diagnostics here are an extension
  of these relations. No undocumented ORCA fitting rule was assumed.
