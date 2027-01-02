# CASPT2-K

`electrolites.caspt2k.CASPT2K` is FIC-CASPT2 with the zeroth-order Hamiltonian of
Kollmar, Sivalingam and Neese (2020). It has no empirical shift parameter. All
parts except the diagonal blocks of six excitation classes are those of
`caspt2_gpu.CASPT2`. It runs on the CPU and the GPU.

## Definition

The spin-summed Koopmans matrices of the active orbitals are

```math
K^+_{tu} = \sum_\sigma\langle 0|a_{t\sigma}[H,a^\dagger_{u\sigma}]|0\rangle, \qquad
K^-_{tu} = \sum_\sigma\langle 0|a^\dagger_{t\sigma}[H,a_{u\sigma}]|0\rangle, \qquad
F_{tu} = \tfrac12 (K^+_{tu}-K^-_{tu})
```

with the CASPT2 Fock matrix $`F`$. The active Fock matrices $`F^+`$ and $`F^-`$ are
the one-body operators that reproduce $`K^+`$ and $`K^-`$ (Eq. 19 of the article). With
$`D_{tu}=\langle E_{tu}\rangle`$,

```math
K^+_{tu} = \sum_v F^+_{vu}(2\delta_{tv}-D_{tv})
 - \sum_{vw}F^+_{vw}\left(\langle E_{tu}E_{vw}\rangle-D_{tu}D_{vw}\right)
```

```math
K^-_{tu} = -\sum_v F^-_{uv}D_{tv}
 + \sum_{vw}F^-_{vw}\left(\langle E_{tu}E_{vw}\rangle-D_{tu}D_{vw}\right)
```

The unknowns are $`F_{vw}/(1+\delta_{vw})`$ with $`v\ge w`$. The inverse eigenvalues
of the symmetric coefficient matrix are regularized, $`x^{-1}\to x/(x^2+\alpha^2)`$,
with $`\alpha`$ = `treg` = 0.01.

| Classes | Electrons in the active space | Active Fock matrix in the diagonal block |
|---|---|---|
| A, B, E | one or two more | $`F^+`$ |
| C, F, G | one or two fewer | $`F^-`$ |
| D, H | unchanged | $`F`$ |

The diagonal block of a class is $`\langle P|F^\pm-\langle F^\pm\rangle|Q\rangle`$. The
blocks between classes keep $`F`$ (Eq. 25).

### Packing Eq. 19 and checking the erratum

For real orbitals let $D^+=2I-D$, $D^-=D$ and write
$C_{tu,vw}=\langle E_{tu}E_{vw}\rangle-D_{tu}D_{vw}$. Define
$\mathcal S_{tu}$ as the **average** over $tu$ and $ut$. The packed
system in [`_system`](../electrolites/caspt2k.py) is

```math
X^{\pm}_{tu,vw}=\pm 2\,\mathcal S_{tu}\mathcal S_{vw}
 \left[\delta_{uw}D^{\pm}_{tv}-C_{tu,vw}\right],
 \qquad t\ge u,\quad v\ge w .
```

The factor two accounts for the choice of unknown in Eq. 21. Thus the
four two-body expectations have equal coefficient $-1/2$ for attachment
and $+1/2$ for removal. The density products contribute $+2D_{tu}D_{vw}$
and $-2D_{tu}D_{vw}$ respectively. This follows by inserting a real
symmetric trial Fock matrix in Eq. 19 and collecting its entries.

The original printed Eq. 22 gives the wrong fluctuation sign for
attachment. We also checked the [publisher's online erratum](https://pubs.aip.org/aip/jcp/article/153/1/019901/199120/Erratum-An-alternative-choice-of-the-zeroth-order).
The grouped signs and factors in its electronic rendering are ambiguous.
For example, reading the outer minus followed by three inner minuses for
attachment, and the four unscaled positive terms for removal, gives
$(X^+,X^-)=(6,0)$ for one singly occupied orbital. Here
$D=\langle E^2\rangle=1$ and the fluctuation must vanish. Eq. 19
requires $(2,-2)$. For $H=hN+g n_\alpha n_\beta$ the regularized solutions
must be $(h+g,h)\,4/(4+\alpha^2)$. The [tests](../tests/test_caspt2k.py)
check this limit as well as correlated determinant sums. This observation
concerns the rendering and does not identify the equations used by ORCA.

The regularization depends on the orbital basis because the packed
coordinates weight diagonal and off-diagonal entries differently. The
article does not specify a basis. The default `active_basis='natural'`
uses natural orbitals. `'canonical'` diagonalizes the ordinary active
Fock matrix. `'reference'` fits in the supplied active orbitals, useful
for comparing a common checkpoint. `fit_rotation` maps the working
canonical basis to the fitting basis. Energies in the latter mode can
depend on active rotations. Degenerate eigenspaces also need a convention.

## Usage

```python
from pyscf import fci, gto, scf, mcscf
from electrolites.caspt2k import CASPT2K

mol = gto.M(atom='N 0 0 0; N 0 0 1.6', basis='cc-pvdz', verbose=0)
mf = scf.RHF(mol).run(conv_tol=1e-12)
mc = mcscf.CASSCF(mf, 6, 6)
mc.fcisolver = fci.direct_spin0.FCISolver(mol)
mc.run(conv_tol=1e-11)
assert mf.converged and mc.converged
pt = CASPT2K(mc, nfrozen=2)
pt.backend = 'cpu'            # default 'gpu'
pt.kernel()
assert pt.converged
pt.e_tot, pt.e_class, pt.min_denominator, pt.class_a_lower_bound
pt.fock_plus, pt.fock_minus
```

`root`, `shift`, `imag_shift`, `coupled=False` (CASPT2-D), `density_fit` and the
other options of `CASPT2` apply. `ipea` and `fock_dm_ao` raise an error. The plain
`CASPT2` has the same new `backend='cpu'` option. The CPU path is meant for
small active spaces, up to about eight orbitals. Inspect `converged`,
`cycles` and `residual_norm` after the coupled solve. The final update
counts even when it reaches `max_cycle`. A failed solve can still return
an energy estimate.

MS-CASPT2-K, where the first-order function of each state is its own CASPT2-K one:

```python
from electrolites.mrpt2_multistate import MSCASPT2
ms = MSCASPT2(sa_mc, h0='koopmans', backend='cpu')
ms.kernel()
```

The effective Hamiltonian of MS-CASPT2 needs only the first-order functions, so this
combination needs no further definition. It is not part of the article or of ORCA. XMS, XDW, RMS and the
MS-MR contraction would need Koopmans matrices of averaged or rotated states, which
are not defined in the article. They raise an error.

## Validation

`tests/test_caspt2k.py` uses these references:

- Determinant sums (`mrpt2_ref`), where $`F^\pm`$ is obtained from matrix elements of
  $`H_{act}`$ between $`E_{ti}|0\rangle`$ or $`E_{at}|0\rangle`$, without density
  matrices. CH4 CASCI(4,4), singlet and triplet, frozen core, real and imaginary
  shifts, density fitting: class energies and totals within 1e-9 Eh.
- For `treg = 0` the classes E and G are those of FIC-NEVPT2 (1e-10 Eh).
- $`K^\pm`$ of a high-spin determinant from its orbital energies.
- Independence of the input active orbitals.
- The MS-CASPT2-K effective Hamiltonian from determinant first-order functions
  (1e-8 Eh).
- CPU and GPU agree to 1e-10 Eh per class, also with density fitting and the H class
  in blocks.

## Comparison with ORCA 7.0.0

### Holding the orbitals fixed

[The replay](../benchmarks/caspt2k_reference.py) uses [inactive and active
columns and the two printed coefficient spectra](../benchmarks/data/caspt2k_reference.json)
from 11 independent ORCA runs and [the archived state energies](../benchmarks/data/caspt2k_orca7.json).
All jobs used exact integrals, all electrons, `TReg=0.01` and cc-pVDZ
unless noted. Extraction checks normal termination and the convergence of
both CASSCF and the perturbation equations for each root.

We symmetrically orthogonalize the printed columns in the AO overlap,
complete their virtual complement, solve CASCI again, and use
`active_basis='reference'`. Over 12 states the maximum reference energy
difference is 3.44e−9 Eh and the largest difference across both packed
spectra is 5.05e−7. The following differences in Eh are Electrolites
minus ORCA. A and B–H refer to the uncoupled diagonal class energies.
The last column is the difference in the **coupled** correction.

| System | max abs. B–H | A | Coupled |
|---|---:|---:|---:|
| CH₂ triplet (4,4), STO-3G | 6.10e−10 | +3.00e−3 | +3.00e−3 |
| CH₂ triplet (4,4) | 4.62e−10 | +3.70e−4 | +1.54e−3 |
| H₂CO (4,3), ground singlet | 4.86e−10 | −1.24e−5 | −2.02e−5 |
| H₂CO (4,3), excited singlet | 5.13e−10 | +1.26e−5 | +2.45e−4 |
| CH₂ triplet (2,2), STO-3G | 6.25e−10 | <3e−15 | −1.34e−8 |
| CH₂ triplet (2,2) | 4.96e−10 | <2e−15 | −1.45e−5 |
| H₂O (2,2), STO-3G | 4.13e−10 | <7e−16 | +2.10e−9 |
| H₂O (2,2) | 3.13e−10 | <3e−14 | +1.80e−9 |
| N₂ (6,6), 1.12 Å | 4.44e−10 | +4.64e−4 | +5.13e−4 |
| N₂ (6,6), 1.6 Å | 4.48e−10 | −3.73e−3 | +1.57e−3 |
| N₂ (6,6), 2.2 Å | 4.00e−10 | +1.15e−2 | −1.87e−2 |
| N₂ (6,6), 3.0 Å | 3.92e−10 | −1.94e−5 | −3.14e−5 |

Even when the direct contribution from A is very small, interclass
coupling can sample it. CH₂ (2,2) illustrates why agreement of the
diagonal energies alone is insufficient.

### A conditional bound on class A

For $E_{ti}E_{uv}|0\rangle$ the active part of the diagonal block in
Eqs. 24–25 is the representation of the one-body operator $F^+$ in a
subspace of the $n+1$ electron space. Let $e_j$ denote its ordered
spin-orbital eigenvalues, counting both spins. The Rayleigh quotient
over the full space gives the lower bound

```math
D_{A,\min}\ge\sum_{j=1}^{n+1} e_j - \mathrm{Tr}(D F^+) -\max_i\epsilon_i .
```

The inactive index can remove at most the highest inactive orbital
energy. Restricting the space to contracted functions cannot lower the
bound. This test assumes the **same fitted operator**, a positive metric
on the retained states, the same energy offset and an unshifted class
denominator. The printed spectra and B/E energies are useful checks on
the fit, but do not uniquely determine all entries of $F^+$.

| System | Bound (Eh) | Electrolites | ORCA ITUV |
|---|---:|---:|---:|
| CH₂ triplet (4,4), STO-3G | 1.026169 | 1.026169 | 0.086325 |
| CH₂ triplet (4,4) | 0.963117 | 0.963117 | 0.285843 |
| H₂CO, ground singlet | 0.840048 | 0.840048 | 0.224322 |
| H₂CO, excited singlet | 0.709787 | 0.709787 | 0.087269 |
| H₂O (2,2), STO-3G | 1.060066 | 1.060066 | 0.825767 |
| H₂O (2,2) | 2.598217 | 2.598217 | 2.302736 |
| N₂, 1.12 Å | 1.038466 | 1.038466 | −756.440 |
| N₂, 1.6 Å | 0.880522 | 0.880522 | −21.521 |
| N₂, 2.2 Å | 0.940406 | 0.940406 | −533.350 |
| N₂, 3.0 Å | 1.074465 | 1.084984 | −1478.962 |

These ten ITUV values fall below the conditional bound. Both CH₂ (2,2)
values are above it. After `kernel()`, `class_a_lower_bound` gives this
bound in hartree for the actual fit, independent of level shifts. It is
`None` when no class A denominator is retained. A minimum more than
1e−6 Eh below the bound triggers a warning. The bound itself may be
negative, especially for a poorly conditioned fit.

[Active-order controls](M5_CASPT2K_ITUV.md) show that permuting the four
active orbitals changes the coupled ORCA 7.0.0 CASPT2-K correction by up to
0.00745 Eh on one fixed reference. An alternative class A contraction
reproduces both this variation and the ten violations above. It is confined
to a diagnostic benchmark. Electrolites keeps the single attachment
operator in Eq. 25 and checks it against explicit determinants.

### Reproduction

```bash
python -m pytest -q -rs tests/test_caspt2k.py
python -m benchmarks.caspt2k_reference
python -m benchmarks.caspt2k_reference --gpu
python -m benchmarks.caspt2k
```

The last command separately optimizes the orbitals with PySCF. It uses
a singlet solver and propagates the optimized N₂ orbitals to the next
geometry to follow the same space. Over the unshifted comparisons, the
largest B–H discrepancy is 1.05e−7 Eh or less. Plain CASPT2 gives class
A differences below 3e−8 Eh on the N₂ and H₂CO controls.

To regenerate the checkpoint test with local ORCA 7.0.0 executables,
start in the repository root. Each case is created in a fresh folder.

```bash
set -eu
work=$(mktemp -d "$SCRATCH/caspt2k.XXXXXXXX")
python -m benchmarks.caspt2k_reference --inputs "$work"
for f in "$work"/*/calc.inp
do
    (cd "$(dirname "$f")" && "$ORCA_PATH/orca" calc.inp > calc.out &&
        "$ORCA_PATH/orca_2mkl" calc -molden)
done
python -m benchmarks.caspt2k_reference --extract "$work"
```

## Limits

- The regularization changes $`F^\pm`$ if an active orbital is almost doubly occupied
  or empty, since the eigenvalues $`x`$ are then as small as `treg`. `min_x` reports
  the smallest one.
- Intruder states remain possible, as the article says. `min_denominator` lists the
  smallest denominator per class and a warning appears below 0.1 Eh.
- A CI vector that is not an eigenstate for the integrals in use, for example
  density fitting on top of a reference with exact integrals, makes $`K^\pm`$
  slightly unsymmetric. The symmetric part is used, with a warning above 1e-5.
- Three sets of active strings are computed instead of one, so this step takes about
  three times as long as in CASPT2.
- Not compared with ORCA: the RI variant and the benchmark numbers of the article
  (organic excitation energies, Cr2).
- [One-electron densities and dipoles](M5_CASPT2K_RESPONSE.md) are
  available at fixed reference or with [CASCI relaxation](M5_CASPT2K_CASCI.md).
  The regularized energy derivative can differ in trace from the normalized
  expectation. [Integral derivatives and nuclear gradients](M5_CASPT2K_ORBITALS.md)
  include RHF, single-state CASSCF and [state-averaged
  CASSCF](M5_CASPT2K_STATE_AVERAGE.md) orbital response on small systems
  with exact integrals or a [common Coulomb density fit](M5_CASPT2K_RI.md).
  The IPEA shift remains unsupported.
- [Normalized transitions and SOC](M5_CASPT2K_TRANSITIONS.md) use the
  reference plus first-order wavefunction, including level shifts.

## Sources

- C. Kollmar, K. Sivalingam, F. Neese, J. Chem. Phys. 152, 214110 (2020),
  [original article](https://doi.org/10.1063/5.0010019) and
  [erratum](https://doi.org/10.1063/5.0017762), J. Chem. Phys. 153, 019901 (2020).
- S. Battaglia, I. Fdez. Galván, R. Lindh, Multiconfigurational quantum chemistry: The
  CASPT2 method (2023), arXiv:2305.06678.
- ORCA 7.0 manual, section 3.19.
