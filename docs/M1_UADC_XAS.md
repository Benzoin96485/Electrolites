# Molecular CVS-EE-UADC(2) and X-ray absorption (G06, G12)

`electrolites.uadc_xas.CVSEE` solves for neutral core excitations of
a real, canonical molecular UHF reference. It returns excitation
energies, eigenvectors, length-gauge oscillator strengths and spin
transition densities. The same roots can be used for polarized
absorption spectra, atomic populations and natural transition orbitals.
For independently counted neutral core roots on CPU and CUDA, use
[`adc_ee.solve`](M3_UADC_CVS_EE_WINDOW.md) with the same selectors.
Pass a checked result to [`uadc_spin.analyze`](M3_UADC_SPIN.md)
for spin-square diagnostics of complete groups.
For [analytic gradients](M3_UADC_GRAD.md), choose explicitly whether
the MP2 reference includes the selected core pairs.
For a closed-shell RHF reference, [CVS-EE-RADC(2)](M1_RADC_CVS.md)
solves directly in the singlet space.
For a common core lifetime, the [full spin-conserving CVS
response](M3_UADC_CVS_RESOLVENT.md) computes XAS and resonant RIXS
with explicit alpha and beta dipole components and no core eigenvectors.

This extends [GPU UADC](M1_UADC_GPU.md).
Use [`adc_ops.analyze`](M3_ADC_OPS.md) after the full-moment solve
for velocity and length spectra, ECD and full plane waves.
[ORCA 7.0 §5.5.4](https://www.faccts.de/docs/orca/7.0/manual/contents/spectroscopyproperties/excitedstates.html#excited-states-with-adc2)
describes closed-shell ADC2 with density fitting and EOM-like
transition moments and excludes core targeting for ADC2. This extension
uses conventional or [fitted integrals](M1_ADC_DF.md) and unrestricted intermediate-state
representation (ISR) moments. [CVS-IP-UADC(2)](M1_UADC_CVS.md) treats
ionization and its pole strengths separately.

## Nitrogen K edge of the amidogen radical

The small basis in this example provides a reproducible code check.
Converge the basis, reference and orbital selection for spectroscopy.

```python
import numpy as np
from pyscf import gto, scf
from pyscf.data.nist import HARTREE2EV
from electrolites.uadc_xas import CVSEE
from electrolites.uadc_population import solve

mol = gto.M(atom='N 0 0 0; H 0 .76 -.5; H .1 -.8 -.45',
            spin=1, basis='cc-pvdz', verbose=0)
mf = scf.UHF(mol).run(conv_tol=1.e-12)
xas = CVSEE(mf, ncvs=1)
xas.tol_residual = 1.e-9
e, u, f, (xa, xb) = xas.kernel(nroots=4)
print(e * HARTREE2EV, f, xas.transition_dipole())
grid = np.linspace(390., 415., 2501)
isotropic = xas.spectrum(grid, fwhm_ev=.30)
parallel = xas.spectrum(grid, fwhm_ev=.30, polarization=[0, 0, 1])
first, = solve(xas)
sigma, hole, particle = first.nto(spin_resolved=True)
charges = first.analyze(spin_resolved=True)['lowdin']['delta_charges']
```

All roots conserve $M_s$. The solver includes dark states in `nroots`.
UHF spin contamination can be significant. The order of the roots
does not establish a total spin or a unique site assignment.

## Selecting and correlating orbitals

Choose exactly one of `ncvs` and `core_orbitals`. Both refer to
zero-based **original** occupied MOs before freezing.

- `ncvs=k` selects the first $k$ occupied MOs of each spin in input
  order. Verify their characters first.
- `core_orbitals=([1], [1])` selects only the second occupied MO of
  each spin. Both lists must be nonempty with distinct occupied indices.
  Spin lists may differ. The solver sorts the selections.
- `frozen` excludes occupied or virtual MOs from both the reference
  correlation and the excitation space. No selected MO can be frozen.
  For CO with O 1s first and C 1s second, `ncvs=2` includes both edges.
  `core_orbitals=([1], [1]), frozen=1` selects C 1s and removes O 1s from
  the active space. Omitting `frozen` in the latter calculation leaves
  O 1s active as an ordinary occupied orbital.

[Herbst et al., Fig. 6](https://arxiv.org/pdf/1910.07757#page=19)
illustrate separate selection and freezing with CVS-ADC(2)-x.
`CVSEE` implements **strict ADC(2)**. Reconstruct the solver to change
the selected orbitals, frozen orbitals or either of the two CVS choices.

| Constructor option | `False` (default) | `True` |
| --- | --- | --- |
| `include_double_core` | Keep exactly one selected hole in each 2h2p configuration | Keep at least one, including pairs of selected holes |
| `correlate_core` | Exclude selected holes in all ground amplitudes | Correlate all active occupied orbitals in the ground amplitudes |

All choices retain only 1h1p configurations with a selected hole.
In the notation of [Herbst and Fransson, §II and Fig. 1](https://arxiv.org/pdf/2005.05848#page=2),
the default space contains $cv$ and $cvov$. Here $c$ is a selected
core orbital, $o$ is another active occupied orbital and $v$ is a
virtual orbital. The first option adds $cvcv$. The authors discuss both the excitation space and neglected
core–valence integrals. Our default reference convention follows the
valence pair amplitudes in the
[adcc 0.17.0 CVS matrix](https://github.com/adc-connect/adcc/blob/v0.17.0/adcc/adc_pp/matrix.py#L297-L314)
and [transition operator](https://github.com/adc-connect/adcc/blob/v0.17.0/adcc/adc_pp/transition_dm.py#L56-L75).
The other combinations make the two choices independently testable.
They represent different approximations.

In the default reference, the driving integrals of the first-order
doubles vanish whenever either occupied endpoint belongs to the selected
core. This restriction precedes the second-order contractions.
Second-order singles and doubles with external core holes are removed
as well. The remaining amplitudes are embedded in the original active
space. The excitation operator retains its core interactions.
`e_corr` uses these same first-order amplitudes. With `correlate_core=True`,
the excited-state matrix is a literal submatrix of ordinary active UADC.
Selecting every active occupied orbital and turning on both options
recovers the full EE calculation.

## Eigenvectors and observables

Write $Q$ for the selected columns of the identity in the full active
EE basis. The GPU solves $Q^T M Q y_k=\omega_k y_k$ and returns
$U_k=Qy_k$. `configuration_indices` lists the selected rows. The full
order is alpha and beta singles, then $aa, ab, bb$ doubles. Both
same-spin pairs are packed in strict lower-triangular order, with
particle indices changing fastest. Mixed-spin doubles have shape
$(n_\alpha,n_\beta,v_\alpha,v_\beta)$ for occupied counts $n$ and
virtual counts $v$. Optional guesses use the full active dimension
and must be independent after projection.

Blocks through dimension 512 are diagonalized directly. Larger blocks
use symmetric Davidson. The reported residual is the norm of
$Q^T(MU_k-\omega_k U_k)$. Valence components of the full residual
can be nonzero. The projection saves eigensolver storage, while
the integrals, full matrix-vector action and property contractions
retain their full active-space cost. Large calculations must fit the
device. Orbital optimization and spin–orbit coupling are outside this model.

Following [Stahl and Sokolov, Eqs. (6)–(7) and (11)–(13)](https://arxiv.org/pdf/2403.06241),
the spin contributions add coherently. For Cartesian component $q$,

```math
\mu_{kq}=-\sum_{s,p,r} r^s_{q,pr} X^s_{k,pr},\qquad
f_k=\tfrac{2}{3}\omega_k|\boldsymbol{\mu}_k|^2,\qquad
f_k(\hat e)=2\omega_k|\hat e\cdot\boldsymbol{\mu}_k|^2 .
```

- `kernel` returns energies in hartree, full active column vectors,
  isotropic $f$ and a pair of active MO densities. Each spin density
  has axes `(root, MO, MO)` with the leading singles in the occupied-row,
  virtual-column block. `transition_density(ao_repr=True)` returns
  the corresponding AO matrices. `transition_dipole()` returns the
  electronic dipole in atomic units with shape `(nroots, 3)`.
- `oscillator_strengths(polarization=...)` accepts a finite nonzero
  real vector in the molecular Cartesian frame and normalizes it.
  Supply the vector and spectrum grid as host arrays or sequences.
  The average along three orthonormal axes recovers isotropic $f$.
  `spectrum` uses these strengths as the weights of unit-area
  Lorentzians per eV. Only computed roots contribute. The FWHM is
  in eV. A finite grid truncates tails. The implementation applies no
  energy shift or conversion to absolute cross sections.
- `single_weights()` returns an array for each spin with one row per
  selected hole and one column per root, summed over virtual orbitals.
  These are squared 1h1p coefficients. The transition operator and
  excitation energy are also needed for an oscillator strength.
- [State analysis](M3_UADC_POPULATION.md) uses full fixed-orbital
  densities and the matching correlated ground state. The AO
  `state.dm_0k` has particle rows and hole columns, the transpose of the
  solver's AO transition density. `state.f` holds the oscillator strength.
  Both spin populations are conserved. The analysis requires
  `compute_properties=True` and `approx_trans_moments=False`, the
  constructor defaults. Individual moments and NTOs can rotate within
  a degenerate manifold. Request a buffer root, select complete
  groups with `group_degenerate=True`, and use their summed strengths
  and mean state densities. NTOs require an isolated root.

## Independent numerical checks

Run from the repository root with a PySCF 2.13.0 environment. The
GPU commands also require CuPy, GPU4PySCF and a CUDA device. The
optional third-party control used adcc 0.17.0 with libtensorlight 3.0.1.

```sh
python -m benchmarks.uadc_xas --cpu-only
python -m benchmarks.uadc_xas
python -m benchmarks.uadc_xas --adcc
python -m pytest -q tests/test_uadc*.py
```

The benchmark prints JSON records. `--cpu-only --adcc` also compares
the two tiny radicals on the host. All geometries, spins, orbital
choices and convergence settings are in
[the benchmark](../benchmarks/uadc_xas.py) and its
[UHF helper](../benchmarks/uadc.py). Each comparison requests four
lowest roots. A common orthogonal transformation aligns both spin
transition densities of a degenerate group. Comparisons use summed
oscillator strengths and mean difference densities within each group.

### Tiny determinant construction

The host control builds antisymmetrized spin integrals directly from
the AO tensor. Bit determinants and Slater–Condon matrix elements of
the normal-ordered fluctuation potential $V$ supply the two orders of
ground coefficients. For positive orbital gaps $\Delta_I$ and allowed
ground doubles $D$,

```math
t_D^{(1)}=-V_{D0}/\Delta_D,\qquad
t_I^{(2)}=-\sum_D V_{ID} t_D^{(1)}/\Delta_I.
```

With selected singles $S$, excited doubles $D'$, triples $T$,
$R_{TS}=V_{TS}$ and $B_{TS}=\langle T|\hat T_2^{(1)}|S\rangle$, the
direct blocks are

```math
M_{SS}=\Delta_S+V_{SS}+\tfrac12(R^T B+B^T R)-E_{\rm MP2}I,\qquad
M_{SD'}=V_{SD'},\qquad M_{D'D'}=\Delta_{D'} .
```

Here $\Delta$ denotes a diagonal matrix in the indicated space.
The benchmark constructs one-body matrix elements by applying creation
and annihilation operators to the determinants after expanding the
unitary correlation transformation. It retains orders 2/1 for the
ground-to-single and ground-to-double elements, and 2/1/0 for the
single–single, single–double and double–double state elements.
It uses no production ADC contractions, spin packing or selector.
This is a small-system check with steep memory and time costs.

For the full ground convention a second host calculation projects
the explicit PySCF EE matrix and recomputes its properties on the
embedded eigenvectors. For NH₂ and triplet CH₂ in STO-3G, both
choices of double-core holes agreed with the direct construction
within $2\times10^{-12}$ in energies (hartree), oscillator strengths,
AO transition and AO difference densities. Additional CUDA tests
cover asymmetric freezing of occupied and virtual orbitals, multiple
selected holes per spin, spin reversal with MO phase changes, the
all-active limit, the CIS limit with no valence holes, projected
guesses and degenerate populations.

### Third-party controls

The same UHF orbitals were passed to `adcc.cvs_adc2` through the
official PySCF adapter with `n_states=4`, `conv_tol=1.e-9` and
`core_orbitals=1` (2 for CO).
The following lines use the default CVS choices, in eV, without
alignment to experiment. The CO degenerate pair is reported as a
single line with its total strength. Dark roots are counted.

| System and basis | Root, one-based | Energy (eV) | Isotropic $f$ |
| --- | ---: | ---: | ---: |
| NH₂ STO-3G | 1 | 398.014420 | 0.05177795 |
| CH₂ STO-3G | 1 | 283.091963 | 0.03939861 |
| H₂O STO-3G | 2 | 544.529465 | 0.04525585 |
| CO STO-3G | 3–4 | 290.021757 | 0.16383434 |
| NH₂ cc-pVDZ | 1 | 397.732875 | 0.04445189 |
| NH₂ cc-pVDZ | 2 | 406.664523 | 0.00148849 |
| NH₂ cc-pVDZ | 3 | 407.675973 | 0.00682096 |
| NH₂ cc-pVDZ | 4 | 408.276891 | 0.00733932 |

With PySCF 2.13.0, CuPy 14.0.1 and an A100-SXM4-40GB, the benchmark
gave the following maximum absolute errors in the stated comparisons.
AO entries include both spin channels. The NH₂ cc-pVDZ projection has
3,953 rows and used Davidson with a residual target of `1.e-9`.

| Reference and scope | Roots | Energy (Eh) | $f$ | AO transition | Projected residual |
| --- | ---: | ---: | ---: | ---: | ---: |
| Determinants, 10 tiny GPU cases | 40 | 6.31e−14 | 1.55e−14 | 3.93e−13 | 2.42e−14 |
| adcc, four STO-3G systems | 16 | 3.91e−14 | 1.36e−13 | 5.13e−13 | 2.85e−14 |
| adcc, NH₂ cc-pVDZ | 4 | 2.02e−12 | 5.20e−12 | 5.68e−10 | 8.56e−10 |

The tiny GPU controls also gave maximum errors of 6.85e−14 a.u. in
electronic dipoles and 5.60e−13 in AO difference densities.
These are numerical implementation comparisons. Absolute K-edge
energies can have appreciable method, CVS, reference and basis errors.

### Difference-density convention

The [adcc CVS difference operator](https://github.com/adc-connect/adcc/blob/v0.17.0/adcc/adc_pp/state_diffdm.py#L99-L136)
computes a difference directly. This implementation follows the
[PySCF EE state-density convention](https://github.com/pyscf/pyscf/blob/v2.13.0/pyscf/adc/uadc_ee.py#L14811)
and subtracts the full correlated reference from an absolute state
density. The double–double block is retained only at zeroth order.
The latter subtraction therefore includes the second-order reference
density correction even for the doubles weight. For the default CVS
space the numerical relation is

```math
\Delta D_{\rm here}=\Delta D_{\rm adcc}-w_D\,P_0^{(2)},\qquad
w_D=\|U_{\rm 2h2p}\|^2 .
```

$P_0^{(2)}$ is the valence-only
[second-order ground correction](https://github.com/adc-connect/adcc/blob/v0.17.0/adcc/LazyMp.py#L400-L409).
The benchmark reports the raw difference and a separate residual
using adcc's own doubles amplitudes and ground intermediate.
The maximum raw AO discrepancy was 2.38e−3 across the 20 roots.
The maximum residual after accounting for the term was 4.40e−11 in
STO-3G and 8.44e−10 in cc-pVDZ. This distinction affects state
populations. It does not enter the transition density, absorption
energies or oscillator strengths.
