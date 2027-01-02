# D04 · Dynamic dipole polarizability of two-step double hybrids

`electrolites.dh_dynamic` computes an undamped, length-gauge electronic
polarizability for a real RKS or UKS ground state. The model is the
mixed derivative of an adiabatic generalized Kohn–Sham (GKS)
quasienergy plus a spin-scaled, time-dependent second-order correlation
term. It uses moving orbitals, both orbital channels, responding doubles,
and a static Z-vector. The zero-frequency result recovers the
[static double-hybrid energy derivative](M3_MP2_POLARIZABILITY.md).

Use this property away from resonances. Its poles belong to the GKS
and perturbative equations. [Double-hybrid excitation energies and
transition properties](M3_DH_TD.md) use a different approximation.

## Example

```python
from pyscf import dft, gto
from electrolites import dh_dynamic, mp2_polar
from electrolites.dhdft import PARAMETERS

mol = gto.M(atom="N 0 0 0; H .14 .72 .59; H -.15 -.65 .53",
            basis="6-31g", spin=1)
xc, c_os, c_ss = PARAMETERS["B2PLYP"]
mf = dft.UKS(mol, xc=xc)
mf.grids.level = 1
mf.small_rho_cutoff = 0
mf.run(conv_tol=1.e-11, conv_tol_grad=1.e-8)
opts = dict(c_os=c_os, c_ss=c_ss, frozen=1, auxbasis="def2-svp-ri")
r = dh_dynamic.polarizability(mf, [0., .037, .083j, .15j, .24j], **opts)
print(r["isotropic"])  # 5.94322, 6.43734, 5.19087, 4.73580, 4.24852
one = mp2_polar.polarizability(mf, freq=.037, **opts)
static = mp2_polar.polarizability(mf, **opts)
```

Frequencies are real or purely imaginary photon energies in hartree.
The scalar default `0.` gives a single 3 × 3 tensor. A nonempty vector
adds a leading frequency dimension, in input order. Opposite signs give
the same tensors. The damped case with two nonzero frequency components
is unsupported. The example grid is for reproduction. Converge the grid
for the property of interest, especially for open shells.

- A bare KS reference requires **both** `c_os` and `c_ss`. A completed
  `electrolites.dhdft.DoubleHybrid` supplies its own spin weights,
  correlation fit and frozen core. Independent frozen occupied lists
  can be specified per spin on a bare reference.
- Use `dh_dynamic.polarizability(..., kinetic="plain")` for ordinary
  kinetic energy density on τ meta-GGAs. The default for that class
  is `"dobson"`. This parameter only applies to τ meta-GGAs. Omitting
  `freq` on `mp2_polar` always keeps its existing static path.
- `polarizability` is `scf_polarizability` plus `corr_polarizability`.
  The correlation part is `fixed_amplitude` plus `amplitude_response`.
  `xc_third` and `current_third` are **already included** in
  `fixed_amplitude` with the polarizability sign. `isotropic` is one
  third of the trace. `model` is `"adiabatic-gks-tdpt2"`.
- Ground-state outputs, including `e_tot`, `dipole` and `corr_dm`, are
  shared among all frequencies. The [MP2 output conventions](M3_MP2_DYNAMIC.md#use)
  for units, residuals, backend and host arrays carry over.
- A PySCF object uses NumPy. A GPU4PySCF object uses CuPy.
  For a composed range-separated XC string with its own ω, call
  `electrolites.xc_omega.apply()` **before building the GPU reference**
  (import `xc_omega` from `electrolites` first). `DoubleHybrid` does
  this internally. The property checks the device Libxc range
  parameter. A mismatch requires rebuilding the SCF.

## Physical definition and sources

A static two-step functional fixes the orbital and correlation terms
at zero frequency. Its continuation to a periodic problem requires
additional choices. Here the GKS orbitals follow the instantaneous
parent functional. In this moving basis, the second-order term follows
the TD-MP2 quasienergy equations with constant spin weights. The result
is a ground-state response model derived here. The following sources
establish its ingredients.

1. [G. L. Stoychev, Bonn dissertation (2021)](https://d-nb.info/125677037X/34#page=28),
   section 2.1.3.1, Eq. (2.71), gives the spin-resolved static energy in the
   context of shielding derivatives. We use its two-step electronic
   energy. A field-independent dispersion energy at fixed nuclei has
   zero field derivative. The property driver adds no dispersion energy.
2. [P. Sałek, O. Vahtras, T. Helgaker and H. Ågren, JCP 117, 9630 (2002)](https://trygvehelgaker.no/Publications/JChemPhys_117_09630_2002.pdf#page=6),
   pp. 9635–9636, Eqs. (75)–(87), relates field derivatives of the
   adiabatic KS quasienergy to response. Eqs. (89)–(92) provide the
   cubic XC expansion. A density-dependent orbital Hessian contributes
   its first derivative to the relaxed correlation response.
3. [O. Christiansen, P. Jørgensen and C. Hättig, IJQC 68, 1 (1998)](https://doi.org/10.1002/%28SICI%291097-461X%281998%2968%3A1%3C1%3A%3AAID-QUA1%3E3.0.CO%3B2-Z),
   pp. 48–49, Eq. (5.88), supplies the TD-MP2 Lagrangian, including
   the time derivative of the amplitudes. Its HF equations are
   detailed in [the MP2 implementation](M3_MP2_DYNAMIC.md#definition-and-source).
4. [Y. J. Franzke and C. Holzer, JCP 157, 031102 (2022)](https://publikationen.bibliothek.kit.edu/1000150333/149243379#page=3),
   Eqs. (4), (6) and (7), gives the spin-current convention and
   current-dependent kinetic density for magnetic properties. We
   differentiate that local functional at zero current for electric
   response with a fixed real AO basis.

### Equations

Apply $+F_x r_x e^{+izt}$ and $+F_y r_y e^{-izt}$ and take the
negative mixed derivative of the time average of $Q_{\rm GKS}+Q_2$.
The orbital term includes $\langle -i\partial_t\rangle$. Stationarity
with respect to the GKS rotations gives the two channels

```math
 (A+B)u-\sigma\omega v=-r_{vo}, \qquad (A-B)v-\omega u=0,
 \qquad z=a\omega,\quad a=1\text{ or }i,\quad \sigma=a^2 .
```

Here $\omega=|z|$ and the induced Fock matrix is evaluated on a
**nonsymmetric** density. This includes the spin-conserving Hartree,
global or range-separated exact exchange and adiabatic semilocal
kernel, plus the current kernel described below when selected.
Both spin channels are coupled in UKS. The time-even and stripped
time-odd AO responses are

```math
 D_e = f(C_v u C_o^T+C_o u^T C_v^T),\qquad
 D_o = f(C_v v C_o^T-C_o v^T C_v^T),\qquad
 D^\pm = D_e\pm aD_o,
```

with $f=2$ in RKS and $1$ per spin in UKS. The response of the frozen
space follows the same moving canonical convention as
[TD-MP2](M3_MP2_DYNAMIC.md#orbital-equations-and-moving-basis).
The shifted doubles equations use the full moving Fock operator
$U^{-1}FU-iU^{-1}\dot U$ and the two differentiated RI vertices.
The second-order correlation model retains only the usual doubles.
The reference occupations and the two spin weights stay fixed.
The [left and right amplitude equations](M3_MP2_DYNAMIC.md#doubles-and-mixed-derivative)
include the time derivative of the doubles, and the mixed orbital
terms include both $[-iU^{-1}\dot U]^{xy}$ and the frozen–active rotations.

The nonlinear semilocal Fock contribution changes the mixed derivative.
Write $P$ for the relaxed static correlation density including the Z-vector.
At zero current let $d$ be the grid features
$(\rho,\nabla\rho,\tau)$ for each spin, omitting unused entries, with
$\tau=\tfrac12\sum_i|\nabla\phi_i|^2$. Let $p=d[P]$,
$d_x=d[D_{e,x}]$ and $e$ be XC energy per unit volume. The missing
third derivative of $e$ in a linear Fock model contributes

```math
 \alpha^{(3)}_{{\rm xc},xy}
 =-\int\sum_{ABC} e_{,ABC} p_C d_{x,A}d_{y,B}\,d^3r.
```

All spin indices of $A,B,C$ are retained. The ordinary mixed density
term $G[D^{xy}]$ and first-order Fock commutators remain in the shared
orbital expression. The static Z-vector eliminates the need for mixed
second-order orbital solutions.

For `kinetic="dobson"` replace the kinetic density in each spin channel
by $\widehat\tau_s=\tau_s-\mathbf j_s^2/(2\rho_s)$. For a spin-restricted
density use the combined spin quantities. This reduces to the same
functional on a real stationary determinant. Define
$q_s=e_{,\tau_s}/\rho_s$. To second order in the currents the energy
density contains $-\tfrac12\sum_s q_s\mathbf j_s^2$. Its variation
supplies the odd GKS kernel already in $A-B$. A further variation along
$P$ supplies the second additional polarizability term

```math
 \begin{aligned}
 q'_s[p] &=\frac{\sum_B e_{,\tau_s B}\,p_B}{\rho_s}
            -\frac{e_{,\tau_s}}{\rho_s^2}p_{\rho_s},\\
 \alpha^{(3)}_{{\rm current},xy}
 &=\sigma\int\sum_s q'_s[p]\,\mathbf J_{s,x}\cdot\mathbf J_{s,y}\,d^3r .
 \end{aligned}
```

For real basis functions $\chi$,
$\mathbf J_{s,x}=-\sum_{\mu\nu}\chi_\mu (D_{o,x})_{\mu\nu,s}
\nabla\chi_\nu$. Then $\mathbf j^\pm=\mp ia\mathbf J$.
The product of the two currents has sign $\sigma$ upon analytic
continuation. Conjugating the imaginary frequency would change this
sign. At zero frequency the time-odd block drops out. The explicit
`current_third` accounts for only the mixed derivative above. The
odd orbital kernel changes the GKS response and other correlation
terms as well.

### Bounds and failure modes

- The reference has real canonical orbitals, integral occupations and
  positive occupied–virtual gaps. Use molecular RKS or UKS in vacuum.
  All-electron and [valence scalar ECPs](M3_DH_ECP_DYNAMIC.md) are
  supported. The latter page documents a strongly grid-sensitive
  B2PLYP example. Exact and fitted SCF can each be combined with a
  separate RI fit for correlation. ROHF/ROKS, frozen virtuals,
  spin–orbit ECPs, X2C, solvent response and periodic systems are excluded.
- The XC model must supply Libxc derivatives through order three.
  LDA, GGA and τ meta-GGA parents with optional short- or long-range
  exchange are supported. Laplacian, nonlocal correlation, memory
  dependence and orbital optimization with respect to the correlation
  term are outside the definition. The current ratios are set to zero
  where the corresponding spin density is at most $10^{-12}$. As in
  the static implementation, nonfinite third derivatives are suppressed
  only for total density at most $10^{-12}$.
- The [MP2 pole restrictions](M3_MP2_DYNAMIC.md#numerical-limits)
  apply with the GKS orbital matrix in place of TDHF. The dense solver
  rejects a smallest singular value below $10^{-9}$ Eh. The shifted
  doubles and frozen–active separations are screened at $10^{-9}$ Eh.
  The frozen–active gap must also be at least $10^{-3}$ Eh at zero
  frequency. On H₂/STO-3G with B2PLYP the tests use the independent
  PySCF TDDFT $A,B$ to exercise an actual orbital pole, then exercise
  a doubles pole at twice the gap.
- Check reference stability and spectral separation separately. A tiny
  residual cannot rule out a dark pole in a matrix-free solve. The PT2
  response may also have second-order poles near a GKS transition.
  There is no line broadening or excited-state resummation.

## Independent numerical checks

### Nonlinear periodic fields

[PeriodicKS](../benchmarks/_dh_floquet.py) independently iterates the
full periodic GKS equations for a field $2h(\mathbf v\cdot\mathbf r)
\cos(zt)$ on the same fixed spatial quadrature. It uses only the XC
energy density and first derivatives. No analytic response kernel,
Z-vector or differentiated RI vertex from the property enters this
calculation.

1. Build the Hartree and exact exchange from conventional AO integrals,
   including a separate long-range tensor when necessary. At each
   iteration evaluate the instantaneous XC potential on $8k+1$ phases.
   The transpose at the opposite phase reduces this to $4k+1$ unique
   evaluations. With currents enabled, evaluate the corrected kinetic
   density and its derivatives at each phase, retaining both the density
   and current derivatives of $-\mathbf j^2/(2\rho)$.
2. Diagonalize $F_{n-m}-nz\delta_{nm}$ for $n,m=-k,\ldots,k$.
   Select the central states by overlap and reconstruct both periodic
   spin densities. Reject ambiguous orbital assignments. For imaginary
   frequency this is analytic continuation of the complex symmetric
   eigenproblem. The phase grid is a Fourier device with no imaginary
   frequency applied in real time.
3. Subtract the time average of $\operatorname{Tr}[(F-h)D]$ from
   the occupied quasiorbital sum and add back the actual nonlinear
   interaction energy including $E_{\rm xc}$. For the PT2 part,
   transform raw three-center integrals with the resulting periodic
   quasiorbitals, apply the inverse metric and sum all Fourier vertices
   with their own denominators $\Delta_{\rm quasi}+nz$. The remaining
   details are in [the finite-field MP2 benchmark](M3_MP2_DYNAMIC.md#finite-periodic-fields).
4. Take the curvature $A_h=[Q(0)-(Q(h)+Q(-h))/2]/h^2$ and extrapolate
   $(4A_{h/2}-A_h)/3$. The two field harmonics account for the
   normalization. Three axes and three normalized pair sums reconstruct
   the full symmetric tensor.

H₂O and NH₂ (doublet) have O or N at the origin and H atoms at
$(0.14,0.72,0.59)$ and $(-0.15,-0.65,0.53)$ Å. The finite-field checks
use STO-3G, def2-SVP/C, one frozen core per spin, $k=4$ and an unpruned
(10, 26) grid for a small independent reference. Both solvers use
exactly this grid for these checks. It is too coarse for molecular
predictions. The label **TPSS** here means a test model with 60% HF,
40% TPSS exchange, 70% TPSS correlation, $c_{\rm os}=0.33$ and
$c_{\rm ss}=0.24$. **LDA** is a test with 50% HF, 50% LDA exchange,
VWN correlation and weights (0.30, 0.20). The other names select
`dhdft.PARAMETERS`.

| Full tensor, maximum absolute error (a.u.) | $z$ (Eh) | $h$ | GKS extrapolated | PT2 at $h$ | PT2 at $h/2$ | PT2 extrapolated |
|---|---:|---:|---:|---:|---:|---:|
| H₂O TPSS, Dobson | 0.071 | 0.003 | 2.57e−8 | 1.33e−6 | 3.31e−7 | 9.36e−10 |
| NH₂ TPSS, Dobson | 0.057 | 0.002 | 3.45e−7 | 1.88e−5 | 4.72e−6 | 2.17e−8 |
| NH₂ TPSS, Dobson | 0.057 | 0.001 | 1.32e−7 | 4.72e−6 | 1.18e−6 | 2.53e−9 |
| NH₂ RSX-QIDH | 0.125i | 0.002 | 1.33e−7 | 3.68e−7 | 9.24e−8 | 9.02e−10 |

For the direction proportional to $(0.21,0.57,-0.44)$, NH₂ TPSS
at 0.057 Eh gives GKS and PT2 components of 2.96440735 and −0.01320508
a.u. The `xc_third` and `current_third` contributions are −1.05303e−3
and −5.63539e−6 a.u. The extrapolated PT2 error at $h=0.002$ is
2.35e−10 a.u. At 0.125i Eh the current term is +6.20339e−6 and the
PT2 error is 1.74e−9. The ordinary `plain` model gives its own
extrapolated PT2 errors of 4.46e−10 and 6.08e−10. These checks resolve
the current term well above the finite-field noise.

| Other directional PT2 errors after extrapolation | Real, 0.071 (H₂O) or 0.057 (NH₂) | Imaginary, 0.125i |
|---|---:|---:|
| H₂O B2PLYP | 2.22e−10 | 7.52e−11 |
| H₂O RSX-QIDH | 3.20e−11 | 2.50e−10 |
| NH₂ B2PLYP | 7.49e−10 | 1.14e−9 |
| NH₂ LDA | 1.18e−10 | 2.39e−10 |
| NH₂ PR2SCAN50 | 2.76e−9 | 3.20e−9 |

For both spin choices, `tests/test_dh_dynamic.py` checks the zero
limit against the static relaxed calculation and the plain orbital
channel against the existing dynamic GKS response. On the same small
grid the largest zero-frequency total discrepancy across the seven
models, including WB2PLYP, was 5.93e−11 a.u. The suite also checks
positive and negative frequencies, independent spin weighting, zero
weights, both solvers, and an asymmetric frozen core with fitted SCF.

### ORCA 7.0.0, static controls and frequency requests

The [46 archived controls](../benchmarks/data/dh_dynamic_orca7.json)
use the same molecular geometries as above, def2-SVP, def2-SVP/C,
conventional SCF, frozen core and the relaxed MP2 density. They use
`LibXC(B2PLYP)` and `LibXC(PBE0-DH)`. On the water static input,
replacing `LibXC(B2PLYP)` with `B2PLYP` stops in
`main_input_check.cpp` at line 1013, where ORCA requests the Libxc
form for the third B88 derivative.

The [ORCA 7 manual, section 5.21.3](https://www.faccts.de/docs/orca/7.0/manual/contents/spectroscopyproperties/electric.html#dynamic-electrical-properties)
describes `Freq_r` and `Freq_i`. For each of the four molecule/functional
combinations the two requests `Freq_r 0.04` and `Freq_i 0.13` stop
at input checking with the diagnostic that analytic frequency-dependent
MP2 polarizabilities are unavailable. These eight cases establish a
boundary for the tested inputs and version. The independent nonlinear
quasienergy calculations above supply the dynamic comparison.

The other 38 records cover the unrotated and rotated static tensors,
six additional grid settings and 24 finite-field dipoles. The table
reports maximum absolute Cartesian differences in a.u. Key `0` uses
ORCA `DefGrid3`, `Z_GridXC 6`, `Z_IntAccXC 5.0`. Key `a` uses
unpruned `AngularGrid 7`, `IntAcc 7`, `HGridReduced false`,
`Z_GridXC 7` and `Z_IntAccXC 7`. The final column uses 110 radial
points and the same 770-point angular order as ORCA on every atomic
shell. Radial grids, partitions and screening still differ.

| Static case | PySCF level 5 vs `0`, GKS | Level 5 vs `0`, total | Level 5 vs `a`, total | Unpruned (110, 770) vs `a`, total |
|---|---:|---:|---:|---:|
| H₂O B2PLYP | 3.52e−5 | 3.92e−5 | 1.44e−6 | 1.48e−6 |
| H₂O PBE0-DH | 1.03e−6 | 1.00e−6 | 8.26e−8 | 1.29e−7 |
| NH₂ B2PLYP | 1.88e−5 | 1.89e−5 | 1.89e−5 | 2.42e−6 |
| NH₂ PBE0-DH | 4.35e−5 | 4.27e−5 | 4.47e−5 | 1.09e−6 |

Three diagnostics help separate quadrature effects from a formula error.

- **Two independent grids.** For water B2PLYP, holding PySCF fixed
  at level 5 and changing only the ORCA Z-grid (`b`) reduces the
  total difference from 3.9244e−5 to 2.4323e−5. Changing only the
  ground-state grid (`c`) gives 3.0169e−5. Changing both (`a`)
  gives 1.4419e−6. For the xx component ORCA's total polarizability
  changes by −4.0686e−5 while the original Electrolites minus ORCA
  value is −3.9244e−5.
- **Rigid rotation.** Key `q` rotates the molecule by the orthogonal
  matrix `ROT` in the benchmark. For NH₂ PBE0-DH the largest
  $|R\alpha R^T-\alpha'|$ is 1.31e−4 at PySCF level 3, 6.49e−5
  at level 5 and 4.41e−7 on ORCA's `0` settings. On NH₂ B2PLYP
  the corresponding values are 1.72e−4, 2.75e−5 and 3.06e−6.
  Against `a`, changing the PySCF unpruned angular order to 590
  and 974 yields NH₂ B2PLYP deviations of 5.42e−7 and 2.30e−6.
  Grid errors need not decrease monotonically.
- **ORCA finite fields.** For water, use the `0` settings with
  `Polar false` and `EFieldOrigin 0,0,0`. Differentiate each printed
  relaxed dipole at fields ±0.001 and ±0.0005 a.u. along each axis,
  without symmetrizing the derivatives. The maximum differences from
  ORCA's analytic total tensor at those two steps and after Richardson
  extrapolation are 2.76e−5, 1.21e−5 and 7.10e−6 for B2PLYP,
  and 2.83e−5, 7.82e−6 and 1.37e−6 for PBE0-DH. The printed dipoles
  have nine decimals. Their rounding alone can contribute about
  1.5e−6 a.u. after extrapolation.

These controls demonstrate sensitivity to both quadratures. They do
not isolate a defect in either implementation.

### Cost and device checks

For $N$ distinct unsigned frequencies including the real/imaginary axis,
the CPU builds the two response blocks explicitly through
$48\min(N,4)$ spin-conserving occupied–virtual pairs. The GPU threshold
is 256 pairs. Larger cases use Krylov, with the MP2 fallback to an
explicit solve on a failed residual check through 384 pairs. This
keeps single-frequency CPU calculations matrix-free above 48 pairs.
On the CPU, for NH₂/def2-SVP B2PLYP with five frequencies, using
explicit blocks instead of repeating Krylov solves changed the maximum
tensor element difference by 7.23e−11 a.u. and took 6.34 s versus
23.06 s in one shared-node run.

The third-derivative grid pass works on at most 4096 points at a time.
When a frequency sweep fits the 64 MiB cache for the weighted $k[p]$
and $q'[p]$ arrays it reuses these contractions. Larger grids stream
them. Both routes recompute the response features. This budget covers
only that cache. The reference, response kernels, static amplitudes,
RI factors and batched first-order doubles also need memory.

On a GPU reference the fitted correlation integrals, orbital and
doubles equations, grid contractions and response densities use the
device path. The small field integrals and returned arrays are on the
host. XC evaluation uses the reference's Libxc backend. The
independent nonlinear finite-field calculation uses the CPU.

Tests on an A100, PySCF 2.13 and GPU4PySCF 1.8.1 included both
CPU orbitals transferred to the GPU and independent GPU SCF. The
maximum tensor difference for fresh GPU B2PLYP, RSX-QIDH and PR2SCAN50,
both spin cases on STO-3G level 0 at 0, 0.037 and 0.125i Eh, was
3.26e−10 a.u. With density-fitted TPSS/UKS, level 1 and asymmetric
frozen lists, the explicit and iterative GPU paths differed from
CPU by 4.70e−13 and 4.83e−13 a.u., respectively.

Example wall times below are in seconds for five frequencies
(0, 0.037, 0.083i, 0.15i, 0.24i Eh), 6-31G, level 1, conventional
SCF, frozen core and def2-SVP/C, excluding SCF and host-to-device
reference conversion. The timings are single samples from a shared
node with one host thread. The explicit CPU run is faster than the
GPU on these small cases.

| System | CPU explicit | CPU Krylov | A100 explicit | Max A100 vs CPU Krylov |
|---|---:|---:|---:|---:|
| NH₂ B2PLYP | 0.594 | 2.28 | 3.39 | 5.95e−11 |
| NH₂ TPSS | 1.78 | 6.64 | 4.37 | 7.18e−11 |
| NH₂ RSX-QIDH | 0.614 | 3.57 | 4.87 | 9.47e−11 |

A repeat of NH₂ B2PLYP with `--profile --solvers --gpu --repeat 2`
gave 0.513, 2.09 and 3.21 s on the second pass for the three paths.
The maximum differences of the GPU and CPU Krylov results from the
explicit CPU run were 6.73e−12 and 5.90e−11 a.u.

## Reproduction

Run from a checkout. For the independent periodic checks a single
linear algebra thread is usually faster on these tiny matrices.

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m pytest -q tests/test_dh_dynamic.py tests/test_mp2_dynamic.py tests/test_mp2_polar.py

python -m benchmarks.dh_dynamic --periodic --name TPSS --spin 0 --freq .071 --tensor
python -m benchmarks.dh_dynamic --periodic --name TPSS --spin 1 --freq .057 --tensor
python -m benchmarks.dh_dynamic --periodic --name TPSS --spin 1 --freq .057 --tensor --step .001
python -m benchmarks.dh_dynamic --periodic --name RSX-QIDH --spin 1 --freq .125j --tensor
python -m benchmarks.dh_dynamic --periodic --name TPSS --spin 1 --kinetic plain
python -m benchmarks.dh_dynamic --profile --name B2PLYP --spin 1 --gpu --solvers --repeat 2

python -m benchmarks.dh_dynamic --level 5 --rotate
python -m benchmarks.dh_dynamic --unpruned 770
```

The last two commands use the supplied control data. To rebuild
them with an installed ORCA 7.0.0, use a fresh scratch directory
and the absolute path to the executable. The parser checks input
files, the version, the static output echo, normal termination,
tensor types and the exact diagnostic for the eight unavailable
requests. It rejects unexpected failures.

```bash
orca_bin=$(command -v orca)
work=$(mktemp -d "$SCRATCH/dh-dynamic.XXXXXX")
python -m benchmarks.dh_dynamic --decks "$work"
for input in "$work"/*/calc.inp
do
    (cd "$(dirname "$input")" && "$orca_bin" calc.inp > calc.out 2>&1) ||
        printf 'Check status of %s\n' "$input"
done
python -m benchmarks.dh_dynamic --extract "$work" --data "$work/results.json"
python -m benchmarks.dh_dynamic --data "$work/results.json" --level 5 --rotate
```
