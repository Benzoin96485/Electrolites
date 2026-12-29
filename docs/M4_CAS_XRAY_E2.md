# Electric quadrupoles in CAS/RAS X-ray spectra (H15)

The [CAS/RAS spectroscopy module](M4_CAS_XRAY.md) supports electric
dipole (E1) and electric quadrupole (E2) absorption, emission and
resonant scattering. A metal K pre-edge is a useful application. A pure
$1s\rightarrow 3d$ excitation has zero E1 strength, yet finite E2
strength. Mixing with $p$ orbitals can make both contributions visible.

## Mn K pre-edge and Kα scattering

This example uses the archived tetrahedral $\mathrm{MnO_4^-}$ reference.
The archive fixes the orbital convention and requires no ORCA installation.

```python
import json
import numpy as np
from benchmarks import cas_xray_e2 as bench
from electrolites import cas_xray as cx

cases = json.loads(bench.DATA.read_text())
m = bench.manifold('mno4', cases['mno4'], 'xas_mos')
r = cx.couple(m, quadrupole=True, velocity=True, density='all', origin='edge')

edge = np.linspace(6529., 6539., 501)
q2 = cx.spectrum(r, edge, model='quadrupole', fwhm_ev=1.15)
electric = cx.spectrum(r, edge, model='electric', fwhm_ev=1.15)
aligned = cx.polarized(r, [0., 0., 1.], [1., 0., 0.])
aligned_xas = cx.spectrum(aligned, edge, model='electric', fwhm_ev=1.15)

x = np.linspace(6529., 6539., 21)
loss = np.linspace(654., 677., 47)
options = dict(gamma_ev=1.15, fwhm_ev=.55)
k_alpha = cx.rixs(r, x, loss, operators=('E2', 'E1'), **options)
powder = cx.rixs(r, x, loss, operators='E1+E2', powder=True,
                 directions=([0., 0., 1.], [1., 0., 0.]),
                 polarization=([1., 0., 0.], None), **options)
print(k_alpha['total'].max(), powder['total'].max())
```

The input uses RHF/def2-SVP orbitals at a Mn–O distance of 1.628 Å.
In a calculation with these orbitals, the manifold call above is equivalent to

```python
m = cx.states(m.mf, core=0, donor=(2, 3, 4), valence=range(29, 34),
              nelec=0, roots={0.: None, 1.: None}, space='ras',
              mo_coeff=np.array(cases['mno4']['mo']))
```

Verify the orbital characters before reusing those indices. Mn $1s$
and $2p$ form the four occupied active orbitals, with at most one hole
between them. The five initially empty orbitals contain Mn $3d$ and
ligand contributions. This gives 20 intermediate $1s$-hole states and
60 inelastic $2p$-hole final states. The $2p$ electron fills the $1s$
hole and the excited electron remains in the valence shell.

Peak values on the example grid follow the
[ROCIS intensity convention](M3_ROCIS_RIXS.md#intensity-convention).
The fixed and powder columns use the same 90° scattering geometry.
The integrated column includes all outgoing directions and both final
polarizations. The first four rows specify the two photon legs separately.

| Absorption and emission | Integrated | Fixed | Powder |
|---|---:|---:|---:|
| E1, E1 | 0.09659654 | 0.005930884 | 0.007656896 |
| E2, E1 | 0.002321944 | 0.0003470242 | 0.0001979725 |
| E1, E2 | 1.0172e-7 | 8.4924e-9 | 7.2286e-9 |
| E2, E2 | 2.4539e-9 | 6.9454e-10 | 2.5603e-10 |
| E1+E2 on both legs | 0.09891859 | 0.006113803 | 0.007854876 |

On this grid the integrated peak rises by 2.40% on including E2.
The broadening and active space here illustrate a calculation. No
experimental energy shift or empirical fit was used. The common
orbitals omit most core relaxation and the Hamiltonian omits scalar
relativistic shifts. These are important for absolute edge positions.

## Emission from an ionized manifold

```python
ion = bench.manifold('ti', cases['ti'], 'xes_mos')
hole = cx.couple(ion, quadrupole=True, velocity=True, density='all', origin='edge')
lines = cx.emission(hole, populations='equal')
grid = np.linspace(lines['energy_ev'].min()-8., lines['energy_ev'].max()+8., 501)
rates = cx.spectrum(lines, grid, model='electric', quantity='rate', fwhm_ev=1.)
analyzed = cx.polarized(lines, [0., 0., 1.], np.array([1., 1j, 0.])/np.sqrt(2.))
differential = cx.spectrum(analyzed, grid, model='quadrupole', quantity='rate')
```

`ion` uses `ionized=True`. Supply populations appropriate to the
ionization experiment if known. The rate spectra integrate to the
population-weighted atomic-unit rates over all photon energies. The
second spectrum is differential per steradian for one circular
analyzer. Divide rates by the atomic unit of time in seconds to obtain
inverse seconds.

## Conventions and returned values

- `couple(m)` retains the original length-form E1 calculation.
  `quadrupole=True` requests raw Cartesian second moments. `velocity=True`
  adds the gradient forms for the requested one-photon operators.
- `origin` can be `'charge'` (default), `'mass'`, `'edge'` for a single
  identified absorbing atom, or a Cartesian point in bohr. For a localized
  metal edge, `'edge'` is often useful. The point is returned under `origin`.
- `dipoles` and `velocities` have axes `(a,bra,ket)`. `quadrupoles` and
  `velocity_quadrupoles` have axes `(a,b,bra,ket)`. The stick arrays
  `dipole`, `velocity`, `quadrupole_length` and `quadrupole_velocity` put
  the line first and use the lower state as bra in both XAS and XES.
- `f_length` and `f_velocity` are E1 strengths. `f_quadrupole_length`
  and `f_quadrupole_velocity` are E2 strengths. `f_electric_length` and
  `f_electric_velocity` include both. All are population weighted.
  `f_unweighted` is E1 in length form. Append `_unweighted` to
  `f_velocity` and `f_quadrupole_*` to remove the population factor.
- `polarized(lines, direction, polarization)` takes a real propagation
  unit vector and a transverse polarization unit vector, possibly complex.
  For `polarization=None` it averages the two modes for oscillator
  strengths. `f_interference_length` and `f_interference_velocity`
  give signed E1/E2 cross terms already included in the electric sums.
- `emission` returns `rate`, `rate_quadrupole` and `rate_electric` in
  length form. Directional rates have suffix `_per_sr`. They sum both
  transverse modes with no analyzer. `rate_interference_per_sr` is the
  signed cross term.
- `spectrum` returns Gaussian intensity per eV with the requested FWHM.
  `model` selects `'dipole'`, `'quadrupole'`, `'electric'` or, for
  directional spectra, `'interference'`. `quantity` selects `'oscillator'`
  (default) or `'rate'` for length-form XES. Large emission tables are
  processed in blocks.
- `rixs` uses length-form moments. `operators` is `'E1'` (default), `'E2'`,
  `'E1+E2'` or an ordered pair of those strings. `directions` gives the
  incoming and outgoing propagation vectors. Each entry of `polarization`
  can be a complex transverse unit vector or `None`. The latter averages
  incoming modes and sums outgoing modes. `powder=True` averages sample
  orientation at fixed laboratory geometry. Omitting both `directions`
  and `polarization` gives the orientation average integrated over
  outgoing modes and angles. Legacy E1 calls with just two polarization
  vectors still address a fixed molecule. `elastic=True` also permits
  a closed-shell edge with only elastic scattering.

## Operators and normalization

Use Hartree atomic units. With $\mathbf x=\mathbf r-\mathbf O$ and
$\mathbf X_A=\mathbf R_A-\mathbf O$, the length operators are

$$
D_a=\sum_A Z_A X_{Aa}-\sum_j x_{ja},\qquad
Q_{ab}=\sum_A Z_A X_{Aa}X_{Ab}-\sum_j x_{ja}x_{jb}.
$$

These are the raw moments, in $e a_0$ and $e a_0^2$. The omitted factor
$-i$ in the momentum convention leaves anti-Hermitian gradient operators

$$
V_a=-\sum_j\partial_{ja},\qquad
W_{ab}=-\sum_j(x_{ja}\partial_{jb}+x_{jb}\partial_{ja}+\delta_{ab}).
$$

The last term follows from integration by parts. Frozen doubly occupied
orbitals contribute to the diagonal of $D$ and $Q$. The active operators
contract with the spin-summed transition density at equal $S,M$. The
full complex SOC transformation is $U^\dagger O U$. In particular, a
real spin-free coefficient matrix need not remain real after this step.

Let $\omega=E_h-E_l>0$, $p$ be the initial population and
$Q^0=Q-\mathbf 1\,\mathrm{Tr}(Q)/3$. For the incident plane-wave
convention $\exp(i\mathbf k\cdot\mathbf r-i\omega t)$ with
$\mathbf k=\alpha\omega\mathbf n$, use the emission amplitude and
its conjugate for absorption,

$$
A=\epsilon_a^*\langle l|D_a|h\rangle
  -\tfrac i2\alpha\omega\,\epsilon_a^*\langle l|Q_{ab}|h\rangle n_b .
$$

For a selected mode $f=2p\omega|A|^2$. Only the traceless part of
$Q$ contributes since $\epsilon\cdot n=0$. In the velocity form
substitute $(V,W)$ and use $2p/\omega$. The mode and orientation
average has $\langle|\epsilon\cdot D|^2\rangle=\|D\|^2/3$ and
$\langle|\epsilon_a Q_{ab} n_b|^2\rangle=\|Q^0\|_F^2/10$.
The isotropic electric interference vanishes, giving

$$
 f_{E2}^{(L)}=\frac{p\alpha^2\omega^3}{20}\|Q^0\|_F^2,\qquad
 f_{E2}^{(V)}=\frac{p\alpha^2\omega}{20}\|W^0\|_F^2.
$$

The integrated spontaneous rate is $2\alpha^3\omega^2 f$.
The directional rate per steradian for one mode is
$\alpha^3\omega^2 f/(4\pi)$. The velocity strengths diagnose basis and
wavefunction sensitivity. Finite active spaces and an effective SOC
Hamiltonian can give substantial differences between gauges.

Moving the origin by $s$ for total charge $q$ changes $D$ to $D-qs$
and $Q$ to $Q-sD^\mathsf T-Ds^\mathsf T+qss^\mathsf T$. $V$ stays
fixed and $W$ changes to $W-sV^\mathsf T-Vs^\mathsf T$. These relations
apply to operator matrices with a state-space identity on constants.
For a dipole-forbidden line $Q$ is invariant. E2 strengths of mixed
pre-edges can change with origin. The electric sum omits magnetic
dipoles, electric octupoles and other terms of the same order in the
full intensity expansion. It has no general origin-invariance guarantee.
See [Bernadotte, Atkins and Jacob](https://arxiv.org/abs/1209.2225).
Use a common stated origin and check sensitivity, particularly if
$\alpha\omega|\mathbf x|$ is large over the transition density.

## Resonant scattering and powder averaging

For incident and scattered frequencies $x$ and $y$ in Hartree, the
resonant Kramers–Heisenberg numerator is

$$
\langle f|\epsilon_{\rm out}^*\cdot(D-i\alpha y Qn_{\rm out}/2)|v\rangle
\langle v|\epsilon_{\rm in}\cdot(D+i\alpha x Qn_{\rm in}/2)|i\rangle .
$$

The code uses the **photon frequencies at each grid point**. In
particular $y=x-\ell$ on a loss grid. Terms with $y\le0$ vanish.
The denominators, final-state Lorentzian, $x y^3\alpha^4$ prefactor,
intermediate widths and optional non-diagonal decay operator follow
[the E1 map](M3_ROCIS_RIXS.md#intensity-convention). See also
[Ament et al.](https://arxiv.org/abs/1009.3630) and
[Juhin, Brouder and de Groot](https://arxiv.org/abs/1302.4816).
The reported `interference` map equals `total-direct` between
intermediate poles. A coherent E1/E2 mixture can interfere within
each pole in **both** maps. `direct='level'` groups degenerate poles.
The antiresonant and nonresonant terms are outside this model.

The implementation uses three Cartesian dipole components and five
orthonormal symmetric traceless components. In the integrated case
distinct photon ranks are orthogonal on each leg. The factor $8\pi/9$
of the E1 map remains with an extra factor $3/10$ in intensity per
quadrupole leg, in addition to its $(\alpha\omega/2)^2$. A fixed
sample uses projected modes on each leg.

For a powder the same rotation acts on both beams. A rotation-matrix
element can appear at most eight times in an E2/E2 squared amplitude.
Nine uniform samples of each outer Euler angle suffice for all Fourier
modes through order eight. The surviving dependence on the middle
angle is polynomial in its cosine through degree eight, integrated
by five-point Gauss–Legendre quadrature. These 405 rotations build a
small matrix of photon-tensor inner products once per geometry.
Absorption and emission contractions then use that matrix for all
states and all grid points. The three possible powers of $y$ from
the outgoing multipoles are applied after broadening. Final levels
are streamed in `block_size` blocks. Dense complex mixed-state
moments still require $16 N^2$ bytes per Cartesian component for
$N$ SOC levels, with nine additional components for length E2 and
twelve more for both velocity operators.


## ORCA 7.0.0 evidence

[The benchmark](../benchmarks/cas_xray_e2.py) and its
[reference file](../benchmarks/data/cas_xray_e2_orca7.json) contain
the exact decks, leading SCF columns, printed SOC levels and origins,
and both `fosc(Q2)` columns. The one-photon data cover 71,736
transitions above 100 eV from 20 CI calculations. The calculations use
one common set of SCF orbitals, `MaxIter 1`, no frozen core and complete
roots within each specified spin and occupation space. SOC uses
`SOCType 3`, `SOCFlags 1,4,3,0` and `SOCMaxCenter 4`. The comparison uses
`density='all'` and the ORCA origin in bohr, printed to six decimals.
See [ORCA 7, CASSCF sections 3.15.18–19](https://www.faccts.de/docs/orca/7.0/manual/contents/modelchemistries/CASSCF.html)
and [One Photon Spectroscopy section 5.15](https://www.faccts.de/docs/orca/7.0/manual/contents/spectroscopyproperties/ops.html).

For each pair of energy levels the comparison sums over the corresponding
degenerate subspaces. Adjacent gaps up to $2\times10^{-7}$ hartree
are grouped. This removes the freedom to choose the individual
eigenvectors within a level. The printed Q2 columns are **unweighted**
and displayed in $10^{-6}$ with five decimal places. The archive stores
integers in units of $10^{-11}$, omitting double-zero entries in the
large tables. The comparison includes those zeros. Population factors
on the printed total column are separate. All energies remain unshifted.

| Case | Runs | Lines | Max level error (cm⁻¹) | Max absolute length E2 error |
|---|---:|---:|---:|---:|
| Ti⁴⁺ K | 3 | 60 | 0.01466 | 2.45e-11 |
| Cu²⁺ K and ionized XES | 5 | 916 | 0.01800 | 3.72e-11 |
| [Ti(H₂O)]³⁺ K and ionized XES | 6 | 920 | 0.01459 | 3.77e-11 |
| NH₂ K and ionized XES | 2 | 69,600 | 0.00589 | 6.93e-11 |
| Tetrahedral MnO₄⁻ with and without $2p$ donors | 2 | 100 | 0.01575 | 1.49e-11 |
| Distorted MnO₄⁻ K and L | 2 | 140 | 0.01606 | 4.98e-12 |

The values are bounds rounded up. NH₂ uses cc-pVDZ. The other cases use
def2-SVP. [Ti(H₂O)]³⁺ was tested at the default ORCA origin, the metal,
the center of nuclear charge and an explicit displaced point. The peak
length E2 strength changes from $7.43\times10^{-6}$ at the metal to
$1.44\times10^{-4}$ at the charge center. This origin dependence is
physically relevant to the interpretation of truncated multipole sums.

### SOC velocity quadrupole discrepancy

There is evidence of a phase-dependent loss of intensity in the
**SOC-corrected velocity-form Q2 column** in ORCA 7.0.0. The following
control uses only values printed by ORCA itself. The spin-free line
strengths and the SOC eigenvectors suffice to predict the strengths of
two spherical ions.

1. For Ti⁴⁺ the $1s^2$ initial state is an isolated singlet. The five
   $1s^1 3d^1$ singlets have mutually orthogonal E2 tensors of identical
   norm by rotational symmetry. The triplets have zero spin-free
   strength. All 20 final spin states occur in the table. Use the five
   singlet coefficients of each final SOC state, times the conjugate
   ground coefficient, as $a_j$.
2. For Cu²⁺ the $3d^9$ orbital hole gives a five-dimensional initial
   orbital space. A final $1s$ hole has two spin components. For each
   printed pair of SOC states use
   $a_j=\sum_M C_{jM,i}^* C_{1s\,M,f}$. The RAS and CAS spaces coincide
   for 11 electrons in six orbitals. ORCA prints two of the six
   degenerate ground components in these absorption tables. The
   sum over both final spin projections is independent of the chosen
   initial component. The grouped comparison therefore takes two
   sixths of the calculated ground-level sum. The reconstruction below
   checks each printed pair directly.

In both cases normalize to one spin-free line, with gap $\omega_0$ and
strength $f_0$ in the corresponding gauge. Electric dipole and magnetic
dipole strengths vanish. The spin-free combined column provides additional
digits of the pure E2 strength. `TPrint 1e-12` in `rel` includes small
SOC coefficients in the six-decimal eigenvector output. Write $p=3$ for
length and $p=1$ for velocity. The predicted strength and a diagnostic
that drops the imaginary part are

$$
 f_{\rm full}=f_0(\omega/\omega_0)^p\sum_j |a_j|^2,\qquad
 f_{\rm real}=f_0(\omega/\omega_0)^p\sum_j (\operatorname{Re}a_j)^2 .
$$

For Ti⁴⁺ the spin-free values are 4979.413123 eV, $2.3091693\times10^{-7}$
(length) and $3.63823437\times10^{-6}$ (velocity). For Cu²⁺ they are
8921.409670 eV, $1.81164915\times10^{-6}$ and $5.73810981\times10^{-6}$.
The table shows velocity-form sums over the printed pairs, followed by
the largest absolute **single-row** discrepancies for the two predictions.

| Ion and run | ORCA sum ×10⁶ | Full sum ×10⁶ | Full max error | Real-only max error |
|---|---:|---:|---:|---:|
| Ti⁴⁺ RAS | 16.10070 | 18.19117 | 5.05e-7 | 3.22e-12 |
| Ti⁴⁺ rotated $3d$ | 13.1504 | 18.19117 | 1.16e-6 | 4.18e-12 |
| Ti⁴⁺ CSFCI | 14.5919 | 18.19117 | 1.59e-6 | 5.98e-12 |
| Cu²⁺ RAS | 5.69761 | 11.47635 | 2.86e-6 | 5.33e-12 |
| Cu²⁺ rotated $3d$ | 5.61372 | 11.47635 | 2.36e-6 | 5.51e-12 |
| Cu²⁺ CSFCI | 3.50389 | 11.47635 | 2.74e-6 | 4.54e-12 |
| Cu²⁺ CAS | 5.31130 | 11.47635 | 2.73e-6 | 4.96e-12 |

The rotated runs mix two disjoint pairs of active $3d$ orbitals by 37°
and 24°. Across these 76 SOC rows, $f_{\rm full}$ reproduces the
length column within $5.11\times10^{-12}$. For velocity,
$f_{\rm real}$ reproduces the column within $5.98\times10^{-12}$.
For instance Ti⁴⁺ levels 4–8 have equal predicted velocity strengths
$1.13545\times10^{-6}$ to print precision. ORCA prints 0.94743,
0.69563, 1.06379, 1.13545 and 0.89081 in those units, consistent with
the real parts of the five individual projections. This is evidence
about the printed values. Establishing the internal cause would
require further information about the program.

A phase change $|v\rangle\mapsto e^{i\phi}|v\rangle$ leaves the
full squared norm invariant and can change the real-only expression.
Electrolites retains all complex components. Its atomic sum rules
reproduce both spin-free ORCA strengths after removing the frequency
powers. Additional independent checks differentiate displaced ket
orbitals to obtain gradient integrals and contract explicit CI
transition densities. The discrepancy varies with the case. For
distorted MnO₄⁻ the K- and L-edge velocity columns agree within
$5.5\times10^{-12}$, and for ionized [Ti(H₂O)]³⁺ within
$5.0\times10^{-11}$. A gauge mismatch in a finite basis alone would
provide no evidence of a program error.

### Two photon legs

The `*.casscf.rixssoc` files give an external **E1** path check.
Tetrahedral MnO₄⁻ uses the Kα example above. The distorted L-edge case
uses $2p$ as core, one occupied valence orbital as donor and the same
five acceptor indices. Both contain 1,200 pathways. The reference maps
are direct sums over these files using the benchmark grids and widths.
The ORCA path file repeats the real xx entry in the imaginary xx slot
on every path in both calculations, as in the
[earlier CAS/RAS tests](M4_CAS_XRAY.md). The rank-one condition on an
outer product restores the xx entry. Its independent real part agrees
within $2.2\times10^{-13}$ of the peak amplitude.

| Edge | Intermediate × final | Restored path strength error | Raw map error | Restored map error |
|---|---:|---:|---:|---:|
| Mn Kα | 20 × 60 | 2.81e-9 | 0.06358 | 0.03273 |
| Mn L | 60 × 20 | 1.92e-8 | 0.01713 | 2.17e-7 |

Errors are maximum absolute deviations divided by the peak. Repairing xx
leaves a Kα interference discrepancy. The [two-factor check](M4_CAS_XRAY_RIXS.md)
extracts the absorption vector from the same ORCA run. Conjugating
this factor in the restored paths reduces the Kα map error to below
6.2e−8 in five choices of active orbitals. Independently inferring
the phase from three spin-free singlets gives errors below 6.7e−8.
No phase adjustment enters the native calculation. The ORCA files
do not validate E2 scattering. The E2 tests independently sum the
complex Cartesian photon amplitudes on the full frequency grid. They
use a Lebedev sphere with ten axial twists for the powder average,
independent incoming and outgoing spheres for the integrated result,
and an explicit matrix inverse for noncommuting widths. They also
change all state phases and rotate an exactly degenerate subspace
by a complex unitary matrix.

## Reproduction

Run the archived comparison or a fresh ORCA calculation from the
repository root. The latter requires a configured ORCA environment and
a new scratch path. Omitting `--case` processes all six systems.

```bash
python -m benchmarks.cas_xray_e2
python -m benchmarks.cas_xray_e2 --case mno4 --backend gpu
python -m benchmarks.cas_xray_e2 --case ti4 --run "$SCRATCH/e2-ti4" \
    --orca /absolute/path/to/orca --output "$SCRATCH/e2-ti4.json"
python -m pytest -q tests/test_cas_xray*.py
```

The runner creates the decks, runs the SCF, converts the orbitals with
`orca_2json` and uses separate copies of the SCF GBW for each CI
calculation. A fresh Ti⁴⁺ run reproduced the three archived controls
in the test environment. Degenerate eigenvectors and individual
printed Q2 rows may differ on another system. Compare level sums and
recompute the projection diagnostics there.
