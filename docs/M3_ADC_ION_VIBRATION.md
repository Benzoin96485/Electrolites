# Removal and attachment spectra from tracked ADC(2) vibrations

For neutral core excitations at fixed electron count see
[CVS-EE vibrations](M3_ADC_CVS_VIBRATION.md).

`electrolites.adc_ion_vibration.Scanner` follows an isolated IP, EA or
CVS-IP state. One path gives the total energy, gradients, frequencies and
IR of both the initial MP2 state and the corresponding ion. A `Band` built
from these surfaces gives signed Franck–Condon amplitudes, thermally
populated lines and broadened **one-electron spectral weight**. The model
has no outgoing electron, light–matter matrix element or absolute
photoionization or electron-capture cross section.
For a vertical calculation with a checked window of complete energy
groups, see [removal and addition poles](M3_ADC_CHARGED.md).

## Optimize both minima and compute a band

Keep the initial charge and electron number throughout. This example
starts at BeH⁺ and adds one electron. geomeTRIC is optional.

```python
import numpy as np
from pyscf import gto, scf
from pyscf.geomopt import geometric_solver
from electrolites.adc_ion_vibration import Scanner

mol = gto.M(atom="Be 0 0 0; H 0 0 1.36", charge=1, basis="sto-3g", verbose=0)
scan = Scanner(scf.RHF(mol), "ea", nroots=4, backend="cpu", verify_count=True,
               min_weight=.15, dyson_response=True)

def relax(method):
    ok, geometry = geometric_solver.kernel(method, maxsteps=28,
                                          convergence_grms=2.e-7, convergence_gmax=5.e-7)
    if not ok:
        raise RuntimeError("optimization failed")
    method(geometry)
    return scan.hessian(step=.002, order=2)

initial = relax(scan.as_reference())
final = relax(scan)
print(initial.ir(reference=True)["frequency"], final.ir()["ir_intensity"])
print(final.ir(mass=[9.012, 2.014])["frequency"])
vg = initial.band()
fc = initial.band(final)
pole = initial.band(final, operator="pole")
dyson = initial.band(final, operator="dyson")
lines = dyson.lines(30, max_initial=4, temperature=295., axis="affinity")
print(fc.e00_ev, lines["energy_ev"][:3], lines["weight"][:3], lines["missing_weight"])
profile = dyson.spectrum(np.linspace(6., 8., 501), axis="affinity",
                         gamma_ev=.02, sigma_ev=.01, temperature=295.)
print(profile["integrated_weight"], profile["total_weight"])
```

`scan(mol)` returns the **final total** energy and nuclear gradient. The
optimizer view `scan.as_reference()` returns the matched MP2 energy and
gradient and shares the same electronic root history. A call to either
sets `scan.result` to the tracked `Point`. `result.mol` is the initial
electron problem at the accepted geometry. `result.charge` is the final
charge. `result.energy` and `result.response.reference_energy` are in
hartree. The signed vertical gap `result.response.omega` obeys

$$
 E_{\rm ref}=E_{\rm HF}+E^{(2)},\qquad
 E_{\rm final}=E_{\rm ref}+\omega,\qquad
 \omega_{\rm IP}=E_{N-1}-E_N,\quad
 \omega_{\rm EA}=E_{N+1}-E_N.
$$

A negative addition energy means attachment lowers the electronic
energy in this model. Electron affinity on an energy-gain scale is
$-\omega_{\rm EA}$. `axis="energy"`, the default, keeps final minus
initial even across zero. `axis="affinity"` reflects the EA abscissa,
preserving the same thermal initial state and each line weight. A
positive finite-basis EA root can describe an unbound channel. Neither
its lifetime nor stability against autodetachment follows from the
harmonic calculation.

## Electronic state, spin and tracking

Use all-electron molecular RHF or UHF in vacuum with symmetry disabled,
the standard Hamiltonian, a complete real occupied-first basis, full J/K
and a positive HF gap in each spin. Density fitting requires spherical
orbitals. The gradient code excludes ghosts, ECPs, X2C and embedding.
`sector` takes `"ip"`, `"ea"` or `"cvs-ip"`. `index` is zero-based in the
**initial** energy-sorted spectrum. Include a buffer above the desired
root using `nroots`. The following GPU example passes through a change
in the ordering of a β attachment and two α states.

```python
from pyscf import gto, scf
from electrolites.adc_ion_vibration import Scanner

def bh(r):
    return gto.M(atom=f"B 0 0 0; H 0 0 {r}", basis="sto-3g", charge=1, spin=1, verbose=0)

scan = Scanner(scf.UHF(bh(.90)), "ea", nroots=4, backend="gpu")
for r in (.90, .89):
    scan(bh(r))
    point = scan.result
    print(point.index, point.channel, point.overlap, point.response.omega)

core = Scanner(scf.UHF(bh(1.22)).density_fit(auxbasis="cc-pvdz-jkfit"),
               "cvs-ip", core_orbitals=((0,), (0,)), nroots=3, backend="gpu",
               auxbasis="cc-pvdz-ri")
core(core.mol)
print(core.result.charge, core.result.pole_strength)
```

- An RHF root is a spin-adapted doublet. `point.dyson` has two equivalent
  rows of AO coefficients, one for each partner. With a single spatial
  vector $d$ the weight is $P=2d^T S d$. `channel="alpha"` or `"beta"`
  in `band` selects half of every RHF weight, including the linear model.
- A UHF root belongs to one removal or addition spin. Its other Dyson
  row is zero. `point.channel` labels the electron removed or added,
  and `point.response.delta_occupations` records the signed changes.
  No implicit spin doubling is applied. UHF conserves spin projection.
  `point.spin_square` measures the initial UHF determinant's spin
  contamination.
- The CPU charged solver uses the PySCF ADC(2) equations. For RHF the
  satellite metric is $2I-P_{ij}$ for IP or $2I-P_{ab}$ for EA. It
  orthonormalizes with the inverse square root and projects the full
  active IP equations when selecting core holes. For
  UHF it solves the two spin blocks separately and merges the lowest
  roots. Both use the full second-order transition amplitudes.
- For CVS-IP give occupied orbitals in the original zero-based numbering,
  e.g. `core_orbitals=(0,)` for RHF and a pair of lists for UHF. Each
  list must be nonempty. Both backends accept nonconsecutive selections
  and different numbers of alpha and beta holes. Keep selected cores
  active. By default they remain correlated and configurations with
  two selected holes are included. Use `correlate_core=False` or
  `include_double_core=False` to change these choices independently.
  See [selected ionization windows](M3_ADC_CVS_IP_WINDOW.md).
  `frozen` excludes
  other orbitals from correlation. Its syntax follows
  [the EE scanner](M3_ADC_VIBRATION.md).
- `backend="gpu"` uses the device charged solver and analytic response
  machinery. SCF continuation, the outer displacement loop, nuclear
  motion, cross-geometry Dyson overlaps, AO derivative integrals and line enumeration run on
  the host. A GPU seed is copied to a host reference. Choose SCF J/K
  fitting on the mean field and correlation fitting independently via
  the scanner's `auxbasis`. The default `auxbasis=None` keeps conventional
  post-SCF integrals even with a fitted mean field. RI response includes
  metric and auxiliary-center derivatives. Host integral generation and
  some host contractions remain. The thermal profile's `backend` is
  independent of the electronic one.
- As in [ADC tracking](M3_UADC_TRACKING.md), the phase follows the signed
  two-geometry Dyson overlap. Orbital, frozen and CVS spaces must also
  remain continuous. `threshold=.8` and `orbital_threshold=.8` are
  minimum cosines. `min_weight=.001` excludes weak candidates.
  `ambiguity_tol=.05` tests the margin over competitors. Even weak
  satellites can have the same normalized shape. At 1.3 Å the second
  LiH/STO-3G IP root has weight 0.02263 and cosine 0.96650 with the
  main root. The default rejects this ambiguity. The main-band
  optimization examples explicitly use `min_weight=.15`. Such a choice
  is inappropriate when following shake-up satellites.
- Optional `verify_count=True` asks the corresponding Schur counter
  to check both sides of the tracked root. For the lowest charged root
  the lower cut mirrors the upper midpoint about that root, allowing
  negative EA energies. Without the count, isolation is checked within
  the computed window. Increase `nroots` when a tracked state reaches
  the buffer. Unsupported counting requests and failed checks raise.
  Near degeneracies (default `degeneracy_tol=1.e-6` hartree), missing
  branches or ambiguous assignments stop the scan.
- Keep the last RHF CVS-IP multiplet complete, including any satellite
  group. For example, roots 4–7 of LiH/STO-3G at 1.55 Å have the same
  energy, 2.8010513 hartree. A four-root window splits them. Three
  roots or seven roots both give the same isolated first state. The
  three-root example still retains two buffers above the main pole.

## Frequencies, IR and signed derivatives

`scan.hessian(step=.002, order=2)` differences fully reconverged analytic
gradients and relaxed static dipoles. The step is in bohr. Order 4 uses
the two additional displacements at twice the step. Each displaced point
tracks directly from the center with a default minimum overlap of 0.98.
A change of root index inside the stencil aborts that derivative, even if
the scanner could follow the state in a geometry optimization. All
branches leave the scanner at the accepted center.

The total `hessian` and `reference_hessian` use (atom, atom, displacement,
displacement) in hartree/bohr². `apt` and `reference_apt` use (atom,
displacement, dipole component) in electron charges. In particular
$\sum_A \partial\mu_y/\partial R_{Ax}=Q\delta_{xy}$ with the **actual**
charge of each state. `relative_hessian` and `relative_apt` subtract the
initial surface. For a direction $u$, `scan.directional(u)` returns
contracted derivatives without normalizing $u$. `samples` records root
and HF overlaps, weights, phases, residuals and energies.

`ir(reference=False)` returns harmonic frequencies in cm⁻¹ and IR
intensities in km/mol. `mass` takes one positive mass in amu per atom.
Use `reference=True` at the MP2 minimum. `ir(stationarity_tol=None)`
permits diagnostic inspection away from a minimum. A band requires
stationary initial and, when supplied, final minima with stable
vibrational frequencies. The default gradient tolerance is
$10^{-4}$ hartree/bohr. Both Hessians for an adiabatic band must come
from the same tracking path. A zero gradient alone is insufficient.
For example a symmetric STO-3G H₂O attachment stationary point has
an imaginary frequency.

## Franck–Condon and Dyson models

`initial.band()` uses the vertical-gradient approximation (VG). In
mass-weighted initial modes of angular frequency $\omega_i$ and final
slope $g_i$ the dimensionless displacement is $k_i=-g_i/\omega_i^{3/2}$.
Both surfaces have the same curvatures. The signed 0–0 gap is the
vertical gap minus $\sum_i \omega_i k_i^2/2$ in atomic units.

`initial.band(final)` uses adiabatic Hessians (AH). Rigidly align the
minima by mass-weighted least squares and project the final modes onto
the initial frame. The 0–0 gap includes the zero-point difference.
Dimensionless coordinates obey

$$
 x_i = X x_f + k,\quad
 X=\Omega_i^{1/2} J \Omega_f^{-1/2},\quad
 E_{00}=E_f^{\rm min}-E_i^{\rm min}+\tfrac12\operatorname{tr}(\Omega_f-\Omega_i).
$$

Here $\Omega$ is diagonal in frequency. The overlap includes
$\sqrt{|\det X|}$ for this change of variables. The projected $J$ can
depart from orthogonality for a bent polyatomic molecule. A singular
map is rejected. Isotopic masses affect both sets of modes and the
alignment. The `Band` exposes the frequencies in cm⁻¹, the initial
dimensionless displacement, `e00_ev` and `info`. The surface energies
and relaxations in `info` are in cm⁻¹, except `vertical_energy_ev`.

Let $T_{nm}=\langle n_i|m_f\rangle$ and
$H_{nm,s}=\langle n_i|x_{i,s}|m_f\rangle$. All electronic quantities
are evaluated about the **initial** minimum. Choose one of three
real amplitudes.

| `operator` | Amplitude | Interpretation |
| --- | --- | --- |
| `"constant"` | $\sqrt{P}\,T$ | Constant pole strength and Franck–Condon factors |
| `"pole"` | $\sqrt{P}\,T + \sum_s H_s\,\partial_s P/(2\sqrt{P})$ | Linearized scalar amplitude, fixed normalized Dyson shape |
| `"dyson"` | $D_0 T + \sum_s H_s\,\partial_s D$ | Full linearized Dyson function, including shape changes |

The weight is the initial thermal probability times the squared norm of
the amplitude. `P` is already the squared norm of $D_0$. Both linear
models include the interference and the square of the linear term.
Neither includes second derivatives of the electronic amplitude.
The derivative `pole_derivative` is available in inverse bohr in every
calculation. Set `dyson_response=True` before forming the initial
Hessian for the last model.

The scalar derivative requires a strictly positive $P$. Tracking
already sets a positive floor. Supplied derivatives with zero strength
or an overflowing linearization are rejected. The standalone `Band`
also supports dark transitions through a full Gram matrix with a
zero central row and column but nonzero shape derivatives. The matrix
is scaled by the norm of each nonzero component before diagonalization
to protect very weak poles from errors on the scale of the derivatives.

For the full model, apply the finite differences to the aligned AO
**coefficients** $d$ only. For a displacement $u$ the AO on atom
$A(\mu)$ moves with its center. The full derivative is

$$
 D'_u=\sum_\mu d'_{u,\mu}\phi_\mu
     -\sum_\mu d_{0,\mu}\,u_{A(\mu)}\cdot\nabla\phi_\mu.
$$

Use analytic AO overlaps, gradient–AO overlaps and gradient–gradient
overlaps to form all inner products of the central function and its
derivatives. This retains components outside the central AO span.
It also avoids differencing sharply localized core functions directly.
The extra host memory includes nine AO-sized square matrices for the
gradient–gradient integrals. `dyson_gram` has one central and $3N$
derivative rows. `band` projects to dimensionless initial modes, where
$2G_{0s}=\partial_s P$ in the differential limit. The unrestricted spin
and RHF doublet conventions apply before taking this norm.

## Lines and continuous profiles

A standalone band can also be built from externally supplied harmonic
parameters.

```python
from electrolites.adc_ion_vibration import Band

band = Band("ip", frequency=[910., 1450.], displacement=[.30, -.55],
            e00_ev=9.4, pole_strength=.84, channel="alpha",
            final_frequency=[865., 1620.], duschinsky=[[.96, -.28], [.28, .96]])
lines = band.lines(14, max_initial=4, temperature=298.15)
print(lines["initial_probability"], lines["missing_weight"])
spectrum = band.spectrum([9.0, 9.2, 9.4, 9.55, 9.8, 10.5], gamma_ev=.02,
                         temperature=298.15)
print(spectrum["density"], spectrum["integrated_weight"])
```

- `lines` enumerates all products through **total** initial and final
  quantum cutoffs. Finite temperature requires an explicit `max_initial`.
  The list keeps the full partition function and the input electronic
  normalization. `initial_probability` is the retained thermal population.
  `missing_weight` is the difference from the infinite-basis sum. Inspect
  both before using a truncated list. The default limit is 250,000 pairs,
  with a separate bound of 8 million pair–mode entries.
- `fc_amplitude` keeps the oscillator sign. `fc_factor` is its square.
  `fc_weight` includes thermal probability and the pole strength.
  `weight` also includes any requested `interference` and `quadratic`
  terms. Line energies are $E_{00}+\sum_s m_s\omega_{f,s}
  -\sum_s n_s\omega_{i,s}$ converted to eV. Product ordering is initial
  major and final minor. Sort by `energy_ev` for display.
- `spectrum` uses the full thermal trace without enumeration. Give a
  strictly increasing eV grid. `gamma_ev` is a Lorentz half-width at
  half maximum and `sigma_ev` a Gaussian standard deviation. At least
  one must be positive. `density` and `fc_density` are strengths per
  eV. `integrated_weight` integrates between the endpoints directly in
  the time-domain quadrature. It does not depend on coarse-grid
  trapezoids. `backend="gpu"` uses CUDA thermal propagation, Fourier
  evaluation and window integration and returns host arrays.
- The full-axis sum rule is $P$ for the constant model, or
  $P+\sum_s G_{ss}(\bar n_s+1/2)$ for a linear operator. This follows
  from oscillator closure. It applies to the selected electronic state
  and spin choice. The total strength is independent of displacement
  and final frequencies. A sum of several electronic channels requires
  a separate tracking path per channel.

The model is double harmonic, adiabatic and local to one isolated
electronic state. It omits anharmonicity, nonadiabatic coupling, electronic
thermal populations, core-hole lifetime theory and electron scattering.
A width supplied by the caller is phenomenological.

## Theory and numerical checks

The following equations fix the electronic and vibrational conventions.

- [Rehn et al., DOI 10.1021/acs.jpca.4c04435](https://doi.org/10.1021/acs.jpca.4c04435),
  [supplement](https://acs.figshare.com/articles/journal_contribution/27103187)
  Eqs. 4–5 and 9–10, give the charged response for EA and IP respectively.
  Eq. 14 and Table 1 give a finite-difference control on the total gradient.
- [Banerjee and Sokolov, DOI 10.1063/5.0040317](https://doi.org/10.1063/5.0040317),
  [Eqs. 15–18 and 46–50](https://arxiv.org/pdf/2012.06714), give the pole
  amplitudes, spectral density and restricted spin normalization.
- [Flick et al., DOI 10.1021/ct4010933](https://doi.org/10.1021/ct4010933),
  [Eqs. 14–15 and 21](https://arxiv.org/pdf/1403.5495), distinguish the
  electron removal spectral function from photoemission matrix elements
  and give the double harmonic approximation. Here the full operator
  traces the squared annihilation (IP) or creation (EA) amplitudes over
  spatial and spin coordinates.
- [Baiardi et al., DOI 10.1021/acs.jctc.6b00958](https://doi.org/10.1021/acs.jctc.6b00958),
  [Eqs. 14–17](https://pmc.ncbi.nlm.nih.gov/articles/PMC5732571/), give the
  constant pole and vertical gradient approximations. Their squared
  equilibrium amplitude equals our strength $P$. The scalar linear model
  therefore expands $\sqrt P$.

The line enumerator uses the joint Hermite generating function for
both oscillator bases. With $G(z)=C\exp(b^Tz+z^TAz/2)$ and coefficients
$T_q$ multiplying $z^q/\sqrt{q!}$, a derivative gives

$$
 \sqrt{q_j+1}\,T_{q+e_j}
 = b_j T_q + \sum_l A_{jl}\sqrt{q_l}\,T_{q-e_l}.
$$

Inserting an initial coordinate applies
$(z_s+\partial/\partial z_s)/\sqrt2$. This keeps the relative signs in
the interference term. For mixed modes the recurrence is evaluated in
order of total quanta. When both oscillators are excited, solve the
two raising equations $vT=r_i$ and $wT=r_f$ for the same entry using
$(v r_i+w r_f)/(v^2+w^2)$. Here $v,w$ are square roots of occupations
in the most populated initial and final modes. An absolute residual
above $10^{-8}$ aborts the enumeration.

For parallel oscillators let $h=k^2/2$ for one mode. At fixed occupation
difference the [associated Laguerre recurrence, DLMF 18.9.1](https://dlmf.nist.gov/18.9.T1),
including the oscillator normalization, yields

$$
 \sqrt{if}\,T_{if} = (i+f-1-h)T_{i-1,f-1}
 - \sqrt{(i-1)(f-1)}T_{i-2,f-2}.
$$

The boundary values are $T_{i0}=e^{-h/2}(k/\sqrt{2})^i/\sqrt{i!}$
and $T_{0f}=e^{-h/2}(-k/\sqrt{2})^f/\sqrt{f!}$. This avoids loss of
precision at high initial excitation. In a test with $k=8$ through
70 initial and 80 final quanta, individual amplitudes agree with the
closed Laguerre formula within $2\times10^{-14}$. The mixed recurrence
for 1400 and 840 cm⁻¹ at the same displacement agrees with direct
Hermite quadrature through 40 quanta on each surface to
$2\times10^{-13}$ in amplitude, including hot bands.

The independent Fourier calculation uses the
thermal Gaussian trace in [the vibronic engine](M3_VIBRONIC.md), with
the zeroth frequency moment computed from the integral of the Fourier
phase over the requested energy window.

[Huh et al., DOI 10.1038/nphoton.2015.153](https://doi.org/10.1038/nphoton.2015.153)
give an independent formic acid photoelectron example in
[Appendix A](https://arxiv.org/pdf/1412.8427). Invert the initial-to-final
map of Eqs. A8–A9 including its offset. All 13 strong Franck–Condon
factors for the seven symmetric modes round to Table A.1. The largest
difference is $4.05\times10^{-5}$. Separate two-mode tests integrate
normalized Hermite functions directly by Gauss–Hermite quadrature,
including signs, nonorthogonal maps and coordinate insertions.
Thermal Voigt profiles agree with sums of individually broadened lines
to $2\times10^{-10}$ per eV in the small controls.

The focused tests passed on CPU (51 cases) and an A100 (14 cases).
They include a deliberately incomplete CVS multiplet, a spin crossing,
an independently projected non-prefix core selection, signed gaps
and thermal line weights. Run with single-threaded BLAS and PySCF.
Omit `--cpu-only` to include A100 comparisons.

```sh
python -m pytest -q tests/test_adc_ion_band.py tests/test_adc_ion_vibration.py
python -m pytest -q tests/test_adc_ion_vibration_gpu.py
python -m benchmarks.adc_ion_vibration --diagnose-upstream
python -m benchmarks.adc_ion_vibration --cpu-only
python -m benchmarks.adc_ion_vibration --larger
python -m benchmarks.adc_ion_vibration --stationary --order 2
python -m benchmarks.adc_ion_vibration --stationary --geometric
python -m benchmarks.adc_ion_vibration --mixed --order 2
python -m benchmarks.adc_ion_vibration --cpu-only --stationary > minima.jsonl
python -m benchmarks.adc_ion_vibration --compare-minima minima.jsonl --order 2
python -m benchmarks.adc_ion_vibration --cpu-only --mixed > mixed.jsonl
python -m benchmarks.adc_ion_vibration --compare-minima mixed.jsonl --order 2
```

The native PySCF 2.13.0 EA transform can mistake a first dimension
of 3 for a packed pair when the last dimension also has length 3.
With frozen H₂O and NH₂ the stored `ovvv` is (3,2,3), and native
unpacking gives (2,2,2,3) where the contraction needs (3,2,2,2).
The local matvec and ground amplitudes use the last packed axis.
The native contraction fails the shape check. The corrected four-root
maximum residuals are $1.87\times10^{-15}$ and $3.82\times10^{-15}$
hartree, with no global PySCF modification.

At a 1.3 Å separation the LiH/STO-3G IP and EA gradients along the
hydrogen coordinate are −0.08976170045 and −0.06581229841 hartree/bohr,
matching Table 1 of the Rehn supplement. For NO⁺/6-31G at the same
distance, the isolated lowest IP is 1.01006300 hartree with slope
+0.08023327 hartree/bohr. The Table 2 slope of −0.10577807 agrees
with the next degenerate pair at 1.06188231 hartree. The
[independent spin matrix and numerical derivatives](M3_RADC_GRAD.md)
resolve this assignment. The scanner verifies the count of the lowest
root and rejects tracking just one partner of the pair.

For BH⁺ at 0.90 and 0.89 Å the β-EA index changes from 0 to 2 and the
cosine is 0.99999086. A displacement stencil crossing that reordering
is rejected. The earlier [ORCA 7 IP and EA probes](M1_ADC_DF.md)
terminated with an MDCI error after printing right-hand roots. These
failed jobs supply no reference values for the present checks.

The RHF core-hole diatomic example uses LiH. In a BeH⁺/STO-3G
CVS-IP search the bond derivative stayed negative at 1.4, 1.6, 1.8
and 2.0 Å. The next step to 2.25 Å lost the assignment. This search
provides no stable BeH²⁺ core-hole minimum for an adiabatic band.

### Numerical controls

The benchmark rebuilds the HF orbitals for each displacement and
external electric field. The small RHF control constructs determinants.
The spin-orbital control builds the full IP secular and transition
matrices, interchanging holes and particles for EA. A separate dense
Coulomb metric solve supplies the fitted AO interactions. At each point
the reference adds the nuclear field energy. The second derivatives
along $(u,-F)$ and $(u,F)$ differ by $4u^T\,{\rm APT}\,F$. Displaced
Dyson functions are independently differentiated as values on a common
real-space quadrature grid. This check includes the motion of the AO
centers.

Tight cores require care when **checking** the analytic AO term by
directly displacing real-space functions. For a rigid translation of
the two identical H₂O/cc-pVDZ oxygen 1s orbitals, the squared derivative
in one test direction is 11.29286211 bohr⁻². A fourth-order difference
of whole functions misses it by 3.68e-5 bohr⁻² at 0.005 bohr and
6.04e-8 bohr⁻² at 0.001 bohr. The real-space controls therefore use
0.001 bohr for core functions while retaining 0.005 bohr for differences
of total energies. The analytic three-axis translation sum also agrees
with twice the kinetic energy to 1e-10 in atomic units.

With distorted H₂O and NH₂ in STO-3G the 24 combinations of sector,
spin reference, J/K fit and correlation fit include the ambiguous
packing cases above. The largest differences from independent energies
and numerical integration for both CPU and A100 scans were as follows.

| Directional quantity | Maximum absolute difference |
| --- | ---: |
| Gradient in hartree/bohr | 9.66e-9 |
| Curvature in hartree/bohr² | 1.01e-8 |
| APT in electron charges | 6.81e-8 |
| Pole derivative in inverse bohr | 5.96e-10 |
| Central and derivative Gram entries in atomic units | 3.38e-7 |

Six all-active cc-pVDZ calculations use explicit spin-orbital matrices
and a sparse independent diagonalization for IP, EA and CVS-IP of both
molecules. They use conventional IP, fitted J/K and correlation for EA
and fitted correlation alone for CVS-IP. Across both CPU and A100 the
corresponding maxima are 3.30e-11, 1.35e-8, 8.32e-8, 3.50e-11 and
3.00e-7 in the same units. The CPU and A100 spin assignments agree in
all 30 cases, with pole strengths within 4.29e-13.

A separate 40-case CPU/A100 comparison with four roots per calculation
includes both frozen and all-active valence cases. The largest differences
were 2.85e-14 hartree for energies, 1.11e-13 for pole strengths,
2.58e-10 e·bohr for static dipoles and 7.66e-11 hartree/bohr for total
gradients.

### Optimized examples

The following are small STO-3G method controls. They use all active
orbitals, the standard isotope-average masses, order-4 Cartesian
stencils at 0.002 bohr, and the AH model. BeH⁺ and LiH use conventional
RHF. For BH⁺ both the UHF J/K and ADC correlation steps are fitted with
cc-pVDZ-JKFIT and cc-pVDZ-RI respectively. The electron spin is shown
for each UHF state. The last column is the zero-temperature constant
operator 0–0 **weight**, including the pole strength.

| Initial molecule | Channel | Initial Å | Final Å | Final cm⁻¹ | Signed 0–0 eV | $P$ | 0–0 weight |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| BeH⁺ | IP | 1.342003 | 1.809061 | 1240.77 | 19.099020 | 1.938887 | 0.015453 |
| BeH⁺ | EA | 1.342003 | 1.318198 | 2431.49 | −7.379989 | 1.973727 | 1.937788 |
| LiH | CVS-IP | 1.527216 | 1.542095 | 1822.71 | 63.573848 | 1.984863 | 1.974430 |
| BH⁺ | IP α | 1.223210 | 1.480198 | 1829.48 | 21.106709 | 0.984972 | 0.127725 |
| BH⁺ | EA β | 1.223210 | 1.227146 | 2804.92 | −6.638429 | 0.967501 | 0.966858 |
| BH⁺ | CVS-IP β | 1.223210 | 1.437763 | 2739.62 | 213.782669 | 0.950968 | 0.162877 |

geomeTRIC and direct bond-gradient zeros reproduce these six pairs of
minima within 2.57e-8 Å and the 0–0 gaps within 4.62e-9 eV. Independent
H and D stretch checks use reduced masses and account for the charged
dipole under translation to a fixed center of mass.

With both fits, the symmetric H₂O IP and NH₂ β CVS-IP examples give
signed 0–0 gaps of 7.669810 and 409.821287 eV. The magnitude of the
first off-diagonal mode overlap is 0.04984 and 0.17181, respectively.
For NH₂ the constant, scalar pole and full Dyson 0–0 weights are
0.126597, 0.125906 and 0.126036. Summing through 21 total final quanta
leaves 6.95e-9 of the full zero-temperature linear Dyson weight outside
the list.

### CPU and A100 at matching geometries

For each of these eight bands the `--compare-minima` control uses the
same pair of equilibrium geometries on both backends. It repeats both
Cartesian stencils with second-order differences at 0.002 bohr.
The comparison includes MP2 and charged force constants and polar
tensors at both geometries. Frequencies and IR intensities use each
state at its own minimum.

The linear Dyson spectra use 295 K, a 0.025 eV Lorentz half-width and
0.01 eV Gaussian standard deviation. The 323-point window runs from
0.75 eV below the CPU 0–0 energy to 1.85 eV above it on the signed axis.
The maxima below include all eight comparisons.

| Quantity | Maximum absolute CPU–A100 difference |
| --- | ---: |
| Ion total energy, hartree | 5.69e-14 |
| Hessian component, hartree/bohr² | 4.48e-9 |
| Polar tensor component, electron charges | 3.92e-8 |
| Pole derivative, bohr⁻¹ | 1.20e-12 |
| Dyson Gram entry, atomic units | 1.42e-11 |
| Frequency, cm⁻¹ | 9.04e-6 |
| IR intensity, km/mol | 1.43e-4 |
| Signed 0–0 energy, eV | 7.53e-10 |
| Broadened spectral strength, eV⁻¹ | 4.01e-8 |
| Integrated window weight | 3.43e-11 |

In separate optimizations, solving the bond-length gradient equations
for diatomics or the two symmetry-preserving H coordinates for the
triatomics on both backends gave coordinates within 7e-12 Å of one
another. The Hessians used all Cartesian directions. Comparing the
order-two GPU calculations to order-four CPU results at these optimized
structures gives a larger change of up to 0.00923 cm⁻¹ in frequency
and 8.51e-7 eV in 0–0 energy. These differences include the effect of
the displacement formula.
