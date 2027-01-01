# State-following EE-ADC(2) vibrations, IR and vibronic spectra

`electrolites.adc_vibration.Scanner` follows one isolated valence excitation
along a molecular geometry path. RHF gives a spatial singlet. UHF gives
a spin-conserving excitation with the reference $M_S$. The scanner
reconverges the electronic problem for each geometry and returns the
**total state energy and gradient**. Its semianalytic Hessian differentiates
those analytic gradients. The same calculations give the MP2 reference
curvature, both static dipole derivatives and a signed derivative of the
ground-to-state transition dipole.
For a selected core excitation or the centroid of a complete core
multiplet see [CVS-EE vibrations](M3_ADC_CVS_VIBRATION.md). For a
change of electron number see [ion vibrations](M3_ADC_ION_VIBRATION.md).

## Run a scan or optimization

```python
from pyscf import gto, scf
from pyscf.geomopt import geometric_solver
from electrolites.adc_vibration import Scanner

mol = gto.M(atom="Li 0 0 0; H 0 0 1.66", basis="sto-3g", verbose=0)
scan = Scanner(scf.RHF(mol), index=0, nroots=3, backend="gpu", verify_count=True)
energy, gradient = scan(mol)
print(energy, scan.result.response.omega, gradient)

ok, minimum = geometric_solver.kernel(scan, maxsteps=24,
                                      convergence_grms=2.e-7, convergence_gmax=5.e-7)
if not ok:
    raise RuntimeError("geometry optimization failed")
scan(minimum)
vib = scan.hessian(step=.002, order=4)
sticks = vib.ir()
print(sticks["all_frequencies"], sticks["ir_intensity"])
heavy = vib.ir(mass=[6.94, 2.014101778])
print(heavy["frequency"], heavy["ir_intensity"])
```

The optimizer requires the optional geomeTRIC package. The callable
scanner alone needs no optimizer. Give it a PySCF `Mole` or geometry
in the current molecule's input units. A `Mole` obtained with
`mol.set_geom_(xyz, unit="Bohr", inplace=False)` makes the units explicit.
The energy is in hartree, the gradient in hartree/bohr. Start with
`index=0` for the lowest root. Indices are zero-based throughout.

An open-shell example follows the isolated sigma excitation of BH⁺.
The lower pi pair stays in the window.

```python
mol = gto.M(atom="B 0 0 0; H 0 0 1.6223319243",
            basis="sto-3g", charge=1, spin=1, verbose=0)
hf = scf.UHF(mol).density_fit(auxbasis="cc-pvdz-jkfit")
s = Scanner(hf, index=2, nroots=6, auxbasis="cc-pvdz-ri", backend="gpu")
s(mol)
print(s.result.index, s.result.spin_square, s.result.response.gap)
v = s.hessian(order=4)
print(v.ir()["frequency"], v.apt.sum(axis=0))
```

Use `backend="cpu"` for host-only calculations. Both backends accept
a conventional or full J/K-fitted HF reference. A supplied GPU HF
object is converted to its host counterpart. At every point **HF is
reconverged on the host**, using the previous density as an initial guess
when available. A scaled DIIS refinement of the HF commutator reduces
orbital noise before differentiation. The scanner uses a private HF
copy with checkpoint output disabled.

`auxbasis=None` always requests conventional ADC correlation integrals.
On the CPU with a fitted SCF this explicitly invokes PySCF's out-of-core
conventional transform to prevent inheritance of the J/K fit. A supplied
ADC `auxbasis` requests correlation fitting independently of the J/K
choice. Both derivatives include the corresponding auxiliary-basis
response. A missing named basis is an error. Verify availability for
each element, including the J/K fit.

On the GPU the ADC amplitudes, secular equations and orbital response
run on device. [Restricted](M3_RADC_GRAD.md) and
[unrestricted](M3_UADC_GRAD.md) derivatives share the existing
placement of explicit two-electron gradient terms. Conventional
calculations use a packed host AO derivative contractor with quartic
storage. The fitted device path differentiates the three-center
integrals and Coulomb metric on device. Cross-geometry AO overlaps,
small diagnostics, returned derivatives and vibrational projection are
on the host. Spectral integration has its own backend option.

## Selection, transport and failures

Supply a real all-electron HF reference in vacuum with the standard
Hamiltonian, occupied-first complete canonical orbitals and a positive
occupied-virtual gap. Use `symmetry=False`, including for a molecule
whose geometry has exact point symmetry. Cartesian displacements must
be free to break that symmetry. Use spherical Gaussians for fitting.
KS, ROHF, CVS, charged ADC sectors, spin-flips and electronic multiplet
derivatives are outside this scanner. Molecular ions such as BH⁺ are
valid references for **neutral excitations** at fixed electron number.

`frozen` is a core count, a sequence of original spatial MO indices
for RHF, or a pair of spin selections for UHF. Each spin selection
can be a count or an index sequence. An integer on UHF freezes that
many orbitals of each spin. Keep each frozen group separated from its
complement by more than $10^{-7}$ hartree. The scanner checks occupied
and frozen spaces by their smallest cross-geometry principal cosine,
separately for alpha and beta. The default `orbital_threshold` is 0.8.
A high overlap does not establish HF stability. Inspect the reference
and the UHF value `point.spin_square`. This records $\langle S^2\rangle$
of the **reference**. Unrestricted ADC states can have
[spin contamination](https://arxiv.org/abs/2403.06241).

At each step the scanner solves a new root window with full second-order
transition moments. The CPU path uses PySCF amplitudes and matrix-vector
products with the [physical singlet coordinates](M1_RADC_LOWEST.md)
or packed UHF coordinates and the shared real symmetric solver. It binds
the last-axis virtual pair unpacker locally for ambiguous PySCF 2.13
dimensions. For each solution, every candidate is checked for convergence,
and the selected vector is rechecked by the gradient code. Keep a buffer
of higher roots. `nroots` defaults to `index+2`. If the selected state
reaches the last candidate, increase the window and retry.

For both [RHF](M1_RADC_LOWEST.md) and [UHF](M1_UADC_COUNT.md),
`verify_count=True` checks the inertia of two shifted Schur complements. The number of roots below the
lower and upper cuts must be $i$ and $i+1$ for the tracked root $i$.
Cuts are midpoints to neighboring roots, with zero as the lower cut
for the first root. This adds integral and memory cost and can fail
near a doubles pole. For
iterative solutions check sensitivity to a wider window. A small
residual alone cannot certify the absence of missing lower roots.

The [RHF](M3_RADC_CHARGED.md) and [UHF](M3_UADC_TRACKING.md) trackers
compare ordered transition densities in the two-geometry AO overlap
metric. The [transition-density approach](https://doi.org/10.1002/qua.26390)
retains information even when symmetry makes the dipole vanish.
The overlap for each spin uses an AO overlap on each index, followed by
a sum over the spin blocks and normalization. The signed cosine aligns
the new density with the previous accepted frame. Its magnitude is the
matching score. `threshold=.8`, `ambiguity_tol=.05` and `min_weight=.001`
reject poor matches, near ties and weak one-body directions. The weight
is the squared one-body transition norm. The isolated-state test uses
`degeneracy_tol=1.e-6` hartree. The target must be separated from the
reference and other states. A transition-density match is a local
character criterion and cannot resolve a true crossing by itself.

A successful call sets `scan.result` to a `Point`. It includes the
selected `index`, all `energies` in the window, the signed alignment
`phase`, `overlap`, `weight`, `orbital_overlap`, `transition_dipole`
and the full gradient `response`. Inspect `response.root_residual`,
`response.z_residual`, `response.orbital_residual` and the fitted flags.
The first point defines the arbitrary electronic phase. A failed call
leaves the last successful reference and result intact and sets
`scan.converged=False`. Retry with suitable geometry steps and a
sufficient window before requesting a Hessian. Geometry optimizers
may evaluate and discard trial geometries. The scanner advances on
each successful evaluation. Keep a common lab frame and inspect the
path near changes in root character.

For conventional BH⁺/STO-3G, shortening the bond from 1.40 to 1.35 Å
takes the tracked sigma state from index 2 to 4, with cosine 0.99743.
A six-root window follows it. With five roots the step is rejected
because the sigma state becomes the last candidate. A finite-difference
stencil spanning the same change in rank is rejected even with a large
window. Shorten the step or move away from the crossing.

## Cartesian derivatives, modes and observables

The state follows the [neutral ADC gradient convention](https://doi.org/10.1063/1.5085117).
Its total surface and static electric dipole are

$$
 E_k(R,F)=E_{\rm HF}(R,F)+E_{\rm corr}^{\rm MP2}(R,F)+\omega_k(R,F),
 \qquad \mu_k(R)=-\left.\partial_F E_k(R,F)\right|_{F=0}.
$$

Both HF and MP2 respond to the nuclear and field perturbations. The
static dipole includes nuclei and uses a fixed origin in bohr,
defaulting to the Cartesian origin. The separate transition moment
$d_{0k}=\langle 0|\sum_i r_i|k\rangle$ is the full ADC(2) ISR
length moment using the
[ADC optical convention](M3_ADC_OPS.md). It has the electronic phase
of the tracked state. In [ORCA 7 §5.5.4](https://www.faccts.de/docs/orca/7.0/manual/contents/spectroscopyproperties/excitedstates.html#excited-states-with-adc2)
the transition observable uses an EOM-like expression, and ADC2 is
restricted to closed shells. The numerical comparisons below use ISR
controls.

`scan.hessian()` starts at the last accepted geometry. If called before
the first scan point, it solves the supplied geometry first. With
`order=2` each of $3N$ Cartesian directions uses steps $\pm h$. With
`order=4` each also uses $\pm 2h$. The default $h=0.002$ bohr.
For a gradient, dipole or phase-aligned transition moment $A$, write
$\Delta A(t)=A(R+tu)-A(R-tu)$. The directional derivatives are
$\Delta A(h)/(2h)$ and $[8\Delta A(h)-\Delta A(2h)]/(12h)$ respectively.
Each displaced calculation starts independently from the same central
HF guess and aligned transition-density frame. It recomputes the HF
orbitals, ADC roots, optical moments and both relaxed responses.
No displaced point advances the parent scanner. The default
`min_overlap=.98` applies to both the electronic transition and the
orbital spaces. A change in root rank, a failed solve or insufficient
overlap aborts the stencil. Inspect the `samples` tuple for the signed
steps, energies, phases, gaps and residuals of accepted branches.

| `Derivatives` field | Definition | Shape and units |
|---|---|---|
| `hessian` | $\partial_R\nabla_R E_k$ | $(N,N,3,3)$, hartree/bohr² |
| `reference_hessian` | Curvature of the matched MP2 surface | same |
| `relative_hessian` | Curvature of $\omega_k$ | same |
| `apt` | $\partial_R\mu_k$ | $(N,3,3)$, elementary charges |
| `reference_apt` | Derivative of the MP2 dipole | same |
| `relative_apt` | Derivative of $\mu_k-\mu_0$ | same |
| `transition_derivative` | $\partial_R d_{0k}$ | same |

The atomic polar tensors (APT) have displacement before field component.
For molecular charge $Q$, each static tensor separately sums over atoms
to $Q I$. The relative and transition tensors each sum to zero.
`asymmetry` and `reference_asymmetry` record the largest raw
mixed-partial mismatch. Both Hessians pass the standard
[mode checks](M3_VIBRATIONS.md) before symmetrization. Check convergence
with respect to displacement size, stencil order and root window.
`scan.directional(u, step=.004, order=4)` evaluates the same stencil
along a supplied $(N,3)$ array without normalization. It returns
`gradient_derivative`, `reference_gradient_derivative`,
`dipole_derivative`, `reference_dipole_derivative`,
`transition_derivative` and `samples`. It requires just four displacements
at fourth order.

`vib.ir()` requires a stationary total excited surface within
`stationarity_tol=1.e-4` hartree/bohr per component. For MP2, use
`reference=True` at the MP2 stationary geometry. A diagnostic call
with `stationarity_tol=None` also permits nonstationary points. Verify
`all_frequencies` for negative values, which represent imaginary modes.
Stationarity alone does not establish a minimum. `frequency` contains
positive wavenumbers above `cutoff` in cm⁻¹. `ir_intensity` uses the
static polar tensors in km/mol. The projection uses the supplied isotope
masses in amu or average atomic masses. See [linear molecules](M3_LINEAR_MODES.md)
for tilted molecular axes. For degenerate vibrational frequencies compare
summed intensities over the subspace.

## Absorption from an MP2 minimum

Start with a **ground-state** MP2 stationary point. The following short
example uses the independently verified LiH geometries from the small
control. Retain the same scanner as the geometry moves.

```python
import numpy as np
from pyscf import gto, scf
from electrolites.adc_vibration import Scanner

m = gto.M(atom="Li 0 0 0; H 0 0 1.5272163882", basis="sto-3g", verbose=0)
s = Scanner(scf.RHF(m), nroots=3, backend="cpu")
ground = s.hessian(order=4)
s(m.set_geom_(np.array([[0., 0., 0.], [0., 0., 1.7530168384]]),
              unit="Angstrom", inplace=False))
excited = s.hessian(order=4)
grid = np.linspace(8000., 58000., 1001)
vg = ground.vibronic(grid=grid, gamma=100.)
ah = ground.vibronic(excited, grid=grid, gamma=100.)
print(vg["e00"], ah["e00"], ah["oscillator_strength"])
```

With one Hessian the vertical gradient model uses the total excited
gradient at the MP2 minimum and the MP2 force constants. With two
tracked minima the adiabatic Hessian model uses the electronic gap
$E_k(R_k)-E_0(R_0)$, then adds the vibrational zero-point difference
once and includes Duschinsky mixing. See the
[vibronic API](M3_VIBRONIC.md) for grid and broadening conventions
and [Baiardi, Bloino and Barone](https://pmc.ncbi.nlm.nih.gov/articles/PMC6485600/)
for the harmonic models.

The `ht=True` default includes the linear Herzberg–Teller term.
Set `ht=False` for a Franck–Condon calculation. Both use the electronic
moment at the MP2 minimum. For each mass-normalized ground vibrational
mode $e_j$ and its wavenumber $\tilde\nu_j$, the Cartesian displacement
per **dimensionless** normal coordinate is
$e_j\sqrt{\mathrm{HARTREE2WAVENUMBER}/(\mathrm{AMU2AU}\,\tilde\nu_j)}$.
Contract this displacement with `transition_derivative` using the very
same modes that define the spectral model. Thus mode signs and any
rotations in degenerate vibrational spaces are shared. The result is
also available from `ground.ir(reference=True)["transition_derivative"]`.
The [ORCA 7 ESD convention, Eq. 5.56](https://www.faccts.de/docs/orca/7.0/manual/contents/spectroscopyproperties/esd.html)
uses final-state coordinates. This absorption interface uses ground
coordinates. The spectral `backend` defaults to CPU and can be set to
`"gpu"` independently of the electronic solver.

## Independent checks

Run with one OpenMP and BLAS thread from the repository root.
`--cpu-only` selects host ADC and gradients. The other cases use a GPU
for the calculation under test. The finite-difference controls run on
the CPU in either case.

```bash
python -m pytest -q tests/test_adc_vibration.py tests/test_linear_modes.py
python -m pytest -q tests/test_adc_vibration_gpu.py
python -m benchmarks.adc_vibration --cpu-only
python -m benchmarks.adc_vibration
python -m benchmarks.adc_vibration --cpu-only --adcc
python -m benchmarks.adc_vibration --adcc
python -m benchmarks.adc_vibration --cpu-only --stationary
python -m benchmarks.adc_vibration --stationary
python -m benchmarks.adc_vibration --cpu-only --geometric
python -m benchmarks.adc_vibration --cpu-only --radical
python -m benchmarks.adc_vibration --radical
```

The [controls](../benchmarks/adc_vibration.py) differentiate total energies
without using the gradients, response densities or polar tensors of the
scanner. Each control perturbation starts a new HF solve and includes
the nuclear field term. For a Cartesian displacement $u$ and field
vector $v$, define

$$
 B(v)=\left.\frac{d^2}{dt^2}E(R+tu,tv)\right|_{t=0}.
$$

Then $B(0)=u^THu$ and $[B(-v)-B(v)]/4=u^T\mathrm{APT}\,v$.
The five energy weights are $(-1,16,-30,16,-1)/(12h^2)$.
The controls use $h=0.005$ in atomic units. They separately differentiate
the new transition moments by a fourth-order stencil, fixing their
signs against the central dipole for these bright states. The scanner
uses transition densities for phase alignment even for dark states. A
[dark-state test](../tests/test_adc_vibration.py) reverses the raw phase
on one side of a symmetric water geometry and verifies the same nonzero
transition derivative at zero central dipole.

For H₂O and NH₂ in STO-3G the independent matrices come from explicit
determinants and singlet projection where applicable. The fitting control
forms a full AO interaction by independently solving the Coulomb metric.
The frozen orbital is 0 in the spatial RHF reference, or alpha 0 only
in UHF. The eight cases span both choices of J/K fit and correlation
fit separately. The fitted bases are cc-pVDZ-JKFIT and cc-pVDZ-RI.
The larger control uses [adcc](https://arxiv.org/abs/1910.07757) 0.17.0
and all-active cc-pVDZ on both molecules, conventional or with both
fits. The tested scanner uses a 0.004 bohr, fourth-order directional
stencil and checks the RHF root count at each point.

The table gives maximum absolute errors for the total state or reference.
Curvatures are in hartree/bohr², the mixed derivative is divided by
$\lVert v\rVert$ in atomic units, and the last column is the largest
transition derivative component in elementary charges. Runs used
PySCF 2.13.0 and an NVIDIA A100-SXM4-40GB for GPU calculations.

| Control | Cases | Curvature | Static APT projection | Transition derivative |
|---|---:|---:|---:|---:|
| Determinants, CPU | 8 | 8.05e−9 | 2.59e−8 | 1.25e−10 |
| Determinants, A100 | 8 | 7.79e−9 | 2.59e−8 | 1.25e−10 |
| adcc, CPU | 4 | 6.56e−9 | 2.67e−8 | 8.59e−9 |
| adcc, A100 | 4 | 6.38e−9 | 2.67e−8 | 1.58e−8 |

### Stationary spectra

The STO-3G controls optimize a bond by solving for zero total gradient,
then evaluate both Cartesian Hessians and all three dipole derivative
tensors with a fourth-order 0.002 bohr stencil. `--geometric` instead
runs an unconstrained geomeTRIC optimization of the excited surface.
The table uses H and D masses 1.007825032 and 2.014101778 amu with
Li and B masses 6.94 and 10.81 amu. Calls without a mass array use
1.008 amu for H on this PySCF build. The electronic geometry is fixed
for isotope substitution. These values are numerical regression controls
for the specified models.

| Surface | Bond in Å | Stretch in cm⁻¹ | IR in km/mol |
|---|---:|---:|---:|
| LiH, singlet 0, conventional | 1.7530168384 | 1121.29806 | 17.91273 |
| LiD | 1.7530168384 | 841.89862 | 10.09809 |
| BH⁺, UHF root 2, both fits | 1.6223319243 | 2725.89451 | 99.63355 |
| BD⁺ | 1.6223319243 | 2008.65619 | 82.35973 |

CPU and A100 differed by at most $6.4\times10^{-8}$ cm⁻¹ and
$1.1\times10^{-8}$ km/mol. The smallest displaced transition cosine
was 0.999980. For BH⁺ the reference $\langle S^2\rangle$ was
0.83307145, appreciably above the doublet value of 0.75. Treat this
as a numerical control for the charged translation term. For both
isotopes the independent stretch control uses the
reduced mass and the fixed-center-of-mass dipole slope
$\partial_{z_H}\mu_z-Qm_H/(m_X+m_H)$. The second term accounts for
translation of the charged molecule. Across both stationary surfaces
and both backends, independent energy differences agreed to
$7.4\times10^{-9}$ hartree/bohr² in curvature and $1.8\times10^{-7}$ e
in the projected static dipole derivative. The largest transition
derivative error was $6.9\times10^{-10}$ e.

In separate unconstrained CPU optimizations geomeTRIC converged to
1.75301600 Å for LiH and 1.62233203 Å for BH⁺. The largest absolute
gradient components were $6.63\times10^{-8}$ and $5.40\times10^{-8}$
hartree/bohr, respectively. Both runs gave one physical stretch.

For LiH the matched MP2 bond minimum was 1.5272163882 Å. At 298.15 K
on 8000–58000 cm⁻¹ with 1001 points and a 100 cm⁻¹ Lorentz HWHM, the
example above gave vertical-gradient and adiabatic-Hessian 0–0 energies
of 32444.52107 and 31716.94214 cm⁻¹. The finite-window oscillator
strengths including the HT term were 0.02998625 and 0.02960331.

### Bent NH₂ and isotopic mode mixing

The `--radical` control treats the lowest spin-conserving valence
excitation of NH₂ in STO-3G, with both fits and all orbitals active.
Place N at the origin and H at $(\pm x,0,z)$ in Å. Starting at
$(1,0.35)$, solve for zero $x$ and $z$ gradients on the first H.
Check all nine gradient components and the translational and rotational
identities of both surfaces. The scanner evaluates its full Cartesian
Hessians and three tensors with a fourth-order 0.002 bohr stencil.

An independent calculation starts from the gradients of **half the
squared pair distances** for the three atom pairs. Stack them into a
$3\times9$ matrix $B$. For a bent molecule these rows span all internal
motions in the appropriate metric. With the diagonal Cartesian mass
matrix $M$ in amu, compute the thin QR decomposition
$M^{-1/2}B^T=QR$. The three Cartesian displacements $u_i$ are the
columns of $M^{-1/2}Q$. They are mass-orthonormal and orthogonal to
rigid motion. This construction uses neither the scanner Hessians nor
PySCF's rotation and translation projector.

Obtain $K_{ii}$ directly from fourth-order differences of independent
determinant energies along $u_i$. The curvature along
$(u_i+u_j)/\sqrt{2}$, less $(K_{ii}+K_{jj})/2$, gives $K_{ij}$. Also
differentiate the electronic transition moment along each $u_i$, and
use fields along all three Cartesian axes with the mixed derivative
formula above. Diagonalizing this separate $3\times3$ force matrix
gives all three frequencies and the transformation of the dipole
derivatives. Align the signs of the resulting normal modes before
comparing signed HT coefficients. Repeat the entire construction
when changing one H mass to D. The N mass is 14.003074004 amu.

The fitted solution gave $x=0.93256853$ Å, $z=0.42256124$ Å and
reference $\langle S^2\rangle=0.75849581$. The positive vibrational
frequencies verify a local minimum in this model.

| Isotopologue | Frequencies in cm⁻¹ | Integrated IR intensities in km/mol |
|---|---|---|
| NH₂ | 1448.66414, 3852.56166, 4198.75159 | 24.29923, 3.87359, 9.16261 |
| NHD | 1276.48115, 2911.14052, 4053.29199 | 19.58998, 3.27719, 7.27630 |

The table uses the host scanner. Over the CPU and A100 runs, maximum
errors against the independent internal-coordinate calculation were
$8.0\times10^{-5}$ cm⁻¹, $8.2\times10^{-6}$ km/mol and
$1.1\times10^{-9}$ atomic units of transition dipole per dimensionless
normal coordinate. The two scanner backends agreed to
$3.3\times10^{-6}$ cm⁻¹ and $8.6\times10^{-7}$ km/mol. The largest
Cartesian gradient component was below $2\times10^{-12}$ hartree/bohr
and the smallest displaced transition-density cosine was 0.999950.
