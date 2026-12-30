# Two-mode NEARIR with GFN2-xTB displacements

This model keeps the equilibrium geometry, normal modes, frequencies and
linear dipole response at a harmonic reference level. The semidiagonal
cubic force constants and dipole Hessian come from a lower-cost calculation
on displaced geometries. The result is a set of **overtone and combination
intensities at harmonic band positions**. It adds no anharmonic shifts and
does not alter the fundamental spectrum.

```python
from pyscf import gto, scf
from electrolites import anharmonic as an, nearir_xtb as nir

mol = gto.M(atom='O 0 0 0; H 0 .75 .57; H 0 -.75 .57',
            basis='def2-svp', verbose=0)
mf = an.relax(scf.RHF(mol).run(conv_tol=1.e-12), tol=1.e-7)
ff = nir.force_field(mf, mass=[15.999, 1.008, 1.008], step=.1)
bands = an.nearir(ff)
for pair, nu, intensity in zip(bands['modes'], bands['energy'], bands['intensity']):
    print(pair, nu, intensity)       # zero-based modes, cm^-1, km/mol
print(ff['displaced_model'], ff['evaluations'], ff['gradients'])
```

The default displaced model needs `tblite>=0.8`, available via
`electrolites[xtb]`. It uses gas-phase GFN2-xTB with the reference
charge and spin, at electronic temperature 300 K. Three backends are
available through `xtb_options`.

| Setting | Displaced electronic method | Default accuracy |
|---|---|---:|
| `{'backend': 'tblite'}` | In-process tblite on CPU | 1e−6 |
| `{'backend': 'native', 'device': 'cuda'}` | [Electrolites GFN](M6_GFN.md), `electrolites[gfn]`, CPU if device omitted | 1e−3 |
| `{'backend': 'xtb', 'executable': '/path/to/xtb'}` | [External xtb](M6_XTB.md) with its JSON dipole | 1e−4 |

The accuracy keyword has different meanings in these backends. The
tighter settings here limit noise after dividing dipole differences by
$h^2$. Check at two steps before interpreting a weak band. External
xtb prints eight-place dipoles in JSON. At very small $h$ even eight
places can be limiting. Other supported options are `temperature` (K),
`max_cycle`, `scratch` and `timeout`, subject to `xtb.run` restrictions.
All requested calculations must converge. No retry changes the backend
or the spin. The SCF reference and the xTB calculation can run on different
devices. Arrays and the final algebra reside on the host.

## Reference, order and units

The [ORCA 7 manual, sections 5.19.2.1 and 5.19.2.3](https://www.faccts.de/docs/orca/7.0/manual/contents/spectroscopyproperties/vibrations.html)
specifies two-mode cubic constants, GFN2-xTB for the higher derivatives
by default, and an optional change of electronic model. Our extension
uses the [existing GFN2-xTB implementations](M6_XTB.md) and the following
perturbative transition moments. See Barone, Biczysko and Bloino,
[PCCP **16**, 1759–1787 (2014), Eqs. (12) and (13)](https://pmc.ncbi.nlm.nih.gov/articles/PMC4604664/#FD16)
and the [full VPT2 formulas](M3_VPT2.md#intensities).

For dimensionless normal coordinates $q_i$, define
$d_{i,Aa}=\partial R_{Aa}/\partial q_i=L_{i,Aa}/\sqrt{M_A\omega_i}$,
where $L$ is a mass-weighted normal mode and $M_A$ is in electron masses.
Let $P_i$ and $P_{ij}$ denote the linear and quadratic dipole derivatives
and $\phi_{ijk}$ the third derivative of the energy. With
$\Omega=\omega_i+\omega_j$,

$$
T_{ij}=\frac{1}{\sqrt{1+\delta_{ij}}}
\left[
\frac12 P_{ij}+
\frac14\sum_{k:\,|\{i,j,k\}|\le 2}
\phi_{ijk} P_k
\left(\frac1{\Omega-\omega_k}-\frac1{\Omega+\omega_k}\right)
\right].
$$

For the overtone in Eq. (12) take $j=i$ throughout. The normalized
two-quantum state supplies the extra $1/\sqrt2$. Every $k$ can contribute
to $T_{ii}$, whereas only $k=i,j$ occur for $T_{ij}$ with $i\ne j$.
The tests construct a 125-state oscillator independently and include
first-order corrections to **both** bra and ket. This checks the factor,
the relative sign of the denominators and the omission of a cubic with
three distinct modes. Energies enter in hartree and dipoles in e bohr.
Integrated intensities use $2\pi\alpha^2 N_A a_0\Omega |T_{ij}|^2/3000$
in km/mol, with $a_0$ in metres.

The same small-denominator check as `an.nearir` applies. A coupled
resonance within 10 cm⁻¹ raises an error. Use [GVPT2](M3_VPT2.md) with
a full field for resonant mixing or anharmonic energies. A compact field
contains no quartics and no three-distinct-mode cubics. The two-mode
truncation depends on the chosen axes within degenerate multiplets.
The phase of a combination transition also depends on the signs of the
two modes. Intensities are independent of mode sign.

A converged vacuum SCF minimum uses the [VCD response](M3_VCD.md)
for the Cartesian Hessian and atomic polar tensor. `gradient_tol`
defaults to $10^{-5}$ Eh/bohr for the largest internal force component.
The masses passed through `mass` are in amu, defaulting to the most
abundant isotopes as in `an.force_field`. The explicit masses above
match the ORCA comparison, which uses 12.011 for carbon. To supply the
harmonic calculation yourself, use `nir.force_field(mol, harmonic=(H, P))`.
`H` has shape `(3N, 3N)` or `(N, N, 3, 3)` and `P` has the Cartesian
coordinate index first, shape `(3N, 3)` or `(N, 3, 3)`. Both must use
atomic units, the same geometry, atom order and frame. With external
harmonic tensors the caller is responsible for stationarity. Imaginary
and near-zero internal frequencies (≤1 cm⁻¹) are rejected.

## Numerical displacements

The lower-level surface need not be stationary at the reference geometry.
We keep its origin at that geometry throughout. A custom function
`evaluate(coords_bohr, need_gradient)` can supply
`(energy, dipole, gradient)` in Eh, e bohr, Eh/bohr. A gradient has
shape `(N, 3)`. Return `None` in that position if `need_gradient` is
false. This callback replaces GFN2-xTB and excludes `xtb_options`.

Write $E(s_i)=E(R_e+s d_i)$ and $g_i(s_j)=d_i\cdot\nabla E(R_e+s d_j)$.
For `stencil='gradient'` the compact matrix is

$$
\phi_{ijj}\simeq\frac{g_i(h_j)+g_i(-h_j)-2g_i(0)}{h^2}.
$$

In particular, dropping the centre gradient would introduce a term
proportional to $h^{-2}$. The independent `stencil='energy'` uses

$$
\phi_{ijj}\simeq
\frac{\displaystyle
 \sum_{s=\pm1}s [E(s h_i+h_j)+E(s h_i-h_j)-2E(s h_i)]
}{2h^3}.
$$

This also covers $i=j$ through single-axis points at $\pm2h$.
The diagonal dipole curvature uses $[\mu(h_i)+\mu(-h_i)-2\mu(0)]/h^2$.
The mixed derivative uses all four corners,

$$
P_{ij}\simeq
\frac{\sum_{s,t=\pm1}st\,\mu(s h_i+t h_j)}{4h^2}.
$$

Reversing either normal mode reverses the sign of a mixed derivative
even at finite $h$. All these derivatives have $O(h^2)$ error.
`extrapolate=True` combines the estimates at $h$ and $2h$ in the
ratio $4:-1$, divided by three. A polynomial test verifies the factor of
four on halving $h$ and cancellation of the leading truncation error.
The independent low-level linear dipole and curvature are retained as
`displaced_dipole1` and `displaced_curvature` for checks. The spectrum
uses `dipole1` and `omega` from the reference instead.

With $m$ modes, both storage and the number of displaced calculations
are quadratic. Only the axis and centre points need gradients.
The energy stencil reuses the $\pm2h$ axis points when extrapolating.

| Stencil | Single step | Two steps | Gradients at one / two steps |
|---|---:|---:|---:|
| Gradient | $1+2m^2$ | $1+4m^2$ | $1+2m$ / $1+4m$ |
| Energy | $1+2m^2+2m$ | $1+4m^2+2m$ | 0 / 0 |

The default step is 0.1. ORCA 7.0.0 uses 0.5 by default. The benchmark
below distinguishes the step, the dipole precision and the stencil.


## Evidence from ORCA 7.0.0

The [reference archive](../benchmarks/data/nearir_xtb_orca7.json)
contains 20 spectra for H₂O and H₂CO at the RHF/def2-SVP minima in
[the VPT2 data](../benchmarks/data/vpt2_orca7.json), plus 49 calculations
with deliberately modified harmonic inputs. The two molecules have all
atoms in the $yz$ plane. Reflection across $y=0$ exchanges the two
hydrogens. The mode labels in this section follow ORCA, starting at 6.

For each molecule we used `AnFreq NEARIR` in vacuum, `NORI ExtremeSCF`,
and the following variations.

- No `%freq` settings, explicit `XTBVPT2 True`, and `Delq 0.5` alone
  give identical printed band energies, intensities and signed moments.
- `Delq` values 0.25, 0.15, 0.1, 0.05 and 0.025 sample the step dependence.
- `XTBVPT2 False` at 0.5 and 0.1 keeps RHF at the displacements. The
  earlier [RHF comparisons](M3_VPT2.md#displaced-hessians-and-native-orca-700-results)
  are retained separately.

### Dipole precision

For $h=0.5$, $0.1$ and $0.025$, the [reproduction script](../benchmarks/nearir_xtb_orca.py)
uses the [documented external executable selection](https://www.faccts.de/docs/orca/7.0/manual/contents/modelchemistries/semiempirical.html)
to record the input coordinates and ordinary `properties.out` returned
by xtb 6.8.0, leaving the electronic calculations and returned values
unchanged. The observed arguments include `--grad` and `--acc 0.010000`.
The three Cartesian components on the `full:` line carry only three
decimal places. We ran the same executable separately with `--json`
at those 357 points including repeated centres, giving eight-place
dipoles. All three-place
values agree with the new values within their rounding interval.
The archive stores the unique displacement rows after checking repeats.

The coordinates identify a grid of $1+3m+2m^2$ points including repeated
centres, with $28$ or $91$ entries. We read the reference polar tensor
from the `.hess` file and project it along the **observed** displacement
directions. This fixes mode phases independently of band intensities.
A reconstruction uses the energy stencil above and the following
dipole derivatives. Define
$S(v)=\mu(R_e+hv)+\mu(R_e-hv)-2\mu(R_e)$. The diagnostic choices are

$$
P_{ii}^{\rm diag}=[16 S(d_i)-S(2d_i)]/(12 h^2),
\qquad
P_{ij}^{\rm diag}=[S(d_i+d_j)-S(d_i)-S(d_j)]/(2 h^2).
$$

With the [overtone screen](#overtone-screen), this reproduces every
Cartesian component of 54 moments at $h=0.5,0.1$ within
$5.43\times10^{-7}$ e bohr. The 27 additional moments at $h=0.025$
differ by up to $2.63\times10^{-6}$ e bohr. The mechanical term
divides differences of twelve-place energies by $h^3$. We have not
isolated the source of this small remaining difference. This
reconstruction uses numerical evidence from the printed outputs.
The internal implementation of ORCA could differ.

The mixed formula samples just the $i+j$ diagonal. Relative to the
four-corner formula, its leading difference is $h^2 P_{iijj}/4$.
This term is even under reversal of either axis. It can leak into a
symmetry-forbidden component. Rounding each dipole to $10^{-3}$
also quantizes the electrical contribution to a combination moment
in multiples of $10^{-3}/(4h^2)$ e bohr. At $h=0.1$ the quantum is
0.025 e bohr.

A direct example is H₂CO $10+11$ at 6307.76 cm⁻¹, $h=0.1$. Mode 10 is
even and 11 odd under the hydrogen exchange. $T_z$ should vanish.
The following comparison uses the **same** energies and reference polar
tensor in each replay. The displayed sign of $T_y$ uses ORCA's mode
phases.

| Dipole source and stencil | $T_y$ (e bohr) | $T_z$ (e bohr) |
|---|---:|---:|
| ORCA output | +0.004748 | +0.025000 |
| Three decimals, $i+j$ | +0.00474761 | +0.025000 |
| Eight decimals, $i+j$ | −0.00315839 | −7.50e−7 |
| Three decimals, four corners | +0.00474761 | −2.33e−13 |
| Eight decimals, four corners | −0.00315839 | −2.30e−13 |

Four corners enforce cancellation in the forbidden component on this
grid. More dipole digits are also important in the allowed component.
Small steps alone can make this discrepancy worse. The following
integrated intensities are in km/mol, comparing the unmodified program
to the gradient stencil with full-precision tblite 0.8.0 dipoles.
The same symmetry test applies to H₂O $6+8$ at 5995.09 cm⁻¹.

| $h$ | H₂O ORCA | H₂O Electrolites | H₂CO ORCA | H₂CO Electrolites |
|---:|---:|---:|---:|---:|
| .5 | 0.49 | 0.119753 | 0.90 | 0.985163 |
| .25 | 6.32 | 0.119640 | 2.71 | 1.012516 |
| .15 | 48.05 | 0.119619 | 52.75 | 1.018404 |
| .1 | 0.10 | 0.119613 | 66.15 | 1.020247 |
| .05 | 0.10 | 0.119609 | 2.30 | 1.021354 |
| .025 | 0.10 | 0.119608 | 2.30 | 1.021631 |

The largest step dependence occurs for overtones. At $h=0.025$ the
strongest ORCA lines are water $7+7$ and formaldehyde $10+10$.
Their printed intensities are consistent with the printed frequencies
and moments, allowing half a unit of rounding in each printed quantity.
The archive test checks this independently for all 270 lines.

| $h$ | H₂O ORCA | H₂O Electrolites | H₂CO ORCA | H₂CO Electrolites |
|---:|---:|---:|---:|---:|
| .5 | 2.96 | 1.201994 | 0.55 | 0.112830 |
| .25 | 8.80 | 1.198353 | 1.61 | 0.115388 |
| .15 | 60.00 | 1.197579 | 30.93 | 0.115937 |
| .1 | 280.41 | 1.197337 | 2.59 | 0.116109 |
| .05 | 4269.91 | 1.197192 | 0.45 | 0.116212 |
| .025 | 67465.65 | 1.197155 | 57013.73 | 0.116238 |

For these two overtones the five-point numerator
$16 S_z(d_i)-S_z(2d_i)$ at $h=0.025$ is 0.015 and 0.016 e bohr
using the three-place dipoles. Division by $24\sqrt{2}\,h^2$ gives
electrical contributions of 0.707107 and 0.754247 e bohr. Adding
the mechanical term gives 0.70859481 and 0.75212598, which round
to the observed 0.708595 and 0.752126. Substituting just the eight-place
dipoles changes the numerators to 0.00003167 and 0.00006782. The
corresponding total moments fall to 0.00298097 and 0.00107582 e bohr.
These two examples isolate the dipole precision without involving the
choice of mixed-derivative stencil.

These comparisons address numerical derivatives for the stated
RHF/GFN2-xTB approximation. They do not assess the accuracy of this
electronic model against experiment. The precision issue is specific
to the tested external xtb interface. A separate ORCA or xtb version
could use a different data path.

### Overtone screen

The two original `XTBVPT2 False` comparisons could be explained by
omitting $\omega_k>1.8\,\omega_i$ in an overtone. To distinguish a
frequency ratio from a signed gap, we supplied external Hessians through
`NEARIR PRINTTHERMOCHEM` with `%geom InHessName "probe.hess" end`.
The input starts with the original water Hessian. Only two eigenvalues
of its mass-weighted form change. Eigenvectors, geometry and polar
tensor stay fixed. Using the modified frequencies in the dimensionless
displacements avoids changing the physical definition of $q$.

The diagnostic tests the contribution of the symmetric stretch (mode 7)
to twice the bending mode (6). We vary $\Delta=2\omega_6-\omega_7$
at fixed $\omega_6$. Table entries are the printed $T_z$ for $6+6$,
in e bohr. Frequencies and gaps are in cm⁻¹.

| $\omega_6$ | $\Delta=-550$ | $\Delta=401$ | $\Delta=438.948$ | $\Delta=438.950$ | $\Delta=501$ |
|---:|---:|---:|---:|---:|---:|
| 1150 | −0.001817 | −0.001817 | −0.001817 | −0.014837 | −0.013419 |
| 1750 | +0.000849 | +0.000849 | +0.000849 | −0.004490 | −0.003877 |

The earlier ratio fit misclassifies 14 of 49 probes. All 49 agree with
keeping this partner for **signed** $\Delta$ above 0.002 Eh
(438.94926 cm⁻¹) and dropping it below. The negative gap distinguishes
this from an absolute-gap resonance test. The observed interval is only
0.002 cm⁻¹ wide, so it supports this threshold without identifying a
unique constant or the equality convention. The two tested modes do
not establish a general rule for all modes, low-frequency self terms
or combination bands. These modified Hessians are numerical probes and
do not represent physical spectra.

On the recorded xTB grids, including the omitted partner shifts a
reconstructed overtone by as much as 0.00307 e bohr in H₂O or 0.00571
in H₂CO. The full two-mode expression retains regular contributions on
either side of resonance. Electrolites uses that expression with its
existing pole guard. Only the comparison scripts contain the inferred
screen and the historical fit.

## Independent checks and reproduction

The [two-molecule benchmark](../benchmarks/nearir_xtb.py) checks the
normal-mode overlaps and aligns axis signs before comparing individual
components. At $h=0.1$ with extrapolation on both stencils, the maximum
difference between gradient and energy cubics is $9.15\times10^{-4}$
cm⁻¹ in water and $5.48\times10^{-4}$ cm⁻¹ in formaldehyde. The largest
moment differences are $5.74\times10^{-9}$ and $3.46\times10^{-9}$
e bohr. The two calculations share the same dipole stencil. Halving
the step on the gradient side keeps the moment differences below
$10^{-8}$ e bohr. The [tests](../tests/test_nearir_xtb.py) also
compare both stencils for an open-shell UHF reference (NH₂).

The following are maximum absolute differences at the default step,
without extrapolation. Each row compares the two indicated runs.
The last two rows use one NVIDIA A100-SXM4-80GB. The GPU test checks
that the RHF reference has device MO coefficients and that each of
the 19 water displacements including the centre uses a CUDA Hamiltonian.
For H₂CO the benchmark evaluates 73 points including 13 gradients.

| Comparison | H₂O $\Delta T$ (e bohr) | H₂CO $\Delta T$ (e bohr) | H₂O $\Delta I$ (km/mol) | H₂CO $\Delta I$ (km/mol) |
|---|---:|---:|---:|---:|
| Standalone xtb 6.8.0 vs tblite 0.8.0 | 4.93e−7 | 5.61e−7 | 3.02e−4 | 5.61e−4 |
| Native CPU vs tblite 0.8.0 | 6.49e−10 | 7.85e−9 | 3.98e−7 | 7.85e−6 |
| Native CUDA vs CPU with RHF on CPU | 4.77e−11 | 1.24e−12 | 3.61e−8 | 1.39e−9 |
| GPU4PySCF RHF and native CUDA vs both levels on CPU | 3.97e−11 | 1.86e−11 | 3.01e−8 | 7.47e−9 |

For the last row, maximum harmonic and cubic differences are below
$4.81\times10^{-7}$ and $3.15\times10^{-7}$ cm⁻¹, respectively. These
device comparisons check the two electronic calculations. The normal
mode projection and finite-difference assembly run on the CPU.

To check the archived observations and the earlier RHF-only comparison
without an ORCA installation, run

```sh
python -m benchmarks.nearir_xtb_orca
python -m benchmarks.vpt2 h2o h2co
```

For the mixed calculations install the optional backends above. The
native runs here used dxtb 0.4.0, tad-dftd4 0.8.0 and tad-mctc 0.7.0.
With tad-mctc 0.11.3 the older tad-dftd4 coordination-number interface
failed to initialize in our environment. Use GPU4PySCF, CuPy and a CUDA
build of PyTorch for the GPU checks. Omit `--gpu` for a CPU-only
benchmark and `--xtb` to skip the external executable.

```sh
export ELECTROLITES_XTB="$ORCA_PATH/otool_xtb"
python -m pytest -q -rs tests/test_nearir_xtb.py tests/test_vpt2.py
python -m benchmarks.nearir_xtb h2o h2co --gpu --xtb "$ELECTROLITES_XTB"
```

To regenerate the reference with ORCA 7.0.0 and its xtb 6.8.0
executable, choose a new scratch directory. The runner executes the
jobs serially. To reprocess an existing run, replace `--run`, `--orca`
and `--xtb` with `--extract "$SCRATCH/nearir-new"`.

```sh
python -m benchmarks.nearir_xtb_orca --run "$SCRATCH/nearir-new" \
  --orca "$ORCA_PATH/orca" --xtb "$ORCA_PATH/otool_xtb" \
  --write "$SCRATCH/nearir-new.json"
```
