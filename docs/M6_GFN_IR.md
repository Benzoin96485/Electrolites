# Native GFN infrared spectra

`GFN.ir_response()` computes analytic solute dipole derivatives at fixed
temperature, fixed spin electron numbers and fixed Cartesian field origin. It
works with GFN1, GFN2 and their spin-polarized variants on a converged,
stable electronic branch. The [electric](M6_GFN_ELECTRIC.md) and
[quadratic](M6_GFN_QFIELD.md) fields in the reference Hamiltonian stay
fixed when a nucleus moves. The medium follows the solute density.

```python
from pyscf import gto
from electrolites.gfn import GFN

mol = gto.M(atom="O 0 0 0; H .961 0 .015; H -.251 .927 -.06", verbose=0)
mf = GFN(mol, 2, conv_tol=1.e-12).run()
ir = mf.ir_response()
print(ir.dipole_derivative, ir.charge_error)
spectrum = mf.ir_spectrum()
print(spectrum["modes"]["frequency"], spectrum["modes"]["ir_intensity"])
isotope = mf.ir_spectrum(spectrum["hessian"], mass=[15.9949, 2.0141, 2.0141])
```

This example uses an illustrative geometry. For harmonic frequencies use
a stationary structure and a Hessian from the same model. Passing a real
Cartesian Hessian in Eh/bohr² as `(3N,3N)` or `(N,N,3,3)` skips the
displaced SCFs. The [harmonic projector](M3_VIBRATIONS.md) removes free
translations and rotations and accepts masses in amu. External fields
can invalidate that free-molecule assumption. The `modes` record gives
frequencies above `cutoff` in cm⁻¹, `ir_intensity` in km/mol and
`all_frequencies` with negative values for imaginary modes.

## Analytic mixed derivative

Let $V_i$ denote the Cartesian dipole integral of coordinate $i$ about a
fixed point $c$ at the unperturbed basis center. The three
[fixed-number field solves](M6_GFN_ELECTRIC.md) give $P_i$ for each
spin. With $U_i=V_i+K[P_i]$ the full screened Fock derivative, the
energy-weighted density derivative in the orthonormal reference MO
basis is

$$
 W_i=P_i\,\mathrm{diag}(\epsilon)+\mathrm{diag}(f)U_i .
$$

This retains occupation derivatives and diagonal Fock changes. The
returned `d_density` has shape `(3,2,nao,nao)`. The spin sum `d_weighted`
is in the centered gauge. To obtain the latter at lab origin $o$, add
$(c_i-o_i)P$ with $P$ the spin-summed AO density.

For an AO interaction energy $E(P,R)$, take the negative nuclear
derivative of the following scalar at fixed reference densities and
response coefficients, summing spin traces as appropriate.

$$
 L_i=\mathrm{Tr}(V_i P)-\sum_A Z_A^\mathrm{val}(R_{Ai}-c_i)
     +\mathrm{Tr}[(h+E_P)P_i]-\mathrm{Tr}(S W_i).
$$

The AO integral and geometry derivatives include ALPB or xTB-COSMO.
For a linear MOIST solvent the fixed-density nuclear gradient $g(P)$
is quadratic in $P$, so $Dg[P_i]=(g(P+P_i)-g(P-P_i))/2$ is exact even
for a nonsymmetric surface map. For SLIC the equilibrium interface
pullback along $P(t)=P+t^2P_i/2$ gives the same directional derivative
from its second derivative. GOSTSHYP uses the directional derivative
of the pressure moment ratio and surface area. The pV term is
density independent. The valence solves use the selected CPU or CUDA
device, and the surface pullbacks and returned arrays are on the host.

The output `dipole_derivative` has shape `(N,3,3)` in elementary charges,
with displacement preceding dipole component. `charge_error` measures
the maximum absolute deviation of its atomic sum from
$Q I + B \alpha^T$, where $B$ is the Hessian of the external quadratic
potential. Its diagonal carries twice the packed QField diagonal.
The result also includes `polarizability`, the response dimension,
minimum curvature and linear residuals. No geometry or field increment
enters this calculation.

## Numerical force constants

With no supplied Hessian, `gfn_ir.numerical_hessian` uses second- or
fourth-order central differences (`order=2` or `4`) of reconverged
analytic gradients. It returns the symmetric Hessian, the largest
absolute antisymmetric difference before averaging, and an independent
dipole derivative from the displaced solutions. Each point starts from
the reference density. A tight SCF tolerance is important because
gradient noise is divided by the step.

With `step=None` the routine starts at 0.002 bohr and halves the step
up to seven times when the sampled solvent or pressure surface changes
branch. `rejected_steps` records the first offending coordinate, scale
and reason at each discarded step. `stencil_evaluations` counts all
distinct displaced SCFs. An explicit step is in bohr and is used
unchanged. By default a detected change invalidates that stencil.
`strict_surface=False` permits a deliberate comparison to a fixed
external stencil and lists all detected changes in `surface_changes`.
Checks include the ALPB neighbor and exposed area masks, xTB-COSMO
surface masks and DROP branches. They cannot exclude a crossing between
sampled points or a switch to another electronic state.

## ORCA 7 controls

See [Numerical frequencies, section 4.7](https://www.faccts.de/docs/orca/7.0/manual/contents/structurereactivity/frequencies.html)
and [IR spectra, section 5.19.1](https://www.faccts.de/docs/orca/7.0/manual/contents/spectroscopyproperties/vibrations.html).
The native ORCA 7.0.0 archive covers 14 references, including gas-phase
and solvated water, thermal occupations, pressure, ammonium,
formate, OH doublets and FeCl₂. Seven `Freq` calculations switch to a
numerical Hessian with a 0.005 bohr increment. Six neutral cases use
translation invariance. The charged case computes all 30 displacements.
Each system also has two `NumFreq` jobs with all displacements, a fixed
dipole origin and central increments of 0.002 and 0.001 bohr. Two
independent runs of the 35 inputs gave identical archives.

Maximum absolute differences using the same archived Hessian and masses
on CPU and CUDA follow. The last column projects the native dipole
derivative again to isolate mode and unit-conversion differences.

| Increment (bohr) | Dipole derivative (e) | Frequency (cm⁻¹) | IR (km/mol) | Reprojection (km/mol) |
|---|---:|---:|---:|---:|
| 0.005 | 5.49e-6 | 2.09e-4 | 3.18e-3 | 1.67e-5 |
| 0.002 | 2.47e-6 | 2.09e-4 | 8.23e-4 | 3.60e-5 |
| 0.001 | 6.15e-7 | 2.09e-4 | 2.13e-4 | 3.60e-5 |

Richardson extrapolation of the two complete stencils gives a maximum
dipole derivative difference of 5.19e-7 e. The archive retains imaginary
modes, which are excluded from the positive-frequency intensity check.
For six water models an additional calculation rebuilds every Hessian
entry from the GFN gradients at 0.001 bohr. The largest CPU deviations
are 7.69e-8 Eh/bohr² in the Hessian and 1.91e-4 km/mol in intensity.
The GFN2 ALPB stencil crosses six area cutoffs. Its maximum gradient
asymmetry is 5.09e-5 Eh/bohr². The default selector instead finds a
regular stencil at 0.0000625 bohr on this geometry. GOSTSHYP and the
combined SLIC + pV + GOSTSHYP case each change two DROP branches at
0.001 bohr.

```sh
python -m benchmarks.gfn_ir_orca --folder "$TMPDIR/gfn-ir" --orca "$ORCA_PATH/orca" --workers 2 --write "$TMPDIR/gfn-ir.json"
python -m benchmarks.gfn_ir_orca --folder "$TMPDIR/gfn-ir"
python -m benchmarks.gfn_ir_orca --device cuda --case joint
pytest -q tests/test_gfn_ir*.py
```

The first command needs an empty output folder. The second validates
the existing native outputs. Without `--folder` the benchmark reads
the packaged data. See the [GFN parameters](M6_GFN_PARAMETERS.md)
for the separate spin and ALPB data needed for the full suite.
