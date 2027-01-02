# Finite-field magnetic circular dichroism with EE-ADC(2)

[`mcd.from_adc`](../electrolites/mcd.py) mixes the ground state and
two matched RHF singlet and triplet windows. Apply a field to the
spin-orbit levels once for each beam direction. The result includes
splitting, intensity changes and changes to thermal populations within
this finite space. Reuse the same model for different fields,
temperatures, polarization operators and spectral grids.

```python
import numpy as np
from pyscf import gto, scf
from electrolites import adc_ee, mcd

mol = gto.M(atom="O 0 0 0; H 0 .75 .49; H 0 -.8 .52",
            basis="sto3g", verbose=0)
mf = scf.RHF(mol).run(conv_tol=1.e-13, conv_tol_grad=2.e-10)
s = adc_ee.solve(mf, 5)
t = adc_ee.solve(mf, 3, triplet=True)
model = mcd.from_adc(s, t)
print(model.metadata["method"], model.energies)
for b in (-5., 0., 5.):
    lines = mcd.analyze(model, b, temperature=300., semiclassical=True)
    grid = np.linspace(5., 30., 2001)
    for gauge in ("length", "velocity", "semiclassical"):
        curve = mcd.spectrum(lines, grid, fwhm_ev=.25, gauge=gauge)
        print(b, gauge, max(abs(curve["delta_epsilon"])))
print(model.magnetic_response(300., [0., 0., 5.]).moment_mu_b)

core = dict(core_orbitals=(0,))
s = adc_ee.solve(mf, 2, **core)
t = adc_ee.solve(mf, 2, triplet=True, **core)
edge = mcd.from_adc(s, t, method="1e")
r = mcd.analyze(edge, 7., direction=[1., 2., -3.])
print(r["energy_ev"], r["df_length"])
```

- Use [`adc_ee.solve`](M3_ADC_EE.md) on the same host RHF reference,
  with matching frozen orbitals, correlation fit and backend. The
  [CVS option](M3_ADC_CVS_SOC.md) also requires identical core indices,
  `correlate_core` and `include_double_core`. Only the selected core
  states and the common ground state are present in this model.
- The default verifies the ranks and completeness of the input
  multiplets. `verify_count=False` disables the extra count check.
  Check convergence by expanding each spin window separately. Assign
  the state identity before comparing individual lines.
- [`adc_soc`](M3_ADC_SOC.md) supplies ordered ISR density matrices
  and molecular SOMF. The default uses exact two-electron integrals
  and the SCF density. `method="1e"` keeps only the nuclear term.
  Alternatively set `integrals=z` to real antisymmetric AO matrices
  of shape `(3, nao, nao)` defining $i\mathbf z\cdot\mathbf s$ in
  hartree. Zero matrices turn off spin-orbit coupling. The spin and
  orbital Zeeman terms remain active.
- For CUDA set `gpu=True` in both solves. `somf_device="gpu"` also
  requests the exact two-electron SOMF integrals on the device.
  ADC pair densities and their MO and AO contractions use the
  solve backend. Small state matrices, their diagonalization,
  PySCF Fourier integrals and spectral broadening use the CPU.
  Plane-wave batches account for both AO and ordered state pairs.
  The full set of reduced densities still scales quadratically in
  the number of spatial roots.
- `origin` defaults to the center of nuclear charge. It also accepts
  `"mass"` or a point in bohr. Keep it fixed across a comparison.
  A finite basis and state truncation permit origin dependence. The
  orbitals and effective one-body operators stay fixed as the field
  changes. This excludes field relaxation, quadratic diamagnetic
  shifts and London orbitals.

## Magnetic and optical signs

The [ORCA 7 manual, Section 5.32](https://www.faccts.de/docs/orca/7.0/manual/contents/spectroscopyproperties/mcd.html)
describes the molecular field, temperature and transition operators for
TD and multireference calculations. [`mcd`](M3_MCD.md) supplies these
observables for ADC using the ISR matrix elements. The ORCA TD amplitude
normalization options do not apply here. The ADC extension is checked
below against independent operators, a spin-coupling model and
a published zero-field response.

With the electron charge negative, the magnetic moment in units of the
Bohr magneton is $-(\mathbf L+g_e\mathbf S)$. In hartree, for signed
field $B$ in tesla along unit beam direction $\mathbf n$,

$$
H_B=H_0+\frac{\mu_B}{E_h} B\,\mathbf n\cdot(\mathbf L+g_e\mathbf S).
$$

$H_0$ includes spin-orbit mixing. The orbital operator is
$\mathbf L=-i(\mathbf r-\mathbf O)\times\nabla$. Spin acts within
each triplet in $M=+1,0,-1$ order. The electric dipole $-\mathbf r$,
momentum $-i\nabla$, orbital angular momentum and plane-wave operator
connect equal $S,M$ in the unmixed basis. For a field-dependent
initial and final column $a,b$ we contract the singlet weights
$a_i^*b_j$ and triplet weights $\sum_M a_{iM}^*b_{jM}$ into their
respective ordered densities. A common ground density cancels between
distinct orthogonal states. In particular the two field rotations
must precede squaring the transition amplitude.

For a right-handed transverse frame $(x,y,\mathbf n)$, use
$v=\langle i|\mathbf O|j\rangle$. Left and right strengths are
$|v_x\mp i v_y|^2/2$ times the population and energy factor. Thus
`df_*` is the **left-minus-right oscillator strength**, proportional
to $2\,\mathrm{Im}(v_x^*v_y)$. The energy factor is the gap in
hartree for length, or its reciprocal for velocity and transverse
plane waves. For `semiclassical=True`, `mcd.spectrum` subtracts
the zero-field CD at the same photon energy after broadening.
This removes natural CD including in chiral geometries. The two
helicities include orbital electric currents only. The spin Zeeman
operator enters the state mixing.

All line comparisons below use dimensionless strengths. `absorption`
and `mcd` are their Gaussian densities per eV. `epsilon` and
`delta_epsilon` are molar absorptivities in L mol⁻¹ cm⁻¹ using
$f=4.33\times10^{-9}\int\epsilon\,d\tilde\nu$ with inverse
centimeters. No experimental cross section or peak scale factor
enters the test.

## Independent controls

[Benchmarks](../benchmarks/adc_mcd_field.py) accept `--gpu`.
The optional archive and environment follow the
[Gator instructions](M3_ADC_TWO_PHOTON.md#independent-checks).

```sh
python -m benchmarks.adc_mcd_field
python -m benchmarks.adc_mcd_field --archive h2o_sto3g_adc2.zarr
python -m benchmarks.adc_mcd_field --augmented 3 6 9
python -m pytest -q tests/test_adc_mcd_field.py tests/test_adc_mcd_field_gpu.py
```

**Spin-orbital determinants.** The field and the independently integrated
four-center SOMF operator are added together before diagonalization.
The spin contribution comes from Pauli matrices acting on every
spin-density block. A tilted −37 T field resolves the levels. The high
temperature $k_BT=(E_1-E_0)/2$ exercises populations of excited
multiplets as a numerical stress test. Conventional and fitted
water, frozen occupied and virtual orbitals, the O K edge, a
noncontiguous correlated two-hole selection and chiral H₄ give
278 transitions per backend. Field energies agree within
$1.5\times10^{-13}$ hartree. Circular sums and differences in both
dipole gauges agree within $3.7\times10^{-10}$. The largest error
occurs for levels only $3.44\times10^{-9}$ hartree apart in the
two-core control. Independent integration of
$\exp(-i\mathbf k\cdot\mathbf r)\mathbf p$ on a real-space grid
reproduces the H₄ plane-wave strengths within $2.5\times10^{-11}$.
The tests also rotate a degenerate singlet or triplet pair and
reverse one root phase before comparing all three spectra.

**Atomic Zeeman control.** Restrict [argon/6-31G](M3_ADC_CVS_SOC.md)
to $2p^5s^1$. In an orbital, hole-spin and electron-spin product
basis use the independently computed triplet energy $E_t$, exchange
$K$ and hole spin-orbit constant $\zeta=1.34735964$ eV. The angular
Hamiltonian is $E_t I+2K P_{S=0}-\zeta\mathbf L\cdot\mathbf s_h$
plus the Zeeman term for both spins and the hole. Circular light
couples the ground state to the spin singlet with $m_l=+1$ or $-1$.
The two beam directions and fields −7, 7 and 700 T give 72 lines.
The maximum absolute difference in energies (hartree) or strengths
is below $3.3\times10^{-14}$ on CPU and A100. The largest field
checks quantization and mixing in this restricted Hamiltonian.

**Spin-free slope.** For isolated singlets use all 65 water/STO-3G
states from the [author archive and B-term evaluator](https://github.com/gator-program/respondo/blob/9abc63460f5de219ccf03efe05a8c42d28027953/respondo/sos.py#L101-L137)
and the Cartesian origin. Switch off SOC. The orbital
[Faraday term](M3_ADC_MCD_B.md) gives
$\partial_B\Delta f=-2E_f\mathcal B_f/(3B_0)$ with
$B_0=E_h/(2\mu_B)$. Central differences at 0.01 and 0.005 T with
Richardson extrapolation reproduce all 65 signed slopes within
$7.5\times10^{-13}$ T⁻¹ on CPU and A100. They also agree at the
first five levels with a complete projected response that needs
only those five final roots. Keeping only five singlets **in the
field Hamiltonian** reduces the fifth slope from
$3.840687\times10^{-6}$ to $1.981292\times10^{-6}$ T⁻¹.

## Unshifted water absorption and field dependence

Use the [MP2 geometry](M3_ADC_TWO_PHOTON.md#augmented-basis-and-limits-of-the-literature-comparison),
aug-cc-pVDZ, all electrons, exact SCF SOMF, the charge center and
a 26-direction powder average at 300 K. The lowest spin-free
singlet is 6.903419 eV. Spin-orbit mixing gives a much weaker
lower level near 6.56217 eV. At both 0 and 5 T the absorption
maximum on a 0.001 eV grid with 0.2 eV Gaussian FWHM is 6.903 eV.
The gas-phase absorption band center of 7.447 eV from
[Mota et al.](https://doi.org/10.1016/j.cplett.2005.09.073) is
0.544 eV higher. This comparison uses unshifted absorption positions
only. The measured absorption does not establish an MCD sign.

| Roots per spin | Length $f$ at 0 T | Length $\Delta f$ at 5 T |
|---:|---:|---:|
| 3 | 0.053660728 | −0.00000828510 |
| 6 | 0.053660657 | −0.00000838514 |
| 9 | 0.053660640 | −0.00000778190 |

The values sum lines between 6.7 and 7.2 eV. The position and
absorption are already stable here while the magnetic difference
continues to change. Larger windows are needed for a quantitative
MCD prediction.
