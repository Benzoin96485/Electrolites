# Native GFN1/2 with GOSTSHYP

Use `gostshyp` in GPa to compress the electronic density during the native
GFN1/2 SCF. An independent `pv` adds [static cavity work](M6_GFN_PV.md).
Both terms use the same surface. A value of `0.` builds that surface at
zero pressure. Negative, nonfinite and nonnumeric pressures are rejected.

```python
from pyscf import gto
from electrolites.gfn import GFN
from electrolites import xtb

water = gto.M(atom='O 0 .1 .03; H .91 -.02 .14; H -.21 .93 -.09',
              basis='sto-3g', verbose=0)
mf = GFN(water, 2, gostshyp=2.).run()
print(mf.e_tot, mf.components['gostshyp'], mf.gradient())
print(mf.with_pressure.info['negative'])

r = xtb.run(water, 1, backend='native', gostshyp=2., pv=1., grad=True,
            pressure_options={'cavity': 'CFC-DROP'})
print(r.energy, r.gostshyp_energy, r.pv_energy, r.volume, r.gradient)
```

Use `spin_polarized=True` for spGFN1/2. The electronic pressure operator
acts equally on both spin blocks. `device='cuda'` puts the GFN model,
packed density contractions, electronic derivatives and SCF on the selected
device. Cavity construction, libcint integrals and the explicit nuclear
derivative use the CPU. Host and device copies of packed integrals are
cached separately when space permits. Size the calculation for the
differentiation graph as well as the integral cache.

The supported fixed-radius cavities are `'DROP'` (default SvdW-DROP),
`'CFC-DROP'` and `'ISWIG'`. The [pV options](M6_GFN_PV.md#scope-and-settings)
apply here as well. The default uses GAUSS radii, 170 Lebedev points per
atom and level-2 DROP pruning. Use a vacuum reference or combine with [MOIST](M6_GFN_MOIST.md).
This interface excludes ALPB, xTB COSMO, GFN0, external executables and
density-following cavities. It provides analytic first nuclear derivatives on a regular
projection and pruning branch. No total GFN Hessian is exposed.

## Electronic and nuclear derivatives

[ORCA 7 §2.15.3, Eqs. 2.124–126](https://www.faccts.de/docs/orca/7.0/manual/contents/essentials/pressuremodels.html)
and the [Scheurer et al. manuscript, pp. 9–12](https://escholarship.org/content/qt09h4z11s/qt09h4z11s.pdf#page=9)
describe the surface pressure amplitude. Let $G_i$ and $F_i$ be the Gaussian
and outward normal trace matrices, $g_i=D:G_i$ and $f_i=D:F_i$, where $D$
is the total AO density. For surface area $A_i$, area switch $s_i$, electronic
pressure $p$ in atomic units and $R(f)=S(|f|)/f$,

$$
 E_G = p\sum_i s_i A_i g_i R(f_i), \qquad
 V_G = p\sum_i s_i A_i \left[R(f_i)G_i + g_i R'(f_i)F_i\right].
$$

The implementation uses the [shared pressure conventions](M3_PRESSURE.md)
and [MOIST ba52c8c thresholds](https://github.com/lukaswittmann/moist/blob/ba52c8cbd820cf82d2725c67c7c4c866e6b6e961/src/moist/model/continuum/component/gostshyp.f90#L35-L39).
The smooth trace switch runs from $10^{-12}$ to $10^{-10}$ in atomic units.
Negative amplitudes are retained by default. `suppress_negative=True` inside
`pressure_options` removes them from the energy and its derivatives.
[Pausch, Zeller and Neudecker](https://pmc.ncbi.nlm.nih.gov/articles/PMC11780742/)
discuss the role of the cavity in negative amplitudes. Check
`mf.with_pressure.info` before interpreting a leaking surface.

The GFN valence AO contractions are placed at the input coordinates, with
the same origin as the surface. The PySCF input basis only serves to build
the molecule. Differentiation of the symmetric packed density produces the
full AO operator, including the normal-trace derivative. The second derivative
enters stability trials. The explicit nuclear derivative of both pressure
terms includes surface motion and AO derivatives at fixed density. The SCF
Lagrangian supplies the energy-weighted overlap term once. At stationarity
the derivative of the total free energy with respect to `gostshyp` is
$E_G/p$ in matching units. The separate parameter `pv` couples to the
geometric volume.

## Occupations and the OH controls

The native ORCA 7.0.0 pressure runs use the regular ORCA SCF. For spGFN2
OH at 300 K and 2 GPa, all four pressure setups in this archive failed to
converge within the requested 300 cycles. Changing to KDIIS, rotating the
initial beta pair by 45 degrees, or allowing 1500 cycles on the default
surface also failed. These seven records contain the echoed input,
temperature and termination message only. Heating the electrons to 600
or 1500 K gives a converged, approximately half-occupied beta pair for
all four setups. These are separate electronic temperatures.

At 300 K, `resolve_degeneracy=False` exposes the almost symmetric
stationary point in this implementation. Its lowest dimensionless
[finite-temperature curvature](M6_GFN_STABILITY.md) is about −0.588.
With the default occupation search, a discrete surface can remove an
exact degeneracy, so the trial window for spin-polarized GOSTSHYP is
$\max(10^{-7}\,E_h, 0.001\,k_B T)$. A favorable transfer triggers a
fixed-number minimum search along both signs of a negative mode.
An explicit `dm0` retains the usual SCF restart semantics.

For small partially occupied spin calculations the SCF can use a Newton
correction near convergence. If $T$ maps stability coordinates to the AO
density and $K$ is the electronic interaction Hessian, the correction is

$$
 -T (I+T^\mathsf{T}KT)^{-1} T^\mathsf{T}
       (F[D]-F_{\rm in}).
$$

The solver tries this only in cycles 4–10 with residual below $10^{-4}$,
occupations between 0.01 and 0.99, and at most 40 active coordinates.
It requires minimum curvature above $10^{-8}$ and a largest AO change
under 0.1. The ordinary SCF residual still determines convergence.

For the OH geometry in the archive, CPU and A100 both give beta
occupations near 0.944 and 0.056, about 282.7 microhartree of relaxation,
and positive lowest curvature on all three cavities. These 300 K
solutions are predictions of this implementation. Independent four-point
energy stencils for H displacement along z, with a step of 0.0001 bohr,
reproduce the analytic gradient to within $2\times10^{-11}$ hartree/bohr.
A stability check identifies local minima only.

## Reproduction

Two fresh ORCA 7.0.0 runs gave identical [records](../benchmarks/data/gfn_gostshyp_orca7.json).
The 92 converged calculations cover water, formaldehyde, ammonium,
formate, the water dimer, and OH. They include four-point nuclear and
pressure scans and joint GOSTSHYP plus pV work. The 52 central cases
retain 23,081 GOSTSHYP points including 2,928 switched-off Gaussians.
Point contributions are checked against native surface ownership.
Small-radius and signed-trace tests separately exercise suppression and
the regularization window. The native central cases have no negative
amplitudes.

| Quantity | Largest absolute deviation, CPU and A100 |
| --- | ---: |
| Total energy, hartree | 5.27e-9 |
| Full Cartesian derivative, hartree/bohr | 2.25e-9 |
| GOSTSHYP contribution, hartree | 1.42e-10 |
| Explicit pressure gradient, hartree/bohr | 5.04e-10 |
| GOSTSHYP energy per point, hartree | 9.41e-13 |

All errors include unit-conversion differences. The independent native
four-point scans reproduce the water H-x derivative within 8e-10
hartree/bohr and the pressure slope within 7e-12 hartree/GPa. Use
the [native GFN dependencies](M6_GFN.md) and optional spin data
(`ELECTROLITES_TBLITE_DATA` or `python -m electrolites.gfn_data --download`).

```bash
python -m pytest -q tests/test_gfn_gostshyp*.py
python -m benchmarks.gfn_gostshyp_orca
python -m benchmarks.gfn_gostshyp_orca --device cuda
python -m benchmarks.gfn_gostshyp_orca --case 2/water/mix --case oh/svdw/t600
python -m benchmarks.gfn_gostshyp_orca --folder "$TMPDIR/gfn-gost" \
  --orca "$ORCA_PATH/orca" --workers 2 --write "$TMPDIR/gfn-gost.json"
```

Start with a fresh scratch folder when supplying `--orca`. Omit `--orca`
to reparse saved outputs. Failed SCFs must have the expected nonconvergence
message and cycle limit. A missing executable, timeout or other termination
is an error.
