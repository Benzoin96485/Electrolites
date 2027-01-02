# Natural circular dichroism at finite wavelength

Use the same amplitudes and orbital spaces for the velocity dipole and the full
interaction. The following example compares the two predictions for the O 1s
edge of chiral H₂O₂. It also resolves transitions between the five core states.

```python
import numpy as np
from pyscf import gto, scf
from electrolites import ecd, xas

mol = gto.M(atom="O 0 0 0; O 0 0 1.452; H .953 0 -.16; H -.37 .90 1.599",
            basis="def2-svp")
mf = scf.RHF(mol).run(conv_tol=1e-13)
s = xas.analyze(mf.TDA().set(nstates=5), (0, 1, -1, -1), transient='all',
                multipoles=True, semiclassical=True)
print(s['R_velocity_cgs'], s['R_semiclassical_cgs'])
t = s['transient']
for i, j, r in zip(t['initial'], t['final'], t['R_semiclassical_cgs']):
    print(i, j, r)
grid = np.linspace(min(s['energy_ev']) - 2, max(s['energy_ev']) + 2, 501)
delta_epsilon = ecd.spectrum(s, grid, sigma_ev=.2, gauge='semiclassical')
```

For a solved TD object, use `ops.analyze(td, semiclassical=True)` or
`ops.transient(td, semiclassical=True)`. The latter also takes the full
response [quadratic or unrelaxed density](M3_OPS.md). For projected
core spaces, transient lines require TDA. The returned lines are upward
transitions from individual initial states. No populations, bleaching or
stimulated emission are included. For pulse-dependent weights, select and
weight the relevant initial states before broadening.

## Normalization and direct tests

Take a right-handed transverse frame (u, w, n) and a plane wave with phase
exp(−i α ω n·r), using atomic units. Project the transition current on
(u ∓ i w)/√2, with the minus sign for left polarization. The two intensities
are averaged over directions and divided by ω. Their sum is
`f_semiclassical` and their difference is `df_semiclassical`.
The code uses the equivalent cross product of the real and imaginary
parts of the [transverse Fourier amplitude](M3_OPS.md#full-plane-waves-and-scope).
The effective rotatory strength is

$$R_{\rm sc}=\frac{3\,(f_L-f_R)}{4\alpha\omega}.$$

It approaches the velocity form in the long-wavelength limit for a real
transition density. `R_semiclassical` is in atomic units and
`R_semiclassical_cgs` in 10⁻⁴⁰ esu² cm². The same units apply to initial and
excited-state transitions. The frequency in every prefactor and phase is
the transition gap. `multipoles=False` still gives the full result and
skips the truncated expansion. A change in origin only multiplies both
amplitudes by a common phase. A reflection reverses the circular difference.

[Tests](../tests/test_ops_wave_ecd.py) check these symmetries, the bound
|f_L−f_R| ≤ f_L+f_R and both circular components against a
[real-space integral](../benchmarks/adc_ops.py). The independent integral
uses AO gradients on a level-4 molecular grid and 6 × 12 directions for
the initial line and an excited-state pair, at both spins with TDA and
full TDHF. For the latter pair the quadratic response supplies the density.
For correlated roots see [ADC spectra](M3_ADC_OPS.md).

## ORCA 7.0.0 comparisons

[Eight inputs and reference tables](../benchmarks/data/ops_wave_ecd_orca7.json)
use the geometry above and its doublet cation. Both include the occupied O 1s
pair. The core calculations restrict the donor space to just these orbitals.
Each spin and window has five TDA and five TDHF lines and ten TDA excited
pairs from `DoTrans All`. The comparison joins the printed root labels,
including when the table is energy sorted. Maximum absolute differences
for the CPU calculation at 110 directions follow.

| Lines | Count | Gap (eV) | Full absorption | Full rotatory strength (10⁻⁴⁰ cgs) |
|---|---:|---:|---:|---:|
| Unrestricted donor space, both spins | 20 | 1.32×10⁻⁶ | 5.66×10⁻⁷ | 9.02×10⁻⁴ |
| O 1s donors, both spins | 20 | 5.41×10⁻⁵ | 1.85×10⁻⁷ | 1.35×10⁻⁵ |
| Pairs in both windows | 40 | 1.32×10⁻⁶ | 3.43×10⁻⁷ | 1.79×10⁻³ |

The largest change from velocity to finite wavelength for the neutral O 1s
TDHF roots is 0.0040645 in the same rotatory strength units. The table checks
the finite-wavelength values themselves. The differences for some weak lines
are comparable to printing and solver errors.

The cation illustrates why a ground-state check matters. With PySCF 2.13
the default UHF guess led to an internally unstable solution at
−150.2273968291 Eh. Following the two signs of the unstable rotation gave
−150.2548287967 and −150.2550792516 Eh. The lower solution has
⟨S²⟩ = 0.803543 and reproduces the reference energy to 7×10⁻¹⁰ Eh.
Using the other minimum changed the comparison of the core TDHF gaps
by up to 0.128 eV. The [benchmark](../benchmarks/ops_wave_ecd.py) tries
both signs and rechecks internal stability. The production spectrum drivers
use the supplied reference unchanged.

## Scalar effective core potentials

The [thirteen scalar ECP inputs](M3_ECP_WAVE.md) give an additional test
of the polarization convention. For each calculation, changing
`ecp_path` changes only the operator for a fixed set of amplitudes.
Maximum absolute differences from the printed full semiclassical CD
tables are in 10⁻⁴⁰ cgs.

| Lines | Count | Canonical | Via center | Straight |
|---|---:|---:|---:|---:|
| All donors | 40 | 0.00537 | 1.305 | 1.210 |
| O 1s | 31 | 4.63×10⁻⁶ | 6.35×10⁻⁵ | 5.87×10⁻⁵ |
| O 1s excited pairs | 30 | 0.000235 | 0.772 | 0.782 |

These tables are consistent with the canonical momentum convention in
the tested ORCA runs. The largest pair differences arise in the localized
IOOH window. Nonlocal paths include the [ECP current](M3_ECP_CURRENT.md)
and give different transverse amplitudes. This observation does not select
a unique path. The [endpoint integral](../tests/test_ecp_wave.py) checks
the complex nonlocal amplitudes directly.

```sh
python -m benchmarks.ops_wave_ecd
python -m benchmarks.ops_wave_ecd --gpu
python -m benchmarks.ops_wave_ecd --orca /path/to/orca --root /fresh/dir --jobs 2
python -m benchmarks.ecp_current
python -m benchmarks.ecp_wave
pytest -q tests/test_ops_wave_ecd.py tests/test_ecp_current.py tests/test_ecp_wave.py
```
