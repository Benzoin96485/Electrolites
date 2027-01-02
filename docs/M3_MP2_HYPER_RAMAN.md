# Static MP2 hyper-Raman spectra and second hyperpolarizability

For `auxbasis`, `c_os` and `c_ss` see the [RI-MP2 and spin-scaled
tensor and mode calculations](M3_MP2_RI_RAMAN.md).
For [scalar ECPs](M3_MP2_ECP_RAMAN.md) the static field couples to the
explicit electrons and effective ionic charges.

`electrolites.mp2_hyper_raman` differentiates the conventional RHF-MP2
energy four times. The field response includes the occupied and virtual
orbitals, changes of the frozen-core projector, MP2 amplitudes, orbital
multipliers and the moving AO basis. No finite fields, nuclear displacements
or fits to measured spectra enter the electronic calculation.

```python
from benchmarks.mp2_vcd import reference
from electrolites import mp2_hyper_raman as hr

mf = reference(basis='cc-pvdz')       # or use mf.to_gpu()
a = hr.kernel(mf, frozen=2, laser_nm=1064., temperature=350.)
print(a['gamma_average'], a['response_residual'])
for w, vv, hv in zip(a['frequency'], a['stokes_vv'], a['stokes_hv']):
    print(w, vv, hv)
```

* `electric(mf)` gives `dipole`, `alpha`, `beta` and `gamma`, the
  negative energy derivatives of orders 1–4 in atomic units without
  factorials. `gamma_average` is the double trace divided by five.
  Check `canonical_residual`, `response_residual` and the three
  `*_asymmetry` values before relying on a small component.
* `tensors(mf)` also gives `derivative`, the Cartesian nuclear derivative
  of beta in (atom, xyz, field, field, field) order, in atomic units.
* `kernel` uses the analytic MP2 Hessian unless supplied one in Eh/bohr².
  `modes(mol, hessian, derivative, mass=...)` reuses both tensors for
  isotopic substitutions. Masses are in amu. `frequency` is in cm⁻¹.
  `frequency_scale` defaults to 1 and changes only frequencies and their
  use in Stokes weights. `tensor` gives each normal derivative in atomic
  beta units per bohr per square root of amu. Returned arrays are on the host.

This in-core implementation needs several four-index arrays at once.
A complete, canonical closed-shell molecular RHF reference with an
occupied–virtual gap is required. The core cutoff cannot split a
degenerate shell. AO integrals including their nuclear derivatives
come from libcint. The GPU route transforms them and performs the
electronic response on the device. The memory check uses `mf.max_memory`
in MB and available device memory.

## Third field derivatives of the relaxed densities

For a field direction `u` let `A_j` denote the jth derivative of an
operator before rotation. Write `L_j A = [A, K_j]` for the action of
the jth derivative of the orbital logarithm, extended to all four slots
of a two-electron integral. Differentiating the exponential three times
gives

```text
 A_3 + L_3 A
     + 3 L_2 (A_1 + L_1 A / 2)
     + 3 L_1 (A_2 + L_2 A / 2 + L_1 (A_1 + L_1 A / 3)).
```

The two orderings of `L_1` and `L_2` are both needed. The third-order
orbital and pair equations reuse the linear systems in the [static Raman
calculation](M3_MP2_RAMAN.md). In the pair and adjoint equations the two
mixed products of orders (1,2) and (2,1) each have multiplicity three.
Transport both relaxed densities back with the opposite rotation.
The derivative of the force also contains three times the explicit
field-integral derivative contracted with the second density response.

Ten unit directions determine a homogeneous cubic in three variables.
We invert the contractions including multinomial factors, measure
permutation errors with the independent dipole slot, then symmetrize.
Conditioning and field convergence enter the finite-difference checks
below only.

## Scattering convention

For a fully symmetric normal derivative `B` set `N = Σ B_ijk²` and
`T = Σ_k (Σ_i B_iik)²`. For a randomly oriented sample at 90° with
linear incident polarization, the spherical sixth moment gives
`vv = (6 N + 9 T) / 105`. Subtracting this parallel projection from
the total projection and dividing equally between the transverse axes
gives `hv = (4 N − T) / 105`. `activity` is their sum. `depolarization` is
`hv/vv`, reported as zero for a dark mode. Sum intensities within a
degenerate band **before** taking the ratio.

With an incident wavelength `laser_nm` the scattered Stokes wavenumber
is `2 ν₀ − ν`. Both channels use the factor
`(1 − ν/(2 ν₀))⁴ / (ν (1 − exp(−hcν/kT)))` for `0 < ν < 2 ν₀`.
All other modes have zero Stokes weight. The weights are relative, with
a common laser-dependent prefactor removed. The wavelength enters only
this kinematic factor. Dispersion of beta, resonances, anharmonic
overtones, solvent effects and absolute cross sections are outside the
model.

## Acetonitrile and deuterated acetonitrile

[Quinet, Champagne and Rodriguez, JCP 124, 244312 (2006)](https://doi.org/10.1063/1.2208350)
give hyper-Raman weights in Eqs. (2)–(7), frequencies in Table I and
spectra in Tables III and V. We compare with their **static MP2**
columns, distinct from the dynamic TDHF calculations. One Cartesian
Hessian and one nuclear derivative suffice for both molecules. The
C₃ᵥ minima use aug-cc-pVDZ. Each of the three optimizations below
has a maximum unconstrained gradient below 2 × 10⁻⁹ Eh/bohr. The
isotopic masses, geometries, mode assignments and twofold sums are in
[the benchmark](../benchmarks/mp2_hyper_raman_nitrile.py).

For Cartesian d functions, three frozen 1s orbitals, 1064 nm and 350 K
the largest discrepancies over the 16 bands are

| Frequency factor | Difference in cm⁻¹ | Same rounded frequency | VV area in percentage points | HV/VV |
|---|---:|---:|---:|---:|
| 0.94, stated in the methods | 32.244 | 0/16 | 0.0812 | 0.00455 |
| 0.95, consistency check | 0.434 | 16/16 | 0.0715 | 0.00455 |

The intersection of the 16 rounding intervals
`[(printed−0.5)/unscaled, (printed+0.5)/unscaled]` is approximately
[0.949963, 0.950030]. This observation depends on the basis convention
and the frozen space. It does not establish what settings were used in
the original calculation. The benchmark also exposes spherical d
functions with and without core correlation. No factor is inferred by
the library. Agreement with a static theory column does not ensure
agreement with experiment. At 0.94 the CH₃CN C≡N stretch and lowest
E bend receive 25.34% and 35.12% of the VV weight. The measurements in
Table III give 24 ± 2% and 65 ± 4% respectively.

The 102-AO example also tests a sensitive basis transformation. On one
A100 run the largest CPU/device core-integral difference grew from
4.37 × 10⁻¹² in the AO basis to 1.65 × 10⁻⁸ in the MO basis. Keeping
the RHF orbitals and GPU response fixed and supplying the CPU core
matrix reduced the canonical residual from 1.64 × 10⁻⁸ to 1.13 × 10⁻¹⁰
and the translation residual from 6.37 × 10⁻⁷ to 4.97 × 10⁻⁹.
Both calculations gave an isotropic gamma of 3132.747904 au. Against
an independent all-CPU run, using the same core matrix reduced the
maximum error in the beta derivative from 6.97 × 10⁻⁷ to 3.57 × 10⁻⁹ au
and in the unscaled frequencies from 0.000143 to 0.000000765 cm⁻¹.

## Independent checks

The PySCF control uses displaced SCF and MP2 calculations at a general
field orientation. At step 0.003 au, over water, frozen-core water,
formaldehyde and hydrogen peroxide, third differences of MP2 gradients
agree within 1.74 × 10⁻⁵ au. Differentiating the analytic beta at
displaced fields or geometries gives errors below 4.79 × 10⁻⁸ and
1.83 × 10⁻⁸ au. The permutation defect is at most 5.45 × 10⁻¹².
Tests also perform angular integration, inversion, origin translation
and rotation checks.

The [ORCA 7.0.0 archive](../benchmarks/data/mp2_hyper_raman_orca7.json)
contains 672 independent conventional MP2 single points. For each of
the four cases, ten field directions use eight points at ±1,…,±4
times 0.003 au at two SCF settings. One oblique direction per case
has an additional 0.0045 au check. Relaxed MP2 properties are read at
full printed precision. The table gives maximum absolute differences
in atomic units compared to the analytic contractions.

| Quantity | Standard run | Tighter SCF | Wider step, oblique only |
|---|---:|---:|---:|
| Last orbital gradient | 8.37e−9 | 1.03e−10 | 6.86e−11 |
| ∂β/∂R from gradients | 0.14073 | 0.00216 | 0.000192 |
| γ from dipoles | 0.3602 | 0.00834 | 0.00120 |
| γ from energies | 0.9843 | 0.04727 | 0.00435 |
| γ from polarizabilities, all-electron only | 0.00324 | 0.0000151 | 0.0000252 |

The last digits of the standard energies and gradients matter after
division by the fourth and third powers of the field step. For example,
the formaldehyde oblique gradient discrepancy falls from 0.14072 to
0.000449 at the same step and to 0.000112 at the larger step.
These checks establish sensitivity to SCF convergence and cancellation.
There is no native analytic fourth derivative in this comparison.

## Reproduce

```sh
python -m benchmarks.mp2_hyper_raman --step .003 .004
python -m benchmarks.mp2_hyper_raman_orca
python -m benchmarks.mp2_hyper_raman_orca --gpu
python -m benchmarks.mp2_hyper_raman_nitrile --gpu --memory 32000
python -m benchmarks.mp2_hyper_raman_nitrile --gpu --same-core --memory 32000
python -m benchmarks.mp2_hyper_raman_nitrile --gpu --spherical --memory 32000
python -m benchmarks.mp2_hyper_raman_nitrile --gpu --spherical --all-electron --memory 32000
pytest -q tests/test_mp2_hyper_raman*.py
```

Use `--optimize` to relax the four independent coordinates again.
To regenerate the external checks, use `--write DIRECTORY` in
`mp2_hyper_raman_orca`, run ORCA 7.0.0 on each `calc.inp`, save stdout
as `calc.out` and the integer exit code as `status`, then use
`--read DIRECTORY --save FILE`. The reader verifies the input, version,
termination, density label and tensor dimensions before comparison.
