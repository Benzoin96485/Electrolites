# Spin components of relaxed MP2 density responses (D04, I13)

The nuclear motion of a charge profile can be separated into its
Hartree–Fock, opposite-spin (OS) and same-spin (SS) contributions.
The same separation works for static electric response through the
third field derivative of the density and for spatial Raman and
hyper-Raman profiles.

Set `c_os` and `c_ss` on `mp2_density_motion.nuclear`, `.kernel`,
`.electric` or `mp2_spatial_raman.kernel`. They weight the two
correlation energies before differentiation. Both default to one.
The coefficients can be any finite real numbers. The examples below
use the weights in the independent ORCA inputs.

| Requested contribution | `c_os` | `c_ss` | `correlation_only` |
| --- | ---: | ---: | --- |
| Ordinary MP2 total | 1 | 1 | `False` |
| SCS-MP2 total | 1.2 | 1/3 | `False` |
| SOS-MP2 total | 1.3 | 0 | `False` |
| Opposite spin alone | 1 | 0 | `True` |
| Same spin alone | 0 | 1 | `True` |
| Hartree–Fock alone | 0 | 0 | `False` |

For the total dipole derivative the ions contribute once. They cancel
when subtracting the HF result. Keeping `correlation_only=False` for two
individual spin calculations would therefore count the full HF part
twice when adding the two.

```python
import numpy as np
from pyscf import gto, scf
from electrolites import mp2_density_motion as md, mp2_spatial_raman as spatial

mol = gto.M(atom='O 0 0 0; H .1 .8 .54; H -.2 -.72 .58',
            basis='sto-3g', verbose=0)
mf = scf.RHF(mol).density_fit('def2-universal-jkfit')
mf.run(conv_tol=1.e-13, conv_tol_grad=1.e-10)
v = np.zeros((mol.natm, 3))
v[1, 2] = 1.
opts = dict(frozen=1, auxbasis='def2-svp-ri')
z = [.25, .5, .75]

def transport(os, ss, corr=False):
    r = md.kernel(mf, z, v, c_os=os, c_ss=ss, correlation_only=corr,
                  bond=(0, 1), fractional=True, **opts)
    return r.derivative.charge[0]

hf = transport(0., 0.)
os = transport(1., 0., True)
ss = transport(0., 1., True)
np.testing.assert_allclose(transport(1.2, 1/3), hf+1.2*os+ss/3, atol=1.e-10)
sos = dict(c_os=1.3, c_ss=0., **opts)
e = md.electric(mf, [.4], order=3, **sos)
r = spatial.kernel(mf, [.4], v, order=2, polarization=(-.36, .48, .8), **sos)
print(e.alpha, e.beta, e.gamma, r.alpha_derivative, r.beta_derivative)
```

## Energy derivative

In the real RHF spatial orbital convention, write Vᵢⱼₐᵦ = (ia|jb)
and let t be the usual unscaled MP2 amplitudes. Then

```text
τᵢⱼₐᵦ = c_os tᵢⱼₐᵦ + c_ss (tᵢⱼₐᵦ − tᵢⱼᵦₐ)
E = E_HF + sum(τᵢⱼₐᵦ Vᵢⱼₐᵦ).
```

Each pair-density contraction uses a single weighted partner τ. Each
derivative of τ uses the same linear combination of derivatives of t.
This also weights the direct source terms in the adjoint equations.
The RHF orbital response, denominator and rotations of the frozen core
remain those of the unscaled reference. As a result the relaxed density
and every derivative are affine in the two weights. Their correlation
parts are linear. This is a derivative of an energy functional. It
does not assign a norm to a spin-scaled wavefunction.

Use a canonical closed-shell RHF with the same requirements as
[conventional MP2 density response](M3_MP2_DENSITY_MOTION.md).
[RI-MP2](M3_MP2_RI_MOTION.md) supports a separate correlation fit with
exact, RI-J or RI-JK Hartree–Fock. These small-system calculations
retain dense four-index tensors in memory. The [molecular Raman and hyper-Raman
interfaces](M3_MP2_RI_RAMAN.md) also accept both weights. [MP2 VCD](M3_MP2_RI_VCD.md)
uses unscaled amplitudes with either conventional or fitted integrals. The
[spatial Raman documentation](M3_MP2_SPATIAL_RAMAN.md) describes the
detector axis and polarization conventions.

## Independent checks

For frozen-core water/STO-3G, a step potential followed a plane at
43% of the O–H bond. A four-point derivative in each of displacement
and potential strength used sixteen energies from independently
converged SCF and PySCF MP2 or SCSDFRMP2 calculations per model.
The largest differences in the transported population were 1.29×10⁻⁸
for the total and 3.40×10⁻⁹ for correlation alone.

The four fitted models were also compared with the separate
[three-center polarizability solver](M3_MP2_POLARIZABILITY.md).
The largest discrepancies were 1.61×10⁻¹¹ for the nuclear derivative
of the relaxed AO density and 1.18×10⁻¹¹ for the projected dipole
derivative. Displacing both the field and the nuclei in the independent
solver gave maximum differences of 2.87×10⁻¹¹ for Raman and 6.88×10⁻⁸
for hyper-Raman along an oblique polarization. For HeH⁺ the SS
contribution vanishes at all orders tested. Other tests reconstruct
signed combinations directly from the two component profiles.

### Native ORCA 7.0.0 controls

The [archive](../benchmarks/data/mp2_scaled_motion_orca7.json) contains
263 separate calculations with explicit `%mp2 DoSCS true PS … PT …`
and relaxed densities. The MP2 fit for all RI cases is def2-SVP/C.

| Basis and system | SCF | MP2 model | Field and nuclear records | Mixed records |
| --- | --- | --- | ---: | ---: |
| Frozen-core water/cc-pVDZ | Exact | Conventional SCS | 19 | 42 |
| Frozen-core water/cc-pVDZ | RI-JK | RI-SCS | 19 | 42 |
| Frozen-core water/cc-pVDZ | Exact | RI, OS only | 19 | 42 |
| Frozen-core water/cc-pVDZ | Exact | RI, SS only | 19 | 42 |
| All-electron CO/def2-SVP | RI-J | RI-SOS | 19 | 0 |

For the 61 water records with exact SCF and fitted correlation, adding
the two spin runs and subtracting one HF term reproduces the
[ordinary RI-MP2 archive](../benchmarks/data/mp2_ri_motion_orca7.json)
within 4.05×10⁻¹² for the relaxed profiles. The maximum electron-trace
error was 2.57×10⁻¹⁰. Reintegrated dipoles agreed with the printed
values within 8.43×10⁻¹⁰ e bohr.

| Compared quantity | Maximum absolute difference |
| --- | ---: |
| Static population and plane density | 1.25×10⁻¹⁰ |
| Nuclear derivative | 6.98×10⁻⁹ |
| First field derivative | 5.68×10⁻⁹ |
| Second field derivative | 1.67×10⁻⁵ |
| Third field derivative | 9.59×10⁻⁴ |
| Mixed derivative for Raman | 4.56×10⁻⁷ |
| Mixed derivative for hyper-Raman | 4.46×10⁻⁴ |

The derivatives include populations, plane densities and the
projected dipole. The larger of two tested steps is used for each row,
with 0.001 bohr for nuclear displacement alone, 0.002 bohr for mixed
derivatives and 0.004 a.u. for the electric field. Halving the field
step raises the largest CO third-derivative discrepancy from 0.000958
to 0.0174. These finite differences are sensitive to numerical noise
in the individual densities. Repeating the comparisons with the HF
part subtracted before differencing reduces the largest third field
response discrepancy to 1.42×10⁻⁴ and the largest hyper-Raman
discrepancy to 1.52×10⁻⁴.

```sh
python -m benchmarks.mp2_scaled_motion --model canonical --check energy
python -m benchmarks.mp2_scaled_motion --model scs --check density
python -m benchmarks.mp2_scaled_motion --model ss --check mixed --correlation-only
python -m benchmarks.mp2_scaled_motion_orca
python -m benchmarks.mp2_scaled_motion_orca --gpu --correlation-only
python -m benchmarks.mp2_scaled_motion_orca --run "$ORCA_PATH/orca" \
    --folder "$SCRATCH/mp2-scaled" --workers 4 --save "$SCRATCH/scaled.json"
```
