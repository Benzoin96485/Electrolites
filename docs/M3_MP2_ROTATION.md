# Spin-rotation and rotational g tensors of MP2 and RI-MP2

[`mp2_rotation`](../electrolites/mp2_rotation.py) differentiates the
closed-shell energy with respect to a uniform magnetic field and
a nuclear moment. It uses the [same stationary response](M3_MP2_LONDON_MAGNETIZABILITY.md)
for conventional, RI, SCS and SOS energies. The [rigid rotor
conventions](M3_MAGNETIZABILITY.md) are shared with HF and KS.

```python
from benchmarks.mp2_ri_vcd import ri, system
from electrolites import mp2_rotation as rot

mf = ri.solve(system('peroxide'), method='jk')
opts = dict(auxbasis='def2-svp-ri', frozen=2, gauge='london',
            mass=[1.007825, 2.014102, 15.994915, 15.994915])
s = rot.spin_rotation(mf, atoms=[0, 1], g_factors={1: 0.8574382338}, **opts)
g = rot.rotational_g(mf, **opts)
print(s['total'], s['shielding'], g['total'])
```

Masses in amu determine the center of mass, inertia, and rotational
constants in MHz. Nuclear g factors set the spin coupling independently.
Use zero-based indices or symbols for `g_factors`. An isotopic substitution
may require both inputs. A linear molecule has an infinite rotational
constant along the molecular axis. That axis is excluded from the inverse
inertia. The calculation requires a real canonical closed-shell RHF
reference in vacuum. Choose conventional integrals or use a separate
MP2 fit with exact, RI-J or RI-JK SCF. The dense CPU and GPU responses
support frozen occupied orbitals and fixed `c_os` and `c_ss` energy weights.
For spin-rotation, `magnetization` can select
[finite Gaussian probes](M3_MP2_GAUSSIAN_MOMENTS.md#orbital-shielding-and-spin-rotation)
for the electronic contribution.

## Units and tensor order

- `spin_rotation` returns `total` in kHz for $H=\sum_K I_K C_K J$.
  Its indices are atom, nuclear spin and rotational angular momentum.
  `shielding` in ppm has the nuclear moment first and applied field
  second. `shielding_dia` is the diamagnetic term with its origin at
  the observed nucleus. `shielding_scf` and `shielding_corr` sum to
  the full shielding. The [separate RI-MP2 shielding interface](M3_MP2_MAGNETIC.md)
  uses field-first order.
- `rotational_g` returns the dimensionless `total` for
  $H=-\mu_N B\,g\,J$ in field, rotation order. `magnetizability`
  and `paramagnetic` are in atomic units about the center of mass.
- Both return `nuclear` and `electronic` parts, with the latter split
  into `electronic_scf` and `electronic_corr`. Only the latter changes
  with the correlation fit or weights.

Both functions default to London orbitals. With `gauge='common'`
the field uses the observed nucleus as origin for each spin-rotation
calculation and the center of mass for the rotational g tensor.

## Electronic response

Write $U_B$ and $U_m$ for imaginary orbital derivatives divided by $i$.
Only the uniform field can change the overlap, with
$U_B^T-U_B=S_B$. The nuclear magnetic moment has $U_m^T=U_m$.
With $D$ the relaxed density and $W_B$ the first field derivative
of the orbital multiplier at fixed density multipliers, the mixed
electronic curvature in field-first order is

$$
\langle D,h_{Bm}\rangle+
\langle U_B,2h_m D\rangle+\langle W_B,U_m\rangle
 +2\langle\bar t_B,\Delta t_m\rangle .
$$

The linear magnetic operators and amplitude derivatives in this
expression have the factor $i$ removed. Terms from the overlap
constraint cancel those from repeated rotations on a single orbital
index. The two-electron integrals have no explicit nuclear magnetic
moment derivative. London phases enter both the magnetic derivative
of the electron interaction and the mixed one-electron operator.
One London response serves all observed sites.

The applied field is equivalent to $-2\omega$ for the electronic
rotation with $\omega=I^{-1}J$. The inverse inertia therefore acts
on the field index of the shielding. After removing the diamagnetic
term the electronic tensor in atomic units is
$-2g_K\mu_N[\sigma_K-\sigma_K^{dia}(R_K)]I^{-1}$ in moment-first
order. The rotational g tensor uses $-4m_p\xi^{para}I^{-1}$ with
the paramagnetic magnetizability relative to the center of mass.

## Independent energy derivatives

The [field benchmark](../benchmarks/mp2_rotation.py) applies unrelated
directions to nuclear spin and rotation. It projects the angular momentum
operator about each relevant center into ordinary real Cartesian Gaussian
functions, using the [polynomial expansion](M3_MP2_LONDON_MAGNETIZABILITY.md#independent-field-calculation)
for London phases. The explicit local diamagnetic cross term is omitted
to isolate the electronic rotational contribution. Complex orbitals,
doubles and energies are recomputed for the two signs and increments of
0.003 and 0.0015 atomic units. Time reversal supplies the remaining signs.

On 32 cases with conventional, scaled and distinct fitted interactions
the largest projected errors for the correlation part were 1.38×10⁻⁹ kHz
for spin-rotation and 1.21×10⁻¹⁰ for rotational g. The references include
water, peroxide and Cartesian HeH⁺. Tests check translations, reflections,
mass and g factor changes, the HF limit, and consistency with the independent
three-center shielding response for exact SCF.

## ORCA 7.0.0 diagnostic

The [ten calculations](../benchmarks/data/mp2_rotation_orca7.json) request
both GIAO shielding and spin-rotation with `Mass2016` on water/def2-SVP.
The two conventional MP2 cases reject the GIAO request. Three HF controls
and five RI-MP2 cases complete. The archive records the SCF, unrelaxed
and relaxed blocks separately. The following comparison uses the relaxed
MP2 results, including both all-electron and frozen-core orbitals.

After converting from ORCA's $M=-C$, the maximum absolute differences
are 0.000498 ppm for shielding, 0.000433 kHz for the nuclear tensor and
0.000283 kHz for the electronic isotropic constant. Individual electronic
elements differ by up to 13.904 kHz. Transposing the shielding before
multiplying by the inverse inertia reproduces those elements to 0.000491
kHz. This extends the [HF index-order observation](M3_MAGNETIZABILITY.md)
to the five tested RI-MP2 cases.

To separate the two index orders, choose the first hydrogen, spin direction
$(0.36,-0.48,0.8)$ and rotational direction $(0.8,0.48,-0.36)$.
The table gives the projected electronic $C$ in kHz. The direct energy
calculation is independent of any shielding tensor contraction.

| SCF for frozen-core RI-MP2 | Mixed energy slope | Analytic | Reversed contraction | Native $-M$ |
|---|---:|---:|---:|---:|
| Exact | −101.585230 | −101.585228 | −105.621829 | −105.621523 |
| RI-J | −101.596357 | −101.596358 | −105.627153 | −105.627014 |
| RI-JK | −101.586984 | −101.586983 | −105.623132 | −105.623366 |

The independent slopes support contracting the field index. Conventional
MP2 gives −101.590539 kHz from the mixed energy and −101.590537 kHz
analytically. Isotropic agreement alone cannot resolve this index choice.

```sh
python -m benchmarks.mp2_rotation --model ri --label native
python -m benchmarks.mp2_rotation_orca
python -m benchmarks.mp2_rotation_orca --run /path/to/orca --folder /fresh/scratch --save /tmp/rot.json
pytest -q tests/test_mp2_rotation.py tests/test_mp2_rotation_gpu.py
```
