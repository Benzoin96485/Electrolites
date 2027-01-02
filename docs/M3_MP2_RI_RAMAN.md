# RI- and spin-scaled MP2 Raman and hyper-Raman tensors

[MP2 Raman](M3_MP2_RAMAN.md) and [hyper-Raman](M3_MP2_HYPER_RAMAN.md)
support independent Hartree–Fock and correlation fits. Their `electric`,
`tensors` and `kernel` functions accept `auxbasis` for the MP2 fit and
`c_os` and `c_ss` for the opposite- and same-spin energy weights. As in
[spin-resolved density profiles](M3_MP2_SCALED_MOTION.md), both weights
default to one. Conventional MP2 uses `auxbasis=None`. Choose an explicit
correlation fit or `'auto'` for RI-MP2. Exact SCF, RI-J and RI-JK are
available with RI-MP2, subject to the [in-core RHF and auxiliary basis
requirements](M3_MP2_RI_MOTION.md). [Scalar ECPs](M3_MP2_ECP_RAMAN.md)
are supported for both Raman and hyper-Raman.

```python
from pyscf import gto, scf
from electrolites import mp2_raman as raman, mp2_hyper_raman as hyper

m = gto.M(atom='O 0 0 0; H .1 .8 .54; H -.2 -.72 .58',
          basis='sto-3g', verbose=0)
mf = scf.RHF(m).run(conv_tol=1.e-13, conv_tol_grad=1.e-10)
weights = dict(c_os=1.2, c_ss=1/3, frozen=1)
conventional = raman.kernel(mf, **weights)
fit = scf.RHF(m).density_fit('def2-universal-jkfit')
fit.run(conv_tol=1.e-13, conv_tol_grad=1.e-10)
opts = dict(auxbasis='def2-svp-ri', **weights)
da = raman.tensors(fit, **opts)['derivative']
db = hyper.tensors(fit, **opts)['derivative']
print(da.shape, db.shape)
# Compare both responses on the same conventional SCS-MP2 normal modes.
lines = hyper.kernel(fit, conventional['hessian'], laser_nm=532., **opts)
print(lines['frequency'], lines['activity'], lines['stokes'])
```

The derivatives are in atomic units with leading atom and Cartesian
indices. The final two or three indices carry the static field components.
The `electric` calculations omit nuclear derivatives. The `tensors`
calculations need no Hessian. A `kernel` calculation converts the
Cartesian derivatives to mode activities using masses in amu. It accepts a
Cartesian Hessian in Eh/bohr² in `(N,N,3,3)` or `(3N,3N)` order, with the
same atom ordering, geometry and orientation. Use the desired vibrational
model for the Hessian. The example deliberately combines conventional
normal modes and RI response. Omit the Hessian to determine matching
[analytic force constants](M3_MP2_RI_HESSIAN.md) including the spin
weights, independent fits and motion of all auxiliary centers.

## Contractions

Differentiating the gradient in a static electric field produces
−∂α/∂R at second order and −∂β/∂R at third order. The pair density
contains separate Coulomb, exchange and MP2 components for independent
fits. Only the channels that share all integrals and their derivatives
can be combined. Every derivative also uses the corresponding separate
orbital metric terms.

Let X = M⁻¹B with Coulomb metric M and three-center matrix B in the MO
basis. For a symmetric pair density D, the coefficients of the explicit
changes in B and M in D contracted against d(BᵀX) are

```text
coefficient of dB =  2 XD
coefficient of dM = −XD Xᵀ.
```

The orbital and auxiliary centers move independently in each channel.
Contracting both coefficients gives all nuclear components at once.
Tests compare this contraction with a directional integral derivative for
each channel separately. They also compare the tensors with the first
moments of [spatial Raman profiles](M3_MP2_SPATIAL_RAMAN.md) for three
detector axes. The latter follow a different differentiation order.

For conventional SCS and SOS force constants the amplitude response
contributes the bilinear form 2 ⟨τ′, Δ t′⟩, with signed MP2 denominator
Δ. Only the left response is spin weighted. In frozen-core water/cc-pVDZ
with SCS weights the Hessian times a random direction agrees with the
four-point derivative of native gradients within 2.82×10⁻¹⁰ Eh/bohr².
Additional tests differentiate PySCF energies at five geometries including
an all-electron SOS case and a signed same-spin coefficient.

## Independent response controls

For five RI-MP2 models on frozen-core water/STO-3G, independently
displacing the [three-center polarizability](M3_MP2_POLARIZABILITY.md)
gives maximum differences of 1.20×10⁻¹², 2.37×10⁻⁹ and 9.02×10⁻⁷ for
α, β and γ. The Raman and hyper-Raman differences are 3.81×10⁻¹¹ and
1.06×10⁻⁷. The geometries are displaced by 0.001 bohr along a general
unit vector. The field increment is 0.002 a.u. along (−0.36, 0.48, 0.8).

The [ORCA 7.0.0 gradient archive](../benchmarks/data/mp2_ri_raman_orca7.json)
contains 558 `EnGrad` jobs for frozen-core water/cc-pVDZ. Each row below
uses ten independent field directions with nine points per direction,
sharing zero field. An additional oblique scan uses a larger step.
The remaining four jobs per model displace the nuclei. The fit for
correlation is def2-SVP/C. The SCF fits are def2/J or def2/JK.
SCS uses (1.2, 1/3) and SOS uses (1.3, 0). OS and SS include the full
HF contribution plus one unit of the indicated spin component.

| SCF | Correlation | Max Raman difference | Max hyper-Raman difference |
| --- | --- | ---: | ---: |
| Exact | Conventional SCS | 1.73×10⁻⁶ | 0.00212 |
| Exact | RI, OS | 2.15×10⁻⁶ | 0.00220 |
| Exact | RI, SS | 2.02×10⁻⁶ | 0.00219 |
| RI-J | RI-SOS | 1.43×10⁻⁶ | 0.00152 |
| RI-JK | RI-SCS | 0.00102 | 0.01534 |
| RI-JK | RI-MP2 | 0.00101 | 0.0143 |

The table uses field steps of 0.003 a.u. Across all six models, field
differences of the native relaxed dipole give α, β and γ within
4.43×10⁻⁸, 1.65×10⁻⁵ and 0.0109 a.u. The following diagnostics explain
the larger gradient discrepancies in the last two rows.

## Native gradient diagnostics

The [84 additional ORCA 7.0.0 calculations](../benchmarks/data/mp2_ri_gradient_orca7.json)
test the native gradients directly against changes in the **same native
energies**. They use the same basis sets as above and translate the
oxygen atom along z with all other coordinates fixed. Both slopes use
the centered four-point stencil. The two electric fields are zero and
F = (−0.00144, 0.00192, 0.00320) a.u. at the laboratory origin.
All gradient and slope values below are in Eh/bohr.

| ORCA keywords | Field | Reported O z | Slope at 0.001 bohr | Slope at 0.002 bohr | Electrolites |
| --- | --- | ---: | ---: | ---: | ---: |
| `RI-MP2 NoRI` | 0 | −0.093578786548 | −0.093578786920 | −0.093578786706 | −0.09357878654 |
| `RI-MP2 RIJONX` | 0 | −0.093528984647 | −0.093528984168 | −0.093528984458 | −0.09352898464 |
| `RI-MP2 RIJK` | 0 | −0.093547342795 | −0.093579045752 | −0.093579046670 | −0.09357904590 |
| `RI-MP2 RIJK` | F | −0.092690422781 | −0.092721700496 | −0.092721700961 | −0.09272170024 |
| `RIJK-MP2` | 0 | −0.093579045897 | −0.093579045752 | −0.093579046670 | −0.09357904590 |
| `RIJK-MP2` | F | −0.095251009859 | −0.092721700496 | −0.092721700961 | −0.09272170024 |

For both RI-JK routes the energies match at the printed precision at
all 14 input points. The maximum absolute difference between the
Electrolites derivatives and both energy slopes over all cases is
8.94×10⁻¹⁰. On exact SCF and RI-J the native gradients agree within
1.36×10⁻¹¹ for all Cartesian components. Two controlled changes to the
[benchmark](../benchmarks/mp2_ri_gradient_orca.py) isolate the remaining
discrepancies.

1. **`RI-MP2 RIJK`**. Retain fitted J and K in the SCF, orbital equations,
   overlap terms and energy. Use the exact four-center exchange derivative
   solely for the explicit nuclear derivative of K. This reproduces all
   nine native gradient components within 1.50×10⁻¹¹ for both fields
   in three models, with a frozen core, with all electrons, and with a
   frozen core and SCS weights. It also reduces the discrepancy in field
   differences for the two RI-JK rows above to at most 8.96×10⁻⁷ for
   Raman and 0.00238 for hyper-Raman. For RI-SCS the original oblique
   Raman difference is 0.00091577 at field step 0.003 and 0.00091603 at
   step 0.0045. With only the exchange derivative changed these become
   8.96×10⁻⁷ and 1.52×10⁻⁷.
2. **`RIJK-MP2`**. Retain the field in the reference orbitals and orbital
   multipliers. Omit the explicit field derivative on the AO dipole
   integrals and the nuclear contribution −Z F to the gradient. This
   reproduces all nine components within 1.50×10⁻¹¹ at the nonzero field.
   The normally calculated gradient already matches the zero-field case.

These changes are numerical diagnostics. They identify terms that
reproduce the observations in these inputs, without access to the
native implementation. Both changes conflict with the measured native
energy slopes. The production calculation differentiates the same
energy throughout, including the fitted K derivative and the explicit
field terms.

```sh
python -m benchmarks.mp2_ri_raman --model scs
python -m benchmarks.mp2_ri_raman_orca
python -m benchmarks.mp2_ri_gradient_orca
python -m benchmarks.mp2_ri_raman_orca --run "$ORCA_PATH/orca" \
    --folder "$SCRATCH/ri-raman" --workers 4 --save "$SCRATCH/fields.json"
python -m benchmarks.mp2_ri_gradient_orca --run "$ORCA_PATH/orca" \
    --folder "$SCRATCH/ri-grad" --workers 4 --save "$SCRATCH/slopes.json"
```
