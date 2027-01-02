# MP2 energy dipole derivatives and harmonic infrared spectra

`mp2_ir` calculates atomic polar tensors (APTs), harmonic IR intensities
and signed atomic contributions. It supports conventional MP2, RI-MP2
and [opposite-spin and same-spin scaling](M3_MP2_SCALED_MOTION.md).
The [analytic force constants](M3_MP2_RI_HESSIAN.md) are calculated in
the same nuclear response pass unless an external Hessian is supplied.
[Scalar ECPs](M3_MP2_ECP_RAMAN.md) use effective ionic charges.

```python
from pyscf import gto, scf
from electrolites import mp2_ir

mol = gto.M(atom='O 0 0 0; H .1 .8 .54; H -.2 -.72 .58',
            basis='sto-3g', verbose=0)
mf = scf.RHF(mol).density_fit('def2-universal-jkfit')
mf.run(conv_tol=1.e-13, conv_tol_grad=1.e-10)
opts = dict(frozen=1, auxbasis='def2-svp-ri', c_os=1.2, c_ss=1/3)
s = mp2_ir.kernel(mf, **opts)
print(s['frequency'], s['ir_intensity'])
print(s['apt_charge'], s['ir_intensity_by_atom'])
# Reuse the electronic tensors with one H replaced by D.
heavy = mp2_ir.modes(mol, s['hessian'], s['apt'], mass=[16., 1., 2.])
print(heavy['frequency'], heavy['ir_intensity'])
```

For interpretation as an equilibrium spectrum, use a geometry optimized
for the intended model and a compatible Hessian. The geometry above
is a compact example. The same restrictions as for the
[in-core force constants](M3_MP2_RI_HESSIAN.md) apply. Choose
`auxbasis=None` for conventional integrals or a correlation fitting
basis for RI-MP2 with exact, RI-J or RI-JK SCF. The two spin weights
default to one. All returned arrays are on the host.

## Electronic response

`tensors(mf, **opts)` returns the dipole, energy gradient and Cartesian
polar tensors without calculating a Hessian. The dipole is evaluated
at the laboratory origin. The total tensor in atomic units is

```text
APT[A,i,j] = ∂μⱼ/∂R_Ai = −∂²E / (∂R_Ai ∂Fⱼ).
```

The energy includes nuclear repulsion and the interaction of the
nuclei with the electric field. The first-order amplitude and orbital
responses to the field and to the nuclear perturbation enter a mixed
energy derivative. The same occupied, virtual and frozen spaces move
in both perturbations. For RI-MP2 the nuclear response includes motion
of both the orbital and auxiliary centers and of the Coulomb metric.

The implementation shares the length-gauge mixed derivative with
[conventional MP2 VCD](M3_MP2_VCD.md), skipping the magnetic and
momentum responses in an IR calculation. Ordinary unscaled MP2 with
exact integrals therefore gives the same APT and intensity as `apt`
and `length['ir_intensity']` in `mp2_vcd.kernel`. The separate
`apt_expectation` in VCD differentiates an expectation value for a
normalized first-order wavefunction. It is a different observable.

| Key | Interpretation |
| --- | --- |
| `apt` | (atom, displacement, field) tensor of the full energy |
| `apt_hf` | Response of the HF reference including the ions |
| `apt_corr` | Relaxed correlation contribution |
| `apt_charge` | Trace of each atomic tensor divided by three |
| `translation_error` | Maximum residual in the charge sum rule, Σ APT = Q I |
| `rotation_error` | Maximum error in the dipole change under rigid rotation |

The rotation test uses the three laboratory unit axes as angular
velocities. For each axis ω, the tensor contracted with the displacement
ω × R of every nucleus must give ω × μ. An ion carries its net charge
Q under translation. These identities follow from the actual response
and are checked before vibrational projection.

## Mode and atom contributions

`kernel(mf, hessian=None, **opts)` includes the tensors above and
the mode quantities in [vibrations.ir_modes](M3_VIBRATIONS.md).
`modes(mol, hessian, apt, mass=None, cutoff=0.)` reuses a Hessian
in Eh/bohr² and an APT in atomic units. Supply masses in amu and a
nonnegative cutoff in cm⁻¹. Frequencies and intensities are reported
for modes above that cutoff. The `all_frequencies` array includes
imaginary frequencies as negative wavenumbers.

For a given normal mode let p_A be the vector obtained by contracting
the displacement of atom A with its APT. The total mode dipole
derivative is p = Σ p_A. In the same units as `ir_intensity`, denote
the conversion factor to km/mol by C.

| Key | Contribution for this mode |
| --- | --- |
| `polar_by_atom` | p_A for each atom |
| `ir_intensity_pair` | C p_A · p_B for all ordered atom pairs |
| `ir_intensity_by_atom` | Row sums, C p_A · p |
| `ir_intensity` | C p · p |

An off-diagonal pair contributes once in each order. A negative row sum
indicates cancellation of the total transition dipole by that atom.
Individual pair terms can be nonzero even for a dark mode. No division
by the total intensity is required. The signs of p_A change together
when a mode is reversed. The scalar pair and row contributions remain
unchanged.

`kernel` also separates the total mode vector into `polar_hf` and
`polar_corr` on **the same modes**. Their squared terms
`ir_intensity_hf` and `ir_intensity_corr` plus the cross term
`ir_interference` sum to the total. Changing the electronic model can
also change the normal modes through the Hessian. To compare several
APTs at fixed displacements, reuse the same Hessian.

## Validation

The [independent benchmark](../benchmarks/mp2_ir.py) compares the
mixed derivative with 24 separately converged PySCF energies per case,
using four displacements at step 0.003 bohr and six electric fields at
step 0.0015 a.u. It also differentiates the nuclear gradient by the
electric field and measures the first moment of the moving density.
The 24 model and system combinations use water with and without frozen
core, frozen-core LiH and Cartesian HeH⁺. They include conventional
SCS, RI-SCS with RI-JK, ordinary RI-MP2 with RI-JK, individual spin
components on exact RHF, and RI-SOS with RI-J.

| Test | Largest absolute discrepancy in atomic units |
| --- | ---: |
| Mixed energy difference | 1.29×10⁻⁸ |
| Mixed correlation energy difference | 3.48×10⁻¹⁰ |
| Field response of the analytic gradient | 1.43×10⁻¹⁴ |
| First moment of the moving density | 2.23×10⁻¹⁵ |
| Translation and rotation | 1.02×10⁻¹¹ |

The [ORCA 7.0.0 archive](../benchmarks/data/mp2_ir_orca7.json)
contains 264 native calculations. Each Cartesian coordinate is moved
by ±0.002 and ±0.004 bohr. The six water models use frozen-core
cc-pVDZ. Additional cases use all-electron RI-MP2/RI-JK on HeH⁺ and
RI-SOS/RI-J on CO, both with def2-SVP. The correlation fit is def2-SVP/C.

The largest difference between the analytic APT and four-point
differences of the native **relaxed** dipole is 3.59×10⁻⁸. The HF
parts agree to 3.89×10⁻⁸ and the correlation parts to 3.43×10⁻⁹.
Projecting both sets of derivatives on the same calculated modes
gives intensities within 9.17×10⁻⁶ km/mol. Using the native unrelaxed
dipole instead changes at least one APT element by 0.021 or more
in every system.

A second check differentiates the existing [native field gradients](../benchmarks/data/mp2_ri_raman_orca7.json).
Four of the six water models agree within 1.10×10⁻⁸. For
`RI-MP2 RIJK` the APT difference is 1.69×10⁻⁴ with ordinary weights
and 1.65×10⁻⁴ with SCS. In a diagnostic calculation, changing only
the explicit exchange derivative reproduces these two field-gradient
results within 9.34×10⁻⁹. The
[gradient analysis](M3_MP2_RI_RAMAN.md#native-gradient-diagnostics)
compares both gradient conventions against native energy slopes.
The energy derivative and the native relaxed dipole agree in both
RI-JK cases.

```sh
python -m benchmarks.mp2_ir --model scs
python -m benchmarks.mp2_ir --model sos --label LiH --gpu
python -m benchmarks.mp2_ir_orca
python -m benchmarks.mp2_ir_orca --run "$ORCA_PATH/orca" \
    --folder "$SCRATCH/mp2-ir" --workers 4 --save "$SCRATCH/dipoles.json"
```
