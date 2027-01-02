# Moving MP2 valence profiles with a scalar ECP

The [relaxed density](M3_MP2_DENSITY_MOTION.md) and
[spatial Raman](M3_MP2_SPATIAL_RAMAN.md) interfaces accept real, canonical,
closed-shell RHF calculations with scalar molecular ECPs. This includes
[RI-MP2](M3_MP2_RI_MOTION.md) and [spin scaling](M3_MP2_SCALED_MOTION.md).
The projected population counts the explicit electrons on one side of
a plane. The density at the plane is its derivative with respect to
position. Neither observable reconstructs the density of the removed core.

```python
from pyscf import gto, scf
from electrolites import mp2_density_motion as md, mp2_spatial_raman as mr

mol = gto.M(atom='I 0 0 0; H .21 -.17 3.04', unit='bohr', basis='def2-SVP',
            ecp={'I': 'def2-svp'})
mf = scf.RHF(mol).run(conv_tol=1.e-12)
cuts = [.25, .5, .75]
v = [[0., 0., 0.], [0., 0., 1.]]
frame = dict(bond=(0, 1), fractional=True)
geom = md.kernel(mf, cuts, v, **frame)
mixed = mr.kernel(mf, cuts, v, order=2, polarization=[0., 0., 1.], **frame)
electric = md.electric(mf, [1.5], order=3)  # fixed laboratory z plane, bohr
```

Here iodine has charge +25 and hydrogen +1 in the ionic dipole. A
zero-field nuclear derivative must include those charges and the
motion of the projection frame. Higher field derivatives have no
ionic term. `correlation_only=True` subtracts the full HF reference,
so the integrated population vanishes even before differentiation.
`frozen` selects occupied orbitals of the explicit system. A spin-orbit
ECP, a periodic pseudopotential or a solvent reference is outside this
model.

The conventional and fitted routes use the [same scalar ECP core
derivative](M3_MP2_ECP_RAMAN.md). It includes derivatives at both
basis centers and at the potential center. AO integrals are built
on the host. Device references keep the orbital transformations, MP2
adjoints and AO density matrices on the GPU. The AO transformation
projects out antisymmetric roundoff after multiplying by the orbital
coefficients. In RbH a symmetric third derivative produced a skew of
1.02×10⁻¹⁰ at a maximum element of 1.46×10⁵. The check on matrices
supplied directly to the plane integrator is unchanged.

## Independent energy controls

The [test system](../tests/test_mp2_ecp_motion.py) has a synthetic Li
potential, three hydrogens and four explicit electrons. For uncontracted
s Gaussians, let S be a pair overlap, p the sum of exponents, and d the
signed distance of the Gaussian product center below the plane. A step
potential has matrix element S (1 + erf(√p d)) / 2. Its derivative is
S √(p/π) exp(−p d²). The test builds both probes directly and moves the
cut at 43% of the Li–H bond.

For each probe, 5 nuclear displacements, 7 fields and 4 probe strengths
give 140 independent PySCF SCS-MP2 energies with spin weights 1.2 and 1/3.
At spacings 0.008, 0.008 and 0.004 in atomic units the largest differences
across the full and correlation-only profiles were 4.17×10⁻⁸ for the
Raman derivative and 2.55×10⁻⁶ for hyper-Raman. The fourth derivative
loses accuracy when all three steps are halved. Separate moving step
controls cover conventional, fitted, frozen, RI-J and RI-JK cases.
A [three-center Lagrangian](../benchmarks/mp2_ri_motion.py) independently
checks the fitted density and its derivative. Other tests cover whole-space
moments, zero total response charge, rigid translations and CPU/GPU agreement.

## ORCA 7.0.0 relaxed-density scans

The [122 native records](../benchmarks/data/mp2_ecp_motion_orca7.json)
use RHF with exact J and K, def2-SVP and a 28-electron def2-ECP. RbH uses
RI-MP2 with def2-SVP/C and 10 explicit electrons. HI uses conventional
MP2 with 26 explicit electrons. Both use `NoFrozenCore`. The extractor
checks each input, normal termination, core count, overlap, trace and
three dipoles from `scfp`, `pmp2ur` and `pmp2re`. Across all three
densities the largest trace error was 2.37×10⁻¹⁰ and the largest dipole
reconstruction error was 6.84×10⁻¹⁰. Replacing the relaxed density with
the unrelaxed one changes the base observables by up to 0.225 in RbH
and 0.0198 in HI.

For each molecule 19 records determine static profiles, nuclear motion
and electric derivatives. Another 42 give the mixed derivatives. The
bond points from the heavy atom to H. The observations are three lower
populations and three plane densities at −0.25, 0.40 and 1.25 bohr from
the heavy atom, plus the bond component of the dipole for derivatives.
The normalized nuclear displacement X uses NumPy seed 773. The field F
points along (−0.36, 0.48, 0.80) in the laboratory. Nuclear differences
use five points and h = 0.0005 bohr. Field differences use nine points
and f = 0.000375 for RbH or 0.001 for HI. The mixed stencil uses seven
fields with spacing 2f at nuclear spacings 2h and 4h.

Maximum absolute errors for the total response in atomic units are
shown at both step sizes. The static profile errors are below 1.56×10⁻¹⁰.

| Derivative | RbH small | RbH large | HI small | HI large |
|---|---:|---:|---:|---:|
| X | 4.89e−9 | 4.70e−9 | 8.08e−9 | 8.02e−9 |
| F | 1.44e−8 | 3.08e−8 | 3.69e−10 | 4.30e−10 |
| FF | 3.88e−5 | 2.48e−6 | 2.68e−5 | 6.49e−6 |
| FFF | 0.405 | 0.908 | 5.58e−4 | 4.00e−4 |
| XF | 3.10e−5 | 1.24e−5 | 2.26e−7 | 3.72e−8 |
| XFF | 0.0935 | 0.0380 | 3.00e−4 | 9.83e−5 |

Repeating these total-response comparisons on an A100 changed every
reported maximum absolute error by less than 6.13×10⁻¹¹.

The RbH FFF response reaches 5.27×10⁵. The two native stencils differ
by 0.503 and the corresponding correlation-only errors are 0.0518 and
0.802 on a scale of 3.12×10⁵. For XFF the total RbH signal reaches 438
and the stencils differ by 0.0555. Those step variations limit the
precision of this comparison. They provide no evidence of an ORCA defect.

## Reproduction

Use the [complete auxiliary file](M3_MP2_ECP_MAGNETIZABILITY.md#reproduction)
for RbH. The HI example only needs the orbital basis and ECP.

```sh
python -m benchmarks.mp2_ecp_motion --cases hi
python -m benchmarks.mp2_ecp_motion --aux "$AUX"
python -m benchmarks.mp2_ecp_motion --aux "$AUX" --correlation-only
python -m benchmarks.mp2_ecp_motion --aux "$AUX" --gpu
python -m benchmarks.mp2_ecp_motion --run "$SCRATCH/new-ecp-planes" \
  --orca "$ORCA_PATH/orca" --jobs 2 --data "$SCRATCH/ecp-planes.json"
pytest -q tests/test_mp2_ecp_motion{,_gpu}.py
```
