# Charge displacement with moving scalar effective cores

[SCF profiles](M3_DISPLACEMENT_MOTION.md), [Pauli and orbital
steps](M3_EDA_MOTION.md), [paired NOCV subspaces](M3_EDA_SUBSPACE_MOTION.md)
and [fragment boundaries](M3_EDA_BOUNDARY_MOTION.md) can use scalar
effective core potentials (ECPs) in vacuum. They integrate the explicit
electron density. A core replaced by a potential does not contribute
electrons. The ionic part of the full molecular dipole uses the same
effective charges as the Hamiltonian. In a deformation, the adduct
and the fragments already share these charges.

```python
import numpy as np
from pyscf import gto, scf
from electrolites import eda_nocv, eda_boundary_motion

m = gto.M(atom='Au 0 0 0; C 0 0 1.95; O 0 0 3.09', charge=1,
          basis='def2-svp', ecp={'Au': 'def2-svp'}, verbose=0)
mf = scf.RHF(m).run(conv_tol=1.e-12, conv_tol_grad=1.e-10)
data = eda_nocv.eda(mf, [[0], [1, 2]], charges=[1, 0],
                    counterpoise=True, conv_tol=1.e-12)
v = np.zeros((m.natm, 3))
v[1:, 2] = 1.
r = eda_boundary_motion.kernel(mf, data, (0, 1), v, max_groups=3)
print(r.distances, r.distance_derivative[0])
print(r.pauli.derivative.charge[0], r.orbital.derivative.charge[0])
```

## Moving the core and the quadrature

For each potential V on a center k, a basis function on atom i has
relative displacement vᵢ − vₖ. The bra derivative is the integral of
−(vᵢ − vₖ)·∇χᵢ against Vχⱼ. Adding its transpose accounts for the ket.
This treats displacements of the center, the basis and both together
with the same integral, including on a one-electron fragment. A
counterpoise ghost carries moving basis functions with no potential.
The host uses the [contracted basis derivative](M6_MINIX_ECP.md#contracted-scalar-ecp-derivatives-in-pyscf)
on the local response driver. Device calculations use the GPU core
derivative, except for the one-electron eigenproblem which reads the
same host core derivative on both backends.

The PySCF 2.13 radius adjustment in the quadrature uses element labels.
Its Becke grid derivative instead reads nuclear charges. They can
differ for ECPs and for counterpoise ghosts that retain element labels.
Only the copy used to reconstruct the moving quadrature is assigned
the label charges. The weights must still match the reference.
The response leaves the input SCF, the effective charges, ECP tables
and its grid object in place.

## Numerical controls

The [independent displacements](../benchmarks/eda_ecp_motion.py) use
a centered four-point formula. At every displacement all fragment
densities and the adduct are recomputed, followed by a new crossing
search and NOCV decomposition. The direction for the group test is
different from that of the stage test. Both tests cover own basis
and counterpoise, with NaH (HF and PBE), Na₂ (HF), Au⁺–CO and Ag⁺–CO
(HF). NaH tests opposite fragment spins and a single explicit electron
on each fragment.

For the axial gold complex the two simple crossings in the adduct
basis are at 0.201401 and 2.002926 bohr from Au. In the fragments'
own bases they occur at 0.202897 and 2.000596 bohr. The line slopes
have opposite signs. The inner crossing is a feature of the effective
valence density close to the core. Choosing the outer surface for a
bond analysis is a separate physical decision. Both are returned.

The silver calculation has a small separation between the second
transfer number and the adjacent degenerate pair (0.001728 electron
with own bases). At steps 0.002, 0.001 and 0.00065 bohr, the maximum
group dipole derivative error there falls from 5.00e−6 to 3.16e−7 to
5.78e−8. The last step is used for Ag group tests. The other fragment
checks use 0.002 bohr.

Over ten stage and ten group comparisons the maximum absolute
discrepancies in atomic units were

| Quantity | Maximum |
| --- | ---: |
| Pauli and orbital charge rates | 2.18e−10 and 1.03e−8 |
| Crossing distance and common point density rates | 2.87e−9 and 1.77e−10 |
| Group weight, charge and dipole rates | 1.74e−8, 1.37e−8 and 6.57e−8 |
| Group charge rates plus unresolved part compared with orbital rate | 2.23e−16 |

The [device comparisons](../tests/test_eda_motion_gpu.py) use direct
integrals for NaH and Na₂ and def2-universal-JKFIT for both metal
carbonyls on both backends. They include individual spins, the
degenerate pair, the sliding planes and their velocity. The displaced
CPU comparisons above all use direct integrals.

### Molecular XeF₂

Move the F at +1.98 Å along z and sample 17 laboratory planes from
−5 to +5 bohr. At ±0.0003 and ±0.0006 bohr the maximum discrepancies
from displaced HF/MINIX references are as follows, in atomic units.
The last column is a diagnostic with the unmodified PySCF 2.13
`ECPscalar_ipnuc` derivative on the same reference.

| Xe core | Charge rate | Plane-density rate | Dipole rate | Original dipole rate error |
| ---: | ---: | ---: | ---: | ---: |
| 28 | 4.12e−9 | 3.88e−8 | 2.41e−8 | 2.50e−6 |
| 46 | 4.48e−9 | 3.97e−8 | 2.54e−8 | 3.11e−5 |

The plane at 3.75 bohr is close to the F nucleus. With a step of
0.002 bohr, truncation error on that plane alone can reach 6.7e−5.
Use tightly converged, independently reoptimized SCFs in a step scan.

```sh
python -m benchmarks.eda_ecp_motion
python -m benchmarks.eda_ecp_motion --direct-gpu
python -m pytest -q tests/test_eda_ecp_motion.py tests/test_eda_motion_gpu.py
```

These are scalar HF and KS density derivatives. Spin-orbit potentials,
solvated ECPs, double hybrids, finite nuclei and all-electron density
reconstruction are outside the interface. The results do not supply
metal EDA energy derivatives.
