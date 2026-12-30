# Linear molecules and the number of vibrational modes

A linear molecule with $N\ge2$ atoms has three independent translations
and two independent rotations. Its vibrational subspace has dimension
$3N-5$. A third nominal rotational vector vanishes. Removing six directions
with an unpivoted QR decomposition can therefore remove a physical vibration.

## Reproducing the upstream issue

In [PySCF's harmonic analysis](https://pyscf.org/_modules/pyscf/hessian/thermo.html)
the rotational constants are proportional to the reciprocals of the
principal moments of inertia. In PySCF 2.13.0 the linear-rotor test requires
the first rotational constant to exceed $10^8$ GHz, and the other two to
differ by less than $10^{-3}$ GHz. For some orientations the computed
zero moment is slightly negative. Its very large **negative** reciprocal
fails the first test. The resulting `REGULAR` classification makes the
projection depend on the arbitrary orientation of an exactly linear molecule.

The following examples were run with PySCF 2.13.0 and NumPy 2.3.5 in
double precision. Different LAPACK builds or roundoff can change the
sign of this particular near-zero eigenvalue. The correction depends
on the observed mode count and Cartesian rank, with no version switch.

| Geometry in Å | First constant, GHz | PySCF modes | Corrected modes |
|---|---:|---:|---:|
| Li at the origin, H at (1, 1, 1) | −3.3950e34 | 0 | 1 |
| C at (0.2, −0.7, 1.3), O atoms at C ± (0.1, 0.3, 1.7) | −5.1442e16 | 3 | 4 |

A minimal reproduction uses a model Li–H spring. The Hessian units are
hartree/bohr², the masses are in amu and the wavenumbers are in cm⁻¹.

```python
import numpy as np
from pyscf import gto
from pyscf.hessian import thermo
from electrolites import vibrations

mol = gto.M(atom="Li 0 0 0; H 1 1 1", basis="sto-3g", verbose=0)
m = mol.atom_mass_list(isotope_avg=True)
x = mol.atom_coords()
x -= np.average(x, axis=0, weights=m)
z = np.ones(3) / np.sqrt(3.)
h = .21 * np.einsum("a,b,i,j->abij", [-1., 1.], [-1., 1.], z, z)
print(thermo.rotation_const(m, x))
print(thermo.harmonic_analysis(mol, h, mass=m)["freq_wavenumber"])
print(vibrations.ir_modes(mol, h, np.zeros((2, 3, 3)), mass=m)["all_frequencies"])
```

The last line gives 2510.91986 cm⁻¹, consistent with a single stretch
whose squared angular frequency is $0.21(1/m_1+1/m_2)$ after converting
the masses to electron masses. For the three-atom example the test
Hessian has two nearest-neighbor axial springs of 0.21, and transverse
blocks $k\,b b^T$ with $b=(1,-2,1)^T$ and $k=0.012,0.023$.
The transverse axes are along the normalized cross product of the lab
$z$ axis with the molecular axis, and the remaining right-handed axis.
Different bending stiffnesses expose each returned component. The original
projection gave 503.74221, 588.93519 and 1127.32379 cm⁻¹. The corrected
frequencies are 381.10500, 527.61598, 588.93519 and 1127.32379 cm⁻¹.
These are controlled mathematical springs. No electronic structure
method or experimental frequencies are implied by their values.

## Correction and limits

The shared `vibrations._modes` first calls PySCF unchanged. Only an output
of $3N-6$ modes triggers a geometry check. Subtract the first atom's
position from all Cartesian coordinates in bohr. Let $s_1\ge s_2$ be
the leading singular values of this $N\times3$ matrix. Require
$s_1>0$ and $s_2\le10^{-12}s_1$. This relative threshold is independent
of length units. It tolerates numerical noise after a rigid rotation
or geometry optimization.

For such a rank-one geometry, choose a proper orthogonal matrix $U$
with the molecular axis as its final column. In a temporary molecule
keep just the axial coordinates. Rotate each Hessian block to $U^TH_{ab}U$,
repeat the same PySCF analysis with the original mass array, and require
exactly $3N-5$ modes. Return all mode rows in the laboratory frame by
right multiplication with $U^T$. The input molecule and Hessian, tensor
origins, isotope masses and frequency conversion remain unchanged.
Existing results with the right number of modes keep their original
orientations and mode phases.

A bent geometry outside the rank tolerance retains the native result.
For example, displacing the central atom by 0.002 bohr perpendicular
to an O–C–O line of half-length 1 Å gives three modes on the tested build.
At still smaller physical bends PySCF may itself classify the rotor as
linear. This correction makes no attempt to redefine that threshold
or infer a bending potential. Public mode projections require at least
two atoms and continue to reject single atoms.

The [tests](../tests/test_linear_modes.py) compare a full Cartesian
mass-weighted eigensolve, SI frequency conversion, translation and
rotation orthogonality, isotope shifts and signed imaginary modes.
They rotate the Hessian, polar, axial and polarizability tensors and
check IR, VCD, Raman and isotope-resolved iron NRVS. For repeated
bending frequencies the total strength of the subspace is invariant.
Signed mode vectors and separate intensities within a degeneracy can
depend on the orthonormal basis chosen by the eigensolver.

```bash
python -m pytest -q tests/test_linear_modes.py tests/test_vibrations.py tests/test_vibronic.py
```
