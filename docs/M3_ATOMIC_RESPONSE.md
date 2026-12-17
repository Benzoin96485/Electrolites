# Atomic moments and static electric response

This implements the atomic part of [I11](Electrolites_Next_Development_Plan.md).
The reference tables are the atom-resolved electric properties in
[ORCA 7 §5.21.2](https://www.faccts.de/docs/orca/7.0/manual/contents/spectroscopyproperties/electric.html).
All outputs use atomic units and the input Cartesian axes.

```python
from pyscf import gto, scf
from electrolites import atomic_response

mol = gto.M(atom='N 0 0 -.1; H 0 .801 .547; H 0 -.801 .547',
            spin=1, basis='def2-svp')
mf = scf.UHF(mol).run(conv_tol=1e-12)  # or scf.UHF(mol).to_gpu().run(...)
a = atomic_response.analyze(mf, origin=[0., 0., 0.], level=5)
print(a['dipole'], a['quadrupole'], a['isotropic'])
print(a['polarizability'].sum(axis=0), a['analytic'])
print(a['quadrature_error'], a['residual'])
```

## Conventions

Each atom has its nuclear charge and the electron density assigned by a
fixed [Hirshfeld weight](M3_POPULATION.md). All atoms use **one origin**
in bohr, defaulting to zero. The first and second Cartesian moments of
that signed charge distribution give `dipole` and `quadrupole`. The latter
retains its trace. For moments about each nucleus use
`stockholder.hirshfeld` instead. The two dipoles differ by the atomic
charge times the displacement of the nucleus from the common origin.

The field convention is an electronic Hamiltonian perturbation
+F·(r−origin). The static CPHF or CPKS solution gives the derivative of
the AO density. The molecular geometry, partition weights and grid stay
fixed. The code integrates each derivative for the following quantities.

* `charge_response[A,j]` is the derivative of atomic charge with respect
  to field j. These derivatives need not vanish individually.
* `polarizability[A,i,j]` is the derivative of atomic dipole component i
  with respect to field j. Moving the origin by a vector t subtracts
  tᵢ times the charge response for field j. Individual tensors can be
  nonsymmetric. In SO₂ the two yz entries of one O differ by over 2 a.u.
* `orca_components` follows the field-first table order XX YY ZZ XY XZ YZ.
  With the above indices the last three entries are yx, zx, zy.
  `symmetric_polarizability` gives the symmetric part and `isotropic` gives
  one third of the trace.
* `analytic` contracts the first-order density directly with molecular
  AO dipole integrals. `quadrature_error` is the atomic sum minus this
  tensor. `residual` is the largest absolute component in the original
  orbital response equations. Failure to converge raises an exception.

Real RHF/RKS and UHF/UKS with integer occupations and an occupied and
virtual space in each spin block are supported. Use `polar=False` for
moments alone, including ROHF. The [stockholder restrictions](M3_POPULATION.md)
on bases, elements and grids apply. The CPU and GPU paths share the
response equations. PySCF prepares the grid and molecular dipole integrals.
The GPU solves for the orbital response and integrates the AO densities on
device. The returned tables are NumPy arrays. Atomic response is static.
See [molecular response](M3_MULTIPOLE_RESPONSE.md) for mixed multipoles,
frequency dependence and the static velocity tensor.

## Validation

[Six ORCA 7.0.0 inputs and reference tables](../benchmarks/data/atomic_orca7.json)
use HF/def2-SVP and a zero common origin. PySCF level 5 integrations with
host SCF orbitals were run on CPU and A100, with two device repetitions.
Maximum absolute differences across atoms and components are in atomic units.

| Controls | Dipole | Raw quadrupole | Atomic polarizability | Molecular analytic polarizability |
|---|---:|---:|---:|---:|
| H₂O, NH₂, H₂CO, PH₃, SO₂ | 1.26e-6 | 3.73e-6 | 9.42e-6 | 1.11e-5 |
| LiF | 9.52e-4 | 7.23e-3 | 7.30e-3 | 6.69e-6 |

LiF deserves a separate check. Its ORCA atomic zz entries sum to
5.947383758, while ORCA reports 5.940088694 for the molecular tensor.
That 0.007295064 difference is comparable to the largest disagreement
in the atomic table. Its integrated electron count also differs by
1.49e-4 e. We retain unadjusted results. Across all six inputs the
Electrolites atomic sum differs from its AO response by at most 7.47e-7,
and the maximum orbital residual is 3.39e-10. The repeated A100 component
tables agree within 1e-13. Warm runs took 3.98–14.17 s for these small
molecules with four host threads.

Independent checks reoptimize RHF H₂O and UHF NH₂ in both signs of a
1e-4 a.u. field along all three axes. Central differences reproduce every
atomic charge and dipole derivative within 2e-5. Other tests check origin
shifts, translation from atom-centered moments and RKS/UKS PBE response.
The existing GPU molecular α and β regression scripts also pass.

```bash
python -m benchmarks.atomic_response --level 5
python -m benchmarks.atomic_response --level 5 --gpu --repeats 2
python -m pytest -q tests/test_atomic_response.py tests/test_atomic_response_gpu.py
python tests/test_polar_gpu.py
python tests/test_hyperpolar_gpu.py
```
