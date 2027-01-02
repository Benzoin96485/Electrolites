# Atomic moments and frequency-dependent electric response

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
b = atomic_response.analyze(mf, freq=.08j, level=5)  # or .08 for a real frequency
print(b['quadrupole_response'].shape, b['quadrupole_error'].max())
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
+F·(r−origin). The CPHF or CPKS solution gives the derivative of
the AO density. The molecular geometry, partition weights and grid stay
fixed. The code integrates each derivative for the following quantities.

* `charge_response[A,j]` is the derivative of atomic charge with respect
  to field j. These derivatives need not vanish individually.
* `polarizability[A,i,j]` is the derivative of atomic dipole component i
  with respect to field j. Moving the origin by a vector t subtracts
  tᵢ times the charge response for field j. Individual tensors can be
  nonsymmetric. In SO₂ the two yz entries of one O differ by over 2 a.u.
* `quadrupole_response[A,i,j,k]` differentiates the raw second moment
  ij with respect to field k. It is symmetric in i and j. Shifting the
  origin by t adds −tᵢαⱼₖ − tⱼαᵢₖ + tᵢtⱼ ∂q/∂Fₖ for each atom.
  `analytic_quadrupole_response` contracts the same density with the AO
  second moments and `quadrupole_error` is the atomic sum minus that result.
* `orca_components` follows the field-first table order XX YY ZZ XY XZ YZ.
  With the above indices the last three entries are yx, zx, zy.
  `symmetric_polarizability` gives the symmetric part and `isotropic` gives
  one third of the trace.
* `analytic` contracts the first-order density directly with molecular
  AO dipole integrals. `quadrature_error` is the atomic sum minus this
  tensor. `residual` is the largest absolute component in the original
  orbital response equations. Failure to converge raises an exception.

Real RHF/RKS and UHF/UKS with integer occupations and an occupied and
virtual space in each spin block are supported. Single-electron HF uses
the occupied spin only. Use `polar=False` for
moments alone, including ROHF. The [stockholder restrictions](M3_POPULATION.md)
on bases, elements and grids apply. The CPU and GPU paths share the
response equations. PySCF prepares the grid and molecular dipole integrals.
The GPU solves for the orbital response and integrates the AO densities on
device. The returned tables are NumPy arrays. The default frequency is
zero. For a real or purely imaginary `freq` in atomic units, the response
uses the time-even part of the [molecular equations](M3_MULTIPOLE_RESPONSE.md).
The time-odd part has no diagonal density. The unperturbed atomic moments
are independent of frequency. Dynamic response requires a converged
molecular vacuum reference. Both all-electron and [scalar ECP
calculations](M3_ATOMIC_RESPONSE_ECP.md) are supported. Avoid resonances.
For meta-GGAs, `tau='dobson'` includes the spin current in dynamic
response as in [velocity response](M3_VELOCITY_RESPONSE.md). With calibrated
weights, `tail_bounds=True` requests componentwise sensitivity intervals
for the moments and their derivatives.

## Static validation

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
atomic charge, dipole and quadrupole derivative within 2e-5. Other tests check origin
shifts, translation from atom-centered moments and RKS/UKS PBE response.
The existing GPU molecular α and β regression scripts also pass.

```bash
python -m benchmarks.atomic_response --level 5
python -m benchmarks.atomic_response --level 5 --gpu --repeats 2
python -m pytest -q tests/test_atomic_response.py tests/test_atomic_response_gpu.py
python tests/test_polar_gpu.py
python tests/test_hyperpolar_gpu.py
```
## Dynamic response and the LiF integration grid

The [12 calculations](../benchmarks/data/atomic_dynamic_orca7.json) use the
same six HF/def2-SVP molecules at 0.08 and 0.08i with tightened SCF and
response convergence. Across CPU and A100 at PySCF level 5, the largest
charge response sum is 1.57e−7. The dipole and quadrupole sums agree with
their direct AO contractions to 7.90e−7 and 4.06e−6 a.u. respectively.
Outside LiF, the maximum deviations from ORCA 7.0.0 are 2.22e−5 for atomic
dipole response and 1.89e−5 for molecular dipole response, both on real
frequency NH₂. These comparisons use ORCA's six printed atomic components.
The quadrupole response is tested independently by finite fields at zero
and by translation and AO sum rules at nonzero frequency.

For LiF, ORCA's two atomic zz values at 0.08 sum to 6.095335153. Its
`rawCartesian` result is 6.088343775837. At 0.08i the corresponding values
are 5.809487636 and 5.801946953707. The Electrolites molecular results
differ from ORCA's by less than 7.3e−8. To locate the discrepancy we
repeated the calculations within ORCA with `GridPruning 0` and varied
`IntAcc`. The [16 records](../benchmarks/data/atomic_lif_grids.json)
include all eight settings for each frequency. Each difference below uses
the atomic table and the molecular property from one ORCA job.

| IntAcc | Points | Integrated electron deficit | Atomic zz sum minus AO zz at 0.08 | At 0.08i |
|---:|---:|---:|---:|---:|
| 6.5 | 90,733 | 1.49206e−4 | 0.00699171 | 0.00754100 |
| 14 | 223,881 | 5.5892e−5 | 0.00287316 | 0.00303633 |
| 32 | 542,024 | 1.4878e−5 | 0.00077741 | 0.00081795 |
| 64 | 1,107,605 | 4.332e−6 | 0.00021409 | 0.00022510 |

The two discrepancies decrease monotonically as the electron count
improves. The AO results vary by less than 2e−8. This localizes most of the
difference to numerical integration of the partitioned response. We keep
the raw values and report the residuals without rescaling individual atoms.
This experiment alone does not establish a defect in the partition formula.

```bash
python -m benchmarks.atomic_dynamic
python -m benchmarks.atomic_dynamic --gpu
python -m benchmarks.atomic_dynamic --lif-scan
d=$(mktemp -d "$SCRATCH/atom-dynamic.XXXXXX")
python -m benchmarks.atomic_dynamic --run-orca "$d/ref" --write "$d/atomic.json"
python -m benchmarks.atomic_dynamic --lif-scan --run-orca "$d/scan" --write "$d/scan.json"
```
