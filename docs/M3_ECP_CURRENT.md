# Optical response of scalar nonlocal ECPs

Use `ops.analyze(td, ecp_path='center')` or `ecp_path='straight'`
on real spherical, all-orbital, conventional singlet or spin-conserving
molecular TDA and full X,Y roots. Both paths use the valence density.
They follow the same paths as the [magnetic response](M3_MAGNETIC_ECP.md#phase-and-derivatives).
An explicit choice is required for these ECP calculations. For
[the simplified models](M6_STDA_ECP.md), the same keyword enables
the correction, while omitting it keeps the canonical momentum convention
used in the archived ORCA checks.

```python
from pyscf import gto, scf
from electrolites import ops

mol = gto.M(atom='I 0 0 0; O .2 0 1.89; O 1.36 .43 2.58; H 1.12 1.31 2.95',
            basis='def2-svp', ecp={'I': 'def2-svp'}, verbose=0)
mf = scf.RHF(mol).run(conv_tol=1.e-11)
td = mf.TDA().run(nstates=3, conv_tol=1.e-7)
result = ops.analyze(td, ecp_path='center')
print(result['f_velocity'], result['velocity_ecp'], result['R_velocity_cgs'])
```

`velocity_ecp` is the additive correction to the real gradient matrix
element, included in `velocity`. With `multipoles=True`, the magnetic
dipole and both higher moments use the same current. This includes ECD
and the interference terms of [one-photon absorption](M3_OPS.md).
The two prescriptions agree for the velocity dipole and the symmetric
velocity quadrupole. They can differ for the magnetic dipole, ECD and
the second-order intensity. Length dipoles and excitation energies are
unchanged. This implementation covers the expansion through second order
in photon wave vector. [Full plane waves](M3_ECP_WAVE.md) use the same
current at finite wave vector. Spin–orbit ECPs, core reconstruction
and periodic potentials remain outside scope. See [core windows and
transient absorption](M3_ECP_TRANSIENT.md) for the same current on
excited pairs and the explicit `ecp_path='canonical'` control.

## The operator

Let r and u denote bra and ket coordinates and V(r,u) a scalar nonlocal
kernel. In the real convention the dipole operator is ∇ + [r,V]. The
second term is (r−u)V. For moments of orders 0, 1 and 2 multiply V by

    integral from u to r of dz_k
    integral from u to r of (z_i−O_i) dz_k
    integral from u to r of (z_i−O_i)(z_j−O_j) dz_k

respectively, with common origin O. The path is the broken line via
the ECP center C or the direct segment. For x = r−C, y = u−C, and O = C
the first moment via C is (x_i x_k − y_i y_k)/2. The straight path
adds (y_i x_k − x_i y_k)/2. The symmetric part is unchanged. Integrating
the quadratic polynomial on each segment gives the second moment in
[the implementation](../electrolites/_ecp_current.py). Local channels
vanish exactly. AO products use the original contractions with angular
momentum raised by at most three. Shifting O by d changes the axial
moment by −d × v with v the **corrected** velocity. Applying the
correction only to v would lose that identity.

## Checks and ORCA 7.0.0 comparison

* Direct radial integration and two independent angular grids project
  the ECP kernel with Legendre polynomials. A separate Gauss integration
  along the line segments gives all three moments without the ECP
  integral engine. Cartesian and spherical contractions agree within
  2e−10 for both paths.
* For one-center Cartesian s, p and d shells with the same exponent,
  multiplying s or p by a coordinate stays within the basis. In this
  block the matrix difference r S⁻¹ H − H S⁻¹ r is exact for the
  one-electron Hamiltonian. The canonical term misses more than 0.01
  in atomic units. Adding [r,V] recovers the block to 2e−12.
* A shift of the optical origin leaves the velocity rotatory strength
  and complete second-order velocity sum invariant on restricted and
  unrestricted test roots. CPU and GPU calculations also check both
  spin sectors in full and simplified response.

The [eight native calculations](../benchmarks/data/ecp_current_orca7.json)
use RHF/def2-SVP, 28-electron cores on I and Te, NoRI, NoFrozenCore
and five singlets per calculation. They include HI, IOOH, HTeTeH and
CHFClI, each with TDA and full TDHF. The benchmark solves the explicit
response matrices and checks the five eigenvectors against the
matrix-free action before comparing properties. The ground energy
comes from the SCF block. The final single-point energy can include
the first excitation. The maximum SCF difference is 2.42e−9 Eh and
the maximum excitation difference is 1.54e−6 eV.

The table shows maximum absolute differences against the printed
spectra, keeping the valence orbitals and amplitudes identical between
operator choices. Rotatory strength units are 10⁻⁴⁰ cgs.

| Quantity | Canonical control | Via center | Straight |
|---|---:|---:|---:|
| Length oscillator strength | 2.82e−6 | 2.82e−6 | 2.82e−6 |
| Velocity oscillator strength | 5.46e−6 | 0.02350 | 0.02350 |
| Complete second-order velocity sum | 6.04e−6 | 0.02350 | 0.02350 |
| Velocity rotatory strength | 0.00536 | 1.305 | 1.21 |

For HI with full TDHF the dipole discrepancy changes from 1.19e−6 to
0.023493. For HTeTeH it changes from 2.91e−6 to 0.022437. This supports
a canonical momentum interpretation of these ORCA tables. The
commutator is required by the specified nonlocal Hamiltonian. The
comparison does not establish the accuracy of either effective model
for the all-electron molecule.

```sh
python -m benchmarks.ecp_current
python -m benchmarks.ecp_current --gpu
python -m benchmarks.ecp_current --root "$SCRATCH/optical" --orca "$ORCA_PATH/orca" --save /tmp/ecp_current.json
pytest -q tests/test_ecp_current.py
```
