# Gaussian electric and magnetic probes for closed-shell MP2

A probe can have a finite extent even if the unperturbed Hamiltonian
uses point nuclear charges. Choose `probe` for the
[EFG and contact observables](M3_MP2_EFG.md) or `magnetization` for
[spin-spin coupling](M3_MP2_SSC.md). Both default to `"point"`, including
for a reference built with Gaussian nuclei.

* `"charge"` takes the charge model from the SCF molecule at each atom.
* A positive exponent $\zeta$ in bohr⁻² sets a Gaussian probe.
* A mapping from zero-based atom indices selects either model or a
  separate exponent per atom. Unlisted atoms retain point probes.

The output records the actual `probe_exponent` per EFG site and
`magnetization_exponents` in atom order for the coupling. A zero in
these outputs denotes a point. The exponents are independent of
isotope data, nuclear g factors and nuclear quadrupole moments. This
calculation uses the nonrelativistic electronic Hamiltonian. The
perturbation leaves its zero-field terms and nuclear repulsion unchanged.

```python
from pyscf import gto, scf
from electrolites import mp2_efg, mp2_ssc

m = gto.M(atom="O 0 0 0; H 0 .76 .59; H 0 -.76 .59", basis="def2-svp",
          nucmod=gto.mole.dyall_nuc_mod)
mf = scf.RHF(m).run(conv_tol=1.e-12)
kw = dict(frozen=1, auxbasis="def2-svp-ri")
site, = mp2_efg.gradients(mf, [0], probe="charge", **kw)
pair = mp2_ssc.kernel(mf, [(0, 1)], magnetization={0: "charge", 1: 1.e8}, **kw)
print(site["rho0"], site["drho0"], pair["K_iso"]["fc_sd"])
```

## Convolved operators

For a normalized density $\rho_\zeta=(\zeta/\pi)^{3/2}e^{-\zeta r^2}$,
the unit Coulomb potential is $G=\mathrm{erf}(\sqrt{\zeta}r)/r$.
Write $F=-\nabla G$ and $H=\nabla\nabla G$. The trace of $H$ is
$-4\pi\rho_\zeta$. Thus the contraction of $-\mathrm{tr}(H)/(4\pi)$
with the relaxed number density gives the probe-averaged contact
`rho0`. Its negative traceless Hessian gives the electronic EFG.
Other nuclei contribute as point charges, as in the
[scalar EFG](M6_ELECTRIC_PC_GRAD.md). The probe follows its nucleus
at fixed width for Cartesian, directional and normal mode derivatives.
The same nuclear density derivative can serve different probe widths
through `mp2_efg.from_density`.

For one electron spin projection the contact operator is
$-\mathrm{tr}(H)/3$. The spin-dipolar operator is
$(H-I\,\mathrm{tr}(H)/3)/2$. The implementation integrates by parts
using [the magnetic field derivative](M6_MAGNETIC_PC.md).
The orbital moment couples through $F\times p$. The diamagnetic
operator uses [two finite or point fields](M3_NMR.md#spin-spin-couplings).
Both orders of the contact and dipolar cross term contribute at
the selected widths.

## Independent energies

The [real-space check](../benchmarks/mp2_gaussian_moments.py)
integrates on an unpruned level-4 grid using values and first
derivatives of the basis. For $u=\mathbf r/r$ and
$f=P(3/2,\zeta r^2)/r^3$ with the regularized lower incomplete gamma
function, it uses $F=f\mathbf r$ and the traceless Hessian
$(3f-4\pi\rho_\zeta)(uu^T-I/3)$. The two vector potentials are
multiplied directly at each grid point. Exponents 2.5 and 1.2 bohr⁻²
make finite-width effects large enough to detect in small bases.
These values are numerical controls, unrelated to physical nuclear radii.

At every displacement the check reoptimizes complex RHF orbitals or
real unrestricted orbitals in the relevant fields and recomputes
canonical doubles. Fourth-order differences use increments 0.003 bohr
and 0.003 in the electric test field. The magnetic increments are
0.004 and 0.002. Twelve cases combine water, peroxide and Cartesian
HeH⁺ with conventional MP2, RI-JK SCS, RI-J SOS and exact-SCF
same-spin RI-MP2. Each oxygen has a frozen core. The values below are
maximum absolute differences of oblique projections.

| Quantity | Maximum absolute difference | Unit |
|---|---:|---|
| Electronic EFG | 1.44e−9 | a.u. |
| Contact density | 3.24e−9 | bohr⁻³ |
| Electronic EFG derivative | 5.17e−8 | a.u./bohr |
| Contact derivative | 1.23e−7 | bohr⁻⁴ |
| SCF reduced coupling, five terms separately | 8.23e−8 | 10¹⁹ T²/J |
| MP2 change of reduced coupling, five terms separately | 1.67e−9 | 10¹⁹ T²/J |

The angular grid matters for the Cartesian d shell. For SCS HeH⁺ the
default pruned level-5 grid gives an electronic EFG derivative difference
of 8.20e−5 a.u./bohr. Retaining the full angular grid at level 4 brings
it below 3.4e−9. An independent three-center overlap of two orbitals
with a normalized s Gaussian verifies the contact matrix from exponents
0.1 through 10⁸ bohr⁻² within 1e−10. Additional tests include the
point limit, moving Gaussian charges in the reference, mixed point
and finite probes, isotope independence of K, and CPU/GPU agreement.
The native ORCA comparisons in the linked property notes refer to
point probes.

```bash
python -m benchmarks.mp2_gaussian_moments --label cart --frozen 0 --model scs
python -m pytest tests/test_mp2_gaussian_moments*.py
```

## Orbital shielding and spin-rotation

The same `magnetization` option is available to
[`mp2_shielding.kernel` and `nics`](M3_MP2_SHIELDING.md) and
[`mp2_rotation.spin_rotation`](M3_MP2_ROTATION.md).
With `atoms`, use zero-based atom indices even for reordered or repeated
selections. With `points` or NICS heights, the indices refer to the
supplied point or height order. A free probe has no charge model.
The output `magnetization_exponents` follows the order of the returned
tensors in each of these functions.

```python
from electrolites import mp2_rotation, mp2_shielding

moments = {0: "charge", 1: 1.e8}
s = mp2_shielding.kernel(mf, atoms=[1, 0], magnetization=moments, **kw)
c = mp2_rotation.spin_rotation(mf, atoms=[1, 0], magnetization=moments, **kw)
p = mp2_shielding.kernel(mf, points=[[0., 0., 1.5]], magnetization=4., **kw)
print(s["isotropic"], c["electronic_corr"], p["total"])
```

The same width applies to the magnetic moment operator, its explicit
cross term with the external field, and its London phase derivative.
The diamagnetic subtraction in the rotor uses this width with its
origin at the nucleus. The rigid rotor's nuclear term, masses, inertia
and rotational g tensor remain independent of the electronic probe.

The [independent energy test](../benchmarks/mp2_gaussian_shielding.py)
uses $A_m=m\times F$ on the same unpruned quadrature as above, with
exponent 2.5 bohr⁻². The orbital moment is $-i A_m\cdot\nabla$.
For a London orbital $\phi_j=\chi_j\exp(iB f_j)$, its matrix
element between two orbitals has derivative

$$
\int \chi_i\left[(f_j-f_i)\, A_m\cdot\nabla\chi_j+
                 \chi_j A_m\cdot\nabla f_j\right]\,d^3r.
$$

The explicit diamagnetic term is the integral of the dot product
of the two vector potentials. For electronic spin-rotation the energy
uses the local origin and omits this explicit term. The remaining
integrals use Cartesian polynomial phase expansions. Reoptimizing
complex orbitals and recomputing doubles in both relative signs of
the fields gives independent mixed slopes at increments 0.003 and
0.0015. The table shows the maximum absolute errors in 72 checks
across the twelve systems and methods above.

| Target | Gauge | SCF | MP2 change | Unit |
|---|---|---:|---:|---|
| Nuclear shielding | Common | 9.82e−7 | 2.62e−8 | ppm |
| Free probe | Common | 2.20e−6 | 1.06e−8 | ppm |
| Spin-rotation | Common | 3.93e−7 | 1.50e−9 | kHz |
| Nuclear shielding | London | 1.66e−6 | 6.21e−9 | ppm |
| Free probe | London | 1.18e−6 | 9.42e−9 | ppm |
| Spin-rotation | London | 3.51e−7 | 1.20e−9 | kHz |

```bash
python -m benchmarks.mp2_gaussian_shielding --target spin --model sos --gauge giao
python -m pytest tests/test_mp2_gaussian_shielding*.py
```
