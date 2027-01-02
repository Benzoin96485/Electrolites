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
