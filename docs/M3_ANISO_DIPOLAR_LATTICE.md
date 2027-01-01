# Magnetic dipoles in a periodic crystal

`electrolites.aniso_dipolar_lattice.DipolarLattice` sums all periodic
point-dipole interactions in a three-dimensional crystal. It gives the
energy and local fields for cell-periodic moments, complex tensors at
general wavevectors, linear instabilities and a nonlinear molecular field
at zero wavevector.
See [spin waves](M3_ANISO_SPIN_WAVE.md) for periodic exchange, local
quantum fluctuations and magnetic neutron intensities.

[ORCA 7 POLY_ANISO](https://www.faccts.de/docs/orca/7.0/manual/contents/spectroscopyproperties/poly_aniso.html)
uses `COOR` with declared interacting pairs. The [finite cluster
calculation](M3_POLY_ANISO_SYMMETRY.md) covers that setting. The
periodic sum, sample shape and wavevector analysis are independent
extensions. Local states may come from [spin–orbit wavefunctions](M3_ANISO.md).

## Example

```python
from electrolites.aniso_dipolar_lattice import DipolarLattice
from electrolites.aniso import CrystalCell
from benchmarks.aniso_dipolar_lattice import mnf2

cell = CrystalCell([17.319, 17.319, 12.388, 90., 90., 90.])
crystal = DipolarLattice(cell, [[0., 0., 0.], [.5, .5, .5]],
                         demagnetization=[.5, .5, 0.])
print(crystal.uniform([[0., 0., 20.]]*2).field_t)
s = mnf2()
print(s.critical_temperature(.05, 10.).projector)
ordered = s.weiss().stationary(.2, spin=[[0., 0., 5.], [0., 0., -5.]])
print(ordered.local_moment_mu_b, ordered.internal_energy_cm)
```

The [crystal cell](M3_ANISO_CRYSTAL_AXES.md) matrix $A$ has direct
vectors as columns in Å. Supply one **row** of fractional coordinates
$u_i$ per site. Sites must be distinct modulo translations. Alternatively
`DipolarLattice.from_centers(cell, centers)` takes Cartesian
`aniso.Center.position` values in **bohr**, with each model truncated to
`nstates`. A cut through a degenerate level is rejected. The moment
operator is always $-(L+g_e S)$ in Bohr magnetons, including its orbital
part. A center's custom exchange operators do not enter.

## Energy, lattice phases and shape

Use the cell convention $m_j(n)=m_j\exp(2\pi i\,q^T n)$ with integer
translation $n$ and $q$ in reciprocal lattice units. `tensor(q)` returns
blocks with axes (site, site, Cartesian, Cartesian) in Å⁻³,

$$
D_{ij}(q)=\sum_n' e^{2\pi i q^T n}
\left(\frac{\mathbf 1}{r^3}-\frac{3\mathbf r\mathbf r^T}{r^5}\right),
\qquad
\mathbf r=A(n+u_j-u_i).
$$

The prime omits only $n=0,i=j$. A shift $u_i\mapsto u_i+l_i$ by integer
cells multiplies block $(i,j)$ by $e^{2\pi i q^T(l_i-l_j)}$. This
unitary change leaves all eigenvalues invariant. Reciprocal lattice
translations of $q$ leave the tensor unchanged. For a convention
with phases on **site positions**, the corresponding cell amplitudes
are $m_j=e^{2\pi i q^Tu_j}\tilde m_j$.

`couplings_cm(q)` multiplies $D$ by `aniso.DIPOLAR` times the cube of
the bohr in Å. Denote this energy tensor by $C$. For repeated real
moments in μB, `uniform` returns the energy per cell in cm⁻¹ and
fields at each site in T,

$$
E=\tfrac12\sum_{ij}m_i^T C_{ij}(0)m_j,\qquad
B_i=-\sum_j C_{ij}(0)m_j/(\mu_B/hc).
$$

There is no one-half in the field. Internally, `aniso.MUB_CM` is the
conversion from one Bohr magneton times one tesla to cm⁻¹.

### Ewald sum

The split, reciprocal factor and self term follow the dipole
[Ewald formulation in Cerdà et al., Sec. II](https://arxiv.org/pdf/0805.4783#page=5).
For clarity the tensor and phase conventions here follow directly
by applying $-\nabla\nabla^T$ to $1/r$ and splitting it into
$\mathrm{erfc}(\eta r)/r$ and $\mathrm{erf}(\eta r)/r$.

* In real space, let $s=\eta r$, $h=2s e^{-s^2}/\sqrt{\pi}$ and
  $b=[\mathrm{erfc}(s)+h]/r^3$. Use
  $b\mathbf 1-[3b+2s^2h/r^3]\mathbf r\mathbf r^T/r^2$ with the
  same phase as in the original sum.
* Poisson summation selects $p=2\pi A^{-T}(g-q)$ for integer $g$.
  Sum the nonzero modes
  $(4\pi/V)e^{-p^2/(4\eta^2)}(p p^T/p^2)
  \exp[i p^T A(u_j-u_i)]$, with cell volume $V$.
* On every diagonal site block subtract
  $4\eta^3\mathbf 1/(3\sqrt{\pi})$, the smooth self contribution
  from the Taylor series at the origin.

The default `eta_inv_angstrom` is $\sqrt{\pi}/V^{1/3}$ and the default
dimensionless `cutoff` is 6. The two spheres have radii
`cutoff` divided by η and `cutoff` times $2\eta$, respectively.
Bounds obtained from inverse-basis row norms include all integer
vectors after shifting the sphere center by up to half a cell.
`max_points` bounds each enclosing grid. The cutoffs are numerical
parameters. Verify convergence by changing the split and enlarging both
spheres, especially for skewed or anisotropic cells.

At reciprocal zero add $4\pi N/V$ to **every** site pair, with
$N$ the Cartesian demagnetization tensor normalized to trace one.
This is the surface field of an ellipsoid with uniform macroscopic
magnetization. See [Garanin and Chudnovsky, Eqs. (12)–(16)](https://arxiv.org/pdf/0805.1433#page=3)
for the uniaxial case. Choices include `'sphere'` (default, $N=I/3$),
a diagonal or full positive semidefinite symmetric tensor, and
`'periodic'` to omit the surface term. The latter convention has zero
trace for $N$ and is distinct from any finite ellipsoid. A compensated
cell has no shape contribution. For nonzero $q$, the shape setting drops
out. As $q$ approaches zero, the omitted reciprocal mode reappears as
$4\pi\hat k\hat k^T/V$ with $k=A^{-T}q$. This directional limit can
differ from the exact zero-wavevector answer.

## Local quantum response

Supply `models` or use `from_centers` for response. Each site contains
a single positive partition function. At zero field and vanishing
local moment let $R_i$ be its exact static moment response to a
conjugate energy field coupled as $-h_i^T m_i$. The thermal divided
differences include off-diagonal matrix elements within degenerate
spaces. With block diagonal $R$, the linearized equation is
$m=-R C(q)m$. `instability(temperature, q)` diagonalizes the Hermitian
matrix $-R^{1/2}C(q)R^{1/2}$. It maps the leading eigenvectors back
with $R^{1/2}$ and orthonormalizes their span. Use `projector` for
degenerate modes. `critical_temperature(low, high, q)` finds a crossing
of the largest eigenvalue through one in a supplied bracket.

These operations test a specified wavevector and continuous instability
of the disordered solution. The leading mode need not have equal
amplitudes on all sites. Real modulations combine $q$ and $-q$.
Determining a global ordered ground state would require additional
wavevectors and constraints. At zero wavevector `weiss()` returns
the [nonlinear solver](M3_ANISO_WEISS.md) with `operator='moment'` and
feedback $J=-C(0)$. Its `spin`, `spin_modes` and initial seeds now
refer to physical moments in μB. An enlarged magnetic cell can represent
commensurate order. The calculation includes no intersite exchange,
short-range correlations, domains, retardation or sample-end fields.

## Reproduction and physical controls

```sh
python -m benchmarks.aniso_dipolar_lattice
python -m pytest -q tests/test_aniso_dipolar_lattice.py tests/test_aniso_weiss.py
```

**Cubic lattice.** [Johnston, Table II](https://arxiv.org/pdf/1505.00498#page=13)
tabulates the **field** tensor $-a^3D$ for one simple cubic site. The
x, y, z components at (½, 0, 0) are −9.687443, 4.843722, 4.843722.
At (½, ½, 0) they are −2.676789, −2.676789, 5.353577. All agree
with the tabulated values within 0.0001. Both the sphere at zero
wavevector and (½, ½, ½) vanish to numerical precision.

**MnF₂.** For [Johnston, Eqs. (97)–(98)](https://arxiv.org/pdf/1505.00498#page=27)
put Mn at the origin and body center. The conventional (0, 0, 1)
ordering pattern has **opposite** moments within our cell and repeats
at cell $q=0$. With the printed ratio $c/a=0.6793$ the z components
of $-a^3D$ are 4.321694 for equal moments and 13.863254 for the
staggered mode, compared with 4.3219 and 13.8639. Taking the ratio of
the listed lengths 3.3103/4.8734 gives 4.323430 and 13.866415.
The easy c axis agrees with experiment. At 5 μB the first geometry
gives staggered fields ±0.555401 T. The dipolar molecular-field
instability for $S=5/2,g=2$ occurs at only 0.87050 K. The
[experimental ordering scale near 67 K](https://arxiv.org/pdf/1505.00498#page=17)
requires interactions beyond this dipolar model.

**Mn₁₂ acetate.** Use the [body-centered tetragonal geometry and
theoretical fields](https://arxiv.org/pdf/0805.1433#page=3) with
$a=b=17.319$ Å, $c=12.388$ Å, $S=10$, $g=2$. Each moment is +20 μB
along z. With $\bar D_{zz}=-V\sum_j D_{ij,zz}(0)$ the shape comparison is

| Shape | Diagonal of N | Reduced field | Local field (mT) |
|---|---|---:|---:|
| Sphere | (⅓, ⅓, ⅓) | 2.156028 | 10.7623 |
| Long needle | (½, ½, 0) | 10.533608 | 52.5809 |
| Thin plate | (0, 0, 1) | −14.599133 | −72.8749 |

The theory reports 2.155 for a sphere and 10.53 for a cylinder,
or 52.6 mT. The [measured saturated field](https://arxiv.org/pdf/0810.4614#page=3)
is 51.5 ± 8.5 mT. A direct spherical sum of unscreened dipoles at radii
100, 250, 500, 1000 and 2000 Å gives 2.14424, 2.15615, 2.16201,
2.15551 and 2.15609. Shell convergence is nonmonotonic.

**Low symmetry and wavefunctions.** The tests fold the wavevector
(⅓, ½, 0) in a triclinic lattice into a 3 × 2 × 1 supercell,
check complex phases under site shifts, vary η by factors 0.43 and
2.1, and differentiate the uniform energy. A separate test puts
two [CAS(5,4) NH₂ doublets](M3_ANISO_ESEEM.md) in an **artificial**
triclinic packing. At 50 mK the dimensionless feedback is 0.12600
at zero wavevector and 0.22159 at (⅓, ½, 0). The finite-field test
reconstructs the density matrices from the local fields and checks the
molar susceptibility against independent field differences.
