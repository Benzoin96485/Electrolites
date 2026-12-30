# Second derivatives of an isodensity cavity (C02)

Use [ISODENSITY](M3_CAVITY_TERMS.md#isodensity-cavity) to project
a grid of spherical anchors onto the contour of the total electron
density. The results on this page concern the local derivatives of
**one fixed set of stationary projections**. A change in this set
can make even the energy discontinuous.

## Geometry and density as independent variables

```python
import numpy as np
from pyscf import gto, scf
from electrolites import drop, isodensity_hessian as iso

mol = gto.M(atom='O 0 0 .12; H 0 .77 -.47; H .1 -.75 -.46',
            basis='sto-3g', verbose=0)
dm = scf.RHF(mol).run().make_rdm1()
s = drop.for_molecule(mol, 50, method='ISODENSITY', dm=dm)
vol = iso.volume_derivatives(s)
area = iso.surface_derivatives(s, area=np.ones_like(s['area']))
print(vol['volume'], vol['gradient'], vol['hessian'].shape)
print(area['response'](.01*dm))
```

`surface_derivatives` accepts the same fixed adjoint weights as
`drop.Surface.pullback` for point coordinates, normals, area, switch,
inverse Gaussian width (`exponent`) and mean curvature. It differentiates
the **linear functional** with those coefficients. For a nonlinear
functional, include changes in its coefficients as well.
`volume_derivatives` includes these product terms and motion of the
nuclear centroid in the discrete divergence formula.

The independent variables $Z=(X,P)$ are Cartesian nuclear coordinates
in bohr and the total AO density matrix. Pack $P$ in lower-triangle
order with $P_{ii}$ on the diagonal and $P_{ij}+P_{ji}$ below it.
The gradient of a scalar with respect to a packed density entry
is then the corresponding element of a symmetric AO matrix.
`gradient` and `hessian` have shapes `(atom,3)` and `(atom,atom,3,3)`.
`fock` and `fock1` have shapes `(AO,AO)` and `(atom,3,AO,AO)`.
`response(dP)` returns the density derivative of `fock` applied to
an AO density change, allowing leading batch indices. It uses the
array backend of the perturbation. `density_kernel` is its dense
matrix in the packed coordinates. `surface_derivatives` also returns
the Jacobian of each surface quantity, with $Z$ as the last axis.

### Projection equations

[Wittmann's article](https://doi.org/10.1021/acs.jctc.6c01905) and
[supporting information](https://doi.org/10.1021/acs.jctc.6c01905.s002)
give the level set and its first density and nuclear derivatives
(Eqs. 5–22 and 49–54). The following second-order extension is for
the discretization implemented here. It uses the same
[DROP projection](https://doi.org/10.26434/chemrxiv.15003893/v2) and
[branch and switching conventions](M3_CAVITY_TERMS.md#branches-of-the-projection)
as the energy, including the distinction between `DROP`, `ORCA7` and
`MOIST2`. We have the DROP article. Its supplementary gate definitions
remain unverified.

At the converged closest point $r$ of anchor $a$, let $y=(r,\lambda)$.
With $S=-\log(\rho/\rho_0)$ the equations are

$$
 B(y,Z)=(r-a+\lambda\nabla S,\ S)=0,\quad
 K=B_y=\begin{pmatrix}I+\lambda\nabla^2S&\nabla S\\\nabla S^T&0\end{pmatrix}.
$$

The logarithm gives the same surface geometry and tangent curvature
as $1-\rho/\rho_0$. We solve $K\,dy=-B_Z\,dZ$. For the second
derivative we evaluate the quadratic variation of $B$ with this
first-order motion and zero second-order motion of $y$, then solve
with the same $K$ and the negative residual. The numerical search for
the roots never enters these derivatives.

Each group of $k$ projections of one anchor has $4+20k$ local
variables $u$. The first four are $a$ and its switch. The others
are fixed-point density derivatives through spatial order three
at each projection. For $|\beta|\le 2$, the change of the density
coefficient of order $\beta$ at a moving point includes

$$
 d^2\rho_\beta(r)=d^2_Z\rho_\beta+
 2\,d_Z\nabla\rho_\beta\cdot dr+
 dr^T\nabla^2\rho_\beta\,dr+\nabla\rho_\beta\cdot d^2r .
$$

This requires **fourth** spatial derivatives of the AOs. A moving
AO center contributes the negative spatial derivative on that AO.
The [implementation](../electrolites/_isodensity_surface.py) uses
the full product rule on both AOs. With $T=u_Z$ and central
surface weights $w$, it accumulates

$$
 w^T\Gamma_{ZZ}=T^T(w^T\Gamma_{uu})T+(w^T\Gamma_u)u_{ZZ}.
$$

The second term contains the anchor switch, basis-center Hessian
and mixed basis-density terms. All branches share their anchor
variables. Closed gates in the softmax still affect the other
branches. MOIST2 removes a closed gate before compositing. The
implementation records such removals separately from missing
stationary points.

For a single normalized primitive $s$ Gaussian of exponent $a$
and occupation $n$, one has $r^2=\log[n(2a/\pi)^{3/2}/\rho_0]/(2a)$
and $d^2V/dn^2=\pi(1/(4ar)-r)/(a n^2)$.
[Tests](../tests/test_isodensity_surface.py) check this limit,
translations, all six surface Jacobians, joint geometry and density
perturbations, and competing projections of two diffuse He centers.

## Fixed-density energies, forces and reaction fields

`fixed_derivatives(dm, solvent=s, load=p)` takes an isodensity
`moist.Continuum` or `pressure.Pressure`, or both on the same cavity.
The models are rebuilt at `dm`, the total AO density or two spin blocks.
For example,

```python
from electrolites import moist, pressure

water = moist.Continuum(mol, 'C-PCM', 78.4, cavity='ISODENSITY', lebedev_order=11)
load = pressure.Pressure(mol, pv=10., gostshyp=40., lebedev_order=11,
                         surface_discretization_method='ISODENSITY')
fixed = iso.fixed_derivatives(dm, solvent=water, load=load)
print(fixed['energy'], fixed['fock1'].shape)
```

The returned derivatives include **only the model energies**.
`hessian` is $E_{XX}$, `fock1` is $E_{XP}$ and `response` applies
$E_{PP}$. They all include response of the projected contour to
their independent variables. `surface_curvature` gives the $3N\times 3N$
block from the weighted second derivative of the contour alone.
For $pV$ we differentiate the volume above. For GOSTSHYP the variation
also acts on the integrals, pressure amplitudes, regularized reciprocal
and area switch of the [implemented energy](M3_PRESSURE.md).
The same differentiable expression is used for spherical and
Cartesian bases. These two pressures can be applied independently.

### Continuum response

Write the [MOIST equations](M3_MOIST.md) as $R(q,Z)=0$ with
surface charges $q$ and solute potential $v$. Set
$L=q^Tv/2-y^TR$ and solve $R_q^T y=v/2$ at the reference.
For each direction $u$ solve $R_q q_u=-R_Z u$.
The reduced second derivative is the bilinear second variation of
$L$ along $(u,q_u)$ and $(w,q_w)$ with $y$ fixed. This eliminates
$q_{uw}$. The [model contractions](../electrolites/_isodensity_models.py)
include the following terms.

* C-PCM and COSMO give $-f b^T S^{-1}b$ in addition to derivatives
  weighted by the central adjoint, with $b=dv-(dS)S^{-1}v$ and
  single layer $S$.
* IEF-PCM and SS(V)PE include product derivatives with
  $W=D\,\mathrm{diag}(A)$. SS(V)PE also differentiates $SW^T$.
* LPB and NLE differentiate both Coulomb and screened layers and
  the additional linear solves, including the NLE correlation term.
* DPCM and SLIC need the solute normal field as well as the potential.
  SLIC differentiates its nonlinear interface law twice. At zero
  dielectric contrast both models give zero derivatives.

[Pair derivatives](../electrolites/_isodensity_operators.py) use
$t=|r_i-r_j|^2,\ e=\xi_i^{-2}+\xi_j^{-2}$ and $x=e^{-1/2}$.
The kernel identity
$K_e=\kappa^2K/4-x^3\exp(-x^2t)/\sqrt\pi$ follows from the screened
Poisson equation. It provides width derivatives and, with the
radial Laplacian, $K_{ttt}$ for differentiating the double layer
$-2K_t(r_i-r_j)\cdot n_j$. Near coincidence the regular solution
in powers of $t$ avoids subtractive cancellation. The diagonal
terms use the implemented switch and mean curvature. Pair Hessians
are contracted in blocks with the adjoint. This avoids a stored
matrix derivative per perturbation. [Solute derivatives](../electrolites/_isodensity_integrals.py)
include center, normal and width motion, AO integral derivatives and
the explicit AO density factors, with point or Gaussian potentials.

The optional [cavitation and dispersion correction](M3_CAVITY_TERMS.md)
uses a separate accessible sphere grid. `nonelectrostatic.solvation(...,
hessian=True)` differentiates its area switches twice with radii and
solvent inputs held fixed. This follows the implementation of
[García-Ratés and Neese](https://doi.org/10.1002/jcc.26139) described
on that page, including the convention for the accessible area.
It contributes no density derivatives. Arbitrary callback energies
and frozen or nonequilibrium media are excluded.

[Fixed-density tests](../tests/test_isodensity_models.py) perturb a
non-idempotent matrix and the geometry simultaneously, comparing
both energy curvature and the change of gradients and Fock matrices
at steps 0.002 and 0.001. [Layer tests](../tests/test_isodensity_operators.py)
also include coincident points. For water/STO-3G with 50 anchors per
atom the maximum absolute CPU–A100 difference in the fixed nuclear
Hessian over the eight continua (both potential conventions), both
pressures and their combination with C-PCM was $2.6\times10^{-13}$
hartree/bohr². Host processing includes the density Taylor coefficients,
weighted curvature, layer derivatives and dense packed Hessian.
The solvent operator solves follow the backend of the model. The
packed response needs memory of order $n_\mathrm{AO}^4$ in addition
to grid-pair tables and the surface Jacobian. Use small molecules
and set `max_memory` in MB.
