# London orbitals and restricted magnetic balance for one electron

`spinor_magnetism.one_electron` independently selects the orbital phase
and the small-component basis. The default remains
[common-gauge RKB](M6_SPINOR_MAGNETISM.md).

```python
from pyscf import gto
from electrolites import spinor_magnetism

mol = gto.M(atom="He .13 -.21 .1; H .57 .2 .98", spin=1, charge=2,
            basis="6-31g**", verbose=0)
x = spinor_magnetism.one_electron(mol, gauge='london', balance='rmb')
print(x.magnetizability, x.isotropic_ppm)
print(x.direct.isotropic, x.electronic.isotropic, x.negative.isotropic)
```

- `gauge='common'` allows `origin` in bohr. A finite basis depends on
  that choice. `gauge='london'` uses a phase for each shell and accepts
  no common origin. The working coordinates are centered at the nuclear
  charge centroid.
- `balance='rkb'` keeps the field-free kinetic factor inside the phase.
  `balance='rmb'` uses the covariant momentum with the applied field.
  Neither choice includes a nuclear magnetic moment in the basis.
- `direct` contains the explicit second derivatives and the
  normalization of the initial pair. Add `electronic` and `negative`
  to recover the total. These pieces depend on the basis convention.
  The total is an equal-population energy curvature for an isolated
  pair. Temperature-dependent population terms are outside its scope.
- `gpu=True` places the eigenproblem, response contractions, vertex
  products and returned tensors on the device. Shell construction and
  libcint integrals use the host. The moving basis increases peak memory
  because it needs raised Cartesian shells. `max_memory` is in MB.

## Derivatives

The [four-component shielding formulation](https://www.respectprogram.org/assets/pdf/article_2010-JChemPhys-132-154101.pdf#page=3)
and [Eqs. 14–16 of the magnetic-balance g-tensor paper](https://www.respectprogram.org/assets/pdf/article_2022-JChemPhys-157-164114.pdf#page=5)
give the phase and kinetic conventions. We use atomic magnetic field
units so that the uniform vector potential enters the momentum as
$\mathbf B\times(\mathbf r-\mathbf O)/2$. The nuclear vector potential
retains its factor $1/c^2$. For an AO at $\mathbf R_A$, the London phase
derivative is $P_i=-i[(\mathbf R_A-\mathbf O)\times\mathbf r]_i/2$.
The derivative of the phase shifts the applied field center from
$\mathbf O$ to $\mathbf R_A$ in the kinetic action. That action is
needed for both balance choices.

If $u$ is a field-free function and $D_i$ its linear magnetic term
inside the phase, the first derivative is $P_i u+D_i$ and the second
is $P_iP_j u+P_iD_j+P_jD_i$. Here $D_i=0$ on a large component and
on an RKB small component. The small RMB component and the kinetic
action have a Pauli contraction with
$\mathbf e_i\times(\mathbf r-\mathbf R_A)/2$ in the London gauge.
The integral construction multiplies each differentiated Cartesian
Gaussian by up to two local coordinates. Contributions raising
different monomials to the same power must be summed.

Let $W_i=H_i-\epsilon S_i$ and $W_{ij}=H_{ij}-\epsilon S_{ij}$ in
the zero-field eigenbasis. Write $P$ for the initial two-dimensional
space at energy $\epsilon$. The mean energy derivative is

$$
E_{ij} = \tfrac12 \Re\,\mathrm{tr}\big[
 W_{ij}^{PP}-S_i^{PP} W_j^{PP}-S_j^{PP} W_i^{PP}\big]
 -\Re\sum_{a\in P,b\notin P}
 \frac{(W_i)_{ab}(W_j)_{ba}}{\epsilon_b-\epsilon}.
$$

This trace avoids fixing the basis inside the doublet when the
first-order operators do not commute. A nuclear perturbation has
$S_j=0$ but retains the cross derivative of its matrix elements
with the uniform field. The signs are $\chi=-E_{BB}$ and
$\sigma=E_{B\mu}$. The shielding axes remain field first.

## Independent checks

`benchmarks.spinor_magnetic_balance` evaluates a separate three-dimensional
quadrature. It constructs the exact phase and small components pointwise
at every displaced field, uses an off-center laboratory origin for
London tests, builds the metric and Hamiltonian and diagonalizes again.
A five-point stencil on the mean energy gives the magnetizability.
The current of the two displaced states gives the nuclear derivative.
No magnetic AO integral enters this reference.

```sh
python -m benchmarks.spinor_magnetic_balance --label H2+ --balance rkb
python -m benchmarks.spinor_magnetic_balance --label HeH --grid 100 590
python -m benchmarks.spinor_magnetic_balance --label H2+ --pair 1 --step .002 --grid 100 590
python -m benchmarks.spinor_magnetic_balance --label H3 --limit --gpu
```

At $c=12$, a 0.006 field step and 75 radial by 434 angular points
per center, the largest absolute component differences are

| System | Gauge and balance | $\chi$ (a.u.) | $\sigma$ |
| --- | --- | ---: | ---: |
| H₂⁺ | common RKB | 1.87e−8 | 2.40e−10 |
| H₂⁺ | common RMB | 2.74e−8 | 2.24e−10 |
| H₂⁺ | London RKB | 1.94e−8 | 6.12e−11 |
| H₂⁺ | London RMB | 2.71e−8 | 2.26e−11 |
| H | London RMB | 2.22e−9 | 4.55e−13 |
| HeH²⁺ | London RMB | 4.13e−8 | 5.08e−10 |
| H₃²⁺ | London RMB | 1.31e−8 | 6.72e−10 |
| LiH³⁺ | London RMB | 2.39e−9 | 7.91e−13 |

H and H₃²⁺ use point moments. Other rows use a Gaussian exponent
of 4.7 bohr⁻². Increasing the HeH²⁺ grid to 100 by 590 gives
5.04e−9 and 1.34e−10. The first excited pair of H₂⁺ on this grid
at step 0.002 gives 4.28e−8 and 4.84e−11. Reducing its step to 0.001
slightly increases the error in the energy curvature to 5.42e−8.

A separate nonrelativistic check uses scalar London integrals and
one occupied spatial orbital. With $c=150,300,600$, eliminating
the $c^{-2}$ and $c^{-4}$ terms of the point-moment London RMB
results leaves absolute errors below 3.1e−14 in $\chi$ and
6.2e−13 in $c^2\sigma$ on the five molecules. This is a limit
check in a fixed basis. It does not measure basis completeness.
