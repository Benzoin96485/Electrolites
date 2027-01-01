# Magnetic curvature of a one-electron Dirac doublet

For one electron, average the energies of the two adiabatically continued
members of a Kramers pair. The resulting curvature is well defined even
when the two first derivatives split. The ground doublet is the default.

```python
from pyscf import gto
from electrolites import spinor_magnetism

mol = gto.M(atom="He 0 0 0; H .1 .05 1.2", charge=2, spin=1,
            basis="cc-pVDZ", verbose=0)
x = spinor_magnetism.one_electron(mol, atoms=[1, 0], magnetization="charge")
print(x.energy, x.separation, x.residual)
print(x.magnetizability, x.isotropic)
print(x.atoms, x.shielding, x.isotropic_ppm)
print(x.negative.magnetizability, x.electronic.ppm)
```

`pair` is a zero-based electronic doublet. `atoms` selects real nuclear
indices in output order. The nuclear magnetization follows the nuclear
charge by default. `"point"` sets the inverse-width parameter to zero
and a positive real number chooses a Gaussian exponent in bohr⁻². This
does not change the electrostatic nuclear model. The default common
origin is the center of nuclear charge, in bohr. `gpu=True` uses CUDA
for the dense solve, transformations, and sums. No ERIs are required.

`magnetizability` is a Cartesian tensor in atomic units. `shielding` is
dimensionless, with axes (nucleus, applied field, nuclear moment).
`ppm` multiplies the latter by $10^6$. Isotropic properties are traces
divided by three. The bare nuclear Zeeman energy is excluded. The
pair populations remain equal, so there is no Curie contribution from
thermal repopulation of the two levels. For a linear Zeeman experiment
or magnetic hyperfine parameters see [spinor_doublet](M6_SPINOR_DOUBLET.md).

For moving phases or a field-dependent small component see
[London orbitals and restricted magnetic balance](M6_SPINOR_MAGNETIC_BALANCE.md).
Both use the same labels, units and tensor order.

## Common-gauge restricted kinetic balance

This calculation holds the zero-field basis fixed. The uniform-field
and nuclear-moment vertices in atomic units are

$$
V_B=\tfrac{c}{2}(\mathbf r-\mathbf O)\times\boldsymbol\alpha,\qquad
V_m=c^{-1}\mathbf F_k\times\boldsymbol\alpha .
$$

$\mathbf F_k=-\nabla_r G_k$ with $G_k=1/|\mathbf r-\mathbf R_k|$
or its Gaussian convolution. The nuclear vertex includes the
electromagnetic $1/c^2$ prefactor relative to the bare current.
No isotope-specific nuclear magnetic moment is needed.

Write $W_{a,ji}=\langle j|V_a|i\rangle$ and $g_j=E_j-\epsilon$.
The two signs below follow from minus the second uniform-field
derivative and plus the mixed derivative of the electronic energy.
The two perturbation orders cancel the population factor of one half.

$$
\chi_{ab}=\Re\sum_{i\in P,j\notin P}
 W_{B_a,ji}^* W_{B_b,ji}/g_j,\qquad
\sigma_{k,ab}=-\Re\sum_{i\in P,j\notin P}
 W_{B_a,ji}^* W_{m_{kb},ji}/g_j .
$$

`electronic` and `negative` separate virtual sectors using the
$-c^2$ boundary. A lower electronic state of an excited pair has a
negative denominator but still belongs to the electronic sector.
There is no explicit quadratic vertex in this fixed-basis Dirac
Hamiltonian. For hydrogen 1s, almost the entire magnetizability is
from the negative sector. Omitting it changes the physics.

The finite basis can retain common-origin dependence. Moving the
molecule and origin together leaves the tensors unchanged. At an
inversion center, moving only the origin by $a$ changes $\chi$ by
$[a]_\times K_0 [a]_\times^T/4$, where $K_0$ is the static
[current response](M6_SPINOR_SPECTRUM.md). This identity is tested for
each virtual-space choice, separately from rotation covariance.

## Independent checks

`benchmarks.spinor_magnetism` constructs the magnetic matrices again
using spherical-spinor integrals `cg_sa10sp` and `sa01sp`, a
nonorthogonal generalized eigenproblem and explicit sums. It also
diagonalizes in four displaced fields per direction. Differentiating
the two-state trace of each moment tests all tensor elements without
following either partner by its eigenvector phase.

On H, H₂⁺, HeH²⁺, H₃²⁺ and LiH³⁺, both lowest pairs, two
magnetization models and $c=12$, the largest CPU/A100 deviations from
the independent electronic and negative contributions were $8.3\,10^{-14}$
for $\chi$ and $1.3\,10^{-15}$ for $\sigma$. Five-point field derivatives
with step $2\,10^{-4}$ agreed within $8.9\,10^{-11}$ and
$1.1\,10^{-11}$ respectively.

For a point-charge hydrogenic ion set $c=137.035999139$ and compare
with [Stefańska, Eqs. (1)–(7)](https://arxiv.org/pdf/1606.09489#page=4)
for $n=0,\kappa=-1,|\mu|=1/2$ and [Table 1](https://arxiv.org/pdf/1606.09489#page=6).
The numerical value in units of $\alpha^2 a_0^3$ is the atomic-unit
magnetizability. The optional `--exact` calculation uses `mpmath` for
the hypergeometric expression. All nine selected table values agree to
relative $5\,10^{-13}$. The independent shielding formula is
[Stefańska and Szmytkowski, Eq. (3.39)](https://arxiv.org/pdf/1102.3853#page=11)
and requires $\sqrt{1-(Z/c)^2}>1/2$ for the point dipole. This limit
matters for the heaviest ions.

A third check solves two radial Sternheimer equations with no molecular
integrals. The M1 angular factor acting on the upper 1s spinor is
$(n_z\,\boldsymbol\sigma\cdot\mathbf n-\sigma_z)\Omega_{-1}$
for unit radial vector $\mathbf n$. Its 1s angular projection
is $-2/3$, with squared length $2/3$ before projection. Thus
$\kappa=-1,2$ enter with weights $4/9,2/9$. The uniform radial source
couples large and small components with $cr/2$ and the nuclear
source with $1/(cr^2)$. A bordered solve removes the occupied radial
function only in the first channel.

```sh
python -m benchmarks.spinor_magnetism
python -m benchmarks.spinor_magnetism --pair 1 --gpu
python -m benchmarks.spinor_magnetism --ions 1 2 5 10 20 40 60 80 90 --n 84 --low -5 --high 16 --exact --gpu
python -m benchmarks.spinor_magnetism --ions 1 40 80 90 --n 120 --low -5 --high 24 --gpu
```

The 1s tests use uncontracted s and d Gaussians with exponents from
$Z^2 10^{\rm low}$ to $Z^2 10^{\rm high}$. The large upper limit
exercises the point-dipole singularity. The radial solver uses symmetric
equilibration. The molecular solver checks the residual of the
initial pair and, when needed, corrects it with a bordered inverse
iteration. A rank-two unitary reflection transports the complementary
eigenvectors. The residual tolerance and orthogonality checks still
apply. At $Z=80$ with 120 exponents the A100 initial residual
$2.54\,10^{-4}$ fell to $4.33\,10^{-11}$ in two corrections.

| Z | $\chi$ | Shielding, ppm | Relative error of $\chi$ | Relative error of $\sigma$ |
|---|---:|---:|---:|---:|
| 1 | −0.49996450 | 17.75300 | 5.37e−10 | 1.47e−12 |
| 40 | −2.7743708e−4 | 896.53175 | 5.14e−10 | 2.32e−11 |
| 80 | −4.4462456e−5 | 3984.53201 | 4.26e−10 | 2.36e−8 |
| 90 | −2.8599844e−5 | 6417.29104 | 3.90e−10 | 7.05e−7 |

The errors use unrounded values for the last A100 command. In the
same basis the full spinor and radial solves agree to relative
$1.6\,10^{-13}$ for magnetizability and $9.6\,10^{-12}$ for shielding.
At $Z=90$ a radial-only check with 184 exponents and upper limit
$10^{39} Z^2$ reduces the shielding error to $1.2\,10^{-10}$.
This convergence is specific to the point model. Finite nuclear
charge and magnetization are essential for a physical heavy-ion
comparison.
