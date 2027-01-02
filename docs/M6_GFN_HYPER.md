# Finite-temperature first hyperpolarizability of native GFN

`GFN.hyperpolarizability()` returns the static tensor
$\beta_{ijk}=\partial\alpha_{ij}/\partial F_k=-\partial^3 A/\partial F_i\partial F_j\partial F_k$
in atomic units. $A$ is the self-consistent electronic Helmholtz free
energy, with fixed nuclear geometry, temperature and spin electron numbers.
A pre-existing [electric field or QField](M6_GFN_QFIELD.md) stays in
the reference Hamiltonian. Only the uniform field varies. The direct
coupling acts on the solute. Its equilibrium solvent and pressure
terms follow the density.

```python
from pyscf import gto
from electrolites.gfn import GFN
from electrolites import gfn_hyper

mol = gto.M(atom="O 0 0 0; H .961 0 .015; H -.251 .927 -.06", verbose=0)
mf = GFN(mol, 2, temperature=12000.).run()
beta = mf.hyperpolarizability()
r = gfn_hyper.analyze(mf, block_size=2)
print(r.beta, r.band, r.interaction)
print(r.residuals, r.permutation_error)
```

`analyze` also returns the simultaneously calculated polarizability,
the minimum scaled curvature and the dimension of the independent
fixed-number response space. `method`, `tol`, `max_cycle`, `cutoff`
and `threshold` have the [linear solver](M6_GFN_ELECTRIC.md) meanings.
`freeze_solvent=True` holds the equilibrium solvent potential fixed in
all response orders. The pressure response stays active. GFN1/2 and
spGFN1/2 share the implementation on CPU and CUDA. The reference must
be converged and stable. The orbital gap at a FOD partition can vanish
while these thermal derivatives remain regular.

## Fixed-number adjoint

The canonical Fermi matrix and the free-energy derivative are described
by [Niklasson et al., Sections II–III](https://arxiv.org/pdf/1503.07037#page=7).
Their $n+1$ rule relates a cubic free-energy derivative to the second
density response. Below we eliminate that second linear solve by
contracting with the field adjoint. The two matrix-function derivatives
use [Rubensson, Eqs. (4.4)–(4.5)](https://arxiv.org/pdf/2306.15814#page=10).

Work in the orthonormal reference MO basis for each spin channel. Let
$P_i$ be the relaxed first density derivative, $V_i$ the AO position
operator in this basis, $K$ the second derivative of the density-dependent
interaction energy, and $T$ its third derivative. The linear solve gives

$$
 U_i=V_i+K[P_i],\quad W_i=U_i-\mu_i I,\quad P_i=Df[W_i].
$$

Here $f$ is the occupation function evaluated at the reference chemical
potential. Its derivative has elements
$Df[X]_{ab}=f[\epsilon_a,\epsilon_b]X_{ab}$. Set $\mu_i$ to the average
of $(U_i)_{aa}$ with weights $f_a(1-f_a)$, separately for each spin.
This removes the trace. When all weights vanish the response is
independent of that shift. For $A_{ij}$ use the same three first-order
solves to obtain $\alpha_{ij}=-\mathrm{Tr}(V_iP_j)$.

Differentiating again yields

$$
 P_{ij}=Df[K[P_{ij}]+T[P_i,P_j]-\mu_{ij}I]+D^2f[W_i,W_j].
$$

Take the inner product with $W_k$. On the left, the trace constraint
removes $\mu_k$. On the right, self-adjointness of $Df$ and $K$ cancels
the unknown $K[P_{ij}]$ term against the induced part of $W_k$, and
$\mathrm{Tr}(P_k)=0$ removes $\mu_{ij}$. The resulting expression is

$$
 \beta_{ijk}=-\sum_\sigma\mathrm{Tr}\big(W_k^\sigma
                     D^2 f^\sigma[W_i^\sigma,W_j^\sigma]\big)
                  -T[P_i,P_j,P_k].
$$

The first term is `band`. The second is `interaction`. Both contain
screening through the relaxed fields or densities. In the band term

$$
 D^2f[X,Y]_{ac}=\sum_b f[\epsilon_a,\epsilon_b,\epsilon_c]
                           (X_{ab}Y_{bc}+Y_{ab}X_{bc}).
$$

Real symmetric fields make the two contracted terms equal. For a repeated
pair the first divided difference uses the derivative limit. The second
difference averages the three possible endpoint recurrences with
weights equal to the squared endpoint gaps. At a common energy the
limit is $f(1-f)(1-2f)/(2(k_BT)^2)$. For a root sum of squared gaps
below $10^{-5}k_BT$ the mean occupation gives that limit with quadratic
error in the spread. `block_size` bounds the number of first orbital
indices processed together. Workspace for the contraction scales as
$O(\mathrm{block\_size}\,N^2)$.

The interaction term uses directional differentiation of the same
density functional used to build the SCF potential. It includes the
third-order charge term, the charge dependence of GFN2 D4, the
implicit SLIC charge and its adjoint, and the switched GOSTSHYP ratio
when active. Linear electrostatic solvents and quadratic interactions
still contribute through screening. Purely geometric pV work has no
field derivatives at fixed geometry. The returned array retains all
27 entries without permutation averaging. No displaced SCF or
finite-difference step enters the production tensor.

## Native controls

The [ORCA 7.0 electric properties input](https://www.faccts.de/docs/orca/7.0/manual/contents/spectroscopyproperties/electric.html)
lists `Hyperpol true` for the static dipole tensor. This experiment uses
the native GFN keywords. It records both `Hyperpol true` and
`Hyperpol true Polar true` for each of 14 reference cases. In these
ORCA 7.0.0 runs, **none of the 28 requests yielded a tensor**.

* Fourteen gas, regular-mixer or ALPB common-orbital jobs reached the
  CP-SCF solution and failed in PROPERTIES opening `calc.grid.tmp`.
  The exit status was zero.
* Two spin-polarized gas OH jobs terminated with a `CopyBlock` error
  during SCF RESPONSE, also with status zero.
* Twelve MOIST jobs rejected analytical electric response with status 55.

For each of 21 series the archive contains a center and six independent
fields $\pm h,\pm 2h,\pm 3h$ in ten directions. These are X, Y, Z, the
sum and difference of each pair and the sum of all three axes. With
$D(v)=\partial_t^2\mu(F+tv)|_{t=0}$, the diagonal entries come from
$D(e_j)$ and the mixed entries from $[D(e_j+e_k)-D(e_j-e_k)]/4$.
This sixth-order stencil reconstructs all 27 components without
imposing symmetry between the measured moment and field indices.
A separate fourth-order stencil evaluates the negative third derivative
of the total free energy in all ten directions, including the XYZ
cross term. Both use `calc.property.txt`. The tests independently
verify the stencil with a known cubic and compare repeated physical
fields reached with different step sizes.

Two independently launched sets of **1,309** jobs yielded the same
archive (SHA-256
`01e47853e8acaf1ad6de2f9f99e11379c5851d34ccac6008972549d67deb4d45`).
The table gives maximum component errors against dipole differences
and maximum directional errors against negative third free-energy
differences, in atomic units.

| Native reference | $h$ | Dipole second derivative | Energy third derivative |
|---|---:|---:|---:|
| GFN1 H₂O | .002 | 2.32e-8 | 5.54e-6 |
| GFN2 H₂O | .002 | 7.63e-5 | 4.42e-6 |
| GFN2 H₂O regular SCF mixer | .002 | 8.07e-7 | 2.77e-6 |
| GFN2 H₂O 12000 K | .002 | 4.40e-5 | 5.43e-6 |
| GFN2 H₂O ALPB | .002 | 5.47e-6 | 4.34e-6 |
| GFN1 H₂O SLIC + pV + GOSTSHYP, mixed field | .002 | 4.77e-6 | 5.96e-6 |
| spGFN2 OH SLIC, 1500 K | .0004 | 1.12e-5 | 2.11e-4 |
| GFN2 formate CPCM | .001 | 1.59e-3 | 8.49e-5 |
| GFN2 formate CPCM | .002 | 3.16e-4 | 7.21e-5 |
| GFN2 FeCl₂ 5000 K | .00005 | 6.04e-2 | 6.45e-1 |
| GFN2 FeCl₂ 5000 K | .0001 | 1.47e-2 | 1.07e-1 |
| GFN2 FeCl₂ 5000 K | .0004 | 8.02e-4 | 1.81e-3 |
| GFN2 FeCl₂ 5000 K | .0008 | 2.12e-3 | 2.84e-4 |

The smallest FeCl₂ increments amplify noise in the total energy.
The test also differentiates the relaxed polarizability along an
independent direction, with an absolute tolerance of 8×10⁻⁵ a.u.
Other checks cover exact and near orbital degeneracy by direct
rediagonalization, a fixed SLIC potential with active GOSTSHYP,
the explicit charge, SLIC and pressure cubic derivatives, and
rotation of the three-index tensor.

```bash
python -m benchmarks.gfn_hyper_orca --folder "$TMPDIR/gfn-hyper" \
  --orca "$ORCA_PATH/orca" --workers 2 --write "$TMPDIR/gfn-hyper.json"
python -m benchmarks.gfn_hyper_orca --folder "$TMPDIR/gfn-hyper"
python -m benchmarks.gfn_hyper_orca --device cuda
pytest -q tests/test_gfn_hyper*.py
```

The first command needs an empty directory and the ORCA 7.0.0
installation. Archive replay only needs the
[GFN dependencies and data](M6_GFN.md), including the optional
parameter archives for spin, ALPB and the independent xTB-COSMO tests.
