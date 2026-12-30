# Stationary double hybrids on Kohn–Sham orbitals (D03)

[OODH](../electrolites/oodh.py) optimizes the **total** energy of a
specified generalized Kohn–Sham (GKS) functional plus scaled, optionally
regularized DF-PT2. All components use the current orbitals. The original
[two-step double hybrids](M2_DH_MGGA_RSH_GRAD.md) still evaluate PT2 on
the self-consistent GKS determinant. Neither calculation changes the
definition of the other.

## Using the solver

```python
from pyscf import gto
from electrolites import oodh

mol = gto.M(atom='N 0 0 0; H .04 .82 .62; H -.03 -.83 .66',
            spin=1, basis='def2-svp', verbose=0)
oo = oodh.pbe_qidh(mol, auxbasis='def2-svp-ri',
                   jkfit='def2-universal-jkfit', gpu=False)
oo.conv_tol_grad = 1.e-8
oo.kernel()
if not oo.converged:
    raise RuntimeError(oo.grad_norm)
print(oo.e_initial, oo.e_tot, oo.e_ref, oo.e_os, oo.e_ss)
print(oo.dipole(unit='AU'), oo.gradient())
```

- Set `gpu=True` for GPU4PySCF. The host implementation needs only
  PySCF. `jkfit=None` keeps conventional Coulomb and exchange integrals.
  The perturbation always uses a correlation fitting basis. Set
  `unrestricted=True` for a spin-unrestricted closed-shell control.
- `e_initial` includes PT2 evaluated at the starting determinant.
  `kernel()` returns the scaled PT2 energy at the last iterate, as in
  [OOMP2](M3_OOMP2.md). `e_tot` includes nuclear repulsion. Supply
  `kernel(mo_coeff)` to restart with orthonormal occupied-first orbitals.
  The maximum independent orbital gradient per spin is `grad_norm`.
- `make_rdm1()` gives the AO derivative with respect to the one-electron
  Hamiltonian, summed over spins for RKS or split into two blocks for
  UKS. The dipole includes the nuclei. `gradient()` returns dE/dR in
  Eh/bohr as a host array. Properties require convergence.
- For a different functional, construct an RKS or UKS object with all
  its exchange and semilocal correlation coefficients already applied.
  Supply the PT2 weights exactly once. For example, the following is
  an explicitly defined damped, spin-scaled variant.

```python
from pyscf import dft
ks = dft.UKS(mol, xc='0.53*HF + 0.47*B88, 0.73*LYP')
ks.small_rho_cutoff = 0.
ks.run(conv_tol=1.e-12)
model = oodh.OODH(ks, auxbasis='def2-svp-ri', c_os=.32, c_ss=.17,
                  kappa=1.1, frozen=1)
model.kernel()
```

`OODH.from_double_hybrid(dh)` carries over the actual spin weights,
KS reference, auxiliary basis and leading frozen orbitals from a completed
`dhdft.DoubleHybrid`. Its original `dh.e_tot` remains available. This
also preserves that driver's numerical precision for the parameters.
For a range-separated XC string with nondefault omega on GPU, apply
`electrolites.xc_omega.apply()` **before** the KS calculation.
`DoubleHybrid` already does this.

## Energy and derivatives

For a real determinant with integer occupations, write
$E=E_\mathrm{GKS}(D)+c_\mathrm{os} E_\mathrm{os}+c_\mathrm{ss} E_\mathrm{ss}$.
At every trial step form the GKS potential at $D$ and diagonalize its
Fock matrix separately within frozen occupied, active occupied and
virtual subspaces of each spin. Include rotations between the first
two subspaces in the variational optimization. With spin orbitals and
a positive pair gap $d=\epsilon_a+\epsilon_b-\epsilon_i-\epsilon_j$,

$$
E_2=-\tfrac14\sum_{ijab} c_{ij}
  |\langle ij\Vert ab\rangle_{\rm DF}|^2 R(d)/d.
$$

The options for $R$ are 1, $(1-e^{-\kappa d})^2$, $1-e^{-\sigma d}$
and $1-e^{-s_2 d^2}$. The argument `sigma2` is $s_2$,
the coefficient multiplying $d^2$ directly. Supply at most one damping
parameter. The [regularization checks](M3_OOMP2_REGULARIZATION.md)
cover the gaps, spin factors and divided differences shared with
[orbital-optimized MP2](M3_OOMP2.md). There are no singles.

The nonquadratic XC functional contributes the actual energy returned
by the KS integration. The half-trace expression appropriate for
Hartree–Fock alone would give the wrong objective. Contracting the PT2
energy derivative with respect to the Fock matrix gives a density $P$.
The orbital derivative contains both the direct variation of the
three-index integrals and the action of the Hartree, exact-exchange and
semilocal XC kernels on $P$. Every response uses the **current**
determinant, including the current tau density for a meta-GGA.

For a nuclear derivative at stationarity the explicit XC term at fixed
AO density matrices is the derivative of

$$
E_{\rm xc}^{\rm grid}[D]+V_{\rm xc}^{\rm grid}[D]:P.
$$

The AO derivatives therefore use $v+fP$ for $D$ and $v$ for $P$.
[The integration routine](../electrolites/_td_grid.py) includes motion
of centers and quadrature weights by default. `grid_response=False`
holds the grid fixed and changes the derivative. The remaining terms
are the one-electron, overlap, J/K, nuclear, three-center and metric
derivatives. Range separation acts on the appropriate exchange
integrals as well as the XC kernel. For finite differences disable
density-based grid pruning so the displaced meshes contain the same
points.

## Scope

The real molecular solver accepts LDA, GGA, tau meta-GGA and compatible
range-separated KS parts. Nonlocal correlation, dispersion wrappers,
scalar-relativistic transformations, solvent, QM/MM, fractional
occupations, arbitrary frozen lists and RO-KS are outside this model.
The gradient requires exact J/K or joint J/K fitting. A small gradient
is a stationarity test. Multiple orientations, broken spin symmetry,
saddle points or small pair gaps can matter. Compare starts and monitor
the returned residual. A change of functional or grid requires a fresh
calculation.

## The O₂⁺ curve

[Sancho-García et al. (2016)](https://doi.org/10.1021/acs.jpca.6b00994),
[accepted manuscript pp. 5–6 and 9](https://rua.ua.es/server/api/core/bitstreams/465e3d8c-01b5-4ca4-b908-b6b57c169b8c/content#page=5),
give the QIDH coefficients $a_x=3^{-1/3}$ and $c=1/3$, and describe
the ordinary KS and optimized orbitals. Equation (1) fixes the
coefficients. For the optimized variant we take the total-energy
stationarity statement literally, varying **one** determinant throughout
the GKS and perturbative terms. The prose also distinguishes separately
calculated orbitals. We test that ambiguity with an additional energy
using the original KS energy plus only the final optimized PT2 term.
This is a diagnostic quantity. No equivalence to the full internal
algorithm of ORCA 3.0.1 or other OO-DH prescriptions is assumed.

[The curve benchmark](../benchmarks/oodh.py) uses UKS, cc-pVTZ,
cc-pVTZ-RI for the PT2 term, conventional J/K and all electrons. The
initial UHF guess uses D₂h to give the partly occupied π shell a
reproducible orientation. The GKS and OO calculations are unrestricted
and unconstrained. With an arbitrary initial orientation a flat rotation
can prevent a residual below 3e−9. With the aligned guess the ten
host solutions below reach 4.75e−10 or better. For each column fit a
quartic to energies at 1.098, 1.102, 1.106, 1.110 and 1.114 Å. Use the
interior minimum and $m(^{16}\mathrm O)/2$ as the reduced mass.

| Model | Bond length (Å) | Harmonic frequency (cm⁻¹) |
|---|---:|---:|
| Paper, ordinary | 1.104 | 2017 |
| Paper, optimized | 1.106 | 1988 |
| Ordinary, exact fractions | 1.1038066 | 2017.49 |
| Stationary, exact fractions | 1.1058090 | 1990.87 |
| Original KS energy plus final PT2 | 1.1080054 | 1961.31 |
| ORCA 7.0.0 exact fractions, ordinary | 1.1038059 | 2017.47 |
| ORCA 7.0.0 exact fractions, OO-RI-MP2 | 1.1058079 | 1990.84 |
| Stationary, 0.69 and 0.33 | 1.1057559 | 1991.84 |
| ORCA 7.0.0 preset, OO-RI-MP2 | 1.1057548 | 1991.82 |

Both bond lengths agree at the published precision. The optimized
frequency remains **2.87 cm⁻¹ above the paper**. The nominal fractions
do not account for this. ORCA 7 and the independent stationary curve
differ by only 0.026 cm⁻¹ with a common fit. There is no direct check
of the historical version, interpolation protocol or raw energies.
The alternative energy moves the minimum and curvature in the wrong
direction. A five-point energy derivative at 1.106 Å reproduces the
analytic gradient within 7.3e−9 Eh/bohr. On an A100, the largest
differences from the host over both scans were 1.6e−12 Eh in optimized
energy and 3.0e−10 Eh/bohr in bond derivative.

## Independent checks

[Spin sums and derivative tests](../tests/test_oodh.py) reconstruct
four-index AO integrals with a separate inverse metric, diagonalize the
occupied and virtual subblocks, and sum unordered pairs explicitly.
The trials exercise occupied–virtual and core–active rotations away
from a stationary point. Other tests include vanishing PT2 weights,
restricted and unrestricted closed-shell equivalence, stale references,
damping, restart, and independent molecular and field differences.

For tilted H₂O and NH₂, def2-SVP, def2-SVP-RI, level 3 unpruned
quadrature and rounded weights, the analytic derivatives were compared
with separately reconverged energies at ±0.002 and ±0.001 bohr, and
±0.001 and ±0.0005 atomic units of electric field. Both exact and fitted
J/K were used. The largest host errors after extrapolation were
1.48e−10 Eh/bohr and 7.92e−10 a.u. The A100 maxima were 8.65e−11
Eh/bohr and 7.51e−10 a.u. CPU and GPU agreed to 8.25e−13 Eh and
2.14e−11 Eh/bohr across all four optimized cases.

See [native gradient and orbital controls](M3_OODH_ORCA.md) for an
independent test of what ORCA returns.

```bash
python -m pytest -q -rs tests/test_oodh*.py
python -m benchmarks.oodh --oxygen --finite
python -m benchmarks.oodh --oxygen --gpu --rounded --finite
python -m benchmarks.oodh --rounded --grid 3 --finite
python -m benchmarks.oodh --rounded --grid 3 --finite --fit --gpu
```
