# CC3 first hyperpolarizability

[cc3_quadratic](../electrolites/cc3_quadratic.py) adds electric-dipole quadratic
response to the [CC3 linear response](M3_CC3_RESPONSE.md): all 27 components of
$\beta_{ijk}(-u-v;u,v)$ at two input frequencies, with the orbitals fixed at the
field-free Hartree-Fock solution.

## Usage

```python
from pyscf import gto, scf
from electrolites.cc3_response import CC3
from electrolites.cc3_quadratic import hyperpolarizability

mol = gto.M(atom='O 0 0 0; H 0 .85 .7; H 0 -.8 .65', basis='6-31g')
mf = scf.RHF(mol).run(conv_tol=1e-12, conv_tol_grad=1e-8)
cc = CC3(mf, frozen=1)                       # RHF or UHF, device='gpu' for CUDA
b = hyperpolarizability(cc, [(0., 0.), (.0656, .0656), (.0656, -.0656)])
print(b['beta'][1, 2], b['output_frequency'], b['residual'])
```

- Atomic units. A single pair returns `(3,3,3)`, a list adds a leading axis. The
  first index is the measured one, at the output frequency $u+v$.
- Signs and keys follow [CCSD](M6_CCSD_QUADRATIC.md). A field adds
  $+\mathbf F\cdot\mathbf r$ to the electronic Hamiltonian and
  $\beta_{ijk}(0;0,0)=-\partial^3E/\partial F_i\partial F_j\partial F_k$.
- An SCF object is accepted too, with the options of `CC3`. `method='ccsd'` runs
  the same code without triples.
- Real, imaginary and complex frequencies are supported, as in the linear
  response. Complex ones are the analytic continuation of the same function.
- `first_residual` and `multiplier_residual` are the relative residuals of the two
  sets of linear equations.

## Equations

The ground-state equations with a field are those of the
[linear response](M3_CC3_RESPONSE.md#equations). With $L=E+\lambda R$ and all
three residuals, $J=\partial R/\partial t$, each pair $a=(X,z_a)$ of a field and a
frequency has first-order amplitudes and multipliers

$$(J-z_a)\,x_a=-\xi^X,\qquad
\ell_a\,(J+z_a)=-\partial_t\,D L[(X,x_a)] .$$

$D$ is the derivative along a direction (field, amplitudes). The right-hand side of
the second equation contains the $\eta$ vector and the $F$ matrix. By the $2n+1$ and
$2n+2$ rules these two sets determine the third-order Lagrangian:

$$S(z_a,z_b,z_c)=D^3L[a,b,c]+\ell_a D^2R[b,c]+\ell_b D^2R[a,c]+\ell_c D^2R[a,b],$$

$$\beta_{ijk}(-u-v;u,v)=-\tfrac12\left[S(-u-v,u,v)+S(u+v,-u,-v)\right].$$

The time derivative is bilinear in multipliers and amplitudes and has no
third-order term of its own.

**Triples.** The linear equations are solved for singles and doubles. At a given
frequency the triples are

$$x_3=-\frac{s_3[x]}{\Delta_3-z_a},\qquad
\ell_3=-\frac{\sigma_3[\ell,x]}{\Delta_3+z_a},\qquad
\Delta_3=\epsilon_a+\epsilon_b+\epsilon_c-\epsilon_i-\epsilon_j-\epsilon_k .$$

$s_3$ contains $[\hat X,T_3]$ and $\tfrac12[[\hat X,T_2],T_2]$. $\sigma_3$ contains
the singles and doubles multipliers and $\lambda_3[\hat X,\cdot\,]$. The second-order
triples have the frequency $z_a+z_b=-z_c$. Their coefficient in $S$ is the triples
part of the equation for $\ell_c$, which is zero. They are therefore left out
everywhere, and $\ell_3$ multiplies the remaining source $D^2R_3[a,b]$, including
$[\hat X_a,x_{3,b}]$, $[\hat X_{ab},T_3]$ and $[[\hat X_a,T_2],T_2]$ with one or two
perturbed doubles. In $D^3L$ the triples equation enters at zero total frequency.

**Derivatives.** The residual contractions were not written a second time. The
[program](../electrolites/_cc3_graph.py) that gives first and second derivatives
now also has a third direction. The transposed program can carry a first-order
change, which gives $\partial_tDL$. The transpose of $[\hat X,T_3]$ was added for it.

**Poles.** $\beta$ diverges when $u$, $v$ or $u+v$ is an excitation energy. A
solution dominated by one eigenvector has $x\cdot b/x\cdot x$ approximately equal to
its distance from the pole, where $b$ is the right-hand side. Distances below
$10^{-4}$ Eh raise an error, and so do linear equations that do not converge. A
state with a very weak transition moment can escape this test.

## Range and cost

| | RHF | UHF | CPU | CUDA |
|---|---|---|---|---|
| $\beta$, static and two real frequencies | yes | yes | yes | yes |
| Imaginary and complex frequencies | yes | yes | yes | yes |

A general pair needs 18 amplitude and 18 multiplier solutions, the static tensor 3
and 3. A step costs $O(o^3v^4)$ as in the polarizability. Up to 20 copies of the
stored $T_3$ are kept, twice that for complex frequencies, and a `MemoryError` is
raised beforehand if they do not fit. H₂O/aug-cc-pVDZ (4 occupied, 36 virtual
orbitals) took 31 s for the static and the second-harmonic tensor at 0.0656 Eh on one
A100 of a shared node. For minimal bases the CPU is faster.

## Validation

[Tests](../tests/test_cc3_quadratic.py). "Explicit" refers to the determinant-space
program of the linear-response tests, which evaluates the commutators as written and
keeps $T_3$ as an unknown.

| Check | Largest deviation (a.u.) |
|---|---|
| Full CI sum over states, HeH₂²⁺/STO-3G and H₃⁺/6-31G, five pairs, one imaginary, one complex | 5e-11 |
| H₅ (UHF): $\beta(-w;w,0)$ against $d\alpha(w)/dF_z$, explicit, re-solved in the field, $w$ = 0, 0.07, 0.15i | 3e-8 |
| The same for $F_x$, larger higher-order terms | 3e-6 of 14 |
| H₅: static $\beta$ against third differences of the explicit energy, four directions | 2e-6 to 6e-5 |
| H₅ at $(0.08,-0.03)$ and H₆ at $(0.06,0.06)$: explicit, with second-order amplitudes in place of the multiplier responses | 3e-11 |
| `method='ccsd'` against [CCSD](M6_CCSD_QUADRATIC.md), H₄, four pairs, one complex | 2e-7 |
| The same, H₂O/STO-3G, frozen core | 1e-8 |
| UHF against RHF, H₆, four pairs | 4e-9 |
| Permutation of the three pairs, separate calculations | < 1e-8 |
| Rotated molecule (H₂O/STO-3G) | 4e-10 |
| H₄ and HeH⁺ at 9000 Å, additivity of all components | 3e-7 |
| CUDA against CPU, H₅ (complex pair) and H₆ | < 2e-7 |

The steps of the $\alpha$ differences were 0.002 and 0.004, those of the energy 0.004
and 0.008, both extrapolated. The energy differences are limited by higher orders in
the field. The code uses the permutation symmetry of equal frequencies, so the static
tensor is symmetric by construction. The independent check of Kleinman symmetry is
that the asymmetry at $(w,2w)$ and the distance to the static tensor vanish as $w^2$.
For H₆⁺, which has nearly degenerate orbitals and $\beta$ up to 2200, the $\alpha$
differences agree within a relative 2e-5.

**Published values.** Wang et al. (2025) give H₂O/cc-pVDZ at 0.078 Eh. Their CC3
$\beta$ is a fit to real-time simulations, with a stated error below 1%. The article
refers to other work for the geometry. The one used here comes from the authors' public input
collection (1.1 Å, 104°). It is confirmed by the CCSD values, which also show that
all electrons were correlated ([data](../benchmarks/data/cc3_quadratic.json)).

| | This work | Published |
|---|---|---|
| CCSD, $\beta_{zxx},\beta_{zyy},\beta_{zzz}(-2w;w,w)$ | −4.0908, −35.4415, −22.4230 | −4.091, −35.441, −22.423 (response) |
| CCSD, $\beta(0;w,-w)$ | −4.4883, −30.4846, −18.8304 | −4.488, −30.485, −18.830 (response) |
| CC3, $\alpha_{xx},\alpha_{yy},\alpha_{zz}(w)$ | 3.1646, 10.5811, 7.0075 | 3.164, 10.581, 7.007 (response) |
| CC3, $\beta(-2w;w,w)$ | −3.8545, −35.5271, −21.7560 | −3.828, −35.414, −21.618 (real time) |
| CC3, $\beta(0;w,-w)$ | −4.2366, −30.4649, −18.2561 | −4.240, −30.415, −18.146 (real time) |

The CC3 $\beta$ values agree within 0.7%. This is not a digit-by-digit confirmation.
For $\beta_{zzz}$ the real-time CCSD fits of the article deviate from response theory by
0.1%, while its CC3 fits deviate from this work by 0.6%. Its real-time CC3
$\alpha_{zz}$, 7.001, also differs from its own response value, which agrees with this
work. Leaving out $[[\hat X,T_2],T_2]$, or the singles in $[\hat X,T_3]$, or both did
not reproduce the real-time numbers. The remaining difference is unexplained.

**Other models.** H₆, STO-3G, components $xxx$, $yyy$, $zzz$, and the norm of the
deviation from full CI over all 27 components.

| | Static | Norm | $(0.05,0.08)$ | Norm |
|---|---|---|---|---|
| CCSD | −6.1815, −2.1093, −0.3628 | 0.088 | −6.6378, −2.2084, −0.3902 | 0.096 |
| CC3 | −6.1823, −2.1154, −0.3782 | 0.062 | −6.6378, −2.2147, −0.4057 | 0.067 |
| CCSDT | −6.1695, −2.1118, −0.3660 | 0.021 | −6.6229, −2.2107, −0.3926 | 0.022 |
| Full CI | −6.1634, −2.1091, −0.3553 | | −6.6165, −2.2080, −0.3815 | |

**ORCA 7.0.0** lists static CC3 polarizabilities but no CC3 quadratic response, so
there was nothing to compare with.

```sh
python -m pytest -q tests/test_cc3_quadratic.py
python -m benchmarks.cc3_quadratic --water --time aug-cc-pvdz --gpu
python -m benchmarks.cc3_quadratic --models
```

## Limits

- The reference rules of [CC3](M3_CC3_RESPONSE.md#limits) apply: canonical, real RHF
  or UHF in vacuum.
- No orbital relaxation. Static values differ from derivatives of the relaxed energy.
- Electric dipoles in the length gauge only. No frequency derivatives, two-photon or
  excited-state moments, or second hyperpolarizability.
- Not tested: $\beta$ with fitted integrals, heavy elements, and systems larger than
  H₂O/aug-cc-pVDZ.

## Sources

- O. Christiansen, P. Jørgensen, C. Hättig, Int. J. Quantum Chem. 68, 1 (1998),
  [doi](https://doi.org/10.1002/%28SICI%291097-461X%281998%2968%3A1%3C1%3A%3AAID-QUA1%3E3.0.CO%3B2-Z):
  quasi-energy Lagrangian, as cited by the CCSD and CC2 modules. Not consulted again.
- H. Koch et al., J. Chem. Phys. 106, 1808 (1997),
  [doi:10.1063/1.473322](https://doi.org/10.1063/1.473322): CC3 equations, as cited by
  the linear response.
- Z. Wang, H. E. Kristiansen, T. B. Pedersen, T. D. Crawford,
  [arXiv:2407.18947v2](https://arxiv.org/abs/2407.18947) (2025): CC3 with a field in
  the triples equation (Eq. 4, the same terms as here) and the values for water.
- Not accessible: H. Larsen, J. Olsen, C. Hättig, P. Jørgensen, O. Christiansen,
  J. Gauss, J. Chem. Phys. 111, 1917 (1999),
  [doi:10.1063/1.479460](https://doi.org/10.1063/1.479460), with CC3 response and full
  CI hyperpolarizabilities of HF and BH.
