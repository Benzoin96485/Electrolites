# CC3 excitation energies, transition strengths and polarizability

[cc3_response](../electrolites/cc3_response.py) adds linear response to the
[CC3 ground state](M5_CC_TRIPLES.md): singlet and triplet excitation
energies of closed shells, spin-conserving states of UHF references,
length-gauge oscillator strengths, and the static, real-frequency,
imaginary-frequency and damped dipole polarizability. The unknowns are the
singles and doubles. The triples are rebuilt in batches, so the iterations
cost $O(o^3v^4)$ and no determinant space is enumerated.

Before this module the repository had CC3 energies, and
[CC3 gradients and relaxed dipoles](M6_APPROX_GRAD.md) in a determinant
projection. The [projected response](M3_PROJECTED_RESPONSE.md) covers CISDT,
CCSDT and CCSDTQ and rejects CC3.

## Usage

```python
from pyscf import gto, scf
from electrolites.cc3_response import CC3, c6

mol = gto.M(atom='O 0 0 -.06990253; H 0 .75753211 .51843474; H 0 -.75753211 .51843474',
            basis='aug-cc-pvdz')
mf = scf.RHF(mol).run(conv_tol=1e-12, conv_tol_grad=1e-8)
cc = CC3(mf, frozen=1)                       # device='gpu' for CUDA
print(cc.e_tot, cc.dipole, cc.estimate)

s = cc.singlets(3)
print(s['energy'], s['oscillator_strength'], s['single_weight'])
print(cc.triplets(3)['energy'])

a = cc.polarizability([0., .0656, .1j, .2+.01j])
print(a['alpha'], a['isotropic'], a['residual'])
print(c6(cc))
```

Use `states(n)` for a UHF reference. All quantities are in atomic units.
`frozen` and `auxbasis` are those of `IterativeCC`: `auxbasis=None` uses
exact integrals, `'auto'` or a name fitted ones. `method='ccsd'` runs the
same code without triples. A group of degenerate states is one entry:
`multiplicity` counts its members, and `residue` and `oscillator_strength`
are sums over the group. The last group is completed even if it exceeds the
requested number. `single_weight` is the weight of the singles in the
norm of the singles and doubles.

States start from the lowest CCSD roots and are followed by overlap. A state
that is low in CC3 but not among the lowest CCSD roots is missed. Increase
`nroots` when states of different character are close.

## Equations

$H=F+U$, and $\hat O=e^{-T_1}Oe^{T_1}$. The orbitals and $F$ stay those of the
field-free Hartree-Fock reference. A one-electron field $X$ is added to $H$
but not to $F$, as in Christiansen et al. (1998), Eq. 27. CC3 counts $T_1$ and
$X$ as zeroth order in $U$, $T_2$ as first and $T_3$ as second order. The
triples equation keeps the terms through second order. This gives

$$\langle\mu_1|e^{-T_2}(\hat H+\hat X)e^{T_2}+[\hat H,T_3]|0\rangle=0,$$

$$\langle\mu_2|e^{-T_2}(\hat H+\hat X)e^{T_2}+[\hat H+\hat X,T_3]|0\rangle=0,$$

$$\langle\mu_3|[F,T_3]+[\hat U,T_2]+[\hat X,T_3]+\tfrac12[[\hat X,T_2],T_2]|0\rangle=0 .$$

Without $X$ these are Eqs. 85, 88 and 89 of Koch et al. (1997). The terms with
$X$ were derived here from the stated orders. The original article on CC3
response, Christiansen, Koch and Jørgensen (1995), was not available.
In the triples equation $\hat X$ carries the response of the singles, and
$X$ also couples two doubles. Both matter: for H₅ (UHF, STO-3G) the
polarizability changes by up to $6\times10^{-4}$ a.u. without
$[[\hat X,T_2],T_2]$ and by $1.5\times10^{-4}$ without the singles in
$[\hat X,T_3]$.

The Lagrangian is $L=E+\sum_n\lambda_nR_n$ with the three residuals $R_n$. With
$J=\partial R/\partial t$, $\xi^X=\partial R/\partial X$ and
$t^X(\omega)$ the first-order amplitudes,

$$(J-\omega)\,t^X(\omega)=-\xi^X,\qquad \lambda J=-\partial E/\partial t,$$

$$\alpha_{XY}(\omega)=-\tfrac12(1+P_{XY})\,
D^2L\big[(X,t^X(-\omega)),(Y,t^Y(\omega))\big].$$

$D^2L$ is the mixed second derivative along two directions, each a pair of a
field and an amplitude change. It contains the $\eta$ vectors and the
$F$ matrix of Christiansen et al. (1998), Eqs. 36 to 42. Excitation
energies are eigenvalues, $JR_n=\omega_nR_n$ and $L_nJ=\omega_nL_n$. The
residue of $1/(\omega_n-z)$ follows from their Eqs. 46 to 48,

$$S^{XY}_n=\tfrac12(1+P_{XY})\,
D^2L\big[(X,t^X(-\omega_n)),(0,R_n)\big]\,
\frac{L_n\xi^Y}{L_nR_n},\qquad f_n=\tfrac23\omega_n\,\mathrm{tr}\,S_n .$$

These are response strengths, not EOM expectation values.

**Triples.** $[F,T_3]$ is diagonal. At frequency $\omega$ the triples response is
its source divided by $\omega-\epsilon_{ijk}^{abc}$, which folds the triples
into an $\omega$-dependent Jacobian of the singles and doubles. Each
excited state is iterated until $\omega$ and the eigenvalue agree, with
secant steps. The norm needs the triples:
$L_nR_n=l_1r_1+\tfrac14l_2r_2-l\,(\partial J_\mathrm{eff}/\partial\omega)\,r$.

**Derivatives.** The residuals are coded once in spin orbitals as sums of
binary contractions ([equations](../electrolites/_cc3_equations.py)).
A small [program class](../electrolites/_cc3_graph.py) applies the product rule
for first and mixed second derivatives and runs the list backwards for the
left action. No differentiation step sizes enter.

## Range and cost

| Quantity | RHF | UHF | CPU | CUDA |
|---|---|---|---|---|
| Ground state, fixed-orbital dipole | yes | yes | yes | yes |
| Singlets, triplets ($M_S=0$) | yes | | yes | yes |
| Spin-conserving states | | yes | yes | yes |
| Oscillator strengths, residues | yes | yes | yes | yes |
| $\alpha(\omega+i\gamma)$, $C_6$ | yes | yes | yes | yes |

Amplitudes and $ov^3$ integrals are stored over spin orbitals. Ladder
integrals take $v^4$ per spin pair. One copy of $T_3$ per spin case is kept
for $i<j<k$ (RHF: two of the four cases). The polarizability needs up to
seven copies, and more for complex amplitudes. `cc.estimate` and a
`MemoryError` before the iterations report the requirement. A spin-adapted
closed-shell code would be faster.

Times on one A100 (80 GB) of a shared node, frozen core:

| Molecule, basis | Occupied, virtual | States with strengths | $\alpha$ at two frequencies |
|---|---|---|---|
| H₂O, aug-cc-pVTZ | 4, 87 | 3 singlets, 28 s | 17 s |
| N₂, aug-cc-pVTZ | 5, 85 | 5 singlets, 51 s | 27 s |
| C₂H₄, aug-cc-pVDZ | 6, 74 | 3 singlets, 48 s | 32 s |
| NH₂, aug-cc-pVTZ (UHF) | 4 and 3, 87 and 88 | 5 states, 65 s | 24 s |
| C₆H₆, cc-pVDZ, fitted | 15, 93 | 1 singlet, energy only, 79 s | not run |

The ground state of benzene took 53 s, and the memory estimate for its
energies was 74 GB. On 8 CPU threads the three singlets of H₂O/aug-cc-pVDZ
with strengths took 210 s.

## Validation

The [tests](../tests/test_cc3_response.py) contain a second implementation. It
builds $H$, $F$, the dipoles and all excitation operators as matrices between
determinants, evaluates the commutators above as written, keeps $T_3$ as an
unknown and differentiates numerically.

| Check | Largest deviation |
|---|---|
| CC3 energy against `IterativeCC`, H₆ and H₆⁺ | 4e-12 Eh |
| Against the commutators, H₆ (RHF) and H₆⁺ (UHF), STO-3G: fixed-orbital dipole | 7e-12 a.u. |
| $\alpha$ at 0, 0.07, 0.15i and 0.09+0.03i | 7e-10 a.u. |
| 16 excitation energies, against eigenvalues of the differentiated Jacobian | 9e-10 Eh |
| residues of 11 states | 2e-9 a.u. |
| $\alpha(0)$ of H₅ against the curvature of the re-solved energy, steps 0.002 and 0.004, extrapolated | < 2e-6 a.u. |
| Residues against $\tfrac\delta2[\alpha(\omega_n-\delta)-\alpha(\omega_n+\delta)]$, $\delta$ = 0.001 and 0.002, extrapolated, H₂O/cc-pVDZ, three states | 2e-8, 6e-6, 4e-8 a.u. |
| H₂/6-31G against full CI: $\alpha$, energies | < 1e-8 |
| RHF against UHF, H₆: $\alpha$, energies, strengths | < 1e-7 |
| H₄ and H₂ at 9000 Å: energy and strength unchanged, $\alpha$ additive | < 1e-7 Eh, < 1e-6 |
| LiH rotated: $\alpha$ covariant, strength of the degenerate pair, shifted origin | < 1e-7 |
| `method='ccsd'` against [CCSD response](M3_CC_POLARIZABILITY.md) | < 1e-7 a.u. |
| He atom: complete threefold state, isotropic residue | < 1e-8 |
| CUDA against CPU | < 1e-7 |

In the residue test the error of the second state falls by four when
$\delta$ is halved, as expected from neighbouring poles.

**Published values.** Energies in eV, frozen core, geometries of the QUEST
database ([data](../benchmarks/data/cc3_response.json)).

| Molecule, basis | This work | QUEST, CC3 |
|---|---|---|
| H₂O, aug-cc-pVDZ, singlets | 7.5109, 9.2927, 9.9211 | 7.511, 9.293, 9.921 |
| triplets | 7.1253, 9.1231, 9.4697 | 7.125, 9.123, 9.470 |
| H₂O, aug-cc-pVTZ, singlets | 7.6046, 9.3822, 9.9663 | 7.605, 9.382, 9.966 |
| triplets | 7.2299, 9.2177, 9.5220 | 7.230, 9.218, 9.522 |
| N₂, aug-cc-pVTZ, singlets | 9.3443, 9.8847, 10.2930 | 9.344, 9.885, 10.293 |
| triplets | 7.6815, 8.0407, 8.8707, 9.6836 | 7.681, 8.041, 8.871, 9.684 |
| C₂H₄, aug-cc-pVDZ, singlets | 7.2859, 7.9350, 7.9741 | 7.286, 7.935, 7.974 |
| triplets | 4.5314, 7.1673, 7.9263 | 4.531, 7.167, 7.935 |
| NH₂, aug-cc-pVTZ, UHF | 2.1257, 6.4932, 7.4450, 7.6954, 7.9158 | 2.126, 6.493, 7.445, 7.695, 7.916 |

The third triplet of ethylene, ³B₁g, is the only deviation above 0.001 eV. The
database gives 7.935 for CC3 and the same number for CCSDT. The article
prints 7.93 for CC3 and 7.94 for CCSDT, and 7.926 agrees with the former.
The archived CC3 entry may be a copy of the CCSDT one. This was not confirmed.
The length-gauge strengths of water are 0.0582 and 0.1047 (aug-cc-pVDZ,
published 0.058 and 0.105), and 0.0547 and 0.1005 (aug-cc-pVTZ, published
0.055 and 0.100).

**Other models.** Lowest singlets of H₆ and lowest states of NH₂, STO-3G, in eV:

| | CCSD | CC3 | CCSDT | Full CI |
|---|---|---|---|---|
| H₆ | 16.899, 17.955, 19.642, 20.918 | 16.924, 17.939, 19.605, 20.900 | 16.942, 17.908, 19.573, 20.891 | 16.942, 17.918, 19.571, 20.892 |
| NH₂ | 2.853, 9.176, 13.325, 13.858 | 2.846, 9.155, 13.236, 13.785 | 2.844, 9.138, 13.101, 13.664 | 2.843, 9.136, 13.105, 13.660 |

**ORCA 7.0.0** documents static CC3 polarizabilities with relaxed orbitals only.
Its manual states that the unrelaxed CC2/CC3 formulation is disabled because
of a known bug. It lists no CC3 excitation energies and no
frequency-dependent CC3 response, so the CC3 quantities of this module have
no ORCA counterpart.

Two neighbouring quantities were compared for H₂O/cc-pVDZ, all electrons
correlated, geometry as above, in a.u. The relaxed CC3 values are second
differences of `IterativeCC` energies with the SCF solved in the field (steps
0.005 and 0.01, extrapolated). They are not produced by this module.

| | $xx$ | $yy$ | $zz$ |
|---|---|---|---|
| CCSD, fixed orbitals, here | 3.1688852 | 7.0655948 | 5.3108438 |
| ORCA, CCSD unrelaxed | 3.1688852 | 7.0655950 | 5.3108440 |
| CC3, relaxed orbitals, energy differences | 3.1487619 | 7.0548758 | 5.2883031 |
| ORCA, CC3 relaxed | 3.1487620 | 7.0548761 | 5.2883031 |
| CC3, fixed orbitals, here | 3.1502563 | 7.0593943 | 5.2932230 |

The CC3 total energies agree within 3e-10 Eh. With `VeryTightSCF` and the
default response thresholds the relaxed ORCA values deviated by up to 1.3e-5.
The values above use tolerances of 1e-10 for the SCF, the CC residuals and the
response.

```sh
python -m pytest -q tests/test_cc3_response.py
python -m benchmarks.cc3_response --quest water --basis aug-cc-pvtz --gpu
python -m benchmarks.cc3_response --models
python -m benchmarks.cc3_response --residues --gpu
python -m benchmarks.cc3_response --relaxed
```

## Limits

- Canonical, converged, real RHF or UHF references. No ROHF, DFT orbitals,
  solvent or periodic systems.
- The orbitals do not respond to the field. The polarizability differs from
  the second derivative of the relaxed CC3 energy, which
  [cc3_relaxed](M3_CC3_RELAXED.md) gives for static fields.
- `cc.dipole` differs slightly from `fixed_dipole` of
  [projected_grad](M6_APPROX_GRAD.md), by 1.2e-5 a.u. for H₂O/STO-3G. That
  module adds the bare field to $F$ in the triples equation and has neither the
  $T_1$-dressed field nor the product of two doubles there. Dropping these terms here
  reproduces its values. Relaxed dipoles and gradients do not depend on
  this choice, because the relaxed $F$ stays diagonal.
- No spin-flip states ($\Delta M_S\neq0$), no excited-state densities, moments or
  gradients, no transition moments between excited states, no velocity
  gauge, no core-valence separation. The first hyperpolarizability is in
  [cc3_quadratic](M6_CC3_QUADRATIC.md).
- Real roots only. Complex conjugate pairs of the Jacobian are skipped or end in
  a convergence error.
- CC3 is less accurate for states dominated by double excitations. Check
  `single_weight`.
- Not compared with published CC3 polarizabilities.

## Sources

- H. Koch, O. Christiansen, P. Jørgensen, A. M. Sanchez de Merás, T. Helgaker,
  J. Chem. Phys. 106, 1808 (1997), [doi:10.1063/1.473322](https://doi.org/10.1063/1.473322):
  CC3 equations.
- O. Christiansen, A. Halkier, H. Koch, P. Jørgensen, T. Helgaker, J. Chem. Phys.
  108, 2801 (1998), [doi:10.1063/1.475671](https://doi.org/10.1063/1.475671):
  partitioning with a field, response function, residues.
- A. C. Paul, R. H. Myhre, H. Koch, J. Chem. Theory Comput. 17, 117 (2021),
  [doi:10.1021/acs.jctc.0c00686](https://doi.org/10.1021/acs.jctc.0c00686),
  [arXiv:2007.01088](https://arxiv.org/abs/2007.01088): orders in CC3 and its Jacobian.
- P.-F. Loos et al., J. Chem. Theory Comput. 14, 4360 (2018),
  [doi:10.1021/acs.jctc.8b00406](https://doi.org/10.1021/acs.jctc.8b00406), and the
  [QUEST database](https://github.com/pfloos/QUESTDB) (CC BY-SA 4.0): reference values
  and geometries.
- Not consulted: O. Christiansen, H. Koch, P. Jørgensen, J. Chem. Phys. 103, 7429
  (1995), [doi:10.1063/1.470315](https://doi.org/10.1063/1.470315), the original CC3
  response functions.
