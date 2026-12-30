# CC3 and CCSDT-n analytic energy derivatives

[ProjectedTriples](M5_PROJECTED_TRIPLES.md) accepts `cc3`, `ccsdt-1a`,
`ccsdt-1b`, `ccsdt-2`, `ccsdt-3` and `ccsdt-4`. The ground-state
Lagrangian differentiates the same approximate residual as the energy
solver, including a possible occupied–virtual Fock block for ROHF.
The [full projection derivatives](M6_PROJECTED_GRAD.md) describe the
units, nuclear contribution and orbital relaxation conventions.

```python
from pyscf import gto, scf
from electrolites.projected_triples import ProjectedTriples
from electrolites import projected_grad as pg

mol = gto.M(atom="O 0 0 0; H .03 1.42 -1.12; H .08 -1.45 -1.11",
            unit="Bohr", basis="sto-3g", verbose=0)
mf = scf.RHF(mol).run(conv_tol=1e-13, conv_tol_grad=1e-9)
cc = ProjectedTriples(mf, "cc3", frozen=1, device="cpu")
cc.conv_tol, cc.conv_tol_residual = 1e-13, 1e-11
cc.kernel()
print(pg.estimate_krylov(cc, max_space=16))
r = pg.kernel(cc, tol=1e-10, z_tol=1e-11, max_space=16)
print(r.de, r.dipole, r.fixed_dipole, r.residual)
(d_a, d_b), (g_aa, g_ab, g_bb) = pg.integral_derivatives(cc)
```

The automatic selection uses restarted GMRES for this family. Use
`device="cuda"` to evaluate the sparse products and solve the adjoint
on a GPU. Reference, integral and determinant setup still need host
memory. As with other determinant projections, check the space estimate
before solving. Nuclear gradients and relaxed AO densities require
canonical RHF, UHF or high-spin ROHF with an integer doubly frozen core
count. The correlation fitting basis and the SCF J/K fit can be set
independently. Keep the geometry, active orbitals and root consistent.
An unconverged reference, a level crossing or a singular orbital
response can invalidate the derivative.

## Projecting the stationary equations

The [energy equations and sources](M5_PROJECTED_TRIPLES.md) follow
[Koch et al., Eqs. 87–89](https://trygvehelgaker.no/Publications/JChemPhys_106_01808_1997.pdf#page=8)
and [Schnabel et al., Sec. III](https://arxiv.org/pdf/2107.00103#page=4),
with the method-specific choices given in the energy implementation.
This is a direct differentiation of those projections.

Let $D$ select and sign the input amplitude ranks, $P$ select and
weight output rows, and $A$ be $H_N$, its Fock part $F_N$ or the
normal-ordered residual $V_N=H_N-F_N$. For products of excitations
let $C(c)$ mean multiplication by $c$ with rank truncation at the
required intermediate space. Write $c=e^{Dt}|0\rangle$,
$U=C(c)$, $W=C(e^{-Dt}|0\rangle)$ and $f=WAc$ before row selection.
The term contributes $Pf$ and the directional derivative

$$
 P\bigl(WAU-C(f)\bigr)Dx.
$$

For a linear term it contributes $PADt$ and $PADx$. Transposing
each product in reverse order gives the stationary Lambda equations.
The two CC3 source terms use opposite signs on doubles and weights
$+1/2,-1/2$. CCSDT-1a also separates the linear triples contribution
to the lower-rank rows. CCSDT-4 has the bare $H_N$ in the linear
triples term. Replacing all these maps with the full CCSDT adjoint
would differentiate a different energy.

For $l=(1,\lambda)$ the operator derivative pairs $W^T P^T l$ with
$c$ or, in a linear term, $P^T l$ with $Dt$. Each pair needs its own
left–right overlap when removing scalar reference contractions.
$F_N$ contributes to the Fock derivative, $V_N$ to the residual
two-body derivative, and $H_N$ to both. Recombining these derivatives
includes the reference and the dependence of $F$ on occupied orbitals.
The analytic nuclear gradient uses the resulting orbital source and
the same HF response and basis derivatives as the full projections.

## Why the two-electron array has a separate interface

`integral_derivatives` returns fixed-orbital energy derivatives in
chemists' order. For real spin-conserving integral changes,

$$
 dE=\sum_s D_s:dh_s+\tfrac12 G_{aa}:dv_{aa}
             +G_{ab}:dv_{ab}+\tfrac12 G_{bb}:dv_{bb}.
$$

Use `with_frozen=False` to keep only active indices. The derivatives
account for the chosen coupling. `make_rdm12s` rejects the six models
because a two-electron integral derivative in this family need not
contract to a multiple of the one-electron density.

A diagnostic uses the first active virtual projector $X$ and changes
only alpha integrals. Set
$\delta v_{pq,rs}=X_{pq}\delta_{rs}+\delta_{pq}X_{rs}$ and
$\delta h=-(N_\alpha-1)X$ with the active alpha count. On the fixed
particle-number sector these operators cancel exactly. Separating
$F_N$ and $V_N$ and retaining only the former on triples can break
this identity. In water/STO-3G with frozen O 1s the slopes per unit
perturbation are

| Model | Integral derivative | Re-solved five-point slope |
| --- | ---: | ---: |
| CC3 | 1.49126198e−5 | 1.49126182e−5 |
| CCSDT-1a | 1.52591368e−5 | 1.52591364e−5 |
| CCSDT-1b | 1.51070396e−5 | 1.51070393e−5 |
| CCSDT-2 | 1.44570796e−5 | 1.44570796e−5 |
| CCSDT-3 | 1.42793382e−5 | 1.42793359e−5 |
| CCSDT-4 | 0 | 4.05e−15 |

A forced contraction correction would spoil this derivative. The
CCSDT-4 result here is a control for the unseparated linear term.

## Reproducing the checks

```bash
python -m pytest -q tests/test_projected_approx_grad.py
python -m benchmarks.projected_approx_grad --null --cases water h6_plus nh2_rohf
python -m benchmarks.projected_approx_grad --null --fit --cases water h6_plus ch2_rohf --seed 238
python -m benchmarks.projected_grad --approx --finite
python -m benchmarks.projected_grad --approx --full --cases water h4 h6_plus nh2 ch2 nh2_rohf ch2_rohf
python -m benchmarks.projected_grad --approx --finite --fit --jfit
python -m benchmarks.projected_grad --approx --finite --gpu --cases water_631g nh2_631g nh2_631g_rohf h6_631g
```

* The tangent at random off-root amplitudes agrees with the independent
  energy implementation and centered differences. A dot-product test
  checks the transpose separately. Independent perturbations of $F_N$,
  $V_N$ and the physical one- and two-electron operators plus the
  number test cover 66 approximate and six full projections. The largest
  slope error was below 1.8e−10.
* For each displaced point we repeat SCF and solve the amplitudes.
  The STO-3G set has 192 CPU directional cases across all four choices
  of SCF and correlation fitting, 42 cases with every coordinate and
  field axis, and 36 A100 directional cases. The largest discrepancies
  were 9.54e−11 Eh/bohr for forces, 1.40e−8 a.u. for dipoles and
  2.29e−10 for independent one-body probes. Another 30 directional
  checks in 6-31G (24 A100 and six CPU) gave at most 5.55e−11 Eh/bohr.
* The [native property archive](M3_PROJECTED_RESPONSE.md) contains
  six CC3 gradient references. Using the tightly reconverged SCF
  orbitals of `benchmarks.projected_grad` gave maximum deviations of
  1.16e−11 Eh/bohr and 6.94e−10 a.u. for relaxed dipoles. The test
  using the original energy benchmark orbitals allows 3e−9 Eh/bohr
  for residual SCF error. ORCA 7.0.0 reported unavailable analytic
  gradients for the archived CCSDT-n requests. The finite differences
  above also cover those models.
