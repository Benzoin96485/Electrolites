# Virtual excitations beyond local exchange cutoffs

Use `electrolites.aniso_virtual.downfold` to study a low-energy product
of local states with virtual excursions to higher products. This can
change the effective exchange tensor and local moments, and can even
induce coupling between sites with no direct exchange.

## Example

```python
from benchmarks.aniso_zeeman import replay, model
from electrolites import aniso, aniso_virtual as av, aniso_exchange

archive, co = replay()
a, b = model(co), model(archive['cobalt'])
expanded = [aniso.Center(a, 8), aniso.Center(b, 8)]
edges = [(0, 1, -1.)]
r = av.downfold(expanded, [2, 4], edges)
print(r.levels_cm, r.guaranteed_gap_cm, r.first_mixing, r.second_mixing)
print(r.moment_mu_b.shape)                   # site, component, initial, final
print(r.model().energies_cm)                # relative to this ground state
p = aniso_exchange.project(aniso.Center(a, 2), aniso.Center(b, 4), -1.)
bases = (p.left.basis, p.right.basis)
print(r.pair_tensor(0, 1, bases=bases).matrix_cm)
print(r.pair_tensor(0, 1, bases=bases, correction_only=True).matrix_cm)
shifted = av.downfold(expanded, [2, 4], edges, field=[0., 0., .1])
print(shifted.levels_cm-r.levels_cm)
```

Each `Center.nstates` is the expanded local dimension. `retained` selects
the lowest states per site. The last site varies fastest. Local energies
are relative to the isolated ground states, positions are in bohr,
fields in tesla and energies and exchange tensors in cm⁻¹. Supply
[the same pair lists and operators as for a full cluster](M3_ANISO.md#several-centers).
Custom exchange operators must span the expanded site. Independent
thermal terms from excited sites are excluded. Use a large enough model
to include thermally populated states explicitly.

The [ORCA 7 POLY_ANISO manual](https://www.faccts.de/docs/orca/7.0/manual/contents/spectroscopyproperties/poly_aniso.html)
defines `NNEQ` local basis counts and the `PAIR` or `LIN1` convention
$-J\,s_i\cdot s_j$. The tests use native calculations in successively
larger bases. The second-order reduction below is implemented here.

## Reduction and transformed observables

The perturbation series follows [Bravyi, DiVincenzo and Loss,
Eqs. 3.11 and 3.15](https://arxiv.org/pdf/1105.0675#page=18).
[Waldmann and Güdel, Sec. III A](https://arxiv.org/pdf/cond-mat/0508225#page=5)
discuss transforming observables in molecular magnets. Here the low
space is a tensor product and can include several different energies.

Let $H=E+V$ in the expanded product, with diagonal $E$ the sums of local
zero-field energies. $V$ includes exchange, the selected dipolar pairs
and $\mu_B B\cdot(L+g_e S)$. $P$ retains a product of local subsets and
$Q$ contains all other expanded products, including simultaneous local
excitations. For $i$ in $P$ and $a$ in $Q$ define

$$T_{ai}=\frac{V_{ai}}{E_i-E_a},\qquad
U_{ai}=\frac{(V_{QQ}T-TV_{PP})_{ai}}{E_i-E_a}.$$

In the unitary map from retained coordinates to physical states the
$QP$ block starts with $T+U$ and the $PP$ block with
$I-\frac12 T^\dagger T$. Substitution and retention of orders zero
through two give

$$H_{\rm eff}=H_{PP}+\tfrac12(V_{PQ}T+T^\dagger V_{QP}),$$

$$O_{\rm eff}=O_{PP}+O_{PQ}(T+U)+(T+U)^\dagger O_{QP}
+T^\dagger O_{QQ}T-\tfrac12\{T^\dagger T,O_{PP}\}.$$

The symmetrized denominators keep $H_{\rm eff}$ Hermitian even within
a split low manifold. No denominator is formed between retained states.
`projected_cm` is $H_{PP}$. `hamiltonian_cm` includes the second-order
term. `spin` and `orbital` apply the second equation at each site.
`moment_mu_b` uses the physical sign $-(L+g_e S)$. `model()` diagonalizes
the effective Hamiltonian and transforms the total operators for
[transition calculations](M3_ANISO_CW_EPR.md).

A nonzero `field` enters the perturbation before reduction. Thus the
Hamiltonian includes terms proportional to $JB$ and $B^2$. Recompute
at each field for a static scan. Fields passed to `model()` are then
additional linear probes about the supplied field. Transforming an
operator through second order keeps terms whose energy derivatives
would require a third-order Hamiltonian. Derivatives of the truncated
Hamiltonian need only agree to first order in $V$.

To extract $-S_i^\mathsf{T}K S_j$, `pair_tensor` traces each spectator
with the maximally mixed state and projects onto products of the two
local spin matrices. The dual of each spin component is
$3S_\alpha/[(2S+1)S(S+1)]$. The default basis uses the input order at
each site. Specify the local pseudospin columns as in the example to
compare with [first-order exchange](M3_POLY_ANISO_EXCHANGE.md).
Higher multipoles, scalar terms and interactions involving several
sites remain in the full effective Hamiltonian.

## When to enlarge the basis

The following sufficient test is a direct operator-norm estimate.
The code computes $g=\min E_Q-\max E_P$ and a bound $v$ on $\|V\|_2$.
For a vector operator $A$, stack its three matrices vertically and use
the spectral norm of that stack, $c(A)$. For an interaction $A^T J D$
on different sites its norm is at most $c(A)\|J\|_2 c(D)$ by writing
it as a row, $J\otimes I$, and a column. Add these bounds over exchange
and dipolar pairs and add the norms of individual Zeeman operators.
This estimate is invariant to rotations inside local degeneracies.

Require $g-2v$ greater than `degeneracy_cm`, default $10^{-4}$ cm⁻¹. The min-max
principle then guarantees separation while turning on the perturbation.
The guard is conservative. Within the expanded space `first_mixing` and
`second_mixing` report $\|T\|_2$ and $\|U\|_2$ as further diagnostics.
Separation alone gives no requested numerical accuracy. Enlarge both
the retained and virtual spaces and compare. Remote states beyond the
expanded dimensions are outside this check. With no elimination the
finite product is exact. Dense storage grows quadratically in product
size, with a default `max_states=1024`.

Two native controls illustrate the guard. Label CoH₂ as A and CoCl₄²⁻
as B and use $J=-1$ cm⁻¹. With B and B the product cut $(2,4)$ in
$(4,4)$ gives exactly zero gap since the local excited doublets have the
same energy on both sites. The eighth native level is 14.040006 cm⁻¹
in the smaller basis and 12.589720 cm⁻¹ in the larger one. With A and B,
$(4,2)$ in $(4,4)$ gives a negative gap of −175.534 cm⁻¹. The fifth
level moves from 187.552417 to 12.322397 cm⁻¹. Both reductions raise an
exception. A separate test with $J=-2.5$ and $(2,2)$ in $(4,4)$ has
a positive unperturbed gap but fails the sufficient bound. Use direct
diagonalization for that case.

## Independent checks

Two analytically solvable examples in
[the tests](../tests/test_aniso_virtual.py) use spin-one matrices
constructed explicitly from the raising operator.

* Two axial spins with local energy $D(1-S_z^2)$, $D>0$, have a low
  doublet on each site. Exchange mixes the antiparallel products through
  $|0,0\rangle$. In descending doublet order this gives
  $K_{xx}=K_{yy}=J^2/D$ and $K_{zz}=4J-J^2/D$.
  The exact symmetric antiparallel energy is
  $(J+2D-\sqrt{(J-2D)^2+8J^2})/2$.
* For two spin halves linked through a spin one with energy $D S_z^2$,
  the middle site has a nonmagnetic ground state. With links $J_l,J_r$
  and no direct outer bond, eliminating the two excited states induces
  $K_{xx}=K_{yy}=2J_lJ_r/D$ and $K_{zz}=0$ on the outer spins.
  Its first-order induced middle-site spin along x is
  $2(J_l s_{lx}+J_r s_{rx})/D$, with the corresponding y term.

For the independent numerical check diagonalize the larger Hamiltonian.
Let $W$ be its lowest eigenvectors. For the singular value decomposition
$P W=U\Sigma V^\dagger$, use $W V U^\dagger$ to project spin, orbital
and energy matrices back to the original coordinates. This choice has a
positive overlap block and removes arbitrary phases and degenerate
eigenvector rotations.

For A and B with four states each and two retained, $J=-1$ cm⁻¹,
the Frobenius error of the two sites' combined magnetic matrices
drops from 0.611 to 0.00862 μB. Halving $J$ repeatedly gives 0.00103,
0.000127 and 0.0000159 μB. The tests also check cubic residuals with
unequal low energies and simultaneous tensor exchange, custom site
operators, dipoles, a field and three sites. Rotations within a
degenerate local eigenspace preserve the results after the corresponding
change of coordinates.

## Native comparisons and convergence

The [archive](../benchmarks/data/aniso_virtual_orca7.json) contains
16 POLY_ANISO runs. Direct diagonalization at identical `NNEQ` counts
reproduces all 416 absolute levels within $4.48\times10^{-6}$ cm⁻¹
and 3,744 field levels within $4.54\times10^{-6}$ cm⁻¹. The three field
directions are x, z and normalized (1,−2,3), at 0.001, 0.051 and 0.101 T.
Each finite-field spectrum uses its zero-field ground state for the
energy origin. The tests include a dipolar pair and both exchange signs.

The table compares the low states against the larger native basis at the
same $J=-1$ cm⁻¹ for A and B. Entries are maximum absolute errors in cm⁻¹.

| Expanded | Retained | Direct restriction | Second order | Second order, field grid |
|---|---|---:|---:|---:|
| 4 × 4 | 2 × 2 | 0.069281 | 0.006847 | 0.013438 |
| 4 × 4 | 2 × 4 | 0.007891 | 0.0000632 | 0.0000411 |
| 8 × 8 | 2 × 4 | 0.009862 | 0.0000592 | 0.0000525 |
| 12 × 12 | 2 × 4 | 0.009939 | 0.0000592 | 0.0000518 |

A separate Electrolites calculation uses all 40 states per site in
a direct 1,600-state reference. With two and four retained states
the direct restriction errs by 0.00998985 cm⁻¹. The second-order
errors for expanded counts 4, 8, 12, 20 and 40 per site are respectively
0.002063, 0.0000955, 0.0000384, 0.0000527 and 0.0000591 cm⁻¹.
At 12 per site the omission of remote products partially cancels
higher-order effects. A single small error can mask both truncations.

## Replay

Run `python -m benchmarks.aniso_virtual` and `pytest -q tests/test_aniso_virtual.py`.
Use `python -m benchmarks.aniso_virtual --all-states` for the larger
direct calculation. A fresh native run uses ORCA 7.0.0, POLY_ANISO
v1.0.0 compiled `04-12-26` and binary SHA-256
`dad896bd4b5ef19049f1e2c0ceac807b5c4da040d608ee925f0959f64f18097a`.
Set `SOURCES` to the same pair of [single-ion data files](M3_ANISO_GIANT_SPIN.md#reproduction),
`ORCA_PATH` to the absolute installation directory and `RUN` to a fresh path.

```bash
python -m benchmarks.aniso_virtual --prepare "$RUN" --sources "$SOURCES"
ulimit -s unlimited
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
for d in "$RUN"/*
do
    (cd "$d" && "$ORCA_PATH/otool_poly_aniso" <poly.in >poly.out 2>poly.err
     echo $? >poly.status)
done
python -m benchmarks.aniso_virtual --collect "$RUN"
```

Each process exited 0 and printed `POLY_ANISO ENDED  OK`. Standard
error reported floating-point underflow and denormal flags. The outputs
were finite. A second independent preparation and execution gave a
byte-identical archive.
