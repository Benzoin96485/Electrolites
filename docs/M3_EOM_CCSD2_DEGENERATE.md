# Directional splittings at RHF EOM-CCSD(2) degeneracies

`eom_ccsd2_degenerate.kernel` returns the full matrices of relaxed
Cartesian gradients, spin-summed AO densities and permanent dipoles for
an isolated real semisimple cluster. A tangent selects the limiting
branches and their first derivatives. The normalized trace gives the
centroid even when some slopes coincide.

## Example

At this pyramidal NH₃ geometry, roots 1 and 2 (zero based) are spatially
degenerate in each of the singlet EE, IP and EA calculations. The
following IP example uses exact integrals and freezes the nitrogen core.

```python
import numpy as np
from pyscf import gto, scf
from electrolites import eom_ccsd2_degenerate as deg

phi = np.arange(3)*2*np.pi/3
h = [("H", (.94*np.cos(t), .94*np.sin(t), -.38)) for t in phi]
mol = gto.M(atom=[("N", (0, 0, 0)), *h], basis="sto-3g", verbose=0)
mf = scf.RHF(mol).run(conv_tol=1.e-13, conv_tol_grad=1.e-10)
r = deg.kernel(mf, [1, 2], "IP", frozen=1, backend="cpu")
d = np.array([[0., 0., 0.], [.3, -.6, .2], [.4, .1, -.3], [.1, .4, .2]])
d /= np.linalg.norm(d)
print(r.gap, r.spread, r.block_residual)
print(r.slopes(d))                       # [-0.00223317, 0.05812309] Eh/bohr
print(r.slopes(d, relative=True))        # derivatives of omega
print(r.branch_gradients(d).shape)       # (2, 4, 3)
print(r.mean_gradient, r.mean_dipole)
for b in r.branches(d, field=[.2, 0., 0.]):
    print(b.slope, b.gradient, b.dipole, b.dm1)
```

The [scalar response](M3_EOM_CCSD2_GRAD.md) describes the underlying
electronic model, primary references, integral choices and frozen
orbital restrictions. For a centroid alone, use its cheaper
`group_degenerate=True` option. The matrix API uses the same
`backend="gpu"` default, paired iterative root solve and host result
arrays. Its exact AO two-electron gradient contractor runs on the host.
For fitted correlation use `density_fit=True` and optionally `auxbasis`.
The small CPU solver permits at most 1200 packed configurations. Set
`gradient=False` to omit nuclear response. Nuclear coordinates and field
origins are in bohr, energies in Eh, dipoles in $e\,a_0$.

Choose the entire consecutive cluster. Its width must be at most
$10^{-9}$ Eh and the gap to computed outside roots must exceed $10^{-7}$
Eh. For example, displacing the NH₃ reference by $5\times10^{-7}$ bohr
along `d` creates an IP splitting of about $3\times10^{-8}$ Eh. The
scalar centroid accepts the pair, while the matrix routine rejects it.
The solver checks both sides when present. The iterative root search
cannot certify that every lower root was found. See the [paired solver
limits](M3_EOM_CCSD2_LEFT.md). A defective root or an exceptional point
does not have the response defined here. No CVS, open-shell or complex
extension is included.

## Matrix convention and equation

Use columns $R$ and rows $L$ with $LR=I$. The returned vectors are
both stored as rows so `r.left @ r.right.T` is the identity. Project
the first-order right eigenvalue equation onto the left eigenspace.
At a common $\omega$ the term involving $dR$ vanishes because
$L(J-\omega I)=0$. For each perturbation $x$ this gives the matrix

$$
 A^x_{ij} = \delta_{ij}\,\partial_x E_{\rm MP2}
            + L_i\,(\partial_x J)\,R_j.
$$

$E_{\rm MP2}$ includes RHF and nuclear repulsion. For EA the eigenvalue
is the signed attachment energy $E_{N+1}-E_N$. Each ordered pair is
differentiated through the [first-order doubles and RHF constraints](M3_EOM_CCSD2_GRAD.md#response-equations),
including the commutator residual. One common reference response is
subtracted from each off-diagonal evaluation. The cost for $m$ states
is one eigenspace solve and $m^2+1$ relaxed responses. Both off-diagonal
elements are needed, since $J$ is generally non-Hermitian. A real
change of coordinates `basis=S` acts as $R'=RS$, $L'=S^{-1}L$ and
$A'=S^{-1} A S$. The code applies this transformation after relaxation.
The singular values of `S` must lie in $[10^{-4},10^4]$ and its condition
number must not exceed $10^4$.

For either side $X$ with maximum individual relative-to-vector
residual $r_X$, a conservative common-energy residual for unit
combinations is $(r_X+\mathrm{spread})\|X\|_F/\sigma_{\min}(X)$.
`block_residual` is the larger bound before a user change of coordinates.
It must be at most $2\times10^{-8}$ Eh and below one fiftieth of the
external gap. This test addresses numerical resolution of the subspace.

`directional_matrix(direction=d, field=f, potential=v)` forms

$$
 M_{ij} = G_{ij}:d-\boldsymbol\mu_{ij}\cdot f
          + \mathrm{Tr}(D_{ij}v)
$$

from `gradient_matrix`, `dipole_matrix` and `dm1_matrix`. Each array
starts with the two state indices, followed respectively by
`(natm, 3)`, `(3,)` and `(nao, nao)`. Supply any combination of real
perturbations in atomic units. Directions are unnormalized. The last
term takes a symmetric AO operator. Its density is a relaxed energy
response, unsuitable for optical transition moments. The overlap
trace is $(N+\Delta N)\delta_{ij}$, with $\Delta N=0,-1,+1$ for
EE, IP, EA respectively. `relative=True` removes the reference from
the diagonal, so the slopes and branch properties refer to $\omega$.

`slopes` reports the ordered real eigenvalues of $M$. Under the
opposite tangent the list reverses and changes sign. `branches` also
returns the limiting properties along the chosen direction. Ordered
real Schur subspaces of $M$ and $M^T$ give right and left bases $U,V$
of a slope block. Its oblique spectral projector is
$P=U(V^TU)^{-1}V^T$. A branch property is
$\mathrm{Tr}(P A^x)/\mathrm{rank}(P)$, contracting $P_{ij}$ with
$A^x_{ji}$. A tie requires `group_degenerate=True` and returns the
mean and multiplicity. Non-real slopes, ill-conditioned subspaces and
unresolved Jordan blocks raise. Directional labels do not imply a
unique global assignment of individual roots.

For two roots, `squared_gap_modes()` diagonalizes the Cartesian
quadratic form of $(M_{11}-M_{22})^2+4M_{12}M_{21}$ retaining the
signs of its coefficients. `branching_plane()` requires exactly two
positive modes with no negative ones. This shares the
[EOM-CCSD discriminant convention](M3_EOM_DEGENERATE.md).

Independent solves can choose different bases for the same degenerate
space, even when only the dipole origin has moved. At fixed orbitals,
form $S=L_a R_b^T$ from the two results. Check $R_b=S^T R_a$ and
$L_a=S L_b$ and compare $S^{-1} M_a S$ to $M_b$. Moving the origin
by $d$ changes the field derivative matrix of a state of charge $Q$
by $Q d$ times the identity. The directional slopes have the same
shift and can be compared without aligning the matrices.

## Independent checks

```sh
python -m pytest -q tests/test_eom_ccsd2_degenerate.py
python -m pytest -q tests/test_eom_ccsd2_degenerate_gpu.py
python -m benchmarks.eom_ccsd2_degenerate
python -m benchmarks.eom_ccsd2_degenerate --gpu
python -m benchmarks.eom_ccsd2_degenerate --gpu --dz
```

The [control](../benchmarks/eom_ccsd2_degenerate.py) rebuilds RHF
and PySCF right-only EOM actions with first-order doubles at all
displacements. Polar factors of the active occupied and virtual
cross-overlaps transport the amplitude basis. For a transport $U(q)$
starting at the identity, differentiating
$L(0)U(q)^{-1}J(q)U(q)R(0)$ gives $L(0)J'(0)R(0)$ because the extra
projected commutator vanishes at degeneracy. This checks every entry
in a nonorthogonally mixed basis without left roots at displaced
geometries. Separately the displaced right energies check the slopes,
in reversing order on the negative side. Both checks include total
and relative derivatives. Central differences use $h$ and $h/2$, then
$[4D(h/2)-D(h)]/3$. The coordinate step $h$ is $10^{-3}$ bohr.
Uniform fields and general symmetric AO potentials use $10^{-4}$ a.u.

NH₃ roots 1–2 and tetrahedral CH₄ roots 0–2 in IP, EA and singlet EE
use STO-3G with one frozen core, conventional RHF and both conventional
and cc-pVDZ-RI correlation. The displaced spectra are dense. Across
36 checks on each backend the largest extrapolated absolute errors were

| Perturbation | CPU entries | CPU slopes | A100 entries | A100 slopes |
| --- | ---: | ---: | ---: | ---: |
| Cartesian | 1.36e-10 | 9.65e-11 | 1.31e-9 | 1.85e-10 |
| Uniform field | 1.26e-9 | 1.37e-9 | 1.29e-9 | 6.97e-10 |
| Symmetric AO potential | 1.91e-9 | 1.39e-8 | 4.61e-9 | 1.42e-8 |

The additional `--gpu --dz` run repeats both correlation choices
for NH₃/cc-pVDZ. The active dimensions are 388 (IP), 2328 (EA) and
4752 (EE). Each displaced PySCF control uses five one-sided Davidson
roots with recomputed residuals below $10^{-10}$ Eh. The A100
matrix and slope errors over all six cases were respectively
$2.71\times10^{-10}$ and $2.95\times10^{-10}$ Eh/bohr for nuclear
displacements, $2.20\times10^{-9}$ and $2.16\times10^{-9}$ a.u.
for the electric field.

A separate [CH₄ regression](../tests/test_eom_ccsd2_degenerate.py)
stretches one C–H bond along $(1,1,1)/\sqrt{3}$. This retains a
twofold group. With exact integrals the simple and repeated IP slopes
are $-0.12982994,-0.02464846$ Eh/bohr. For EA they are
$-0.37589876,-0.00491546$ Eh/bohr. The single-root and centroid
responses recomputed at $\pm0.00025,\pm0.000125$ bohr approach the
projected limiting gradients, dipoles and AO densities, including the
reversal of the two groups. The extrapolated maximum across those
three properties was below $4\times10^{-11}$ in atomic units.

## ORCA 7.0.0 displacement check

The [input generator and parser](../benchmarks/eom_ccsd2_degenerate_orca.py)
use the NH₃ example above, exact correlation and displacement `d`.
Set `ORCA` to the executable and choose an empty working directory.

```sh
folder="$SCRATCH/eom2-nh3-degenerate"
python -m benchmarks.eom_ccsd2_degenerate_orca --inputs "$folder"
for run in "$folder"/*; do
    (cd "$run" && "$ORCA" calc.inp > control.out 2>&1)
done
python -m benchmarks.eom_ccsd2_degenerate_orca --extract "$folder" > "$folder/results.json"
python -m benchmarks.eom_ccsd2_degenerate_orca
python -m benchmarks.eom_ccsd2_degenerate_orca --gpu
```

The [archive](../benchmarks/data/eom_ccsd2_degenerate_orca7.json) contains
24 converged energies from separate `IROOT 2` and `IROOT 3` runs.
The `CCSD2 true` controls used the same strict SCF settings and maximum
residual check as the [water test](M3_EOM_CCSD2_GRAD.md#orca-700-convergence-controls).
With `NRoots 6` ORCA optimized six EE, four IP and three EA roots.
At each of $\pm0.004,\pm0.002$ bohr the two states were resolved.
The 12-decimal final energies permit testing derivatives more precisely
than the six-decimal printed roots. Each pair below follows positive
direction slope order. Differences are ORCA minus the analytic result.

| Sector | Analytic slopes (Eh/bohr) | Extrapolated differences (Eh/bohr) | Largest ORCA minus dense energy magnitude (Eh) |
| --- | --- | --- | ---: |
| EE | −0.05535067, +0.15597137 | +1.65e-8, −1.36e-8 | 2.16e-9 |
| IP | −0.00223317, +0.05812309 | +1.52e-7, −1.55e-7 | 5.51e-8 |
| EA | −0.04935836, +0.15501071 | +7.35e-7, −7.91e-7 | 1.08e-7 |

For example, the high-slope EA branch has ORCA minus PySCF dense
energy offsets of −101.66, −103.20, −106.37 and −107.99 nEh in order
of increasing displacement. Differencing those offsets alone gives
$-7.912\times10^{-7}$ Eh/bohr. Substituting the dense right energies
at the same steps gives slope differences below $6\times10^{-10}$
Eh/bohr across all six branches. This locates the observed discrepancy
in displaced single-point energies. The controls cannot separate
internal stopping tests from implementation or integral differences.
No empirical correction is applied.
