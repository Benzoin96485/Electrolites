# Common-orbital high-spin MP2

Use `oomp2.OOMP2` with a real, highest-weight molecular ROHF reference.
A single set of spatial orbitals defines the determinant throughout
optimization. Each spin has its own semicanonical energies. The MP2
part includes doubles only, with optional spin scaling and one of the
three [regularizers](M3_OOMP2.md#definition). The [fixed-orbital
calculation](M3_REGMP2_ROHF.md) still includes singles by default.

```python
from pyscf import gto, scf
from electrolites.oomp2 import OOMP2, MP2

mol = gto.M(atom="N 0 0 0; H 0 .802 .614; H .1 -.803 .617",
            spin=1, basis="def2-svp", verbose=0)
mf = scf.ROHF(mol).density_fit(auxbasis="def2-universal-jkfit")
mf.run(conv_tol=1e-12, conv_tol_grad=1e-9)
kw = dict(auxbasis="def2-svp-ri", frozen=1, kappa=1.45)
fixed = MP2(mf, rohf_singles=False, **kw).run()
oo = OOMP2(mf, **kw)
oo.conv_tol_grad = 1e-9
oo.kernel()
assert oo.converged
print(fixed.e_tot, oo.e_tot, oo.grad_norm)
print(oo.dipole("AU"), oo.gradient())
print(oo.make_rdm1().shape)  # (2, nao, nao)
restart = OOMP2(mf, **kw)
restart.kernel(oo.mo_spatial)
```

For CUDA start from a GPU4PySCF ROHF object. `mo_spatial` is in doubly
occupied, singly occupied, virtual order $(d,s,v)$. `mo_coeff` and
`mo_energy` hold the two semicanonical spin sets for contractions.
A restart requires one orthonormal spatial matrix. Keep the occupation
sector, AO ordering and metric consistent. For forces in Eh/bohr check
the orbital gradient and the identity of the stationary point. A
decreasing optimization does not guarantee the global minimum.

## Energy and constraints

The [OO-MP2 functional](M3_OOMP2.md) uses the doubles energy evaluated
at the current determinant. The choice to neglect singles in the OO
functional is discussed by [Lee, Eq. 1.108 and surrounding text](https://escholarship.org/content/qt45j4r9qq/qt45j4r9qq.pdf#page=35).
See also [Lee and Head-Gordon](https://doi.org/10.1021/acs.jctc.8b00731)
for regularization. We apply the following common-orbital restriction
by direct differentiation. The fixed doubles-only option gives a way
to compare the same functional before and after optimization.

Diagonalize the **full** occupied and virtual Fock blocks of each spin
at each step. The open shell belongs to the occupied alpha and virtual
beta spaces. If `frozen=n`, exclude the lowest $n$ occupied eigenvectors
in each spin after this diagonalization. The frozen spin projectors
therefore depend on the orbitals and on any external perturbation.
In RHF and UHF OO-MP2 the existing optimizer instead varies core-active
rotations independently. Compare the closed-shell limit at `frozen=0`.

Let $U_\sigma$ transform the common basis into semicanonical orbitals,
$Y_{pq}=C_p^T\partial E/\partial C_q$ in a spin basis, and
$g=Y-Y^T$. For a frozen orbital $i$ and an active occupied orbital $j$,

$$
 Z_{ji}=Z_{ij}=-\frac{g_{ji}}{2(\epsilon_j-\epsilon_i)}.
$$

Add $Z$ to the Fock derivative $P$. The increments to $Y$ are
$2F Z$ plus $2C^T G_\sigma[Z] C_{\rm occ}$ in occupied columns,
where the potential includes both spins' Coulomb response. This makes
each spin's frozen eigenspace stationary in the constrained Lagrangian.
The gradient for a lower-triangular spatial rotation is

$$
 \left[\sum_\sigma U_\sigma (Y_\sigma-Y_\sigma^T) U_\sigma^T\right]_{pq},
 \qquad (p,q)\in(v,d),(v,s),(s,d).
$$

All other spatial rotations preserve the determinant. In particular
the spin gradients need not vanish individually. Limited-memory BFGS
uses the common frame and an approximate diagonal from the alpha plus
beta, alpha, and beta Fock gaps for those three blocks, respectively.
The fixed-orbital variant additionally solves the coupled spatial
[ROHF adjoint](M3_REGMP2_ROHF.md#response-of-the-common-orbitals).

The AO density and the symmetric energy-weighted density now include
the core multipliers. Nuclear derivatives include the orbital and
auxiliary basis responses. With small damping parameters $P$ can be
below the numerical rank cutoff of a fitted exchange gradient. For a
quadratic J/K derivative $Q$, the implementation can evaluate
$Q(D)+[Q(D+aP)-Q(D-aP)]/(2a)$ with finite $aP$ in place of
$Q(D+P)-Q(P)$. Both give the same first-order cross term. For $P=0$
only $Q(D)$ is needed.

Use separated core and active levels, positive denominators and a stable
reference. The underlying [limits](M3_OOMP2.md#limits) also apply.
A fixed energy with `rohf_singles=False` has no undamped Brillouin
contribution in the strong-damping limit. Changing that flag changes
both the reference energy correction and its response.

## ORCA 7.0.0 checks

[The manual, Sections 3.10.3 and 3.10.18](https://www.faccts.de/docs/orca/7.0/manual/contents/modelchemistries/MP2.html)
distinguishes the dedicated RIJKMP2 program from RI-MP2 using RIJK for
SCF. The regularization section documents single points and excludes
regularized densities and gradients. The following are observations on
version 7.0.0. No source code of that program was used.

The [232-case archive](../benchmarks/data/oomp2_rohf.json) uses
`ExtremeSCF NoAutoStart NoSym def2-SVP def2-SVP/C` with `def2/JK`
on the fitted paths. It includes input and output checksums, energies,
gradient controls and the exported orbitals and densities needed for
the diagnostics. It holds 216 normal terminations and 16 negative
controls. The older `OO-RI-MP2 NoRI` rejected all eight ROHF requests.
Five singlet ROHF controls stopped in the initial guess. The three
regularized high-spin `EnGrad` runs explicitly rejected a density
request. The bare gradient calculations completed.

### Backend and singles controls

The energies below are in Eh. Every column uses the same geometry
and the same auxiliary bases. The bottom pair uses a closed shell,
so the orbital and singles conventions coincide in the bare limit.

| Reference and request | Bare | κ = 0.0001 |
| --- | ---: | ---: |
| NH₂ ROHF RIJK-OO-MP2 | −55.660813891166 | −55.660813891166 |
| NH₂ ROHF RIJK-MP2 | −55.660231478028 | −55.660231478028 |
| NH₂ ROHF RI-MP2 RIJK | −55.662964130505 | −55.516022129338 |
| H₂O RHF RIJK-MP2 | −76.161373165377 | −76.161373165377 |
| H₂O RHF RI-MP2 RIJK | −76.161373165377 | −75.958626343871 |

For NH₂ the native dedicated backend labels ROHF as doubles-only.
Independent fixed-orbital singles sum to −0.002732652475 Eh, explaining
the difference between the two bare fixed calculations. The fixed
doubles-only energies agree with the dedicated implementation within
1.33e−10 Eh in five high-spin gradient cases.

For the dedicated fixed and optimized paths, 72 comparisons vary κ
(0.0001, 1.45 and 100), σ (0.9) or σ² (0.9), including two frozen-core
small-κ checks. The energies remain unchanged within 2e−10 Eh across
these comparisons. SCS changes the corresponding energies. The controls
using `RI-MP2 RIJK` do respond to damping. The observation is specific
to the dedicated backend. The two routes through RIJK must be named
separately when reporting results.

### Stationarity and nuclear slopes

In ten bare and SCS optimizations, reinserting the exported spatial
orbitals into the doubles-only functional gives the native energies
within 3.83e−10 Eh, total densities within 1.28e−10 and spin densities
within 7.7e−12 in the AO basis. A five-point rotation of the largest
gradient component at the exported orbitals reproduces the analytic
derivative within 7.2e−11 Eh/radian. The native reported final maximum
gradient was below 1e−9. The full derivative reaches 0.00413 Eh/radian.

To isolate the difference let $F_\times$ consist of both occupied–virtual
blocks of the semicanonical Fock matrix, with zeros elsewhere. Form
$X=F_\times P$ including frozen-core response in $P$. Subtracting
$2(X-X^T)$ from the spin orbital gradient before spatial transformation
reduces the largest remaining element below 1.26e−8 Eh/radian in all
ten examples. The production optimizer retains this term.

For each of five cases, displace the first atom along $z$ with all
other Cartesian coordinates fixed. Repeat the **native** optimization
at $\pm h,\pm 2h$ for $h=0.002$ and 0.004 bohr. The resulting five-point
slopes differ by at most 3.92e−9 Eh/bohr between step sizes. The table
uses the smaller step. FC freezes one spatial core level for NH₂ and
two for O₂. Each column is in Eh/bohr.

| Molecule | Native EnGrad | Native energy slope | Partial at exported C | Orbital term | Change from modified overlap weight |
| --- | ---: | ---: | ---: | ---: | ---: |
| NH₂ | 0.020442638 | 0.020478631 | 0.020603626 | −0.000124995 | −0.000160989 |
| NH₂ FC | 0.021525712 | 0.021554278 | 0.021680462 | −0.000126185 | −0.000154751 |
| O₂ | 0.055489719 | 0.056723497 | 0.056559167 | 0.000164334 | −0.001069454 |
| O₂ FC | 0.056375749 | 0.057592036 | 0.057440265 | 0.000151775 | −0.001064522 |
| H₃ | 0.044430007 | 0.044496180 | 0.044526397 | −0.000030217 | −0.000096390 |

1. The partial derivative uses the symmetric overlap term $-W:dS$,
   $W=\frac14\sum_\sigma C_\sigma(Y_\sigma+Y_\sigma^T)C_\sigma^T$.
   Align the displaced spatial coefficients within each occupation
   block using polar factors. Let $K$ be the antisymmetric part of
   $C^T S\,dC/dz$ at the central geometry. The partial derivative
   plus the orbital term $\frac12 g_{\rm spatial}:K$ reconstructs
   both native energy slopes within 7.8e−9 Eh/bohr.
2. A separate diagnostic replaces $W$ by
   $W-\sum_\sigma C_\sigma(X_\sigma+X_\sigma^T)C_\sigma^T$.
   The change in the last column added to the partial derivative
   reconstructs the reported native gradient. The maximum error over
   **all** Cartesian components is 5.8e−9 Eh/bohr. This fit identifies
   an algebraically equivalent change on these data. It cannot identify
   the program's internal implementation.

The native analytic and energy derivatives disagree most for O₂,
by 0.001234 Eh/bohr. The discrepancy is already present using native
data alone. For comparison, in the fixed doubles-only cases the largest
native gradient versus native energy slope difference was 4.78e−6.
The Electrolites fixed derivatives agree with those native slopes to
2.1e−8 Eh/bohr. Optimizing the complete functional changes the stationary
point. With all electrons the O₂ total becomes −149.842154815709 Eh
and the first gradient component along $z$ is 0.056753708 Eh/bohr.
The latter is checked against new optimizations of the same energy.

## Reproduction

```bash
python -m pytest -q tests/test_oomp2_rohf.py
python -m benchmarks.oomp2_rohf
python -m benchmarks.oomp2_rohf --gpu
python -m benchmarks.oomp2_rohf_response --fit --core --cases nh2 o2
python -m benchmarks.oomp2_rohf_response --fixed --fit --core --cases nh2 o2
python -m benchmarks.oomp2_rohf_response --full --fit --cases nh2 --methods bare kappa sigma sigma2
python -m benchmarks.oomp2_rohf_response --gpu --cases o2 --core --methods bare sigma sigma2
```

The response driver repeats SCF and, where applicable, orbital
optimization at every displacement, electric field and symmetric AO
probe. Tests also compare energies with a direct spin-orbital sum,
differentiate each of the three rotation blocks, check invariance to
redundant rotations and exercise restarts and the closed-shell limit.
The validation sweep included 162 distinct host and 11 CUDA combinations
of system, energy model, frozen count, orbital treatment and J/K option.
These include the commands above and controls on CH₂ and high-spin
hydrogen. For repeat runs of a system with the same options we count
one entry. Absolute errors below refer to the displaced energy slopes
and include the core response. The nuclear values are in Eh/bohr.

| Reference treatment | Count | Nuclear | Dipole (a.u.) | AO probe | Net force |
|---|---:|---:|---:|---:|---:|
| Fixed ROHF | 63 | 3.72e−11 | 1.68e−10 | 4.49e−9 | 1.83e−14 |
| Optimized spatial orbitals | 110 | 2.66e−10 | 8.37e−10 | 2.32e−9 | 4.30e−14 |

The displaced SCF starts at the reference density, passed positionally
to `run`. A PySCF 2.13.0 call with `run(dm0=dm)` silently left this
density unused. Fixed-orbital PT2 can retain first-order errors from
incomplete ROHF convergence. With the initial density actually used,
the largest fixed-orbital dipole error before tightening the stationarity
equations was 1.86e−7 a.u. Refining every fixed-orbital determinant
reduced this to 1.68e−10. Both runs use the same PT2 expressions.

For the random one-body perturbation of triplet O₂ we polish ROHF and
reduce the step. In the frozen, fitted, fixed-orbital case the slope
error decreases from 9.80e−7 at 0.0004 to 5.92e−8 at 0.0002 and
3.28e−9 at 0.0001, consistent with fourth-order truncation error.

To regenerate the native data, write inputs with
`python -m benchmarks.oomp2_rohf --write "$SCRATCH/oo-controls"`.
In each case run `orca case.inp >case.out 2>&1` with ORCA 7.0.0.
For successful optimized cases run `orca_2json case.gbw -json` in
the same directory. Keep the `case.engrad` files. Recollect with
`python -m benchmarks.oomp2_rohf --read "$SCRATCH/oo-controls" --save "$SCRATCH/oo.json"`.
Full output hashes also include run-specific data. Compare the
numerical fields when reproducing on another computer.
