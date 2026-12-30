# Optimizing a restricted three-shell state average (H14)

[ailft_orbital.py](../electrolites/ailft_orbital.py) minimizes a spin-adapted
state average for one s, one p and one d shell on the same atom. It starts
from supplied orbitals. The objective is an electronic energy with the
nuclear repulsion included. The [three-shell ligand-field fit](M4_AILFT_THREE.md)
is a separate calculation after convergence. Its residual is a diagnostic
of the model at these orbitals. It plays no role in the optimization.

## Example

```python
from pyscf import gto, scf
from electrolites import ailft, ailft_shells, ailft_orbital

mol = gto.M(atom='Ni 0 0 0; F 1.85 .1 .2; F -.6 1.7 .1', spin=2,
            basis={'Ni': 'def2-svp', 'F': '6-31g'}, verbose=0)
mf = scf.ROHF(mol).newton().run(conv_tol=1e-12)
one = ailft.ailft(mf, 8, conv_tol=1e-11)
mo, cols, ne = ailft_shells.add_shell(mf, one, '2p')
cols['1s'] = [0]  # identified for this molecule
active = set(sum((list(v) for v in cols.values()), []))
closed = [i for i in range(mo.shape[1]) if i not in active][:(mol.nelectron-ne-2)//2]
p = ailft_orbital.Problem(mf, mo, cols, ne+2, core_holes=1,
                          roots='valence', frozen=closed)
x = p.evaluate()
print(x.energy, x.grad_norm, p.pairs)
out = p.optimize()
print(out.history[-1], out.point.average.valence_overlap)
print(out.field.casci.rank, out.field.casci.matrix_rms)
```

The caller chooses the radial shells. The first unused columns in input
order form the doubly occupied inactive space, followed by the empty
external space. All columns must be real and S-orthonormal. The labels
determine the angular subspaces. At each accepted frame we require a
minimum singular value of at least `min_overlap` (default 0.5) for **each**
metal shell, using the radial projection of [one-shell AILFT](M4_AILFT.md).
Overlap guards against loss of metal character. It cannot distinguish a
change of principal shell among orbitals of the same atom and angular
momentum. Check the optimized orbitals, particularly for deep holes.

## The state average

Use `spins` for distinct S values, `weights` for their positive total
weights summing to 1. Each spin defaults to equal weight, independent
of the number of roots or magnetic degeneracy. Average equally within a
spin, once per multiplet. For example, the 16-electron one-hole case has
30 triplets and 35 singlets. The default weights per root are 1/60 and
1/70. The RAS restriction is fixed throughout. `core_holes=1` requires
$8-N_s-N_p\le1$. An additional `limits` dictionary specifies shell bounds
as in [the fixed-MO fit](M4_AILFT_THREE.md).

* `roots='all'` takes a trace over each entire restricted spin sector.
  The trace of any spin scalar at fixed S is the difference of traces at
  $M=S$ and $M=S+1$. For a determinant, the one-body density is the
  diagonal occupation $n_i$. Its direct contribution to
  $\Gamma_{ii,jj}$ is $n_i n_j$, and the exchange contribution to
  $\Gamma_{ij,ji}$ is $-\sum_\sigma n_{i\sigma}n_{j\sigma}$. The two
  contributions overlap for $i=j$. Subtracting the projected traces and
  dividing by the pure-spin dimension yields the averaged densities
  without diagonalizing a Hamiltonian. A list of disjoint `limits`
  dictionaries is supported in this mode. The trace includes all their
  multiplets with equal weight per root of a given S.
* `roots={1: 10, 0: 15}` takes the specified lowest roots within each S
  in a **single coupled block**. At every frame, solve in a spin-adapted
  basis and transform the selected eigenvectors back to determinants to
  form the averaged 1- and 2-RDM. The energy from the densities must
  agree with the mean eigenvalue. When truncating, the gap to the next
  root of that spin must exceed `gap_tol` (default $10^{-7}$ Eh).
  Degeneracy inside the selected manifold is allowed.
* `roots='valence'` takes the lowest $k_S$ roots, where $k_S$ is the
  dimension of spin S in $s^2p^6d^{N-8}$. This selects the 10 triplets
  and 15 singlets of the minimal $d^8$ space for $N=16$. The *smallest*
  squared singular value of their projection onto that space must reach
  `min_valence` (default 0.5). This checks every normalized linear
  combination in the selected subspace and tolerates signs, permutations
  and mixing within the cluster. It cannot follow a state through an
  intruding lower root. A failed starting frame raises `LostState`.
  A failed trial is rejected during the line search.

The number of roots and concern about outer-space states are motivated
by [Rao et al., Inorg. Chem. (2024), pp. 24676–24677](https://doi.org/10.1021/acs.inorgchem.4c03893).
Their orbital preparation uses initial CSFs corresponding to the minimal
space, a check for outer-space states, localization and $L_z$ alignment
in an extended CAS. Here the fixed RAS, spectral selection with a
subspace test, and three-shell retention are independent choices.
No automatic CSF homing, Boys localization or downfolding is implied.

`active_average(h1, h2, nelec, ...)` evaluates just the active objective
and densities in the given s,p,d order. Supply real one- and two-electron
integrals in Eh using PySCF's chemists' ordering. For a molecular problem
`point.average.energy` excludes `point.ecore`, the inactive and nuclear
contribution. `point.average.eigenvalues` contains active energies only
when explicitly diagonalized. In the final fit every root of the supplied
occupation blocks and spins is retained, even for a selected average.

## Orbital derivative

Let $C$ and $A$ contain current unfrozen inactive and all active columns
in the working orthonormal MO basis. Frozen inactive MOs are folded into
the constant and one-electron matrix $h$. Set $D_c=2CC^T$,
$V[D]=J[D]-K[D]/2$, $h_c=h+V[D_c]$. Let $d$ and $\Gamma$ be the
state-averaged spin-free active densities, normalized to
$\mathrm{tr}(d)=N$ and $\sum_{ij}\Gamma_{ii,jj}=N(N-1)$. With
$g_{abcd}=(ab|cd)$ the objective is

$$
 E= E_{\rm fixed} + D_c:(h+\tfrac12V[D_c])
  + d:(A^T h_c A)+\tfrac12\Gamma:g.
$$

For a rotation of the current orbitals $U\exp(tK)$, $K^T=-K$, the CI
response drops out by variational stationarity, or directly by the trace
identity. Differentiating the transformed integrals gives the following
generalized Fock columns. The index $p$ denotes any current orbital,
$i$ is inactive, $a,b,c,d$ are active and $v$ is empty.

$$
\begin{aligned}
 F_{pi} &= 2\langle p|h_c+V[A d A^T]|i\rangle,\\
 F_{pa} &= \sum_b\langle p|h_c|b\rangle d_{ba}
               +\sum_{bcd}(pb|cd)\Gamma_{ab,cd},\\
 F_{pv} &= 0,\qquad G_{pq}=2(F_{pq}-F_{qp}),\\
 \frac{dE}{dt}\bigg|_0 &= \sum_{p>q}G_{pq}K_{pq}.
\end{aligned}
$$

`evaluate(U)` accepts an orthogonal matrix in the **original MO order**
that fixes all frozen columns. `point.gradient` gives $G$ in that order
with forbidden pairs zeroed. `point.grad_norm` is the 2-norm over the
independent lower triangle. `point.shell_gradient` gives the full
active-active block in s,p,d order before masking. `point.mo_coeff`
retains input order and phases along the optimization path. The fit
orients each shell within its span only after convergence.

[The original RASSCF article by Malmqvist, Rendell and Roos](https://doi.org/10.1021/j100377a011),
pp. 5480–5481, Eqs. (9), (13)–(15) and following text, discusses inter-RAS
rotations, the exact energy gradient and a quasi-Newton update. We use the
rotation test of [ORMAS](M4_ORMAS.md) and derive the gradient above directly.
We do not implement that paper's approximate super-CI iteration.

* `frozen` lists original MO columns that may never rotate. To vary only
  the shell orbitals, freeze **all** unused columns. Inactive-inactive,
  external-external and within-shell gauges are omitted. An always-filled
  shell does not rotate against the closed space and an always-empty shell
  does not rotate against the virtual space.
* A shell pair is redundant if all redistributions at fixed spectator
  occupation are present in every selected spin sector. For a trace over
  disjoint blocks the test applies to their union. With a joint s+p
  hole restriction the s-p rotation is redundant, while s-d and p-d
  can be essential. `active_rotation=False` drops all direct shell-shell
  steps. Successive external rotations can still change the final frame.
* The optimizer uses local exponential updates with a limited-memory BFGS
  direction, a positive diagonal scale, Armijo backtracking and a
  round-off allowance near stationarity. The diagonal scale uses twice
  the absolute product of Fock diagonal and occupation differences.
  It has a floor of 0.02 and, for shell-shell pairs of a truncated CI,
  a cap of 0.04 Eh/rad² because single substitutions can strongly relax
  internal rotations. Both are search scales, independent of the energy.
  `max_step` caps the independent angle norm (default 0.15 rad).
  `max_cycle` defaults to 200. Only `grad_norm <= conv_tol_grad`
  (default $10^{-6}$ Eh/rad) declares convergence. A failed search or
  exhausted cycle count raises an exception before fitting.

## Scale and checks

This path uses molecular spherical all-electron nonrelativistic integrals
without imposed point-group symmetry or solvent. An exact or density-fitted
reference fixes the integral choice and auxiliary basis. The initial
working-MO tensor is built on the host. With `backend='gpu'` it is then
kept on the device for Coulomb and exchange, partial integral rotations,
generalized Fock contractions and, for selected roots, the spin-block
eigensolves. Determinant construction, density evaluation, the line search
and orbital exponentials use the host. The independent fit uses its own
[device path](M4_AILFT_THREE.md).

Cost grows as the fourth power of the working MO count for the stored
two-electron integrals. `max_memory` (MB) checks the estimated dense
working arrays before allocation. AO, DF, CI and library scratch are
additional. The default `dense_limit=2000` bounds determinants per
block at fixed spin projection for explicit diagonalization and the fit.
For a trace-only energy use `fit=False` in `optimize` to avoid the latter.
No relativistic, spin-orbit or dynamical-correlation correction enters
the objective.

[Tests](../tests/test_ailft_orbital.py) check spin, particle numbers and
trace densities against explicit diagonalization. A separate Coulomb
contraction and two-hole Hamiltonian verify seven classes of directional
derivatives against two central differences ($2\times10^{-4}$ and
$10^{-4}$ rad) and extrapolation at displaced frames. The exact and
Weigend DF comparisons use a $2\times10^{-7}$ Eh/rad tolerance.
Other tests cover omitted directions, frozen columns, in-shell gauges,
disjoint blocks, gap and projection failures, and the limit of filled s
and p shells. See also [independent ORCA 7.0.0 controls](M4_AILFT_CAHF.md)
and [device tests](../tests/test_ailft_orbital_gpu.py).

With the [benchmark](../benchmarks/ailft_orbital.py) and the above
tolerance, 16 active electrons and one hole allowed in s+p, a two-thread
host calculation gave the following. The NiF₂ geometry and initial $d^8$
orbitals are those of the example. For a free ion the initial $d$ space
comes from projection on the closed-shell Ni¹⁰⁺ virtual orbitals.

| System | Shells | Roots | Fixed closed MOs | Independent angles | Energy / Eh | Projected norm / (Eh/rad) |
|---|---|---|---:|---:|---:|---:|
| Ni²⁺ | 3s3p3d | all | 0 | 303 | −1503.891064119 | 1.57e−8 |
| Ni²⁺ | 3s3p3d | valence, no direct shell-shell steps | 0 | 283 | −1505.731893303 | 4.50e−7 |
| NiF₂ | 1s2p3d | all | 15 | 245 | −1643.607122825 | 9.19e−7 |
| NiF₂ | 1s2p3d | valence | 15 | 245 | −1705.445693304 | 7.15e−7 |
| NiF₂ | 3s3p3d | valence | 15 | 245 | −1705.447916697 | 3.22e−7 |
| NiF₂ | 3s3p3d | valence | 0 | 755 | −1705.447986053 | 9.81e−7 |

These are stationary points under the stated constraints. Different root
averages define different physical objectives. All six fits retained 52
independent parameters. Reconstructing each spin average from the full
restricted CI spectrum after the fit agreed within $5\times10^{-12}$ Eh.
The free-ion valence solution has negative s-d curvature when those
rotations are admitted. For NiF₂ with deep 1s2p3d holes, releasing the
inactive space can instead lose shell character. In a trial with the
all-root trace the lowest 3d metal overlap reached 0.5, the search failed,
and no fitted field was returned.

Repeating all six optimizations on an A100-SXM4-40GB with the same
starting orbitals as the host gave maximum energy differences below
$7\times10^{-13}$ Eh. The 755-angle case took 138 steps on both paths
in that run. Step counts can vary with the initial $d^8$ optimization,
threading and numerical round-off. The small tensor sizes and host CI
construction can make the device route slower for these examples.

```bash
python -m pytest -q tests/test_ailft_orbital.py tests/test_ailft_orbital_gpu.py
python -m benchmarks.ailft_orbital --gpu --extended
python -m benchmarks.ailft_orbital_orca --gpu
```

## Directional curvature and stability

Use `p.curvature(K, rotation=x.rotation)` for derivatives of the energy
along the actual curve $U\exp(tK)$ through a frame `x`. The result
reports `energy`, `first` and `second`, with
`second = fixed_ci + response`. The generator is real, skew and in
original MO order. It must leave every explicitly frozen column fixed.
Its scale is preserved. A direct shell-shell direction may be tested
even if it was excluded in the optimizer. Only the CI responds to
this imposed orbital displacement. Other orbital directions are held
fixed.

For a unit vector in independent angles, derivatives have units Eh/rad
and Eh/rad². `p.projected_hessian([K1, K2, ...], rotation=x.rotation)`
requires a small orthonormal set with
$\frac12\operatorname{tr}(K_i^TK_j)=\delta_{ij}$. It returns the local
exponential-coordinate Hessian projected into that set. If $Q(K)$ is
the directional second derivative, the off-diagonal element is
$[Q(K_i+K_j)-Q(K_i)-Q(K_j)]/2$. This exact polarization needs
$m(m+1)/2$ curvature evaluations for $m$ directions and reuses a single
CI diagonalization per spin at that frame. It is intended
for testing specific instabilities. Positive curvatures in a selected
subspace do not certify stability elsewhere.

### Derivation and CI response

We differentiate the integral transformation with
$U'=UK$ and $U''=UK^2$. For each transformed index, apply the product
rule up through $(XY)''=X''Y+2X'Y'+XY''$ before projecting the next.
The same rule gives $D_c'$ and $D_c''$, so the inactive contribution
is $E_c''=D_c'':h_c + D_c':V[D_c']$. Both derivatives of $h_c$ enter
the active one-electron matrix. No displaced orbitals are used in
computing these derivatives.

In a fixed determinant or spin-adapted basis let $H,H',H''$ denote
the active Hamiltonian and the matrices built from those integral
derivatives. For the lowest $k$ eigenvalues of a given spin, differentiating
$Hu_i=E_i u_i$ and projecting onto any unselected $u_j$ gives
$u_j^T u_i'=u_j^T H'u_i/(E_i-E_j)$. Rotations among the selected
vectors drop out of the derivative of their projector. Thus

$$
Q_S=\frac{1}{k}\sum_{i\le k} u_i^T H''u_i
    -\frac{2}{k}\sum_{i\le k,\ j>k}
    \frac{|u_j^T H'u_i|^2}{E_j-E_i}.
$$

The first term enters `fixed_ci` along with $E_c''$ after spin
averaging. The second term is `spin_response[S]` before weighting.
Only the selected-to-excluded gap is needed. A degeneracy across
the boundary triggers the same `LostState` test as for the gradient.
For a full trace the response is zero and the second-order transformed
integrals are contracted directly with the fixed densities.

### A spherical stationary point can be unstable

[The curvature benchmark](../benchmarks/ailft_curvature.py) optimizes
the 3s3p3d valence average on free Ni²⁺ with direct inter-shell steps suppressed,
then tests all 20 s-d and p-d angles. The objective includes one s+p
hole and averages the 10 lowest triplets and 15 lowest singlets.
At $-1505.731893303$ Eh the projected gradient norm is below
$10^{-8}$ Eh/rad. The selected-to-excluded gaps are 2.3453 and
2.1793 Eh. Both CPU and A100 give the following negative curvatures.

| Eigenvalue / (Eh/rad²) | Multiplicity |
|---:|---:|
| −0.07189051 | 3 |
| −0.01452069 | 5 |
| −0.01282688 | 5 |
| −0.01194357 | 7 |

For a normalized most negative direction the fixed-CI term is
+2.17887050 and relaxation contributes −2.25076101 Eh/rad². A
centered energy difference at ±0.001 rad gave −0.07189055 on the
host and −0.07189010 on an A100-SXM4-40GB in one run. At this step
one rounding unit of the total energy corresponds to about
$2.3\times10^{-7}$ Eh/rad². Along an internal d-shell gauge rotation,
terms near ±0.003735
cancel to within $10^{-13}$ Eh/rad². These checks are sensitive to
the response sign and the exclusion of transitions within the cluster.

Releasing the inter-shell angles after an imposed 0.001 rad s-d
perturbation converges to $-1505.733392648$ Eh on both backends. The minimum squared
valence projection remains 0.9273, yet the three-shell matrix-fit
RMS increases from below $10^{-8}$ to about $0.0079$ Eh. The one-hole
truncation depends on the partition of orbitals. A lower variational
energy can accompany a worse representation of the spherical ion.
No automatic displacement is applied. This stability issue is
independent of the [ORCA iteration discrepancy](M4_AILFT_CAHF.md).

[Independent CPU tests](../tests/test_ailft_curvature.py) compare
the analytic second derivative with explicit two-hole energies, finite
changes of the orbital slope and projected Hessians under a basis
change. [Device tests](../tests/test_ailft_curvature_gpu.py) cover a
moving frame with inactive MOs, DF, and a spherically degenerate cluster.

```bash
python -m pytest -q tests/test_ailft_curvature.py tests/test_ailft_curvature_gpu.py
python -m benchmarks.ailft_curvature --gpu --relax
```
