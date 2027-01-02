# Static FIC-NEVPT response with reference relaxation

`result.properties().relaxed()` differentiates the actual [FIC-NEVPT3,
FIC-NEVPT4(SD) and FIC-NEVPTX(SD) energy](M5_FIC_NEVPT.md). Its default
follows the chosen CASCI eigenvector at fixed orbital subspaces. Existing
[fixed-reference properties](M5_FIC_NEVPT_PROPERTIES.md) are unchanged.

| Choice on `r.properties()` | What follows the perturbation |
|---|---|
| `relaxed()` | One isolated CASCI root at fixed orbital subspaces |
| `relaxed('rhf', mc=mc)` | A CASCI root in [canonical RHF subspaces](#following-canonical-rhf-subspaces) |
| `relaxed('casscf', mc=mc)` | [One stationary CASSCF state](#single-state-casscf-response), with a [canonical split](#partially-frozen-inactive-core-after-casscf) for partially frozen inactive orbitals |
| `relaxed('sa-casscf', mc=mc)` | [Shared CASSCF orbitals](M5_FIC_NEVPT_STATE_AVERAGE.md) with fixed state weights and a state-averaged canonical core split |

For [the shared-diagonal approximation](M5_FIC_NEVPT_SHARED_RESPONSE.md),
choose `relaxed('sa-casci', mc=mc)` to follow all roots at fixed
orbital subspaces or `relaxed('sa-casscf', mc=mc)` for fully
stationary ensembles. The original reference is required in both cases.

Every choice supports one-electron operators and
[real two-electron integral variations](#static-derivative-with-respect-to-the-eris).
The `rhf`, `casscf` and `sa-casscf` choices also support
[analytic nuclear gradients](M5_FIC_NEVPT_NUCLEAR.md) including the
basis overlap derivative and nuclear repulsion.
The determinant-space adjoint targets small systems. Inspect
[the memory, root and rank checks](#same-spin-resolvent-and-safeguards)
before using a large orbital basis.

```python
from electrolites.fic_nevpt import fic_nevpt

r = fic_nevpt(mc, order=7, root=0, nfrozen=1)
p = r.properties().relaxed()
dm = p.make_rdm1(ao_repr=True, by_order=True)
mu = p.dipole()                                      # e bohr, total
slopes = p.one_body(operators, ao_repr=True)          # electronic
print(p.casci_gap, p.metric_margin)
```

The operators are real, spin-free, symmetric, static one-electron
perturbations $H+\epsilon O$ at fixed nuclei and AO overlap. The MO order
is `r.mo_coeff`. By energy order, entry zero differentiates the reference
including its frozen electrons, entry one vanishes, and entries two through
$m$ differentiate the individual correlation increments. Contracting the
density with a position operator gives the electronic *energy derivative*.
`dipole()` reverses its sign and includes the nuclei at order zero.
The derivative is a spin-summed density. No positivity assumption is used.
The only relaxed kind is `dyall`. A normalized truncated-state expectation
and a prescribed fixed gap have separate definitions in `r.properties()`.

## Derivation

The source of the SD energy recursion is [ORCA 7, section 3.13.9.4,
Eqs. (3.169)–(3.170)](https://www.faccts.de/docs/orca/7.0/manual/contents/modelchemistries/autoci.html#fic-nevptx-sd).
[Kempfer et al., JCTC 21 (2025), Eqs. (12)–(25)](https://pmc.ncbi.nlm.nih.gov/articles/PMC12020360/)
discuss the fourth-order contributions, contraction and omissions.
[Angeli et al., JCP 124 (2006), Eqs. (1)–(5)](https://doi.org/10.1063/1.2148946)
provide a third-order reference in a different, strongly contracted space.
The static derivative below follows directly from the projected energy
implemented here. ORCA's section 3.13.10 property convention is unrelaxed.
No agreement with an ORCA relaxed derivative is implied.

Write $c$ for the normalized CASCI vector embedded in the determinant
basis of all correlated orbitals. Let $B$ be the matrix of orthonormal
contracted external states. Define $A=H-c^THc$, $D=H_D-c^TH_Dc$ as
operators on determinants, with scalar shifts times the identity.
For coupling $t$, $y=Bx=\sum_{i\ge1} y_i t^i$, $N=y^Ty$, and
$\eta$ equal to 1 for `renormalize=True` and 0 otherwise, the equations are

```math
e=t\,y^THc,\qquad
\rho=(1-t)Dy+tAy+tHc-\eta e\,y,\qquad B^T\rho=0.
```

The full determinant residual generally survives projection onto the
complement of $B$. Differentiate both equations. In $dy=B\,dx+dB\,x$,
the term $B\,dx$ cancels using $B^T\rho=0$ and symmetry. The result is

```math
(1+\eta N)\,de =
  2t\,y^T(dH)c + t\,y^T(dA)y + (1-t)\,y^T(dD)y
  + 2t\,y^TH\,dc + 2\rho^T(dB)x .
```

The scalar shifts in $dA$ and $dD$ include expectation values of the
operator changes. Both Hamiltonians have the selected CAS root as an
eigenvector **when projected into the CAS**, so their scalar shifts
have zero tangent contribution from $dc$. The reference derivative
$dE_0$ is added separately. Only $y_1,\ldots,y_{m-1}$ are required.
Division by $1+\eta N$ uses polynomial coefficients through $m$.

The active two-electron part of $H_D$ is unchanged by this field. Its
one-body active block contains the core potential. The correlated-core
and virtual blocks contain the spin-averaged Fock matrix. With
$G(d)=J(d)-K(d)/2$ the density-dependent derivative of those blocks is
$G(d\gamma_\mathrm{act})$. Accordingly, for
$L=\langle y|E|y\rangle-N\gamma_0$, the source on the active density is
$(1-t)G(L_{cc}\oplus 0_{aa}\oplus L_{vv})_{aa}$, by self-adjointness of
$G$ on symmetric matrices. This term would be lost if the Dyall Fock
blocks were differentiated at fixed reference density.

### Changing the contraction

For a given external occupation put the raw vectors in rows of $R$.
A sparse linear map assembles these rows as $E_{pq}E_{rs}c$. The
eigenspaces $U,V$ of $S=RR^T$ denote kept and discarded columns under
the **same unscaled overlap cutoff** as the energy. Let $a$ be the raw
coefficient vector of $y=R^Ta$. The derivative of $a$ along $U$ makes
no contribution since $U^TR\rho=0$. Between the two spaces,

```math
(V^T dU)_{ji}=
 \frac{(V^T(dR\,R^T+R\,dR^T)U)_{ji}}{\lambda_i-\lambda_j},
\qquad i\in U,\quad j\in V .
```

This follows by differentiating $SU=U\Lambda_U$ and multiplying on
the left by $V^T$. It avoids divisions between eigenvalues *within* a
space, including degenerate eigenvalues. In the pullback, $L_R=a\rho^T$
is the direct coefficient of $dR$. Form
$T=V[(V^T R L_R^T U)_{ji}/(\lambda_i-\lambda_j)]U^T$.
The total coefficient is $L_R+(T+T^T)R$. Apply the transposed raw
map to obtain the CASCI source. Discarded **nonzero** eigenvalues
matter. Rotations of the retained orthonormal basis, including the
diagonalization of the projected Dyall operator, cancel by stationarity.

A direct test sets $R=\mathrm{diag}(1,1,1/2)$, keeps the degenerate
unit pair and perturbs only the discarded row by $dR_{31}=1$.
For $y=e_1$ and $\rho=e_3$ the direct raw derivative vanishes.
The projector term gives $2\rho^T dB x=4/3$, also obtained from
an independent finite difference of the right singular projector
after an arbitrary rotation within the kept pair.

For a molecular control, `test_water_projector_sensitivity` disables
only the discarded-kept term in the adjoint of H₂O CAS(4,4) with two
frozen orbitals and a $10^{-4}$ cutoff. At rank 25 the largest
change in a density element is $1.38\times10^{-6}$, and the third-order
field slope changes by $1.98\times10^{-7}$. This exceeds the complete
derivative's field errors in the table below.

### Same-spin resolvent and safeguards

Let $g$ be the coefficient of $dc$ in $de$ after combining the
connection, Fock and projector terms. $Y$ spans the complement of $c$
in its $S,M_S$ subspace. For each order use the adjoint

```math
z=-Y[Y^T(H_\mathrm{act}-E_\mathrm{act})Y]^{-1}Y^Tg,\qquad
dE_\mathrm{CI}=z^T(dH_\mathrm{act})c .
```

The active density addition is the symmetric part of
$\langle z|E_{pq}|c\rangle$. Both signs of the denominators are
retained for excited states. This gauge enforces $c^Tz=0$ and zero
trace of every correlation density. Opposite-spin degeneracies
cannot couple through the specified operators.

- `gap_tol` (default $10^{-7}$ hartree) rejects a same-spin CASCI
  gap or absolute retained Dyall denominator at or below that value.
  No root averaging or level shift is introduced.
- `metric_tol` (default $10^{-10}$, dimensionless) rejects raw overlap
  eigenvalues this close to `r.thresh`, including wholly dropped blocks.
  The derivative is local to a fixed rank. A finite field can still
  leave this interval. The calculation checks projected residuals,
  semicanonical core/virtual rotation invariance, CASCI spin and
  normalization, and the energy coefficients reconstructed from
  determinant actions.
- The energy and right amplitudes use the usual contracted solver.
  Response builds sparse $E_{pq}$ maps and the array $E_{pq}y_i$
  of size $O(m n^2 N_\mathrm{det})$ for $n$ correlated orbitals.
  $N_\mathrm{det}=\binom n{N_\alpha}\binom n{N_\beta}$ excludes
  frozen electrons. `max_memory` (default 2000 decimal MB) guards the
  estimated working arrays before this expansion. It is not a bound
  on Python, BLAS or CUDA allocator overhead. The implementation
  requires fewer than 64 correlated orbitals and at most 2000
  active determinants. It is a small-system implementation.
- With `backend='gpu'` the right amplitudes, sparse excitation products,
  determinant Hamiltonian actions and adjoints run on CUDA. Link
  construction, metric eigendecompositions, spin-projected active
  resolvent and final AO transformations use the host.

## Reproduction

```bash
python -m pytest -sv tests/test_fic_nevpt_relax.py
python -m benchmarks.fic_nevpt_relax --backend gpu
```

Field points rebuild the CASCI eigenvector, the raw vectors, the
retained metric space, the semicanonical orbitals and the Dyall operator.
The benchmark uses the geometries in `benchmarks.fic_nevpt_field`,
STO-3G, and a real nonlocal AO operator drawn with NumPy seed 42.
For BeH₂ a second energy algorithm reconstructs the external configurations
directly as determinant vectors, applies an SVD at the squared singular
value threshold, solves the projected problem at 32 complex couplings
of radius 0.4 and extracts coefficients by Fourier analysis at each field.
The other field energies use the CPU contracted solver. All roots retain
the specified spin and a full CAS wavefunction overlap above 0.9999998.

On an NVIDIA A100-SXM4-40GB the maximum absolute errors over orders
$0,\ldots,m$ were as follows. The two central differences use $h=2\times
10^{-4}$ and $h/2$, except $h=10^{-4}$ for the two CAS(4,4) rows.
“Change” measures the difference from the fixed-reference derivative.
“Device” compares the GPU and CPU order-resolved AO density elements.

| System, CAS | $m$ | Frozen | Rank | Change | $h$ | $h/2$ | Richardson | Device |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| BeH₂ (2,2) | 7 | 1 | 57 | 2.25e-5 | 4.99e-9 | 1.25e-9 | 3.63e-11 | 2.71e-16 |
| BeH₂ (2,2), $\eta=1$ | 7 | 1 | 57 | 2.25e-5 | 4.99e-9 | 1.25e-9 | 3.63e-11 | 2.46e-16 |
| NH₂ doublet (3,3) | 3 | 1 | 93 | 1.28e-3 | 2.61e-8 | 6.65e-9 | 1.77e-10 | 2.55e-15 |
| H₂O excited singlet (4,3) | 4 | 1 | 54 | 6.40e-4 | 7.85e-9 | 1.96e-9 | 9.70e-11 | 3.06e-16 |
| H₂O (4,4), cutoff $10^{-4}$ | 5 | 2 | 25 | 2.68e-3 | 1.15e-9 | 5.14e-10 | 3.01e-10 | 6.54e-16 |
| H₂O (4,4), cutoff $10^{-6}$ | 5 | 2 | 30 | 2.68e-3 | 1.15e-9 | 5.14e-10 | 3.01e-10 | 7.39e-15 |

Additional tests change phases and rotate the core, active and virtual
orbitals, compare lower-order prefixes, verify the fully active limit,
and check the charged dipole origin shift. At a 20 Å bond length, H₂
has a singlet and triplet degenerate to $10^{-10}$ hartree with an
isolated singlet root in its spin sector. The calculation succeeds.
At the same geometry H₂⁺ has two nearly degenerate doublets and the
isolated-root derivative is rejected.


## Following canonical RHF subspaces

```python
# Choose canonical RHF orbitals and their partitions before CASCI.
mc.canonicalization = False
mc.kernel(mf.mo_coeff)
r = fic_nevpt(mc, order=4, nfrozen=1)
p = r.properties().relaxed('rhf', mc=mc)
print(p.dipole(), p.orbital_gap)
```

The original complete, real, closed-shell RHF reference must be converged
with exact integrals or the [same density fit as the CAS
reference](M5_FIC_NEVPT_RI.md). The code rebuilds its Fock matrix, verifies
canonicity and matches its orbital projectors to the frozen, correlated
core, active and virtual subspaces. Internal rotations of each subspace
are allowed, including rotations between occupied and unoccupied
orbitals **within the active space**. CASCI canonicalization may mix
frozen and correlated core orbitals. The example prevents this ambiguity.

In addition to the CASCI-root density, the adjoint needs the derivative
with respect to the two-electron integrals at fixed orbitals. In chemists'
notation use $dE=\gamma:dh+\Gamma:dg/2$ for real, eightfold-symmetric
integral variations. Form pair transition densities from
$\langle E_{qp}y_i|E_{rs}y_j\rangle-\delta_{qr}\langle y_i|E_{ps}|y_j\rangle$.
Use the same polynomial as for $\gamma$, retaining the purely active
quartet in the Dyall part. The inactive Fock and active core potential
also vary with $g$. Their coefficients in the numerator of $de$ are

```math
(1-t)\left[L_{cc,vv}:G_{dg}(\gamma_0)
           +L_{aa}:G_{dg}(d_\mathrm{core})\right],
```

where the first $L$ keeps the two diagonal blocks separately and all
densities in this equation exclude frozen orbitals. Embed the CI adjoint
in the determinant space to include its core-active pair density. A frozen
closed shell adds its own reference pairs and the cross potential
$\gamma_\mathrm{corr}:G_{dg}(d_\mathrm{frozen})$ at every order.
These coefficients supply the orbital chain rule and the explicit ERI derivative below.

For $dC=C\kappa$ with $\kappa^T=-\kappa$, the energy gradient with
respect to independent rotations is $P-P^T$ with

```math
P_{pq}=2\sum_r h_{pr}\gamma_{qr}+2\sum_{rst}g_{prst}\Gamma_{qrst}.
```

All four intraspace gradient blocks must vanish. Transform the remaining
coefficients to the canonical RHF basis. Differentiating the off-diagonal
RHF equations at fixed overlap gives

```math
(\epsilon_a-\epsilon_i)\kappa_{ai}+G(\delta d)_{ai}=-O_{ai},
\qquad \delta d_{ai}=\delta d_{ia}=2\kappa_{ai}
```

for occupied $i$ and empty $a$. For pairs with equal occupation spanning
different subspaces, including a frozen/correlated split, the rotation is
$\kappa_{pq}=(O+G(\delta d))_{pq}/(\epsilon_q-\epsilon_p)$.
Substituting these rotations into the energy gradient gives a direct
operator coefficient and an extra source on the occupied-virtual
variables. One adjoint CPHF solve per energy order then suffices for
all symmetric operators. Both the reference and the correlation
increments can acquire orbital response. The density can now include
frozen-orbital off-diagonal terms.

Canonical selection requires a positive occupied-virtual gap and
separated same-occupation orbitals across partition boundaries.
Near-singular response Hessians are rejected at `gap_tol` in hartree.
`orbital_gap` gives the smallest absolute CPHF matrix eigenvalue.
A finite gap alone does not establish RHF stability.
The pair density contractions run on the selected backend. The
full-MO ERIs, orbital gradient, RHF Hessian and its diagonalization use
the host. This adds order $O((m+1)n_\mathrm{MO}^4)$ working storage
including frozen orbitals. Unrestricted Hartree–Fock references
remain outside this orbital path.

### Checks

For the following rows the perturbed calculations solve RHF, CASCI
and FIC-NEVPT from the field-dependent Hamiltonian at both signs of
$2\times10^{-4}$ and $10^{-4}$. The lowest full CAS overlap was
0.99999990. With the same error definitions and device as above,

| System, CAS | $m$ | Frozen | Rank | $h$ | $h/2$ | Richardson | Device |
|---|---:|---:|---:|---:|---:|---:|---:|
| BeH₂ (2,2) | 7 | 0 | 124 | 1.99e-8 | 4.95e-9 | 2.05e-11 | 2.49e-16 |
| BeH₂ (2,2), $\eta=1$ | 7 | 1 | 57 | 1.99e-8 | 4.95e-9 | 2.05e-11 | 1.44e-16 |
| H₂O excited singlet (4,3) | 4 | 1 | 54 | 7.99e-9 | 2.48e-9 | 6.45e-10 | 3.26e-16 |
| H₂O (4,4) | 3 | 2 | 30 | 2.02e-9 | 4.94e-10 | 2.05e-11 | 4.68e-15 |
| LiH 1.5 Å (2,2), $\eta=1$ | 4 | 1 | 12 | 1.20e-8 | 2.97e-9 | 7.78e-11 | 2.60e-17 |

`tests/test_fic_nevpt_orbitals.py` also exercises the selection boundary
in atomic Be. The RHF $2p$ triplet is degenerate to below $10^{-10}$
hartree. Selecting one member for CAS(2,2) rejects the derivative.
Selecting all three for CAS(2,4) retains a spherical $p$-shell density
and zero dipole.


## Single-state CASSCF response

`r.properties().relaxed('casscf', mc=mc)` follows a stationary,
unconstrained single-state CASSCF. Use the original `mc`. The
orbital gradient is checked for the selected root with the integrals
of the calculation. The reference energy is stationary. Its first
derivative is the ordinary reference density, while the higher-order
increments acquire both CI and orbital relaxation. All orbitals
optimize in CASSCF, including any inactive orbitals excluded from
FIC-NEVPT. Freezing a proper subset of the inactive core in
FIC-NEVPT requires canonically separated subspaces of the
selected-state Fock matrix, as described below.
For fixed-weight state averages use
[`'sa-casscf'`](M5_FIC_NEVPT_STATE_AVERAGE.md). Constrained orbital
optimizations are outside both responses.

The reference equations use the orbital and CI blocks of
[Sun, Yang and Chan, arXiv:1610.08394, pp. 4–5, Eqs. (14)–(23)](https://arxiv.org/pdf/1610.08394#page=4).
The following elimination for the projected energy derivative uses
the same-spin CASCI inverse $R=Y[Y^T(H_\mathrm{act}-E_\mathrm{act})Y]^{-1}Y^T$
introduced above. Let $K_j$ span the independent core-active, core-virtual
and active-virtual rotations. For each generator transform both indices
of $h$ and all four indices of $g$ to first order. Denote the resulting
active Hamiltonian variation on the reference by
$M_j=\partial_j H_\mathrm{act}\,c$ including the changing core potential.
Write $A$ for the fixed-CI orbital Hessian, obtained by differentiating
the reference orbital gradient with these integral variations. The
linearized CI equation and reduced orbital equation for source $O$ are

```math
dc=-R(M\kappa+O_\mathrm{act}c),\qquad
(A-2M^TRM)\kappa=-b(O)+2M^T R\,O_\mathrm{act}c.
```

Here $b(O)$ is the explicit operator derivative of the reference
orbital gradient at fixed CI. The factor two in the orbital row
arises from differentiating the real reference expectation with
respect to the ket and bra. If $l$ is the higher-order orbital
gradient after CASCI relaxation, solve for
$u=-l(A-2M^TRM)^{-1}$. The orbital part of the density is

```math
K\gamma_0-\gamma_0 K
 + \operatorname{sym}\langle -2uM^TR | E_\mathrm{act} | c \rangle ,
\qquad K=\sum_j u_j K_j .
```

The response matrix must be symmetric within roundoff and separated
from singularity by `gap_tol`. A stationary solution can be a saddle.
The calculation follows the specified local state and makes no global
minimum assertion. The additional small orbital Hessian, mixed block
and final adjoint solve use the host.

For independent verification, every finite-field point optimizes a
PySCF CASSCF and further reduces the orbital gradient with numerical
root finding on PySCF's own `get_grad`. This is confined to the
benchmark. It prevents division of residual orbital optimization
errors by the small field step. The benchmark checks a maximum
gradient below $10^{-11}$ and follows the root by wavefunction
overlap.

The analytic path checks that the independently reconstructed reference
orbital gradient is below $10^{-8}$ hartree per radian and then uses
the stationary value zero for its orbital source. This check uses the
CI eigenvector and integrals from the energy calculation.

The independent controls diagonalize the full small CAS matrix at
every field and at every optimization step, selecting the lowest root
of the required spin. On the A100 with steps $2\times10^{-4}$ and
$10^{-4}$, the minimum full-CAS overlap was 0.99999983.

| System, CAS | $m$ | Frozen | Rank | $h$ | $h/2$ | Richardson | Device |
|---|---:|---:|---:|---:|---:|---:|---:|
| BeH₂ (2,2) | 7 | 0 | 124 | 5.56e-9 | 1.44e-9 | 6.17e-11 | 3.92e-16 |
| LiH 1.5 Å (2,2), $\eta=1$ | 4 | 1 | 12 | 1.50e-8 | 3.73e-9 | 6.80e-12 | 2.78e-17 |
| H₂O (4,3) | 4 | 0 | 98 | 5.64e-10 | 2.08e-10 | 8.98e-11 | 3.19e-16 |
| NH₂ doublet (3,3) | 3 | 0 | 156 | 2.53e-8 | 6.34e-9 | 2.37e-11 | 6.98e-16 |

### Why the benchmark resolves the CI in each orbital gradient

An initial warm-started field control gave Richardson errors of
$9.50\times10^{-7}$ for BeH₂ and $8.04\times10^{-7}$ for LiH.
Run `python -m benchmarks.fic_nevpt_relax --solver-control` to inspect
this control independently. With a CI energy tolerance of $10^{-14}$,
the zero-field LiH orbital gradient from the iterative CI was
$3.40\times10^{-16}$, but the CAS eigenvector residual was
$8.39\times10^{-8}$. A full diagonalization at those same orbitals
gave an orbital gradient of $1.62\times10^{-8}$. For BeH₂ the
corresponding numbers were $6.44\times10^{-16}$, $2.20\times10^{-8}$
and $7.45\times10^{-9}$. A small iterative orbital gradient alone
can therefore conceal CI errors that a field difference amplifies.

For NH₂, unrestricted selection of the lowest root at fixed
$M_S=1/2$ gave $\langle S^2\rangle=3.75$ even at zero field.
Adjacent field points retained a large wavefunction overlap with
this quartet. The intended doublet has $\langle S^2\rangle=0.75$.
Explicit spin checks and the independently resolved eigenvectors
are both needed for this control. No ORCA data enter this diagnosis.


## Static derivative with respect to the ERIs

For the same three choices of reference, `eri_density` returns the
coefficient $\Gamma$ defined by

```math
dE = \sum_{pq}\gamma_{pq}\,dh_{pq}
   + \tfrac12\sum_{pqrs}\Gamma_{pqrs}\,dg_{pqrs}.
```

This convention uses an Einstein sum over **all ordered** chemists'
indices. The operator and the coefficient are symmetric under exchange
of the two members of either pair, and under exchange of the two pairs.
The method returns a real, eightfold-symmetrized derivative. It has
insufficient information to reconstruct a general unsymmetrized 2-RDM.
No packed-integral multiplicities are needed in `two_body`.

```python
p = r.properties().relaxed('rhf', mc=mc)
gamma = p.eri_density(ao_repr=True, by_order=True)
# dg has shape (..., nao, nao, nao, nao)
slopes = p.two_body(dg, ao_repr=True, by_order=True)
```

The reference contribution is at order zero, again including frozen
electrons. `by_order=False` sums through the requested PT order.
The orbital adjoints use this coefficient internally even for one-body
properties. At fixed orbital subspaces a one-body request skips the
pair contractions, so requesting the ERI density first avoids repeating
the determinant work if both coefficients are needed. Arrays in the
MO and AO bases contain four full indices. The memory estimate includes
the additional full-MO arrays. AO transformation uses the host.

The direct and CASCI terms are the pair coefficients used to form the
orbital gradient. Two further orbital terms are important.

- In RHF the adjoint multiplies the perturbation of the Fock matrix.
  Substituting $dh+G_{dg}(d_\mathrm{RHF})$ for the original one-body
  source gives the additional pair coefficient
  $2\,\operatorname{sym}_8(\Delta\gamma_\mathrm{orb}
  \otimes_G d_\mathrm{RHF})$, where
  $(a\otimes_G b)_{pqrs}=a_{pq}b_{rs}-a_{pr}b_{qs}/2$.
- For CASSCF apply the adjoint rotation $K$ to the four indices of
  $\Gamma_0$. Then add the symmetrized transition pair density from
  $-2uM^T R$ in the active space and its cross potential with the
  inactive core. The active transition and final orbital terms are
  evaluated on the host. The larger determinant pair contractions
  still follow the selected backend.

### A constant pair operator tests the partition derivative

A useful diagnostic is $dg_{pqrs}=\delta_{pq}\delta_{rs}$ in an
orthonormal basis, or $S_{\mu\nu}S_{\lambda\sigma}$ in the AO basis.
The full Hamiltonian shifts by $N(N-1)/2$ on every $N$-electron state.
The spin-averaged Fock contribution shifts by $NI-\gamma_0/2$.
For a determinant block with $k$ inactive holes and $l$ external
particles, the active electron count changes by $k-l$. Combining the
inactive and virtual Fock shifts with the active Hamiltonian gives

```math
d(H_D-E_D)_{k,l}=\tfrac12\left[k+l+(k-l)^2\right].
```

This expression also holds when a closed frozen shell is folded into
$h$. The perturbation therefore changes the partition at finite order,
even though it shifts the exact Hamiltonian by a scalar. In particular
$dE_2=\langle y_1|d(H_D-E_D)|y_1\rangle$ can be positive. A trace
constraint appropriate to a normalized wavefunction 2-RDM would remove
this genuine derivative of the selected finite series.

### Independent two-electron field benchmark

```bash
python -m pytest -sv tests/test_fic_nevpt_eri.py
python -m benchmarks.fic_nevpt_eri --backend gpu
```

The control perturbs the full AO integral array, including all
frozen indices. It uses PySCF in-core integrals throughout the
displaced SCF and active-space solves. The explicit integral array
is preserved when copying the SCF object. For each field point the
benchmark independently transforms all four indices, rebuilds the
frozen potential and constant, and verifies the CAS energy from a
full determinant action to $10^{-10}$ hartree. This catches lost
perturbations, including one found in an early CASSCF test where
copying a PySCF SCF object discarded its in-core integrals.
The field energies then use explicit determinant contractions,
a fresh SVD and the complex-coupling contour of the BeH₂ check above.
No displaced point uses the production FIC-NEVPT recurrence.


On the A100, the largest unperturbed energy error relative to the
independent determinant control was $4.27\times10^{-14}$ hartree.
The smallest wavefunction overlap was 0.99999927. The nonlocal
operators use NumPy seed 429, as defined by `operator` in the script.
All rows below use one frozen orbital. The two RHF rows repeat the
same derivative with different step pairs. The device column compares
the order-resolved AO $\Gamma$ elements. The field slopes use the
one-half factor in `two_body`.

| System, CAS | $m$ | $h$ | Error at $h$ | At $h/2$ | Richardson | Device |
|---|---:|---:|---:|---:|---:|---:|
| BeH₂ (2,2), constant pair | 7 | 2e-4 | 1.84e-9 | 4.60e-10 | 2.42e-11 | 5.63e-16 |
| BeH₂ (2,2) | 7 | 2e-4 | 9.74e-8 | 2.44e-8 | 5.69e-12 | 5.63e-16 |
| H₂O excited singlet (4,3) | 4 | 2e-4 | 9.42e-7 | 2.36e-7 | 5.35e-11 | 1.03e-15 |
| NH₂ doublet (3,3) | 3 | 2e-4 | 2.69e-7 | 6.73e-8 | 6.74e-11 | 5.28e-15 |
| BeH₂ RHF (2,2), $\eta=1$ | 7 | 2e-4 | 1.30e-5 | 3.22e-6 | 4.42e-8 | 2.98e-16 |
| BeH₂ RHF (2,2), $\eta=1$ | 7 | 5e-5 | 8.02e-7 | 2.00e-7 | 2.92e-10 | 2.98e-16 |
| LiH CASSCF (2,2) | 4 | 2e-4 | 3.07e-8 | 7.67e-9 | 9.05e-12 | 2.22e-16 |

The RHF example is sensitive to the finite field. Halving the
coarse step to $10^{-4}$ reduced the extrapolated error to
$2.83\times10^{-9}$. At $5\times10^{-5}$ the smaller direct errors
and the further reduction of the extrapolated error are consistent
with truncation of the field expansion. The production derivative
has no field step.

For BeH₂ the constant-pair derivative at order zero is 15. The
second-order derivative is 0.023213661921, also recovered by
summing the analytical gap shifts above with squared first amplitudes
grouped by excitation class. Another independent control scales $h$
and $g$ together. Both Hamiltonians then scale uniformly and the
contracted derivatives must reproduce the entire series of electronic
energies, order by order, for all three reference choices.


## Partially frozen inactive core after CASSCF

```python
# mc is an unconstrained stationary CASSCF for one root.
mc.mo_coeff, mc.ci, mc.mo_energy = mc.canonicalize(sort=True, cas_natorb=False)
r = fic_nevpt(mc, order=4, nfrozen=1)
p = r.properties().relaxed('casscf', mc=mc)
print(p.dipole())
```

Here `nfrozen` applies to the perturbation theory. **All** inactive
orbitals still participate in the CASSCF optimization. The derivative
tracks a fixed group of core eigenvectors under changes to the
selected-state spin-averaged Fock matrix
$F=h+G_g(\gamma_0)$. This is the convention of PySCF's
[CAS canonicalization and Fock construction](https://pyscf.org/_modules/pyscf/mcscf/casci.html#canonicalize).
It is distinct from using the original RHF Fock matrix or keeping the
ordering of noncanonical CASSCF orbitals. The solver diagonalizes both
inactive blocks internally. Across the split, the largest off-diagonal
matrix element must be at most $10^{-8}$ hartree. A separation no
larger than `gap_tol` across this boundary raises an error. Degeneracy
inside a single block does not require a denominator.

In an unconstrained CASSCF both groups have occupation two. Rotations
between them are absent from the nonredundant orbital Hessian. They
become observable for the correlation energy when only one group
can be excited. First remove the corresponding selection equations.
For $p$ in the correlated core and $q$ in the frozen group, let $l_{pq}$
be the FIC-NEVPT energy gradient after the CASCI adjoint. Define the
symmetric matrix $W$ with $W_{pq}=W_{qp}=l_{pq}/[2(\epsilon_q-\epsilon_p)]$
on these pairs and zeros elsewhere. The rotation source is $W:dF$,
where $dF$ is evaluated before the compensating internal core rotation.

- At fixed CI and fixed other rotations this adds $W$ to $\gamma$
  and $2\,\operatorname{sym}_8(W\otimes_G\gamma_0)$ to $\Gamma$.
- The CI-dependent contribution is $G_g(W):d\gamma_0$. Put
  $b=G_g(W)_{aa}\cdot E_\mathrm{act} c$ and add transition densities
  from the new CI adjoint $-2 R b$, including the inactive potential.
- Transforming the integrals by each nonredundant rotation induces these
  same variations. Add the orbital gradient computed from the two
  density additions to the source for the usual CASSCF adjoint.
  The independent rotations inside the entire inactive block must now
  have zero gradient. This cancellation is checked before solving the
  reduced orbital system.

The frozen and nonfrozen limits have no boundary equation. The
correction vanishes identically for the reference at order zero.

### Selection-specific checks

```bash
python -m pytest -sv tests/test_fic_nevpt_core.py
python -m benchmarks.fic_nevpt_core --backend gpu
```

For a perturbation with only the off-diagonal core pair of BeH₂
nonzero, the reference energy and subspaces are stationary and
the operator has no explicit matrix elements in the frozen-core
projected correlation problem. A fixed-orbital calculation gives
less than $10^{-16}$ for the second-order slope. Following the
canonical split gives $7.79886736\times10^{-4}$. The full reoptimized,
recanonicalized finite-field control differs by at most
$2.52\times10^{-11}$ after extrapolation over orders zero to four.

For Li₂ at 12 Å in STO-3G, CAS(2,2), the same-spin active root
is isolated but the two inactive Fock eigenvalues are within
$10^{-7}$ hartree. Freezing one of the two gives no reliable
isolated-subspace derivative. A separate test applies arbitrary
rotations and phases within the inactive groups of H₂O and checks
both AO derivative tensors.


For the following fully reoptimized CPU references the one-body
field used $h=2\times10^{-4}$ and $h/2$. The independent determinant
two-body control used $h=5\times10^{-5}$ and $h/2$. The reported
errors are maxima over all orders after Richardson extrapolation.
In each case the largest error was in the reference energy
derivative. Considering only the perturbative increments, the largest
one- and two-electron slope errors were $4.70\times10^{-12}$ and
$1.87\times10^{-11}$ respectively. The benchmark reports the
signed error at each order, reference gradient, spin, canonical
split gap and absolute reduced orbital Hessian gap.

| System, CAS | $m$ | Frozen | Rank | One-body error | Two-body error |
|---|---:|---:|---:|---:|---:|
| BeH₂ (2,2) | 7 | 1 | 57 | 3.39e-12 | 1.94e-11 |
| H₂O (4,3), $\eta=1$ | 4 | 1 | 62 | 1.35e-10 | 1.27e-9 |
| H₂O (4,3) | 4 | 2 | 34 | 1.35e-10 | 1.32e-9 |
| NH₂ doublet (3,3) | 3 | 1 | 95 | 3.02e-10 | 2.60e-11 |

The largest independently evaluated orbital gradient component
was $4.45\times10^{-15}$ hartree per radian. The smallest separation
across the selection boundary was 0.23365015 hartree, for the second
water split. The two water calculations have the same variational
reference but retain different external spaces.

The same partial-freeze series on the A100-SXM4-40GB reproduced
the host AO derivative matrices to $4.25\times10^{-16}$ for $\gamma$
and $8.88\times10^{-16}$ for $\Gamma$. The fully active H₂ limit has
no independent CASSCF orbital rotation. In that case both orbital
choices reproduce the same fixed-subspace derivative tensors.
The tests also reject an orbital constraint in the CASSCF optimization
even when the later PT calculation freezes the same orbital.
