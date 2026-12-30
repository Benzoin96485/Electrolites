# Static FIC-NEVPT response of an isolated CASCI root

`result.properties().relaxed()` differentiates the actual [FIC-NEVPT3,
FIC-NEVPT4(SD) and FIC-NEVPTX(SD) energy](M5_FIC_NEVPT.md). Its default
follows the chosen CASCI eigenvector at fixed orbital subspaces. Existing
[fixed-reference properties](M5_FIC_NEVPT_PROPERTIES.md) are unchanged.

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
