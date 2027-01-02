# CASPT2-K one-electron response at fixed reference

For a solved [CASPT2-K](M5_CASPT2K.md) state,
`pt.fixed_reference_properties()` returns three spin-summed one-electron
matrices. The **derivative** includes the change of both regularized
Koopmans fits. This choice has a measurable consequence even in a
spatially constant field. The trace can differ from the number of
electrons. Use the **expectation** for the charge distribution of a
normalized state. For matrix elements between two such states, see
[transition densities and SOC](M5_CASPT2K_TRANSITIONS.md).

| `kind` | Definition |
|---|---|
| `'derivative'` (default) | Derivative of the reference plus corrected PT2 energy with respect to a one-electron integral |
| `'expectation'` | Expectation in the normalized sum of the reference and first-order wavefunctions |
| `'reference'` | Expectation in the CAS state |

All three hold the input MOs and selected CAS vector fixed. There is
no SCF, CI or CASSCF relaxation in this interface. Use
[CASCI response](M5_CASPT2K_CASCI.md) to follow the selected CI vector.
[Integral derivatives](M5_CASPT2K_ORBITALS.md) also cover two-electron
operators, orbital relaxation and nuclear gradients.
For the derivative the code updates
the ordinary Fock matrix, the symmetrized commutators, both fits and
the first-order equations. It also follows rotations used *internally*
for canonicalization and the fit. The derivation below starts from
the [published energy definition](https://doi.org/10.1063/5.0010019).
The derivative is an Electrolites extension. It uses one attachment
operator throughout class A. The
[ITUV diagnostic](M5_CASPT2K_ITUV.md) is separate.

## Usage

```python
from pyscf import gto, mcscf, scf
from electrolites.caspt2k import CASPT2K

mol = gto.M(atom='Be 0 0 0; H 0 .1 1.3; H .05 0 -1.4',
            basis='sto-3g', verbose=0)
mc = mcscf.CASCI(scf.RHF(mol).run(conv_tol=1e-12), 2, 2).run()
pt = CASPT2K(mc)
pt.backend = 'cpu'             # or 'gpu'
pt.h_class = 'store'
pt.kernel()
assert pt.converged

p = pt.fixed_reference_properties()
gamma = p.make_rdm1(ao_repr=True)
response = p.one_body(mol.intor_symmetric('int1e_kin'), ao_repr=True)
mu = p.dipole()
mu_state = p.dipole(kind='expectation')
mu_correction = mu - p.dipole(kind='reference')
delta_n = p.trace_defect
```

The MO representation is in `pt.mo_coeff` order, including frozen
orbitals. `ao_repr=True` selects the AO basis. `one_body` accepts a real
symmetric operator or batch of shape `(..., n, n)` and supplies its
electronic contribution. `dipole` includes the nuclei and returns
$e\,a_0$. The origin is in bohr and defaults to the coordinate origin.
Results are NumPy arrays. Retain `p` to reuse the matrices.

The field convention is $h(F)=h+F\cdot r$ and
$E_{\rm nuc}(F)=E_{\rm nuc}(0)-F\cdot\sum_A Z_A R_A$.
The derivative dipole is $-\partial E/\partial F$. For molecular
charge $Q$, origin displacement $a$ and
$\Delta N=\mathrm{Tr}(S_{\rm AO}\gamma_{\rm AO})-N$,

```math
\mu(O+a) - \mu(O) = -(Q-\Delta N)a.
```

For the normalized expectations $\Delta N=0$. The derivative stores
its actual value in `trace_defect`. Subtracting this defect by hand
would change the derivative.

## Differentiating the equations

Let $v$ be the reference coupling and $A$ the orthonormal projected
zeroth-order matrix with the reference energy subtracted. Write $B$
for the blocks of $A$ within each class. For `coupled=False` set $A=B$.
For the real and imaginary shifts $s$ and $\eta$, put

```math
G=(B+sI)^{-1},\quad L=sI+\eta^2G,\quad
(A+L)x=-v,\quad E_2=2v^T x+x^T A x.
```

The last formula is the corrected energy at the converged amplitudes.
If $\eta=0$ the inverse $G$ is unnecessary. With the adjoint
$(A+L)z=Lx$ the differential is

```math
dE_2=2(x+z)^Tdv+x^T(dA)x+2z^T(dA)x-2\eta^2(Gz)^T(dB)(Gx).
```

The reference derivative adds $\langle0|dh|0\rangle$. For unshifted
amplitudes $z=0$. For a nonzero shift the last two terms matter even
when the residual vanishes. The [implementation](../electrolites/caspt2k_response.py)
polarizes the quadratic terms into centered one-body expectations.
For example the two terms in $dA$ are the quadratic form on $x+z$
minus the one on $z$. It uses [active vectors grouped by external
spin occupations](M4_NEVPT2_DENSITY.md) to avoid forming a four-body
density. The diagonal terms center on the reference expectation
times the amplitude norm. The interclass terms appear only for the
coupled solve.

### Active fit

Take the active part of each centered quadratic form separately for
A/B/E and C/F/G. Contract these two matrices with $dF^+$ and $dF^-$
in place of the ordinary active $dh$. At fixed reference, in a fixed
fit frame with density $D$, the symmetrized right-hand sides change by

```math
dK^+=\mathrm{sym}[(2I-D)dh],\qquad dK^-=-\mathrm{sym}[D\,dh].
```

The perturbed reference need not be an eigenvector, so the derivative
uses the actual commutator. Replacing the right-hand action of the
Hamiltonian by a scalar reference energy away from the stationary
point would give a different derivative.

For the [packed equations](M5_CASPT2K.md#packing-eq-19-and-checking-the-erratum)
write $y=r(X)k$, $r(w)=w/(w^2+\alpha^2)$ and $\alpha=\texttt{treg}$.
If $g$ is the symmetric derivative with respect to $F$, the derivative
with respect to the packed unknown $y$ is $2g_{ij}$, including the
diagonal. Apply $r(X)$ once to this adjoint, then unpack into a symmetric
matrix with half the weight on off-diagonal entries. For a constant
potential the exact unregularized solution $F'=I$ instead acquires the
factors $w^2/(w^2+\alpha^2)$ along the packed eigendirections. This
explains the trace defect. A discarded null space can also limit this
argument for a pseudoinverse.

The reference fit frame is fixed. A canonical fit follows the Fock
eigenvectors. A natural fit follows the Fock eigenvectors only inside
occupation groups tied under the solver convention. If the lower
triangle of a symmetric matrix rotates by $I+T$ to first order,
$dk_{\rm rot}=Tk$ and $dX_{\rm rot}=TX+XT^T$. The change of the
output coordinates adds $T^Ty$ on returning to the original frame.
In the eigenbasis of $X$ the Fréchet derivative of $r(X)$ multiplies
each $dX_{ij}$ by

```math
\frac{\alpha^2-w_iw_j}{(w_i^2+\alpha^2)(w_j^2+\alpha^2)} .
```

This also covers repeated eigenvalues for $\alpha>0$. For
$\alpha=0$ the code uses divided differences on the fixed-rank
pseudoinverse. Degenerate Fock axes used to select a fit orientation
require an explicit `active_basis='reference'` and another energy solve.

### Retained contracted space

At fixed CI, orthogonal transformations of the raw functions leave an
unscaled spectral projector invariant. Repeated external indices of
B, E, F and G use different coordinates from distinct pairs. B and F
also use just one active triangle for a repeated index. With a finite
cutoff the retained *physical* span can therefore rotate even at fixed
rank. The [projector derivative](../electrolites/_caspt2k_metric.py)
uses only residuals normal to that span. For overlap $S$, raw
orthonormalization columns $W$ and unprojected covector $r$ they are
$r_\perp=r-SW(W^Tr)$. The correction includes each external index and
its exchanged partner. For a rotation $K$ on a raw active pair,
$dS=K^T S+S K$. In the packed Gram matrix $M$ the derivative from a
kept direction $i$ into a discarded direction $j$ uses
$u_j^T(dM)u_i/(w_i-w_j)$, plus the direct rotation of the raw vectors.

`fixed_space=True` freezes the retained physical span for this part
only. It is required for scaled metrics or a separate diagonal cutoff.
The two fitted operators and any fit-frame response still change.
Exactly crossing a rank cutoff can make the derivative discontinuous.

## Validation

The [independent field benchmark](../benchmarks/caspt2k_response.py)
embeds the [distorted CH₂ triplet](M5_CASPT2K_ITUV.md) in 735 explicit
determinants. It retains 187 external states by singular value
decomposition, acts with spin-free operators on the determinant
vectors, builds the commutators directly and solves an augmented
least-squares fit for each sector. The projected Hamiltonian is affine
in the field for this fixed input fit and span. Dense linear solves
at the positive and negative field points use the full shifted
equations. The correction at zero field agrees within 3e−16 Eh and
the normalized AO expectation within 1e−12.

The table gives the largest absolute discrepancies across six cases
covering coupled and diagonal calculations, real and imaginary shifts
separately and together. The last column uses $(4d(h/2)-d(h))/3$.
The random AO operator uses seed 17.

| Perturbation | $h=0.0002$ | $h=0.0001$ | Extrapolated |
|---|---:|---:|---:|
| Three Cartesian fields | 1.71e−8 | 4.26e−9 | <1e−12 |
| Constant potential | <1e−12 | <1e−12 | <1e−12 |
| Random symmetric matrix | 3.74e−6 | 9.35e−7 | <1.8e−11 |

At `treg=0.01` the unshifted coupled correction in this example has
$\partial E_2/\partial c=+8.7343689\times10^{-5}$ for $h+c S_{\rm AO}$.
The resulting dipole in $e\,a_0$ is
$(0.00246285,0.01703462,-0.06986956)$ at the coordinate origin.
The normalized expectation gives $(0.00257667,0.0206034,-0.06727926)$.

The [tests](../tests/test_caspt2k_response.py) also rerun the actual
energy kernel with a perturbed one-electron operator, keeping the
supplied CI vector and orbitals fixed. For the second singlet of
distorted CH₄ with $s=0.2$ and $\eta=0.15$, omitting the retained-space
response gives a discrepancy of $1.54\times10^{-7}$ for the random
operator. Including it brings the discrepancy below $10^{-9}$.
At the default cutoff the B and F repeated-index blocks both have
rank 9. They recover rank 10 at $10^{-8}$. Tests also include a frozen
core, fitted integrals, the unregularized inverse, a charged molecule,
an empty external space and comparison of host and GPU solves.

```bash
python -m pytest -q tests/test_caspt2k_response.py
python -m benchmarks.caspt2k_response
python -m benchmarks.caspt2k_response --gpu
```

The primary and adjoint equations and amplitude expansion use the
energy backend. The spin-pattern factorization, one-body contractions,
small fit and projector derivatives, and AO transformations run on the
host. Loose primary amplitudes are refined on a copy to a relative
residual tolerance of $10^{-11}$. Store the full H amplitudes and allow
host space for the raw amplitudes and active strings. This path is
intended for small active spaces. It excludes blockwise elimination
of H, complex orbitals and response of a multistate effective Hamiltonian.
