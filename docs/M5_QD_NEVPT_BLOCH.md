# Bloch QD-NEVPT2

`QDNEVPT2.kernel()` continues to return the arithmetic-symmetrized
energies. After convergence, `pt.heff_bloch` contains the original
nonsymmetric matrix. `pt.bloch()` solves it separately, using the
same contracted wavefunctions. Both modes support strongly
contracted (`'sc'`) and fully internally contracted (`'fic'`) inputs.
The Hermitian solution also provides [state and transition
densities](M5_QD_NEVPT_TRANSITIONS.md).

## Example

```python
import numpy as np
from benchmarks.qd_nevpt_bloch import archived, reference
from electrolites.mrpt2_multistate import QDNEVPT2

mc = reference('beh2', archived('beh2'))
pt = QDNEVPT2(mc, backend='cpu', contraction='sc')
hermitian = pt.kernel()
bloch = pt.bloch()

print(bloch.heff)
print(bloch.e_tot)
print(hermitian)
print(bloch.condition_number)
assert np.allclose(bloch.left.conj().T @ bloch.right, np.eye(3))
assert np.allclose(pt.heff, (pt.heff_bloch + pt.heff_bloch.T)/2)
```

The example replays a three-root BeH₂ calculation in the
[ORCA 7.0.0 archive](../benchmarks/data/qd_nevpt_bloch_orca7.json).
Here $B_{02}=-0.01791548$ Eh and $B_{20}=-0.00443105$ Eh. The
distinction matters even though the right eigenvectors are well
conditioned ($\kappa_2=1.026$).

| Root | Bloch (Eh) | Arithmetic symmetrization (Eh) |
| ---: | ---: | ---: |
| 0 | −15.52889788 | −15.52898325 |
| 1 | −15.36370008 | −15.36370025 |
| 2 | −14.99658714 | −14.99650160 |

## Equation audit

[Angeli, Borini, Cestari and Cimiraglia (2004)](https://doi.org/10.1063/1.1778711),
pp. 4044–4045, give the strongly and partially contracted perturbers in
equations (5) and (6). In their multipartitioning, equations (15)–(17),
each reference $J$ has its own perturbers, denominators and first-order
wave operator. For real reference vectors, equation (18) reads

$$
H^{\rm B}_{IJ}=E_J^{(0)}\delta_{IJ}+B_{IJ},\qquad
B_{IJ}=\sum_{\mu}
\frac{\langle I|H|\mu_J\rangle\langle\mu_J|H|J\rangle}
{E_J^{(0)}-E_{\mu_J}}.
$$

**Every term in column $J$ uses the perturbers of the ket.**
The reference states must be expressed on common orbitals before
the state-specific canonicalizations. The [mixed solver root
rules](M5_MRPT2_SPIN_ROOTS.md) apply. The code uses the state-specific
Fock operator to define the external orbitals and checks convergence
of every column. In the fully internally contracted method (PC in
the article), $B_{IJ}=\langle I|H|1_J\rangle$, using intermediate
normalization. This is a different observable from a
[normalized PT2 transition](M5_MRPT2_TRANSITIONS.md).

In the SC variant, let $v_{eJ}=P_e H|J\rangle$ contain the determinants
with fixed external spatial occupations $e$, and let
$D_J=H_{D,J}-E_J^{(0)}$. The unnormalized form used by the solver is

$$
 B_{IJ}=-\sum_e \langle I|H|v_{eJ}\rangle
      \frac{\langle v_{eJ}|v_{eJ}\rangle}{\langle v_{eJ}|D_J|v_{eJ}\rangle}.
$$

`pt.b` is the correction $B$. `pt.e_single` is the diagonal of
$H^{\rm B}$. `pt.heff`, `pt.si` and `pt.e_tot` retain their Hermitian
meaning. In this QD driver the legacy `heff_raw` field is the input
to the common Hermitian eigensolver and was already symmetrized.

### Which symmetrization?

- Angeli et al., equation (19), describe a des Cloizeaux similarity
  transformation using the overlap of projected states. A similarity
  transformation preserves the spectrum. The method here offers the
  original equation (18) and a separate arithmetic symmetrization.
  It does not implement equation (19).
- The [ORCA 7.0 manual, section 3.18.12](https://www.faccts.de/docs/orca/7.0/manual/contents/modelchemistries/NEVPT2.html)
  describes `QD_Bloch` and `QD_VanVleck`. The latter corresponds to
  $(H^{\rm B}+H^{\rm B\,T})/2$ for these real matrices. Paired runs
  below check this prescription. The [Lang, Sivalingam and Neese
  article](https://doi.org/10.1063/1.5133746) is still pending
  full-text review. We make no claim here about the details of its
  derivation or invariance analysis.

For distinct, well-separated unperturbed energies, scaling $B$ by
$\lambda^2$ gives identical diagonal energy shifts through second
order. The two spectra can differ at fourth order. For the BeH₂
example the largest differences at $\lambda=1,1/2,1/4$ are
$8.55\times10^{-5}$, $5.11\times10^{-6}$ and $3.16\times10^{-7}$ Eh.
This is an algebraic scaling test of the fixed matrix. The argument
does not carry over to degenerate or nearly degenerate levels. In the
synthetic test with equal zeroth-order energies and
$B=\lambda^2\left(\begin{smallmatrix}0&1\\4&0\end{smallmatrix}\right)$,
the Bloch shifts are $\pm2\lambda^2$ and the symmetrized shifts are
$\pm2.5\lambda^2$.

## Numerical conventions

The host eigensolve subtracts a common energy before diagonalization.
Eigenvalues are ordered by real part, then imaginary part. The right
eigenvectors $R$ have unit Euclidean norm with their largest element
real and positive. The left columns $L$ are the dual basis,

$$
 H^{\rm B}R=R\,{\rm diag}(E),\qquad
 L^\dagger H^{\rm B}={\rm diag}(E)L^\dagger,\qquad L^\dagger R=I .
$$

The result carries `left`, `right`, `condition_number`, both scaled
residuals and `biorthogonality_error`. These columns represent
model-space projections. Applying the Hermitian-state convention of
squaring a right eigenvector to obtain populations is generally invalid.
The default AILFT and spin-orbit workflows retain the Hermitian solution.

A nonzero imaginary energy component sets `has_complex_roots`, emits
`RuntimeWarning` and remains in the result. Treat such roots as
unreliable physical energies. The default `max_condition=1.e8` rejects
a right eigenbasis that could lose eight decimal digits in the dual
solve. Defective matrices and excessive residuals raise
`numpy.linalg.LinAlgError`. An exact degeneracy with a complete,
well-conditioned basis is allowed. Individual eigenvectors inside a
repeated eigenspace are not unique. [Tests](../tests/test_qd_nevpt_bloch.py)
cover a complex pair, a Jordan block, a condition number of $10^9$,
a repeated diagonalizable root and changes of root order and phase.

## Validation

```sh
python -m benchmarks.qd_nevpt_bloch
python -m benchmarks.qd_nevpt_bloch --fit
python -m pytest -q tests/test_qd_nevpt_bloch.py
```

The [benchmark](../benchmarks/qd_nevpt_bloch.py) solves CASCI on fixed
STO-3G orbitals, then forms each column independently. SC groups
$H|J\rangle$ by external occupations. FIC uses SVD of explicit double
excitation images. The full Hamiltonian acts on the first-order
correction and the result is projected on **every** reference. The
spectrum control uses generalized Schur decomposition against the
identity. RI uses a Weigend fit rebuilt from three-center integrals
and the Coulomb metric.

Over eight combinations of molecule, active space and frozen core, two contractions
and two integral models, the 32 CPU calculations gave maximum
absolute differences of 2.85e−14 Eh in the Bloch matrices, 2.85e−14 Eh
in their eigenvalues and 5.69e−14 Eh in symmetrized eigenvalues.
The largest left or right residual was below 5.95e−16. The GPU
tests cover both contractions and integral models, including the H
class streamed in blocks.

With `orca` and `orca_2mkl` on PATH, `--run NEW_DIRECTORY` generates
both SC variants. `--collect DIRECTORY` checks normal termination,
the input decks, orbitals, reference energies, single-state energies
and matching raw matrices across the two variants before saving the
archive. The comparison allows one diagonal sign change of the
reference vectors on **both** sides of the matrix. For all five
unfrozen rows the matrices agree to the six printed decimals.
Maximum absolute spectral differences against ORCA were

| System | CAS | Roots | Frozen | Bloch (Eh) | Symmetric (Eh) |
| --- | --- | ---: | ---: | ---: | ---: |
| H₄ | (2,2) | 2 | 0 | 1.19e−12 | 1.19e−12 |
| BeH₂ | (2,2) | 3 | 0 | 1.65e−11 | 1.65e−11 |
| CH₂ | (4,4) | 3 | 0 | 4.83e−11 | 4.83e−11 |
| CH₂ | (2,2) | 2 | 0 | 5.26e−11 | 5.26e−11 |
| H₂O | (4,3) | 3 | 0 | 1.01e−10 | 1.01e−10 |
| CH₂ | (4,4) | 3 | 1 | 3.03e−7 | 3.03e−7 |
| CH₂ | (2,2) | 2 | 1 | 1.36e−7 | 1.36e−7 |
| H₂O | (4,3) | 3 | 1 | 4.53e−7 | 4.53e−7 |

For the last three rows the differences are present in the diagonal
energies before either QD diagonalization. The default solver freezes
the same input orbital for every state. As a separate control, first
diagonalizing the full inactive Fock block for each root and then
freezing its lowest orbital reduces all eight single-state discrepancies
to at most 1.01e−10 Eh. This identifies a frozen-space convention
that reproduces those diagonals. It gives no evidence of a defect in
the native eigensolver. The optional
[state-specific frozen selection](M5_QD_NEVPT_CORE.md) now applies
that choice to every column, with separate checks of the two QD
spectra and all-electron transition elements.
