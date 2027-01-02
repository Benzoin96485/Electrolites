# State and transition densities after QD-NEVPT2 mixing

A converged `QDNEVPT2` calculation with full CAS references now
provides spin-summed one-electron matrices for all pairs of roots.
The method uses the Hermitian eigenvectors `pt.si`. It supports
SC and FIC amplitudes, exact and RI integrals and either choice of
[frozen orbitals](M5_QD_NEVPT_CORE.md).

```python
from benchmarks.qd_nevpt_bloch import archived, reference
from electrolites.mrpt2_multistate import QDNEVPT2

mc = reference('beh2', archived('beh2'))
pt = QDNEVPT2(mc, backend='cpu', contraction='fic', h_class='store')
pt.kernel()
ref = pt.state_densities()
d = pt.state_densities('full', max_memory=2000.)
print(d.gram)
print(ref.dipole()[0, 1], d.dipole()[0, 1])
occ, coeff = d.natural_orbitals(1)
q = mc.mol.intor_symmetric('int1e_rr', comp=9)
print(d.one_body(q, ao_repr=True)[0, 1])
```

`electrolites.qd_nevpt_density.state_densities(pt, order=...)`
is equivalent. The [DMRG interface](M4_DMRG_DENSITY.md) shares
the result type, operator contractions and mixing equations.

## Matrix conventions

`dm1[i,j,p,q]` is $\langle i|E_{qp}|j\rangle$ in the first
single-state solution's MO frame. `dm1_ao` transforms both orbital
indices to the AO basis. `one_body(h)` contracts $h_{pq}$ with
`dm1[i,j,q,p]`, accepts additional leading operator axes and returns
shape `(nroots, nroots, ...)`. Use `ao_repr=True` for AO integrals.
`dipole(origin)` includes the nuclear contribution on the diagonal
and returns e bohr. Signed transition elements depend on the phases
of both roots. `natural_orbitals(i)` diagonalizes a state density
and returns occupations in descending order and orbitals as AO
coefficient columns.

Write $X$ for the reference columns and $Y$ for their first-order
corrections, with $X^T X=I$ and $X^T Y=0$. Let $G=Y^T Y$,
$D_0=X^T E X$, $D=(X+Y)^T E(X+Y)$, and $U=$ `pt.si`. For each
one-body operator the result is $U^T A U$ with the following $A$.

| `order` | $A$ | Meaning |
| --- | --- | --- |
| `'reference'` (default) | $D_0$ | Revised CAS vectors |
| `'first'` | $D_0+X^T E Y+Y^T E X$ | Terms linear in the correction included |
| `'expanded'` | $D-(G D_0+D_0 G)/2$ | Terms through quadratic order in $Y$ |
| `'full'` | $(I+G)^{-1/2}D(I+G)^{-1/2}$ | Symmetric orthogonalization before mixing |

`gram` holds $G$ before rotation and is `None` at reference order.
In the BeH₂ example, $G_{02}=0.0325199$. Separate normalization
of each corrected column would leave nonzero off-diagonal overlaps
and violate the particle-number trace after mixing. The
[raw single-state transitions](M5_MRPT2_TRANSITIONS.md) retain those
overlaps for users who need them.

Only `'reference'` is compared with the
[ORCA 7 QD population analysis](https://www.faccts.de/docs/orca/7.0/manual/contents/modelchemistries/NEVPT2.html)
using `QDPopulationAnalysis` and `QDNatOrbs`. The three correction
options are explicit definitions for truncated wavefunctions.
They omit the second-order wavefunction and reference and orbital
response. Linear and quadratic expansions can yield occupations
outside the physical interval. [Bloch eigenvectors](M5_QD_NEVPT_BLOCH.md)
would require a left and a right transformation. This interface
uses only the Hermitian solution.

## Common orbital frame and cost

Each active vector and all four orbital indices of its amplitudes
are transformed to a common frame. If $C_c$ spans the first root's
entire inactive space and $C_{J,r}$ the correlated inactive orbitals
of root $J$, a hole index uses the rectangular matrix
$C_c^T S_{\mathrm{AO}} C_{J,r}$. Frozen directions have zero
amplitudes in their own frame. The reference already contains all
inactive pairs. Thus even roots with different frozen projectors
use the same full inactive space for overlaps and operator
contractions.

After spin-free reduction at most four ordered active generators
remain. Active strings are built on the host and the orbital tensor
contractions follow the selected CPU or GPU backend. Reference order
works with streamed H blocks. Other orders require `h_class='store'`,
retaining the amplitudes for every root. The memory estimate in MB
includes common-frame amplitudes and up to one pair's active
strings, which scale as $n_{\rm act}^8$ for `'full'` and `'expanded'`.
It excludes the already solved energy objects. This implementation
requires full CAS roots from one alpha/beta sector. A selected
subset of a mixed-spin solver is supported.

## Independent checks

```sh
python -m benchmarks.qd_nevpt_transitions
python -m benchmarks.qd_nevpt_transitions --fit
python -m benchmarks.qd_nevpt_transitions --fixed
python -m benchmarks.qd_nevpt_transitions --fixed --fit
python -m benchmarks.qd_nevpt_transitions --orca
python -m pytest -q tests/test_qd_nevpt_transitions.py
```

The [control](../benchmarks/qd_nevpt_transitions.py) rebuilds $X$,
$Y$ and the effective Hamiltonian in a common all-electron
determinant basis, then diagonalizes it independently and aligns
one sign per isolated root. For `'full'` it obtains the polar factor
of $X+Y$ directly by SVD. The linear and quadratic checks interpolate
all five coefficients of the density polynomial of
$X+tY-t^2 XG/2$. Each density is evaluated with PySCF after rotating
the determinant vectors.

Over 44 CPU cases and all four orders, the maximum absolute errors in
the energies, $G$, AO transition matrices and dipoles were below
8.53e−14 Eh, 1.93e−13, 4.65e−12 and 7.20e−12 e bohr. These cover
eight archived systems with SC and FIC, exact and Weigend RI integrals,
and both freezing choices on the three partially frozen systems.
The tests also include an independent single-state reduction,
two triplets selected from a singlet and triplet ensemble, and
all four orders on an A100.

The [ORCA 7.0.0 controls](../benchmarks/data/dmrg_density_orca7.json)
use two SC roots at fixed 6-31G HF orbitals on H₄ through H₈.
Across the ten roots the energy differences were below 2.72e−10 Eh
and the permanent dipole differences below 1.67e−8 e bohr. Natural
occupations agreed within 4.99e−6 and transition components within
4.47e−6 e bohr after one sign per pair, consistent with five printed
decimals.
