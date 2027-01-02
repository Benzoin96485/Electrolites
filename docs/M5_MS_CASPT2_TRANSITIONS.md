# Transition densities after multistate CASPT2 mixing

`MSCASPT2.state_densities()` evaluates spin-free one-electron
operators in the mixed roots. It covers MS-CASPT2, the ordinary
single-state contraction of XMS, XDW and RMS-CASPT2, and
MS-CASPT2-K. Use full CAS references in a common spin projection.

```python
from benchmarks.qd_nevpt_bloch import archived, reference
from electrolites.mrpt2_multistate import MSCASPT2

mc = reference('h4', archived('h4'))
ms = MSCASPT2(mc, xms=True, backend='cpu', shift=.2, h_class='store')
ms.kernel()
print(ms.e_tot)
ref = ms.state_densities()
d = ms.state_densities('full', max_memory=2000.)
print(ref.dipole()[0, 1], d.dipole()[0, 1])
print(d.gram)
occ, orbitals = d.natural_orbitals(0)
one_body = d.one_body(mc.get_hcore(), ao_repr=True)
```

This two-root H₄ example gives $G_{01}=0.00660889$ before mixing.
The `'full'` transition dipole has components
$(0.00050012,-0.06471061,0.05315085)$ e bohr in one choice of
state phases. Its overall sign is phase dependent.

## Which states enter the density

Each column of $X$ is the actual zeroth-order reference used by a
single-state solve. For MS and MS-K these are the selected CAS
roots. For XMS, XDW and RMS they include the
[model-space rotation](M5_MS_CASPT2_REFERENCE.md) `ms.u_xms`.
Each column of $Y$ is its first-order wavefunction. CI vectors and
amplitudes are transformed to a common orbital frame. The mixing
matrix $V=$ `ms.si` acts **once** on these columns. Starting instead
with the original CAS vectors at reference order requires
`ms.u_xms @ ms.si` in the rotated variants.

For the one-body operator $E$ write $D_0=X^T E X$,
$D=(X+Y)^T E(X+Y)$, $G=Y^T Y$ and $S=I+G$. The result in each
case is $V^T A V$.

| `order` | $A$ | Wavefunction content |
| --- | --- | --- |
| `'reference'` | $D_0$ | CAS columns alone, the default |
| `'first'` | $D_0+Y^T E X+X^T E Y$ | Through linear order in $Y$ |
| `'expanded'` | $D-(G D_0+D_0 G)/2$ | Through quadratic order in $Y$ |
| `'full'` | $S^{-1/2}D S^{-1/2}$ | Symmetrically orthogonalized $X+Y$ |

The same [matrix conventions and common orbital
transforms](M5_QD_NEVPT_TRANSITIONS.md) apply to the QD-NEVPT2
and CASPT2 interfaces. `dm1[i,j,p,q]` stores
$\langle i|E_{qp}|j\rangle$ in the first solved column's MO basis.
`dm1_ao` transforms both indices to the AO basis. `gram` is $G$
in the pre-mixing basis and is `None` for reference order.

Real, imaginary and IPEA shifts enter the energy solver's actual
amplitudes. The coupled equations are refined to $10^{-11}$ when
the energy tolerance was looser. The original result is preserved.
No response multiplier is part of $Y$. The density formulas describe
truncated, unrelaxed wavefunctions. They omit a second-order
wavefunction and orbital and CI response. These are explicit
property conventions for the existing energy models. No equivalence
to an external program's relaxed densities is assumed.

For reference order the H class may be streamed. Other orders need
stored amplitudes, and `'expanded'` and `'full'` use ordered strings
with up to four active generators. The additional workspace estimate
`max_memory` is in MB. Contractions follow the solver backend with
active strings generated on the host. For the joint XMS contraction
see [MS-MR transitions](M5_MSMR_CASPT2_TRANSITIONS.md), which have
different storage and accuracy requirements.

See [spin-resolved transitions](M5_MULTISTATE_PT2_SPIN.md) for
highest-weight roots and the active Fock axis check at the metric
cutoff.

## Validation

The [independent computation](../benchmarks/ms_caspt2_transitions.py)
projects the full electronic Fock operator in a determinant basis
to obtain the rotation. It builds the weighted densities, solves the
perturbation in explicit excitation spaces and reconstructs the
Hamiltonian in the full frozen-plus-correlated basis. Shifted
diagonal energies use the Hylleraas functional. Signed transition
operators follow an independent diagonalization and phase alignment.
A rectangular SVD supplies the orthogonalized wavefunctions. The two
polynomial truncations are checked by interpolating exact densities
at five values of a parameter multiplying $Y$.

```sh
python -m benchmarks.ms_caspt2_transitions
python -m benchmarks.ms_caspt2_transitions --fit
python -m benchmarks.ms_caspt2_transitions --case h4 --case beh2 --shift 0
python -m benchmarks.ms_caspt2_transitions --case h4 --case beh2 --fit --shift .1 --imag .12
python -m benchmarks.ms_caspt2_transitions --case h4 --case beh2 --fit --diagonal
python -m benchmarks.ms_caspt2_transitions --case h4 --case beh2 --ipea .25 --imag .12
python -m benchmarks.ms_caspt2_transitions --case h4 --case beh2 --fit --ipea .25 --fock-ipea
python -m benchmarks.ms_caspt2_transitions --case h4 --case beh2 --case water-fc --diagonal --ipea .25 --fock-ipea
python -m pytest -q tests/test_ms_caspt2_transitions.py
```

The first two commands cover H₄, BeH₂, frozen-core CH₂ and
frozen-core H₂O with five models and two integral choices. Additional
commands cover the unshifted, imaginary, diagonal and IPEA options
where applicable. MS-K uses the canonical active basis in this control
and excludes IPEA.

| Maximum absolute error across 98 CPU cases | Bound |
| --- | ---: |
| Effective matrix before symmetrization | 2.12e−13 Eh |
| Final energies | 2.00e−13 Eh |
| First-order Gram matrix | 4.20e−12 |
| AO state and transition densities | 3.71e−12 |
| Dipole components | 9.18e−12 e bohr |

The regression additionally checks both closed and open shells, the
zero-weight-exponent XDW limit, consistency with single-state
normalization, and the independence of the original energy objects
from the additional refinement.
