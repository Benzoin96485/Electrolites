# CASPT2-K transition densities and spin-orbit interaction

For matching inactive, active and virtual spaces, the [direct spin
tensor contraction](M5_MRPT2_SPIN.md) avoids a full determinant
expansion and also provides lower orders in the amplitudes.

For two converged [CASPT2-K calculations](M5_CASPT2K.md), `a.transition(b)`
evaluates matrix elements with `a` as the bra. For each state, let $B_s$
be the raw double excitations acting on the reference, $W_s$ the
orthonormalizing transformation in subspace $s$, and $x_s$ the
first-order amplitudes. We use

$$
|\Phi\rangle =
\frac{|0\rangle+\sum_s B_s W_s x_s}{\sqrt{1+\sum_s x_s^\dagger x_s}}.
$$

The first-order solution includes the chosen coupling and real and
imaginary shifts. A loose coupled solve is refined to $10^{-11}$ for
the amplitudes. No energy-derivative multiplier enters this vector.
Matrix elements retain all products of the normalized vectors, including
first-order times first-order terms. The diagonal density agrees with
`kind='expectation'` in the [fixed-reference properties](M5_CASPT2K_RESPONSE.md).
For ordinary CASPT2 and NEVPT2 see
[single-state PT2 transitions](M5_MRPT2_TRANSITIONS.md).

## Example

```python
from pyscf import fci, gto, mcscf, scf
from electrolites import somf
from electrolites.caspt2k import CASPT2K
from electrolites.caspt2k_transitions import state_interaction

mol = gto.M(atom='Be 0 0 0; H 0 .1 1.3; H .05 0 -1.4', basis='sto-3g', verbose=0)
mf = scf.RHF(mol).density_fit(auxbasis='weigend').run(conv_tol=1.e-13)
singlet = fci.direct_spin0.FCISolver(mol)
triplet = fci.direct_spin1.FCISolver(mol)
singlet.nroots, singlet.spin, triplet.spin = 2, 0, 2
singlet.conv_tol = triplet.conv_tol = 1.e-14
mc = mcscf.addons.state_average_mix_(mcscf.CASCI(mf, 2, 2),
                                     [singlet, triplet], [.50, .28, .22])
mc.canonicalization = False
mc.kernel(mf.mo_coeff)

def run(root):
    pt = CASPT2K(mc, nfrozen=1, root=root)
    pt.backend, pt.h_class = 'cpu', 'store'
    pt.active_basis, pt.coupled = 'reference', False
    pt.imag_shift, pt.conv_tol = .14, 1.e-11
    pt.kernel()
    assert pt.converged
    return pt

a, b, t = [run(i) for i in range(3)]
ab = a.transition(b)
print(ab.overlap, ab.dipole())

z = somf.somf_integrals(mol, mf.make_rdm1(), method='exact')
so = state_interaction([a, t], z, shifts=[0., .0002])
print(so.metadata, so.levels_cm)
element = t.transition(a).one_body(1j*z, ao_repr=True, spin=True)
assert abs(element-so.soc[1, 0]) < 1.e-10
```

In this RI example the absolute singlet overlap is 0.000307825.
For these three states, comparing `pt.transition(pt).make_rdm1(True)`
with `pt.fixed_reference_properties(fixed_space=True).make_rdm1(True, kind='expectation')`
gives a maximum AO difference below $2\times10^{-15}$. Comparing the
same matrix with the default energy derivative instead gives a maximum
difference of 0.02666. Both quantities use the same shifts.

## Conventions and limits

- The [one-body convention](M5_FIC_MRCI_TRANSITIONS.md#conventions) is
  $T_{pq}^{\sigma\tau}=\langle\Phi_a|a^\dagger_{p\sigma}a_{q\tau}|\Phi_b\rangle$.
  `spin_blocks()` gives the four blocks. The trace of the spin sum
  `make_rdm1()` in the bra MO basis equals $N\langle\Phi_a|\Phi_b\rangle$.
  Use `ao_repr=True` for AO matrices. `dipole(origin)` includes the
  nuclear moment times the overlap in e bohr. The sign of a transition
  follows the relative CI phases.
- Restore frozen pairs before rotating both spin sectors into the bra
  frame. The electron count, geometry, AO basis, real orthonormal MO span
  and array backend must agree. Use `h_class='store'` for the H class.
  Raw transitions can involve different models and nonorthogonal states.
  Such moments alone do not define oscillator strengths.
- `state_interaction` uses spin-pure $M_S=S$ inputs. Supply common real
  antisymmetric AO SOMF matrices in hartree with the prefactor included,
  $H_{\rm SO}=i\sum_k z_k s_k$. [QDPT](../electrolites/qdpt.py) expands
  the spin components. Its spin-free diagonal is the corrected CASPT2-K
  energy `pt.e_tot` plus optional `shifts` in hartree. These offsets are
  independent of `shift` and `imag_shift` in the amplitude equations.
  The normalized state's Rayleigh quotient can differ considerably from
  this energy, by up to 0.0107542 Eh in the unshifted LiH control below.
- Interaction requires a common frozen space, spin-free Hamiltonian
  (including the constant term), coupling, level shifts, regularization
  and active orbital settings. Same-spin overlaps above $10^{-8}$ are
  rejected. There is no implicit orthogonalization or multistate PT
  effective Hamiltonian. The example pairs one singlet with the triplet.
- The determinant expansion is for small systems. Use fewer than 64
  spatial orbitals, at most 2000 active determinants per root and set
  `max_memory` in MB. The Hamiltonian check for RI expands the fitted
  two-electron integrals. CuPy can contract amplitudes, transform
  vectors and evaluate annihilation products. The orbital minors,
  index construction and QDPT solve use the host.

## Independent checks

```sh
python -m benchmarks.caspt2k_transitions
python -m benchmarks.caspt2k_transitions --fit
python -m pytest -q tests/test_caspt2k_transitions.py
```

The [control](../benchmarks/caspt2k_transitions.py) constructs the
Koopmans fits and projected linear system in determinant space.
For the coupled or block-diagonal matrix $A$ and its diagonal blocks
$D$, the shifted solve uses
$A+sI+\epsilon^2(D+sI)^{-1}$. The reference and solution are added
and normalized before a PySCF CI rotation. Independent spin-orbital bit
strings and spin lowering produce matrix elements in all four
singlet/triplet components. The magnetic test applies
$(0.23,-0.31,0.78)$ T.

Each STO-3G row uses two singlets and one triplet, with exact integrals
and again with a common Weigend fit. The first two systems use CAS(2,2)
and water uses CAS(4,3). BeH₂ and H₂O freeze one pair. The mixed rows
use a common CASCI calculation with the example weights. The remaining
rows use different MO frames with active-external rotations and a
reflection.

| System | Active | Mixed | Coupled | $s$ | $\epsilon$ | Absolute singlet overlap, exact |
| --- | --- | --- | --- | ---: | ---: | ---: |
| LiH | Reference | No | Yes | 0 | 0 | 0.00636865 |
| LiH | Canonical | No | No | 0.18 | 0 | 0.00429851 |
| BeH₂ | Canonical | No | Yes | 0.2 | 0.15 | 0.00015161 |
| BeH₂ | Reference | Yes | No | 0 | 0.14 | 0.00030732 |
| H₂O | Reference | No | Yes | 0.1 | 0 | <1e−14 |
| H₂O | Canonical | Yes | Yes | 0.18 | 0.12 | <1e−14 |

The first water row sets `treg=0.03`. Over 36 states, 108 ordered
pairs and 12 interactions the CPU maximum absolute errors were

| Quantity | Maximum absolute error |
| --- | ---: |
| Corrected energy | 5.69e−14 Eh |
| Reference weight | 5.41e−14 |
| Overlap | 1.27e−14 |
| AO spin transition blocks | 4.27e−13 |
| SOC matrix | 1.26e−17 Eh |
| Dipole matrix | 8.63e−13 e bohr |
| Zeeman matrix | 2.36e−14 |
| Magnetic levels | 4.45e−16 Eh |

The tests also use synthetic spin operators, a one-electron spin flip,
phase reversal, natural orbitals, loose solver tolerance, diagonal
shifts, incompatible states and model settings. The GPU cases cover RI
BeH₂ and exact-integral H₂O.
