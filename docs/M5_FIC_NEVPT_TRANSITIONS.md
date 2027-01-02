# Truncated FIC-NEVPT transition moments and spin-orbit interaction

`a.transition(b)` computes raw matrix elements between the normalized
wavefunctions associated with two [FIC-NEVPT solutions](M5_FIC_NEVPT.md).
The first input supplies the bra. For energy order $m\ge2$, set
$n=\lfloor m/2\rfloor$ and form

$$
|\Phi_m\rangle=\sqrt{c_0}\left(|0\rangle+\sum_{k=1}^{n}B x_k\right),
\qquad
c_0=\left(1+\left\|\sum_{k=1}^{n}x_k\right\|^2\right)^{-1}.
$$

Here $B$ contains orthonormal external configurations. The result
reports `order` and `wavefunction_order` separately. Normalizing
after truncation gives the same state used by `make_rdm1` for both
choices of `renormalize`. The matrix elements contain all products
of retained amplitudes and no orbital or CI response. For derivatives
of the energy series, use [one-electron properties](M5_FIC_NEVPT_PROPERTIES.md)
or the [relaxed derivative](M5_FIC_NEVPT_RELAX.md).

For states sharing the same orbital partition, the
[contracted interface](M5_FIC_NEVPT_SPIN.md) evaluates these
operators directly from the CI vectors and external amplitudes.

## Example

```python
from pyscf import fci, gto, mcscf, scf
from electrolites import somf
from electrolites.fic_nevpt import fic_nevpt
from electrolites.fic_nevpt_transitions import state_interaction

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
opts = dict(order=5, nfrozen=1, renormalize=True, density_fit=mc.with_df,
            external_fock='shared-diagonal')
a, b, t = [fic_nevpt(mc, root=i, **opts) for i in range(3)]
ab = a.transition(b)
print(ab.overlap, ab.dipole())

z = somf.somf_integrals(mol, mf.make_rdm1(), method='exact')
so = state_interaction([a, t], z)
print(so.metadata, so.levels_cm)
element = t.transition(a).one_body(1j*z, ao_repr=True, spin=True)
assert abs(element-so.soc[1, 0]) < 1.e-10
```

This BeH₂ example has two singlet roots and a highest-weight triplet
on [shared external orbitals](M5_FIC_NEVPT_SHARED.md).
The two singlet wavefunctions have absolute overlap $4.3902\times10^{-4}$.
Their raw transition dipole remains defined. Its sign follows the
relative CI phases. Only the singlet and triplet enter `so`. The
example uses the RHF density to construct a common mean field for
the spin-orbit operator.

## Raw transitions

The implementation uses the [FIC-CI transition convention](M5_FIC_MRCI_TRANSITIONS.md#conventions)
and the same all-electron determinant operations. Frozen electron
pairs are restored before any change of MO frame. For each spin sector
the transformation is the corresponding exterior power of
$C_a^T S_{\rm AO} C_b$. After applying annihilation operators in the
common frame, the four blocks of `spin_blocks()` are

$$
T_{pq}^{\sigma\tau}=\langle\Phi_a|
a^\dagger_{p\sigma}a_{q\tau}|\Phi_b\rangle.
$$

- `make_rdm1()` on the transition returns the sum of the two
  spin-conserving blocks. Its trace in the bra MO basis is
  $N\langle\Phi_a|\Phi_b\rangle$. Set `ao_repr=True` for AO matrices.
- `spin_density()` returns the Cartesian spin components. The spin
  sum may vanish while a spin-flip block is nonzero. `one_body()`
  contracts the spin sum or, with `spin=True`, the three spin matrices.
- `dipole(origin)` includes the nuclear moment times the overlap, in
  e bohr. The neutral-molecule result is origin independent even when
  the overlap is nonzero.

Raw transitions allow different orders and nonorthogonal vectors.
The AO basis, geometry, electron count, real orthonormal MO span and
array backend must agree. Nonorthogonal transition moments alone do
not define oscillator strengths.

## Orthogonal-state interaction

`electrolites.fic_nevpt_transitions.state_interaction` constructs an
orthogonal-state SOC model. Use spin-pure $M_S=S$ inputs. Supply the
three real antisymmetric AO SOMF matrices in hartree, including the
spin-orbit prefactor, for $H_{\rm SO}=i\sum_k z_k s_k$.
[QDPT](../electrolites/qdpt.py) expands the other spin components
and diagonalizes their interaction. `so.active` includes the entire
first MO frame and `so.core` is empty. The supplied SOMF matrices
specify the mean field externally.

The spin-free diagonal uses the **energy series** `e_tot` plus
optional additive `shifts` in hartree. This diagonal generally differs
from $\langle\Phi_m|H|\Phi_m\rangle$. For example, in the exact
LiH benchmark the maximum absolute difference over three roots is
0.0107334 Eh at order two. Orders two and three use the same
first-order wavefunction there, while the energy changes. The output
metadata records `order`, `wavefunction_order`, `renormalize`,
`external_fock` and `diagonal='energy-series'`.

All interacting roots require a common spin-free Hamiltonian, frozen
space, energy order, normalization convention and external Fock
prescription. The shared-diagonal option also checks the state weights
and the actual resolved axes and eigenvalues up to MO signs.
Same-spin overlaps above $10^{-8}$ are rejected. The implementation
provides no multistate PT effective Hamiltonian and performs no
orthogonalization or Rayleigh-Ritz substitution for the spin-free
energies. Check the perturbation denominators and convergence with
energy order before interpreting the resulting spectrum.

The all-electron reconstruction is for small systems. The
[FIC-CI memory limits](M5_FIC_MRCI_TRANSITIONS.md#spin-orbit-coupling-and-scope)
apply, including fewer than 64 spatial orbitals and at most 2,000
active determinants per root. `max_memory` is in MB. CuPy can perform
the reconstruction, orbital rotation of the vectors and annihilation
contractions. Orbital minors, indexing and the final QDPT solve use
the host.

## Independent checks

```sh
python -m benchmarks.fic_nevpt_transitions
python -m benchmarks.fic_nevpt_transitions --fit
python -m pytest -q tests/test_fic_nevpt_transitions.py
```

In each integral model, the [benchmark](../benchmarks/fic_nevpt_transitions.py)
runs two singlets and one triplet per row. All molecular orbitals use
STO-3G. The common RI fit uses the Weigend auxiliary basis. The three
target-specific calculations in each such row use different MO frames,
including active-external rotations and a reflection. The shared rows
use the weights 0.50, 0.28 and 0.22 on one CASCI reference.

| System | CAS | Frozen | Order | Renormalized | Axes | Absolute singlet overlap, exact integrals |
| --- | --- | ---: | ---: | --- | --- | ---: |
| LiH | (2,2) | 0 | 2 | No | Target | 0.00574938 |
| LiH | (2,2) | 0 | 3 | Yes | Target | 0.00574938 |
| BeH₂ | (2,2) | 1 | 4 | No | Target | 0.00045809 |
| BeH₂ | (2,2) | 1 | 5 | Yes | Shared | 0.00043835 |
| H₂O | (4,3) | 1 | 6 | Yes | Target | <1e−14 |
| H₂O | (4,3) | 1 | 7 | No | Shared | <1e−14 |

The control uses all-electron SVD bases even for frozen cores.
It builds the true and Dyall matrices by applying operators to
determinants. Thirty-two solves on a complex coupling circle of
radius 0.32 give the energy and amplitude coefficients by Fourier
extraction. The control then normalizes the truncated vector and
applies the PySCF orbital transformation. Explicit spin-orbital bit
strings and spin lowering reconstruct the SOC, dipole and Zeeman
matrices in all four singlet/triplet components. The last comparison
applies a magnetic field $(0.23,-0.31,0.78)$ T.

Over 36 states, 108 ordered pairs and 12 singlet/triplet interactions,
the maximum absolute errors in the two CPU runs were

| Quantity | Maximum absolute error |
| --- | ---: |
| Energy coefficients | 5.69e−14 Eh |
| Reference weight | 7.22e−15 |
| Overlap | 1.34e−14 |
| AO spin transition blocks | 1.89e−13 |
| SOC matrix | 2.96e−17 Eh |
| Dipole matrix | 2.02e−13 e bohr |
| Zeeman matrix | 2.18e−14 |
| Magnetic levels | 3.34e−16 Eh |

The direct tests add synthetic antisymmetric spin operators, diagonal
shifts, input phase reversal, one-electron spin flips, nonorthogonality
and invalid Hamiltonian or axis checks.
