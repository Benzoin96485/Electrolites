# FIC-MRCI and FIC-DDCI3 transition moments

Use `a.transition(b)` to take matrix elements between two separately
normalized, converged [FIC-MRCI](M5_FIC_MRCI.md) or
[FIC-DDCI3](M5_FIC_DDCI3.md) states. The left state `a` is the bra. The
result includes frozen pairs. Its overall sign follows both input reference
phases. A spin-free electric dipole between pure singlet and triplet states
vanishes, while a spin-dependent matrix element can survive.

```python
from pyscf import gto, mcscf, scf
from electrolites import somf
from electrolites.fic_mrci import fic_mrci
from electrolites.fic_mrci_transitions import state_interaction

mol = gto.M(atom='Li 0 0 0; H 0 0 1.6', basis='sto-3g', verbose=0)
mf = scf.RHF(mol).run(conv_tol=1e-12)

def state(nelec):
    mc = mcscf.CASCI(mf, 2, nelec)
    mc.canonicalization = False
    mc.kernel()
    return fic_mrci(mc, conv_tol=1e-10)

s, t = state((1, 1)), state((2, 0))
pair = t.transition(s)
dm = pair.make_rdm1(ao_repr=True)
mu = pair.dipole()
z = somf.somf_integrals(mol, mf.make_rdm1(), method='exact')
soc_element = pair.one_body(1j*z, ao_repr=True, spin=True)

so = state_interaction([s, t], z)
assert abs(so.soc[1, 0] - soc_element) < 1e-10
mixed_dipoles = so.dipole()
zeeman = so.zeeman()
levels = so.magnetic_response(200., [.23, -.31, .78]).levels_eh
```

For systems with common orbital subspaces there is also a
[contracted spin interface](M5_FIC_MRCI_SPIN.md), including the
option of MRCI+Q energy diagonals.

## Conventions

For each state the normalized wavefunction is
$`\sqrt{c_0}(|0\rangle+\sum_P x_P\Phi_P)`$, where `c0` in the result is
the reference **weight**. The transition object exposes the following data.

- `overlap` is $`\langle A|B\rangle`$. `bra_ms` and `ket_ms` are the spin
  projections of the two supplied wavefunctions.
- `spin_blocks()` returns $`T^{st}_{pq}=\langle A|a^\dagger_{ps}a_{qt}|B\rangle`$
  with shape `(2,2,n,n)`, alpha first. The **creation index is the row**.
  This convention is the transpose of PySCF's spin-conserving `trans_rdm1s`.
  MO indices refer to the bra. `ao_repr=True` transforms both indices to AOs.
- `make_rdm1()` returns $`T^{\alpha\alpha}+T^{\beta\beta}`$, whose MO trace is
  $`N\langle A|B\rangle`$. For `a.transition(a)` this equals the unrelaxed
  density of `a`. `spin_density()` returns the three matrices
  $`(T^{\alpha\beta}+T^{\beta\alpha}, -i(T^{\alpha\beta}-T^{\beta\alpha}),
  T^{\alpha\alpha}-T^{\beta\beta})/2`$.
- `one_body(op)` sums the elementwise product of `op` and the spin sum.
  `spin=True` takes the dot product with the three spin matrices instead.
  Complex operators and leading batch dimensions are allowed. Supply the
  coefficient of $`a^\dagger_p a_q`$ in `op[...,p,q]` without conjugation.
- `dipole(origin)` returns the total dipole in e bohr, with coordinates
  relative to `origin` in bohr (zero by default). It includes the nuclear
  contribution multiplied by the overlap. For a neutral molecule this keeps
  the dipole independent of origin even for nonorthogonal states.

## Spin-orbit coupling and scope

`state_interaction` uses [QDPT](../electrolites/qdpt.py) to reconstruct all
spin components of the supplied highest-weight roots ($`M_S=S`$).
Provide three real antisymmetric AO matrices `z` in hartree including
the spin-orbit prefactor, so that $`H_\mathrm{SO}=i\sum_k z_k s_k`$.
Choose one common mean field explicitly. The example uses the RHF density.
`so.active` contains the entire first MO frame, `so.core` is empty and
the supplied integrals carry no density on the result. Optional `shifts`
in hartree change only the input diagonal energies `e_tot`. No Davidson
correction or orbital response enters the wavefunctions.

The diagonal spin-free model assumes mutually orthogonal same-spin roots
(overlap tolerance $`10^{-8}`$). It requires the same method, frozen space
and spin-free Hamiltonian, including any density fitting. Independent
one-root CI calculations do not guarantee orthogonality. For example,
the LiH DDCI3 benchmark below gives $`|\langle S_0|S_1\rangle|=0.01381`$.
Raw matrix elements remain well defined. Direct QDPT rejects that pair.
Use a [spin-free projection](M5_FIC_MRCI_PROJECTED.md) to solve the
generalized eigenproblem in their span before coupling the states.
Do not interpret raw dipoles between such states as oscillator strengths.

Both paths require a common geometry, AO basis, electron count, real
orthonormal MO span and backend, with a converged amplitude residual at
most $`10^{-6}`$. CEPA(0), ACPF and AQCC are excluded. For different MO
frames the code restores the frozen pairs, forms
$`U=C_A^\mathrm{T} S_\mathrm{AO} C_B`$ and rotates each spin sector with
$`D^\sigma_{IJ}=\det(U_{I,J})`$. It evaluates the four transition blocks as
inner products of the annihilation images. Removing a beta electron carries
the extra $`(-1)^{N_\alpha}`$ from the alpha string.

This is a small-system implementation with fewer than 64 spatial orbitals.
The vectors have $`\binom{n}{N_\alpha}\binom{n}{N_\beta}`$ elements even
when the energy solve freezes orbitals. Frame changes require square
matrices in each spin-string space. `max_memory` estimates working arrays
in MB (default 2000). Determinants of orbital minors, address maps and
the QDPT solve use the host. CuPy performs the FIC reconstruction, CI
matrix rotations and annihilation contractions on GPU runs. Returned
transition and QDPT data are on the host.

## Independent checks

```sh
python -m benchmarks.fic_mrci_transitions
python -m benchmarks.fic_mrci_transitions --fit
python -m pytest -q tests/test_fic_mrci_transitions.py
```

[The benchmark](../benchmarks/fic_mrci_transitions.py) uses STO-3G LiH,
BeH₂ and H₂O, conventional or Weigend-fitted spin-free integrals, and both
CI methods. It solves two singlets and one triplet per case (36 energies,
108 ordered pairs). For the second singlet and the triplet it mixes an
active orbital with an external orbital and changes the frame orientation.
BeH₂ and H₂O freeze the first core orbital. The physical SOMF operator uses
the corresponding RHF density and exact SOMF integrals throughout.

The reference independently builds the external span with an SVD of
full determinant excitation vectors and solves a dense projected
Hamiltonian. PySCF's orbital transformation brings the CI states back
to the RHF frame. Literal spin-orbital creation and removal on integer bit
strings give all transition blocks. Repeated $`S_-/\sqrt{2}`$ supplies the
two remaining triplet components, so each of 12 singlet-triplet coupling
tests checks the entire four-state matrix without spin recoupling formulas.
The check transforms mixed dipole and Zeeman matrices back to this basis
and diagonalizes the explicit Hamiltonian in a field of
(0.23, −0.31, 0.78) T. Maximal absolute errors on CPU were

| Quantity | Conventional | Fitted |
|---|---:|---:|
| Total energy, Eh | 8.53e−14 | 4.27e−14 |
| Overlap | 1.70e−11 | 1.67e−11 |
| AO spin blocks | 4.39e−11 | 3.43e−11 |
| SOC matrix, Eh | 1.26e−15 | 1.19e−15 |
| Dipole, e bohr | 1.96e−10 | 1.94e−10 |
| $`L+g_e S`$ | 2.23e−14 | 1.87e−14 |
| Field levels relative to zero-field ground, Eh | 2.78e−16 | 2.23e−16 |

`--probe` replaces the molecular SOC operator by a seeded antisymmetric
probe, useful for testing signs even at symmetry zeros. `--gpu` runs the
production CI and transition contractions with CuPy. Tests include spin
flips of a single electron, reference phase reversal, origin independence
and a near-resonant diagonal shift.
