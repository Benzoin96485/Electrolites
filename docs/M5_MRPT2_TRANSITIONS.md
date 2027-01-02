# Single-state CASPT2 and FIC/SC-NEVPT2 transitions

For matching inactive, active and virtual spaces, the [direct spin
tensor contraction](M5_MRPT2_SPIN.md) avoids a full determinant
expansion and also provides lower orders in the amplitudes.

`a.transition(b, kind=...)` gives one-body matrix elements with `a` as
the bra. Both states use a full CAS reference plus its first-order
correction,

$$
|\Phi_I\rangle=(|0_I\rangle+|1_I\rangle)/\sqrt{1+\langle1_I|1_I\rangle}.
$$

The same `kind` selects both wavefunctions and, for `state_interaction`,
the spin-free energies.

| Solved object | `kind` | First-order vector | Energy diagonal |
| --- | --- | --- | --- |
| `caspt2_gpu.CASPT2` | `'fic'` (default) | Coupled or block-diagonal, including any shifts | `e_tot` |
| `fic_nevpt2_gpu.FICNEVPT2` | `'fic'` | Fully internally contracted | `e_tot` |
| `fic_nevpt2_gpu.FICNEVPT2` | `'sc'` | Strongly contracted | `e_tot_sc` |

The transition retains the product of both first-order corrections.
The diagonal NEVPT2 density coincides with the [full, exactly normalized
unrelaxed density](M4_NEVPT2_DENSITY.md). These matrix elements omit
orbital and reference response. For CASPT2-K see its
[separate interface](M5_CASPT2K_TRANSITIONS.md). For global root
indices and solver blocks see [mixed-spin roots](M5_MRPT2_SPIN_ROOTS.md).
For NEVPT2, [state-specific frozen orbitals](M5_QD_NEVPT_CORE.md)
are supported in raw transitions. SOC still needs a common frozen space.

## Example

```python
from pyscf import fci, gto, mcscf, scf
from electrolites import somf
from electrolites.caspt2_gpu import CASPT2
from electrolites.fic_nevpt2_gpu import FICNEVPT2
from electrolites.mrpt2_transitions import state_interaction

mol = gto.M(atom='Be 0 0 0; H 0 .1 1.3; H .05 0 -1.4', basis='sto-3g', verbose=0)
mf = scf.RHF(mol).density_fit(auxbasis='weigend').run(conv_tol=1.e-13)
singlet = mcscf.CASCI(mf, 2, (1, 1))
singlet.fcisolver = fci.direct_spin0.FCISolver(mol)
singlet.fcisolver.nroots = 2
triplet = mcscf.CASCI(mf, 2, (2, 0))
for ref in (singlet, triplet):
    ref.canonicalization = False
    ref.fcisolver.conv_tol = 1.e-14
    ref.kernel(mf.mo_coeff)

def run(cls, ref, root=0):
    pt = cls(ref, nfrozen=1, root=root)
    pt.backend, pt.h_class, pt.conv_tol = 'cpu', 'store', 1.e-11
    if cls is CASPT2:
        pt.ipea, pt.imag_shift = .25, .14
    pt.kernel()
    assert pt.converged
    return pt

z = somf.somf_integrals(mol, mf.make_rdm1(), method='exact')
for cls in (CASPT2, FICNEVPT2):
    a, b, t = run(cls, singlet), run(cls, singlet, 1), run(cls, triplet)
    for kind in (('fic', 'sc') if cls is FICNEVPT2 else ('fic',)):
        tr = a.transition(b, kind=kind)
        so = state_interaction([a, t], z, kind=kind)
        print(so.metadata['diagonal'], tr.overlap, tr.dipole(), so.levels_cm)
        flip = t.transition(a, kind=kind).one_body(1j*z, ao_repr=True, spin=True)
        assert abs(flip-so.soc[1, 0]) < 1.e-10
```

In this RI calculation the FIC and SC singlet overlaps have magnitudes
0.000439210 and 0.000519522. Their transition dipole $y$ components
have magnitudes 0.225393 and 0.245204 e bohr. The corresponding first
triplet-like levels lie at 57862.37 and 57865.72 cm⁻¹. The transition
between the singlets is well defined. Only one singlet enters each SOC
model because of the nonzero singlet overlap.

## Model and conventions

For SC-NEVPT2 each set of spatial occupations outside the active space
defines a projector $P_e$. With $v_e=P_e H|0\rangle$ and
$N_e=\langle v_e|v_e\rangle$,

$$
|1\rangle_{\rm SC}=-\sum_e
\frac{N_e\,|v_e\rangle}{\langle v_e|H_D-E_0^D|v_e\rangle}.
$$

The calculation uses the separate `sc_thresh` metric and omits
$N_e\le10^{-30}$. FIC uses the full retained Dyall eigenbasis, called
partially contracted in [Angeli, Cimiraglia and Malrieu
(2002)](https://doi.org/10.1063/1.1515317), sections III and IV.
The projection, denominators and energies follow their equations (1),
(23)–(24) and (42)–(43). The transition and SOC construction here is
our choice of normalized truncated vectors.

For CASPT2 the coupled amplitude equations are refined to $10^{-11}$
when the original tolerance is looser. Real and imaginary level shifts
act on the amplitudes. The spin-free energy is the solver's corrected
energy, which can differ from $\langle\Phi_I|H|\Phi_I\rangle$.
In the exact-integral BeH₂ control with IPEA below, the largest such
difference is 0.0133066 Eh.

For the IPEA check we used the incoming and outgoing active indices of
$E_{pr} E_{qs}|0\rangle$ in [Ghigo, Roos and Malmqvist
(2004)](https://doi.org/10.1016/j.cplett.2004.08.032), equations
(10)–(13). The orbital shift for an outgoing electron has a minus
sign. Subtracting that orbital energy in the denominator gives a
positive contribution. In the raw metric the diagonal change is

$$
\delta B_{\ell\ell}=\frac{\mathrm{IPEA}}2 S_{\ell\ell}
\left[\sum_{j\in\{p,q\}\ {\rm active}}D_{jj}+
\sum_{j\in\{r,s\}\ {\rm active}}(2-D_{jj})\right],
$$

counting repeated indices separately. The choice of raw basis matters.
The [existing solver convention](MRPT2_PLAN.md) uses plain distinct
pairs and drops duplicate equal-index functions in B and F. It uses
sum and difference combinations for distinct external pairs in E
and G. The choice of these combinations, the natural or canonical axes
and the orientation of tied orbitals are implementation conventions.
The determinant controls below test those choices. They establish
neither a unique reading of the article nor agreement with a specific
ORCA version.

## Scope

- Converge the two single-state kernels with `h_class='store'` and
  state-specific Fock densities. Use a common method, electron count,
  geometry, AO basis, real orthonormal MO span and array backend.
  This path excludes custom Fock densities, MPS or selected CI inputs,
  and multistate effective Hamiltonians.
- The [transition convention](M5_FIC_MRCI_TRANSITIONS.md#conventions)
  is $\langle\Phi_a|a^\dagger_{p\sigma}a_{q\tau}|\Phi_b\rangle$.
  Frozen electrons are restored before transforming to the bra frame.
  `spin_blocks()` returns the four spin blocks, `make_rdm1()` the spin
  sum and `spin_density()` the Cartesian spin components. All three
  take `ao_repr=True` for the AO basis. `dipole(origin)` includes
  nuclear moment times overlap. Signs follow the relative CI phases.
  Raw moments between nonorthogonal states do not by themselves
  define oscillator strengths.
- `state_interaction` requires spin-pure $M_S=S$ roots with common
  model settings, frozen subspace and spin-free Hamiltonian. Supply
  three real antisymmetric AO SOMF matrices including their prefactor
  in hartree for $H_{\rm SO}=i\sum_k z_k s_k$. Optional `shifts`
  add to the diagonals in hartree. Same-spin overlaps above $10^{-8}$
  are rejected. This orthogonal-state interaction is separate from
  [MS-CASPT2 and QD-NEVPT2](../electrolites/mrpt2_multistate.py).
  For matrices after symmetric state mixing, see
  [multistate CASPT2](M5_MS_CASPT2_TRANSITIONS.md) and
  [QD-NEVPT2](M5_QD_NEVPT_TRANSITIONS.md).
- The small-system determinant reconstruction requires fewer than
  64 spatial orbitals and at most 2000 active determinants per root.
  `max_memory` is in MB. RI Hamiltonian comparisons expand the fitted
  integrals. CuPy can perform the amplitude contractions, vector
  rotations and annihilation products. The orbital minors, indexing
  and final QDPT solve use the host.

## Independent checks

```sh
python -m benchmarks.mrpt2_transitions
python -m benchmarks.mrpt2_transitions --fit
python -m pytest -q tests/test_mrpt2_transitions.py
```

The [benchmark](../benchmarks/mrpt2_transitions.py) uses STO-3G, with
exact integrals or a common Weigend fit. Each row tests two CASPT2
settings and both NEVPT2 contractions. Here $s$ and $\epsilon$ denote
real and imaginary shifts in hartree. Each shifted IPEA row uses 0.25 Eh.

| Molecule | CAS | Frozen | CASPT2 without IPEA | CASPT2 with IPEA |
| --- | --- | ---: | --- | --- |
| LiH | (2,2) | 0 | Coupled | Natural, uncoupled, $s=0.2$ |
| BeH₂ | (2,2) | 1 | Uncoupled, $\epsilon=0.15$ | Canonical, coupled, $s=0.1$, $\epsilon=0.12$ |
| H₂O | (4,3) | 1 | Coupled, $s=0.13$ | Natural, coupled, $\epsilon=0.14$ |

The control rotates active and external spaces independently of the
production code. For FIC, explicit excitation images and SVD give the
projected equations, including an independent IPEA diagonal. For SC,
grouping determinants of $H|0\rangle$ by external occupation avoids the
contracted metric entirely. PySCF transforms the normalized vectors.
Bit-string operators and explicit spin lowering give all four spin
components of each singlet/triplet interaction. The magnetic test uses
a field of $(0.23,-0.31,0.78)$ T.

Over 24 models, 72 states, 216 ordered pairs and 24 interactions,
maximum absolute CPU errors were

| Quantity | CASPT2 | CASPT2 with IPEA | FIC-NEVPT2 | SC-NEVPT2 |
| --- | ---: | ---: | ---: | ---: |
| Energy (Eh) | 4.27e−14 | 2.85e−14 | 4.27e−14 | 2.85e−14 |
| Reference weight | 5.52e−14 | 7.47e−14 | 2.00e−15 | 1.23e−15 |
| Overlap | 1.19e−14 | 1.34e−14 | 1.22e−14 | 1.30e−14 |
| AO spin blocks | 3.46e−13 | 8.75e−13 | 5.36e−14 | 1.87e−14 |
| SOC (Eh) | 2.57e−17 | 1.92e−17 | 5.02e−18 | 1.69e−18 |
| Dipole (e bohr) | 6.20e−13 | 1.55e−12 | 2.76e−14 | 8.55e−15 |
| Zeeman matrix | 2.31e−14 | 2.31e−14 | 2.14e−14 | 2.36e−14 |
| Magnetic levels (Eh) | 2.87e−14 | 1.46e−14 | 2.89e−14 | 1.43e−14 |

The GPU tests cover both IPEA bases and both NEVPT2 contractions with
synthetic antisymmetric spin operators. Further cases exercise phase
reversal, a loose amplitude tolerance, empty external space, diagonal
shifts and rejection of incompatible inputs.
