# Uncontracted multireference CI and perturbation theory

Item H08 of the [development plan](Electrolites_Next_Development_Plan.md).
[mrci](../electrolites/mrci.py) correlates a CASCI, CASSCF or freely chosen list of
reference configurations with all their single and double excitations.

| Model | Call |
|---|---|
| MRCI-SD, with four corrections for higher excitations | `kernel(..., method='mrci')`, `corrected(kind)` |
| MR-ACPF, MR-AQCC, MR-CEPA(0) | `method='mracpf'`, `'mraqcc'`, `'mrcepa(0)'` |
| Difference-dedicated CI | `excitations='ddci1'`, `'ddci2'`, `'ddci3'` |
| Individual selection | `tsel`, `tpre`, `unselected` |
| MRMP2 | `mrpt2(..., h0='projected')` or `'diagonal'`, `g3`, `shift` |
| Spin-orbit coupling | `state_interaction(states)` |
| Densities, dipoles, natural orbitals | `State.rdm1`, `State.dipole`, `natural_orbitals` |

## Usage

```python
from pyscf import gto, scf, mcscf
from electrolites import mrci

mol = gto.M(atom='C 0 0 0; H 0 .9 .6; H .05 -.88 .62', basis='cc-pvdz')
mf = scf.RHF(mol).run(conv_tol=1e-12)
mc = mcscf.CASSCF(mf, 2, 2).run()

r = mrci.kernel(mc, 2, 2, {0: 2, 1: 1}, frozen=1)      # two singlets, one triplet
print(r.e_tot, r.corrected('davidson1'), r.converged)
r = mrci.kernel(mc, 2, 2, {0: 1}, frozen=1, method='mracpf')
r = mrci.kernel(mc, 2, 2, {0: 1}, frozen=1, tsel=1e-6, tpre=1e-4)
r = mrci.mrpt2(mc, 2, 2, {0: 1}, frozen=1, shift=0.2)
```

The arguments are the number of active orbitals, active electrons, and a mapping from
the spin S to a number of roots. Orbitals are ordered as doubly occupied, active,
virtual. `refs` replaces the complete active space by a list of occupations, for example
`[[2, 0], [1, 1]]` or the output of `mrci.ras_references`. `auxbasis` fits the
integrals and `backend='gpu'` runs the products with the Hamiltonian on the GPU.

## Space

A configuration belongs to the space if at most two electrons must move to reach it
from some reference. All its determinants with $M=S$ are kept, so the space is closed
under $\hat S^2$. A determinant is written as $a^\dagger_a b^\dagger_b|I\rangle$, with zero, one or
two external electrons in front of a string $I$ of core and active orbitals. The DDCI
variants limit the number of core holes $h$ plus external electrons $p$:
$h+p\le1,2,3$ for DDCI1, DDCI2 and DDCI3.

For $S>0$, references with fewer than $2S$ open shells do not contribute, and by default
neither do their excitations. ORCA does the same. The energy then depends slightly on
rotations among the active orbitals. `reject_refs=False` includes the excitations and
restores the invariance.

## Energies

With $W$ the weight of the reference part, $E_0$ its energy and $n$ the number of
correlated electrons, all variational models make

$$E=E_0+\frac{\langle\Psi|H-E_0|\Psi\rangle}{W+g\,(1-W)}$$

stationary, with $\langle\Psi|\Psi\rangle=1$ and

| | MRCI | MR-AQCC | MR-ACPF | MR-CEPA(0) |
|---|---|---|---|---|
| $g$ | 1 | $1-\frac{(n-3)(n-2)}{n(n-1)}$ | $2/n$ | 0 |

The equations are $[H+(1-g)E_cQ]c=(E_0+E_c)c$, with $Q$ the projector on the excited
configurations. Two choices of $E_0$ are available:

- `reference='fixed'` (default): the energy of the root of the reference CI, the
  functional of Gdanitz and Ahlrichs.
- `reference='relaxed'`: the energy of the reference part of $\Psi$ itself. As $E_0$ now
  depends on the coefficients, the stationary equations gain the term
  $-(1-g)\frac{1-W}{W}P(H-E_0)P$. This reproduces ORCA to $10^{-9}$ Eh. The two choices
  differ by $3\times10^{-6}$ Eh for singlet CH₂.

Corrections for higher excitations, with $\Delta E=E-E_0$:

| `kind` | Correction |
|---|---|
| `davidson1` | $(1-W)\Delta E$ |
| `siegbahn` | $\frac{1-W}{W}\Delta E$ |
| `davidson2` | $\frac{1-W}{2W-1}\Delta E$ |
| `pople` | $\left[\frac{\sqrt{n^2+2n\tan^2 2\theta}-n}{2(\sec2\theta-1)}-1\right]\Delta E$ with $\cos^2\theta=W$ |

`corrected(kind, 'relaxed')` uses the relaxed $E_0$, as ORCA does.

### MRMP2

The first-order function of each root solves $Q(F-E_0^{(0)})Q\,|1\rangle=-QH|0\rangle$ with
$E_0^{(0)}=\langle0|F|0\rangle$ and the generalized Fock operator $F=h+J(D)-\frac12K(D)$ of
that root. `h0='diagonal'` keeps only $F_{pp}$ and needs canonical orbitals. `shift`
is a real level shift $\epsilon$ with the correction $-\epsilon\langle1|1\rangle$. `g3=True`
adds $-\frac12\,x\,K(x)\,x$ with $x=D(2-D)$ in the active space, which stabilizes open shells
and is zero for closed shells. ORCA uses it by default. The state's `details` give the
smallest gap. A gap near zero or below signals an intruder state.

### Selection

1. `tpre`: after the reference CI, configurations with a weight below `tpre` in every root
   are dropped, and the reference CI is repeated.
2. `tsel` (Eh): an excited configuration is kept if its second-order energy, with diagonal
   $H_0$, reaches `tsel` for some root. The energy is summed over its determinants and
   hence independent of a choice of spin functions. All single excitations stay unless
   `all_singles=False`.
3. The second-order energy of the rejected configurations is added
   (`State.e_unselected`), computed with the relaxed reference part.

`tnat` of `natural_orbitals` freezes core orbitals with an occupation above
$2-t_{nat}$ and counts the virtual orbitals below $t_{nat}$, so that a next calculation can
omit them. The averaged density is diagonalized within the core, active and virtual
blocks. The active space therefore stays fixed, also if an active occupation is 2 or 0.
ORCA has no such restriction documented.

A small `tsel` does not converge to `tsel=0`: configurations without a first-order
interaction are never selected. For CH₂ with a CAS(4,3) this costs up to 0.2 mEh.

## Properties

`State.rdm1` is the expectation value for the normalized vector, without orbital response,
also for ACPF and MRMP2. `state_interaction` passes the roots to
[qdpt](M2_CAS_QDPT.md). The mean-field spin-orbit operator uses the average density unless
`density` is given, for example `states[0].rdm1_ao()`. A correction can be added to the
diagonal energies. ACPF roots of the same spin are not orthogonal in general and are then
refused.

## Validation

[Tests](../tests/test_mrci.py) against PySCF's FCI code, in which every vector is written
out in the full determinant space:

- $H$ on random vectors in six spaces (S = 0, 1/2, 1, 3/2, CAS, lists, DDCI3, frozen core)
  to $10^{-11}$, and $\langle S^2\rangle$ to $10^{-10}$.
- FCI limits to $10^{-9}$ Eh: two correlated electrons, with several singlets and a triplet
  for CI, ACPF and AQCC, and a complete reference space with doublets and a quartet.
- One closed-shell reference: PySCF's CISD and MP2 to $10^{-9}$ Eh.
- The stationary equations and the functional value of ACPF, AQCC and CEPA(0), and the
  first-order equation of MRMP2, to $10^{-8}$ or better.
- Invariance to rotations within the core, active and virtual orbitals to $10^{-9}$ Eh.
- Densities, spin-flip densities and transition dipoles. SOC levels equal those of a full
  valence CASCI in `qdpt`.
- Selection: energies fall monotonically with `tsel` and `tpre`, spin stays pure.
- GPU and CPU agree to $10^{-9}$ Eh.

### Size consistency

Energy of two H₂ molecules at 500 Å minus twice that of one (mEh). One reference:
6-31G at 0.74 Å. CAS(4,4) against CAS(2,2): cc-pVDZ at 1.4 Å.

| | MRCI | Davidson 1 | Davidson 2 | Siegbahn | Pople | ACPF | AQCC | CEPA(0) | MRMP2 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| one reference | 0.697 | −0.656 | −0.735 | −0.694 | 0.002 | 0.000 | | | 0.000 |
| CAS | 0.562 | −1.609 | −1.800 | −1.701 | −0.569 | −0.574 | 0.195 | −0.632 | −0.350 |

With several references no model here is exactly size consistent. For MRMP2 the
reason is the projector: the product states of an excited fragment with other CAS states
of the second fragment are absent from the calculation on one fragment.

### ORCA 7.0.0

The [benchmark](../benchmarks/mrci.py) compares CH₂ (RHF orbitals, CAS(2,2), three roots),
NH₂ (CASSCF(7,6)) and N₂ at 1.6 Å (CASSCF(6,6), a singlet and a triplet) in cc-pVDZ
with a frozen core, exact integrals and zero thresholds.

| Quantity | Largest difference (Eh) |
|---|---:|
| CH₂: MRCI, DDCI1 to DDCI3, ACPF, AQCC, CEPA(0) | $5\times10^{-10}$ |
| CH₂: MRMP2, projected $H_0$, with `g3` and with a shift | $8\times10^{-10}$ |
| CH₂, all four corrections (printed to $10^{-6}$ Eh) | $8\times10^{-7}$ |
| NH₂: MRCI, ACPF, MRMP2, `tpre=1e-2` | $2\times10^{-8}$ |
| N₂: ACPF, MRMP2 (ORCA with `RTol 1e-8`) | $8\times10^{-8}$ |
| N₂: MRCI total energy (limited by corrections printed to $10^{-6}$ Eh) | $4\times10^{-7}$ |
| N₂: MRCI correlation energy relative to the relaxed reference, linear in the vector | $1.4\times10^{-6}$ |
| CH₂: SOC levels and matrix elements | all printed digits |

Observations:

- **Convergence.** With `RTol 1e-7` the MRCI energies of ORCA are off by up to
  $2\times10^{-7}$ Eh, and quantities linear in the vector by more. The printed residual behaves
  like a squared norm. The CH₂ and NH₂ data use `RTol 1e-17`.
- **Default MRMP2.** The default Fock operator (`Fopt`) is `G3`, not `Standard`. We inferred
  the expression above from the printed zeroth-order energies of CH₂. It then gives the
  second-order energies of three CH₂ states, NH₂ and N₂. The original
  article was not read.
- **Diagonal $H_0$.** ORCA is $7\times10^{-5}$ Eh higher for the singlet ground state. The whole
  difference comes from the class with two core holes and two external electrons. There
  ORCA leaves out the active part of the denominator. With this change our
  number agrees to $10^{-8}$. We keep the actual energies of the configurations.
  `MRPT_shift` and `MRPT_b` had no effect in ORCA together with the diagonal $H_0$.
- **Selection.** ORCA keeps fewer configurations at the same `tsel`, for example 857 of 883
  singlets and 420 of 445 triplets at $10^{-5}$ Eh, and the final energies differ by up to
  $9\times10^{-5}$ Eh there and by $10^{-5}$ Eh at $10^{-6}$. The manual describes a criterion for the
  largest CSF of a configuration instead of the sum, which would explain the sign. ORCA's CSF
  basis and its exact denominators in this step were not established.
- **SOC.** ORCA builds the mean field from the density of the lowest MRCI state.
- **Degenerate active orbitals.** `tpre`, and for $S>0$ also the rejection of references,
  depend on the orientation of the $\pi$ orbitals of N₂. Rotating all pairs together changes
  our triplet MRCI energy by up to $1.2\times10^{-6}$ Eh, and by nothing with
  `reject_refs=False`. The benchmark aligns the pairs. For `tpre=1e-2` both programs then keep
  8 and 6 references, but the energies still differ by 3 and $4\times10^{-5}$ Eh, and unaligned
  pairs change ours by $10^{-3}$ Eh. The orientation in ORCA was not
  established, so this case is not a validation.

## Cost

All integrals of the correlated orbitals are held in memory, $2.3\,v^4$ numbers for
$v$ virtual orbitals, and the calculation stops before it starts if they do not fit.
The number of determinants grows as (strings) $\times v^2$, the work per product as
(couplings) $\times v^3$ + (strings) $\times v^4$. Selection shortens the vectors and the
number of iterations, but not the work of one product, so it saves little time here.

N₂, frozen core, CAS(6,6), one singlet root, 32 iterations to a residual of $10^{-6}$:

| Basis | Determinants | Hardware | One product | Total |
|---|---:|---|---:|---:|
| cc-pVDZ | 1.9 million | 16 CPU threads | 1.5 s | 50 s |
| cc-pVDZ | 1.9 million | NVIDIA A100 | 0.3 s | 14 s |
| cc-pVTZ | 14.5 million | NVIDIA A100 | 0.4 s | 20 s |

The CPU node was shared with other jobs.

## Limits

- Real spatial orbitals of a molecule, at most 31 correlated core and active orbitals. No
  gradients. With a relativistic one-electron Hamiltonian in the SCF only energies are
  consistent.
- Roots start from the reference CI. A state whose symmetry does not occur there is not
  found. Check `State.weight` and compare with `e_ref`.
- There is no point-group symmetry. Selection and the space use all references, as in an
  ORCA run without `UseSym`.
- MRMP2 is state specific and has no protection against intruder states besides `shift`.
- `davidson2` and `pople` need $W>0.5$.
- Not implemented: SORCI and SORCP, MR-ACPF2, MR-CEPA(R), MRMP3 and MRMP4,
  Epstein-Nesbet and Fink partitionings, the intruder-state parameter `MRPT_b`, the DDCI MP2
  correction, improved virtual orbitals.
- Not tested: transition metals, nearly linearly dependent basis sets,
  spins above 3/2, `backend='gpu'` beyond the cases above.

## Sources

- [ORCA 7.0 manual](https://www.faccts.de/docs/orca/7.0/manual/), section 3.22, for the
  definitions of the thresholds, classes and options
- S. R. Langhoff, E. R. Davidson, Int. J. Quantum Chem. 8, 61 (1974), [doi:10.1002/qua.560080106](https://doi.org/10.1002/qua.560080106)
- E. R. Davidson, D. W. Silver, Chem. Phys. Lett. 52, 403 (1977), [doi:10.1016/0009-2614(77)80475-2](https://doi.org/10.1016/0009-2614(77)80475-2)
- J. A. Pople, R. Seeger, R. Krishnan, Int. J. Quantum Chem. 12 (S11), 149 (1977), [doi:10.1002/qua.560120820](https://doi.org/10.1002/qua.560120820)
- P. E. M. Siegbahn, Chem. Phys. Lett. 55, 386 (1978), [doi:10.1016/0009-2614(78)87046-8](https://doi.org/10.1016/0009-2614(78)87046-8)
- R. J. Gdanitz, R. Ahlrichs, Chem. Phys. Lett. 143, 413 (1988), [doi:10.1016/0009-2614(88)87388-3](https://doi.org/10.1016/0009-2614(88)87388-3)
- P. G. Szalay, R. J. Bartlett, Chem. Phys. Lett. 214, 481 (1993), [doi:10.1016/0009-2614(93)85670-J](https://doi.org/10.1016/0009-2614(93)85670-J)
- J. Miralles et al., Chem. Phys. 172, 33 (1993), [doi:10.1016/0301-0104(93)80104-H](https://doi.org/10.1016/0301-0104(93)80104-H) (DDCI)
- B. O. Roos, K. Andersson, Chem. Phys. Lett. 245, 215 (1995), [doi:10.1016/0009-2614(95)01010-7](https://doi.org/10.1016/0009-2614(95)01010-7) (level shift)
- K. Andersson, Theor. Chim. Acta 91, 31 (1995), [doi:10.1007/BF01113860](https://doi.org/10.1007/BF01113860) (modified Fock operators)

The equations are the textbook forms, checked by the tests above and against ORCA. The
articles themselves were not consulted.
