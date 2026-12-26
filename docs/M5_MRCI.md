# Uncontracted multireference CI and perturbation theory

Item H08 of the [development plan](Electrolites_Next_Development_Plan.md).
[mrci](../electrolites/mrci.py) correlates a CASCI, CASSCF or freely chosen list of
reference configurations with all their single and double excitations.

| Model | Call |
|---|---|
| MRCI-SD, with four corrections for higher excitations | `kernel(..., method='mrci')`, `corrected(kind)` |
| MR-ACPF, MR-ACPF-2, MR-AQCC | `method='mracpf'`, `'mracpf2'`, `'mraqcc'` |
| MR-CEPA(0), MR-CEPA(R) | `method='mrcepa(0)'`, `'mrcepa(r)'` |
| Difference-dedicated CI | `excitations='ddci1'`, `'ddci2'`, `'ddci3'` |
| Spectroscopy-oriented CI | `sorci(...)` |
| Individual selection | `tsel`, `tpre`, `unselected` |
| MRMP2 | `mrpt2(..., h0='projected')` or `'diagonal'`, `g3`, `shift` |
| Second order with Fink's $H_0$ | `mrpt2(..., h0='re')`, `shift` |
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
r = mrci.sorci(mc, 2, 2, {0: 2, 1: 1}, frozen=1)
print(r.e_tot, r.states[0].dipole(), r.states[0].dipole(r.states[1]))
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

With $W$ the weight of the reference part, $E_0$ its energy, $n$ the number of
correlated electrons and $W_p$ the weight of a class $p$ of excited configurations, all
models except MR-CEPA(R) make

$$E=E_0+\frac{\langle\Psi|H-E_0|\Psi\rangle}{W+\sum_p g_pW_p}$$

stationary, with $\langle\Psi|\Psi\rangle=1$ and

| $g_p$ | MRCI | MR-AQCC | MR-ACPF-2 | MR-ACPF | MR-CEPA(0) |
|---|---|---|---|---|---|
| two external electrons | 1 | $g'$ | $2/n$ | $2/n$ | 0 |
| at most one external electron | 1 | $g'$ | $g'$ | $2/n$ | 0 |
| no core hole, no external electron | 1 | 1 | 1 | 1 | 1 |

$$g'=\frac4n\left[1-\frac1{2(n-1)}\right]=1-\frac{(n-3)(n-2)}{n(n-1)}$$

The last row exists only if the references are not the complete active space. The equations are
$[H+\sum_p(1-g_p)E_cQ_p]c=(E_0+E_c)c$, with $Q_p$ the projector on the class. Two
choices of $E_0$ are available:

- `reference='fixed'` (default): the energy of the root of the reference CI, the
  functional of Gdanitz and Ahlrichs.
- `reference='relaxed'`: the energy of the reference part of $\Psi$ itself. As $E_0$ now
  depends on the coefficients, the stationary equations gain the term
  $-\frac1W\sum_p(1-g_p)W_p\,P(H-E_0)P$. This reproduces ORCA to $10^{-9}$ Eh. The two choices
  differ by $3\times10^{-6}$ Eh for singlet CH₂.

### MR-CEPA(R)

The method of Ruttink et al. has no energy functional. It solves
$[H+\sum_p\Delta_pQ_p]c=Ec$. Class $p=(h,k)$ has $h$ core holes and $k$ external electrons.
Its shift is the part of the correlation energy from classes that cannot be combined with it
inside the CI space:

$$\Delta_{hk}=\sum_{h'>2-h\ \text{or}\ k'>2-k}E_{h'k'},\qquad
E_{hk}=\frac{\langle P\Psi|H|Q_{hk}\Psi\rangle}{\langle P\Psi|P\Psi\rangle}$$

For one closed-shell reference with double excitations it is CEPA(0). The reference
coefficients are always relaxed, and `reference` has no effect.

### Corrections for MRCI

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
and is zero for closed shells. This is the correction $g_3$ of Andersson (1995, Eq. 14). The
article also defines $g_1$ and $g_2$, which differ in the factors around $K(x)$. They are not
implemented. The article notes that such corrections reduce the gaps between inactive and
active orbitals, so small denominators may appear. ORCA uses it by default. The state's `details` give the
smallest gap. A gap near zero or below signals an intruder state.

### Fink's zeroth-order Hamiltonian

`h0='re'` uses the part of $H$ that retains the excitation degree. $H_0$ then has one
block of $H$ for each pair (core holes, external electrons), and the first-order
equation is solved block by block with $E_0^{(0)}=E_0$. No Fock operator appears. The
third-order energy vanishes, because the remaining part of $H$ has no elements inside a block.

Fink's article defines $H_0$ for one closed shell, with occupied and virtual
orbitals. Here the numbers of core, active and external electrons are conserved separately.
This extension keeps a complete-active-space state an eigenfunction of $H_0$. Active orbitals
that are doubly occupied (empty) in all references count as core (external), so one
closed-shell reference gives the original theory. Excitations within the active space that are
missing from an incomplete reference list are treated as perturbers.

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
`mix=True` diagonalizes the complete density, as SORCI does.

A small `tsel` does not converge to `tsel=0`: configurations without a first-order
interaction are never selected. For CH₂ with a CAS(4,3) this costs up to 0.2 mEh.

### SORCI

`sorci` follows Neese's article:

1. Reference CI, removal of references below `tpre` (0.01), configuration selection with
   `tsel` ($10^{-5}$ Eh), and CI in the DDCI2 space.
2. The densities of all roots of all spins are averaged with equal `weights`. The complete
   density of the correlated orbitals is diagonalized. Natural orbitals with an
   occupation below `tnat` ($10^{-4}$) are deleted, and those above $2-$`tnat_core` (default
   `tnat`) are frozen. At most the core orbitals can be frozen and only virtual orbitals deleted.
3. The same with the DDCI3 space in the new orbitals, starting from all references again.

$$E=E_\text{CI}+E_\text{unselected}+(1-W)(E_\text{CI}-E_0)+\Delta_\text{pairs}$$

$E_0$ is the energy of the relaxed reference part. The terms are stored in
`State.energy`, `e_unselected`, `e_correction` and `e_ddci`. $\Delta_\text{pairs}$
(`ddci_mp2=True`) is the MP2 energy of two core electrons excited to two external orbitals,
which DDCI omits. It is the same for all roots and needed only to compare geometries. The
orbital energies belong to the first root of the first spin in `roots`. The printed
equation 21 of the article restricts its sum to $a\le b$, which leaves out terms for
$i\ne j$. We sum over all $a,b$, as ORCA does.

`unselected='relaxed'` is the more accurate variant of the article, `'reference'` the simpler
one with the reference state. The Fock operator of the selection includes `g3`. The
active orbitals are the natural orbitals at the positions of the old ones, so check
`details['occupations']`: an active orbital with an occupation near 2 or 0, or a strongly
occupied external one, calls for another active space. `method='mracpf'` with
`correction=None` replaces the CI steps by a coupled-pair model.

## Properties

`State.rdm1` and `State.dipole` are expectation values for the normalized vector, without orbital
response, for all models. For SORCI the vector of the last step is used, without the rejected
configurations. `state_interaction` passes the roots to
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
- The stationary equations and the functional value of ACPF, ACPF-2, AQCC and CEPA(0), the
  equations and class energies of CEPA(R), and the first-order equations of MRMP2 and
  `h0='re'`, to $10^{-8}$ or better, also for an incomplete reference list.
- `h0='re'` against Table 1 of Fink's article, valence electrons, cc-pVDZ: the errors from full
  CI agree to the printed 0.001 mEh for Ne, BeH₂, BH₃ and N₂. HF differs by 0.003 mEh and
  H₂O by 1.9 mEh, but for these two the SCF energies at the printed geometries differ as well.
- MRMP2 with and without `g3` against Table 1 of Andersson's article (CH₂, below).
- SORCI: natural orbitals from the FCI-code densities, the DDCI3 energies in them, dipole
  and transition moments, and the pair energy against PySCF's MP2 with a frozen orbital.
- Invariance to rotations within the core, active and virtual orbitals to $10^{-9}$ Eh.
- Densities, spin-flip densities and transition dipoles. SOC levels equal those of a full
  valence CASCI in `qdpt`.
- Selection: energies fall monotonically with `tsel` and `tpre`, spin stays pure.
- GPU and CPU agree to $10^{-9}$ Eh.

### Size consistency

Energy of two H₂ molecules at 500 Å minus twice that of one (mEh). One reference:
6-31G at 0.74 Å. CAS(4,4) against CAS(2,2): cc-pVDZ at 1.4 Å.

| | one reference | CAS |
|---|---:|---:|
| MRCI | 0.697 | 0.562 |
| Davidson 1 | −0.656 | −1.609 |
| Davidson 2 | −0.735 | −1.800 |
| Siegbahn | −0.694 | −1.701 |
| Pople | 0.002 | −0.569 |
| AQCC | 0.469 | 0.195 |
| ACPF | 0.000 | −0.574 |
| ACPF-2 | 0.002 | 0.031 |
| CEPA(0) | 0.000 | −0.632 |
| CEPA(R) | 0.000 | −0.007 |
| MRMP2, projected $H_0$ | 0.000 | −0.350 |
| second order, `h0='re'` | 0.000 | 0.000 |

- ACPF is size consistent for identical closed-shell fragments only. ACPF-2 loses this
  slightly through the single excitations, since $g'$ is not proportional to $1/n$.
- CEPA(R) is nearly, but not exactly, size consistent. Its shifts assume that the references are
  the complete active space of all spins and symmetries, and that single
  excitations behave like double ones. The error in the table is about 1% of those of
  ACPF and CEPA(0). The original article reports 0.1 and 3 μEh for He₂ and O₂. With an
  incomplete reference list the property is lost.
- `h0='re'` is size consistent also with several references if each fragment has its complete
  active space.
- MRMP2 is not, because of the projector: the product states of an excited fragment with
  other CAS states of the second fragment are absent from the calculation on one fragment.
- SORCI is not size consistent, as any truncated CI.

### Published values for `g3`

CH₂, full valence active space, frozen core, in Hartree. The article takes the basis
and geometry from another work. Those used here are a double-zeta set with polarization
functions (Cartesian d on C, exponent 0.51 for the singlet and 0.74 for the triplet, p on H with 1.0) and
2.11 bohr, 102.4° and 2.045 bohr, 132.4°. They are identified by the CASSCF energies, which
agree in all six decimals. CASPT2 uses the same $H_0$ with contracted functions.

| | ¹A₁, no correction | ¹A₁, `g3` | ³B₁, no correction | ³B₁, `g3` |
|---|---:|---:|---:|---:|
| Andersson, CASPT2 | −39.013078 | −39.013049 | −39.037664 | −39.033686 |
| here, CASPT2 with the same Fock matrix | −39.013070 | −39.013041 | −39.037658 | −39.033680 |
| here, MRMP2 (uncontracted) | −39.013305 | −39.013276 | −39.037945 | −39.033883 |

The second row is a single check with the contracted CASPT2 code of this package. That code
has no public option for `g3`. The differences of at most 8 μEh are the same with and
without the correction. Their origin was not studied.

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
| N₂: ACPF (ORCA with `RTol 1e-8`) | $8\times10^{-8}$ |
| N₂: MRMP2, singlet / triplet | $5\times10^{-8}$ / $4\times10^{-7}$ |
| N₂: MRCI total energy (limited by corrections printed to $10^{-6}$ Eh) | $4\times10^{-7}$ |
| N₂: MRCI correlation energy relative to the relaxed reference, linear in the vector | $1.4\times10^{-6}$ |
| CH₂: ACPF-2, CEPA(R) | $1\times10^{-9}$ |
| CH₂, references (2,0) and (1,1) only: ACPF, ACPF-2, AQCC, CEPA(0), CEPA(R) | $6\times10^{-10}$ |
| H₂O: `h0='re'` against ORCA's CEPA/0 without single excitations | $1\times10^{-9}$ |
| CH₂: SORCI with `tsel=0`, both steps, `tnat` 0 and $10^{-4}$, pair energy | $1\times10^{-9}$ |
| the same, natural occupations / dipole moments (a.u.) | $5\times10^{-9}$ / $3\times10^{-7}$ |
| NH₂: ACPF-2, CEPA(R), SORCI with `tsel=0` | $2\times10^{-8}$ |
| SORCI with default thresholds, CH₂ / NH₂ | $4\times10^{-5}$ / $1\times10^{-4}$ |
| the same, dipole moments (a.u.) | $5\times10^{-4}$ / $8\times10^{-4}$ |
| CH₂: SOC levels and matrix elements | all printed digits |

Observations:

- **Convergence.** With `RTol 1e-7` the MRCI energies of ORCA are off by up to
  $2\times10^{-7}$ Eh, and quantities linear in the vector by more. The printed residual behaves
  like a squared norm. The CH₂ and NH₂ data use `RTol 1e-17`.
- **Default MRMP2.** The default Fock operator (`Fopt`) is `G3`, not `Standard`. We inferred
  the expression above from the printed zeroth-order energies of CH₂. It then gives the
  second-order energies of three CH₂ states, NH₂ and N₂. Equations 7 to 9 of Neese's SORCI
  article and Eq. 14 of Andersson's article give the same expression.
- **Diagonal $H_0$.** ORCA is $7\times10^{-5}$ Eh higher for the singlet ground state. The whole
  difference comes from the class with two core holes and two external electrons. There
  ORCA leaves out the active part of the denominator. With this change our
  number agrees to $10^{-8}$. We keep the actual energies of the configurations.
  `MRPT_shift` and `MRPT_b` had no effect in ORCA together with the diagonal $H_0$.
- **Selection.** ORCA keeps fewer configurations at the same `tsel`, for example 857 of 883
  singlets and 420 of 445 triplets at $10^{-5}$ Eh, and the final energies differ by up to
  $9\times10^{-5}$ Eh there and by $10^{-5}$ Eh at $10^{-6}$. The manual describes a criterion for the
  largest CSF of a configuration instead of the sum, which would explain the sign. ORCA's CSF
  basis and its exact denominators in this step were not established. With `g3=True`, which is
  ORCA's default Fock operator, the numbers agree in all classes except those with two
  external electrons and at least one core hole. The DDCI2 step of SORCI has no such class.
  There both programs select the same configurations for CH₂, but 548 and 543 for NH₂, with energies
  $4\times10^{-4}$ Eh apart before the correction for the rejected ones.
- **Fink's $H_0$.** `Partitioning RE` of ORCA's MRCI module stopped with "MR-MP: inhomogeneity"
  in all our attempts (one and three references, both `H0Opt`, both solvers, `Fopt`, with and
  without single excitations, MRMP3). For several references there is no ORCA comparison.
  For one closed shell the theory equals CEPA(0) with double excitations, which the
  MDCI module computes.
- **Incomplete references.** ORCA leaves configurations inside the active space unshifted, as Gdanitz
  does. The active space stays as defined in the input, also if `tpre` leaves an orbital
  doubly occupied in all references. Neese's article would then count it as internal.
- **SORCI.** Averaging, the treatment of the natural active orbitals, freezing and deletion agree. The
  remaining energy differences with default thresholds come from `tsel`.
- **SOC.** ORCA builds the mean field from the density of the lowest MRCI state.
- **Degenerate active orbitals.** `tpre`, and for $S>0$ also the rejection of references,
  depend on the orientation of the $\pi$ orbitals of N₂. Rotating all pairs together changes
  our triplet MRCI energy by up to $1.2\times10^{-6}$ Eh, and by nothing with
  `reject_refs=False`. ORCA's own triplet MRMP2
  energy changed by $5\times10^{-7}$ Eh between two runs of the same input.
  The benchmark aligns the pairs. For `tpre=1e-2` both programs then keep
  8 and 6 references, but the energies still differ by up to $4\times10^{-5}$ Eh, and unaligned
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
- Not implemented: ORCA's variant ACPF-2a (we know no definition), MRMP3 and MRMP4, the
  Epstein-Nesbet partitioning, Fink's cheaper REST operator, the intruder-state parameter
  `MRPT_b`, improved virtual orbitals, more than one natural-orbital iteration.
- SORCI saves time through fewer orbitals only. The selection does not make a product with
  $H$ cheaper, so large molecules as in the article are out of reach.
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
- F. Neese, J. Chem. Phys. 119, 9428 (2003), [doi:10.1063/1.1615956](https://doi.org/10.1063/1.1615956) (SORCI)
- R. J. Gdanitz, Int. J. Quantum Chem. 85, 281 (2001), [doi:10.1002/qua.10019](https://doi.org/10.1002/qua.10019) (ACPF-2, classes of $g$)
- P. J. A. Ruttink, J. H. van Lenthe, R. Zwaans, G. C. Groenenboom, J. Chem. Phys. 94, 7212 (1991), [doi:10.1063/1.460204](https://doi.org/10.1063/1.460204) (CEPA(R))
- R. F. Fink, Chem. Phys. Lett. 428, 461 (2006), [doi:10.1016/j.cplett.2006.07.081](https://doi.org/10.1016/j.cplett.2006.07.081) (retained excitation degree)
- K. Andersson, Theor. Chim. Acta 91, 31 (1995), [doi:10.1007/BF01113860](https://doi.org/10.1007/BF01113860) (modified Fock operators)

The articles of Neese, Gdanitz (2001), Ruttink et al., Fink and Andersson were read. The other equations are
the textbook forms, checked by the tests above and against ORCA.
