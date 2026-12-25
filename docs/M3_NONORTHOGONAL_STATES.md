# Properties of nonorthogonal SCF states

[Roadmap A08](Electrolites_Next_Development_Plan.md) covers ΔSCF states and
their properties. [MOM/IMOM, spin purification and tracking](M1_DELTA_SCF.md)
converge the states. The module `electrolites.nonorthogonal` adds
transition densities, dipoles and oscillator strengths between them, matrix
elements of the Hartree–Fock (HF) Hamiltonian, nonorthogonal configuration
interaction (NOCI), generalized Mulliken–Hush (GMH) couplings and a simple
search for low-lying singlets. It is experimental.

## Example

```python
from pyscf import gto, scf
from electrolites import nonorthogonal as no

mol = gto.M(atom="""
C  0.00  0.030000 -0.602985
O  0.12  0.000000  0.605394
H  0.05  0.934673 -1.182175
H -0.10 -0.934673 -1.082175
""", basis='def2-svp', verbose=0)
mf = scf.RHF(mol).run(conv_tol=1e-12, conv_tol_grad=1e-8)

# Ground state and purified singlets from the three smallest orbital gaps.
states, records = no.search(mf, 3)
lines = no.spectrum(states)
print(lines['energy_ev'], lines['overlap'])
print(lines['f_length'], lines['f_velocity'])

# Variational mixing of the same states with the HF Hamiltonian.
r = no.noci(states, mf)
print(r['energy'], r['s2'])
```

The search gives 2.6162, 8.0153 and 12.4784 eV with length strengths
0.000018, 0.0625 and 0.7489.

A hole that moves between two unlike helium environments gives a GMH coupling:

```python
from pyscf import gto, mcscf, scf
from electrolites import nonorthogonal as no

mol = gto.M(atom='He 0 0 0; He 0 0 2.5; Ne 0 0 5.5', charge=1, spin=1, basis='6-31g', verbose=0)
mc = mcscf.CASSCF(scf.ROHF(mol).run(), 2, 3).state_average_([.5, .5])
mc.kernel()
g = no.gmh(*no.casscf_dipoles(mc))
print(g['coupling'], g['dipole'])
```

| function | purpose |
|---|---|
| `from_scf(mf)`, `from_orbitals(mol, mo_coeff, mo_occ, energy)` | One determinant from a converged R/RO/U HF or KS object, a `delta_scf` result, or orbitals. |
| `singlet(mixed, triplet_energy)` | Two-determinant singlet with the purified energy. |
| `pair_density(bra, ket)` | Overlap and spin-resolved AO transition density. |
| `matrices(states, mf=None, origin='charge')` | Overlap, dipole, gradient and ⟨S²⟩ matrices, and the HF Hamiltonian if `mf` is given. |
| `transition(bra, ket, orthogonalize='symmetric')`, `spectrum(states)` | Length and velocity transition moments and oscillator strengths. |
| `noci(states, mf)` | Roots of the HF Hamiltonian in the space of the states. |
| `gmh(energy, dipole, direction, blocks)` | Two-state and multistate diabatic couplings. |
| `tda_dipoles(td)`, `casscf_dipoles(mc)` | Energies and dipole matrices of other methods for `gmh`. |
| `search(mf, ncandidates)` | Purified singlets of the lowest orbital-energy gaps. |

## Matrix elements

Let $C^A_\sigma$ and $C^B_\sigma$ be the occupied orbitals of two determinants.
The singular value decomposition of their overlap gives the corresponding
orbitals of each spin,

$$C_\sigma^{A\,T} S\, C^B_\sigma = U_\sigma\,\mathrm{diag}(s_i)\,V^T_\sigma,\qquad
P_i = (C^BV)_i\,(C^AU)_i^T,\qquad \eta_\sigma=\det U_\sigma\det V_\sigma .$$

The overlap of one channel is $\eta_\sigma\prod_i s_i$. The transition
density and the same-spin pair energy are

$$T_\sigma=\eta_\sigma\sum_i\Big(\prod_{k\ne i}s_k\Big)P_i,\qquad
G_\sigma=\eta_\sigma\sum_{i\lt j}\Big(\prod_{k\ne i,j}s_k\Big)\big[J(P_i,P_j)-K(P_i,P_j)\big].$$

With the channel overlaps $S_\sigma$, the full elements are

$$D_\alpha=S_\beta T_\alpha,\qquad D_\beta=S_\alpha T_\beta,\qquad
\langle A|r_{12}^{-1}|B\rangle=S_\beta G_\alpha+S_\alpha G_\beta+J(T_\alpha,T_\beta),$$

$$\langle A|S^2|B\rangle=S_{AB}\Big[\tfrac{(N_\alpha-N_\beta)^2}{4}+\tfrac{N_\alpha+N_\beta}{2}\Big]
-\mathrm{Tr}(T_\alpha S\,T_\beta S).$$

These sums are the Löwdin rules. One zero singular value leaves one term
in the density, two leave one term in the pair energy, and three give zero.
The code never divides by a small $s_i$, so there is no threshold that
decides whether a value is zero. Values above 0.1 are combined into one
matrix $\sum_i P_i/s_i$. Values below 0.1 are summed explicitly. The split
only affects the cost. One pair needs two J/K matrices plus one for each
small value. All J/K builds use the `get_jk` of the supplied HF object,
including density fitting and GPU4PySCF. The other steps run on the host.

Determinants with different $M_S$ do not couple. States need the same
geometry, basis and number of electrons.

## Orthogonalization and the gauge origin

Dipoles here include the nuclei. For a charge $Q$, moving the origin by
$R$ changes the raw element by $-QRS_{AB}$. The electronic part alone
changes by $+N_eRS_{AB}$, also in a neutral molecule. `transition` first
applies the symmetric orthogonalization $X=S^{-1/2}$ to the two states:

$$\mu'_{AB}=\frac{\mu_{AB}-\tfrac12S_{AB}(\mu_{AA}+\mu_{BB})}{1-S_{AB}^2},\qquad
f_L=\tfrac23\Delta E\,|\mu'_{AB}|^2,\qquad
f_V=\frac{2}{3\Delta E}\,|\langle A'|\textstyle\sum_i\nabla_i|B'\rangle|^2 .$$

This element does not depend on the origin or on the nuclear term. It is the
trace of the orthogonalized transition density of Bourne Worster, Feighan and
Manby, their Eqs. (8) and (9), and the code returns the same density. Their raw
element, Eqs. (4)–(7), is the Löwdin form above. They apply Eq. (9) to the ground
state and the single mixed determinant, and use spin purification for the
energy only. Here the two-determinant singlet of the next section is
orthogonalized, so the dipole also contains its normalization factor. Pass the mixed
determinant to `transition` to follow the article. The article also mentions the nuclear
dipole times the overlap as a simpler correction. The raw elements for
`orthogonalize=None` contain this term. `orthogonalize='schmidt'` keeps the bra unchanged.
`None` returns the raw elements. The energies remain the SCF or purified
energies. `spectrum` treats each excited state separately with the first
state. NOCI roots are already orthogonal.

$f_V$ uses the plain gradient operator. It omits the commutator with
nonlocal potentials such as ECPs. $f_L$ and $f_V$ differ strongly for the
examples below, because ΔSCF states are not eigenstates of one Hamiltonian
and the basis is small.

## Spin-purified singlets

`singlet` adds the determinant with exchanged α and β orbitals and
normalizes the sum:

$$|{}^1\Psi\rangle=\frac{|A\rangle+|\bar A\rangle}{\sqrt{2(1+\langle A|\bar A\rangle)}},\qquad
E_S=2E_A-E_T .$$

This removes all odd spins. Even spins above zero can remain when the
other orbitals relax differently for α and β. With a closed-shell ground
state the transition dipole is $\sqrt{2/(1+\langle A|\bar A\rangle)}$ times
that of the mixed determinant. For frozen orbitals $E_S$ is the exact HF
expectation value. After relaxation it is an approximation. `noci` gives
the actual expectation value and mixing for HF.

## Kohn–Sham determinants

Overlaps and one-electron properties accept KS determinants. They then
describe the noninteracting reference, not the physical wave function. There
is no unique KS Hamiltonian element between two determinants, so `matrices`
and `noci` refuse a KS object as Hamiltonian. KS orbitals can be used
with an explicit HF object. The result is then an HF expectation value.

## Generalized Mulliken–Hush couplings

The dipole matrix of orthonormal adiabatic states is projected on one axis
and diagonalized, $u\cdot\mu=W m W^T$. The diabatic Hamiltonian is
$H=W^TEW$. For two states,

$$|H_{ab}|=\frac{|\mu_{12}|\,\Delta E}{\sqrt{\Delta\mu^2+4\mu_{12}^2}} .$$

`direction` is a pair of states whose dipole difference defines the axis, or a
vector. For two states with equal dipoles the transition dipole is used,
and the coupling is $\Delta E/2$. For several states, `blocks` lists the
diabats that belong to the same site, counted in the order of increasing
projected dipole. The Hamiltonian is diagonalized again in each block.
The user must choose the blocks. `coupling_norm` uses
vector norms in the two-state formula, as printed in the ORCA manual.

`gmh` accepts energies and dipoles from any method. `tda_dipoles` builds
unrelaxed matrices for all-orbital CIS/TDA roots. It refuses full TDDFT
roots, which have no state wave function. Supply their matrices directly.

## Search for low-lying singlets

`search` sorts all occupied–virtual pairs of a closed-shell RHF or RKS
reference by orbital-energy gap. For each of the first `ncandidates` pairs it
converges a mixed and a triplet determinant with IMOM from the ground-state
orbitals. PySCF is used on the host and `delta_scf` on the GPU. It rejects unconverged
candidates and mixed determinants that overlap by more than 0.9 with the
ground state or an accepted state. `records` lists the outcome of every
candidate. This is not a complete state search. A state that is not
reached from one of these pairs is missed.

Both backends skip the extra diagonalization without DIIS after
convergence. For the first PBE0 state of formaldehyde it raised the orbital
gradient from 3 × 10⁻⁷ to 2 × 10⁻⁵, because the solution is a saddle point.

## Validation

`tests/test_nonorthogonal.py` compares with independent references:

- **Determinant expansion.** Each determinant is expanded in the FCI basis of
  water/STO-3G through its minors. Overlap, dipole, gradient, ⟨S²⟩ and
  Hamiltonian agree to 10⁻¹¹ a.u. This includes one, two and three zero
  singular values in either spin, and values of about 10⁻⁹ and 10⁻⁴.
- **Exact limits.** Orthogonal determinants give the Slater–Condon
  elements to 10⁻⁹ Eh (Brillouin element below 10⁻⁸ Eh). The diagonal
  element of the RHF state is its SCF energy to 10⁻¹⁰ Eh.
- **Invariances.** Occupied rotations, orbital phases, translation and the
  origin leave the results unchanged to 10⁻¹⁰ or better.
- **Orthogonalized density.** `transition` agrees with Eq. (9) of Bourne Worster
  et al. to 10⁻¹² for two overlapping determinants.
- **NOCI.** Every root of H₃⁺/6-31G lies above the FCI root of the same number.
  42 determinants span the full space of 36 and reproduce all FCI energies
  to 10⁻⁸ Eh.
- **GMH.** Two-state and three-state models return the input couplings to
  10⁻¹² Eh. A symmetric He₂⁺ CASSCF pair gives half of the splitting.
- **Adapters.** TDA matrices agree with explicit sums over singly excited
  determinants to 10⁻⁷. CASCI matrices reproduce all 36 energies in a
  finite field to 10⁻⁸ Eh.

On an A100, the HF Hamiltonian elements from GPU4PySCF agree with PySCF to
6 × 10⁻¹² Eh, with and without density fitting. The HF and PBE0 searches on
formaldehyde accept the same three states on both backends, with strengths equal to
5 × 10⁻⁷ or better. This was a manual check and is not part of the CPU test.

## Comparison with ORCA 7.0.0

`benchmarks/nonorthogonal.py` repeats five `AutoDeltaSCF` jobs with spin
purification on formaldehyde and protonated formaldehyde (def2-SVP). It
needs no ORCA files. The largest deviations over three transitions are:

| case | SCF energies (Eh) | gaps (eV) | dipoles, ORCA convention (a.u.) | GMH, ORCA convention (eV) |
|---|---|---|---|---|
| H₂CO, HF | 3.1e-9 | 1.6e-6 | 1.1e-5 | 7.0e-6 |
| H₂COH⁺, HF | 2.7e-9 | 1.5e-6 | 2.5e-5 | 6.4e-5 |
| H₂CO, PBE0 | 1.7e-5 | 1.3e-5 | 2.3e-5 | 2.4e-5 |

With ORCA's own orbitals instead of new SCF solutions, the formulas below
give the printed dipoles and couplings to all printed digits. The PBE0
energies differ by 1.6–1.7 × 10⁻⁵ Eh in all states, including the ground
state. The PySCF energy is converged with the grid to 10⁻⁸ Eh. The cause of
the shift was not established. The PBE0 job uses `NORI`, because
RIJCOSX is the default for hybrid functionals and shifts the energies by 10⁻⁴ Eh.

These jobs show what ORCA prints:

- The transition dipole is $\sqrt2$ times the raw electronic element of the
  mixed determinant. The factor $1/\sqrt{1+\langle A|\bar A\rangle}$, the
  nuclear term and orthogonalization are absent.
- The result therefore depends on the origin, by $N_eS_{AB}$ and also for
  neutral molecules. The default is the center of mass, which
  hides the effect under translation of the whole molecule. `%elprop Origin`
  changes it.
- GMH uses the same dipoles with vector norms, and the purified dipole
  $2\mu_A-\mu_T$ for the excited state.

| transition | overlap with ground | ORCA f, center of mass | ORCA f, center of nuclear charge | this module, length |
|---|---|---|---|---|
| H₂CO, 12.478 eV | 0.183 | 0.5906 | 0.9820 | 0.7489 |
| H₂COH⁺, 11.821 eV | 0.280 | 0.4034 | 0.7159 | 0.5517 |
| H₂CO, 8.015 eV | 0.0006 | 0.0625 | 0.0625 | 0.0625 |

The overlaps are those of the normalized singlet. States with a small overlap
agree. States with a large overlap do not, and the two ORCA values differ from
each other. The differences follow from the conventions above, not
from the orbitals.

## Limits

- Real orbitals, molecules, integer occupations and one geometry only. No GHF,
  solvent, X2C or dispersion term in the Hamiltonian elements.
- The host linear algebra and one J/K call per pair limit `noci` to small sets
  of determinants.
- No spin–orbit coupling between nonorthogonal determinants, no magnetic
  or quadrupole transition moments, and no relaxed TDA dipoles.
- ORCA's ROHF ΔSCF, freeze-and-release and generalized mode following are
  not available. The minimum-splitting coupling is half of an energy difference
  and has no function of its own.
- Heavier elements, ECPs, large molecules and range-separated functionals were
  not tested. Oscillator strengths were not compared with experiment.

## Sources

- P.-O. Löwdin, *Phys. Rev.* **97**, 1474 (1955), [10.1103/PhysRev.97.1474](https://doi.org/10.1103/PhysRev.97.1474): matrix elements of nonorthogonal determinants.
- H. F. King et al., *J. Chem. Phys.* **47**, 1936 (1967), [10.1063/1.1712221](https://doi.org/10.1063/1.1712221): corresponding orbitals.
- A. J. W. Thom and M. Head-Gordon, *J. Chem. Phys.* **131**, 124113 (2009), [10.1063/1.3236841](https://doi.org/10.1063/1.3236841): NOCI.
- T. Ziegler, A. Rauk and E. J. Baerends, *Theor. Chim. Acta* **43**, 261 (1977), [10.1007/BF00551551](https://doi.org/10.1007/BF00551551): purified energies.
- S. Bourne Worster, O. Feighan and F. R. Manby, *J. Chem. Phys.* **154**, 124106 (2021), [10.1063/5.0041233](https://doi.org/10.1063/5.0041233): orthogonalized ΔSCF transition dipoles.
- R. J. Cave and M. D. Newton, *Chem. Phys. Lett.* **249**, 15 (1996), [10.1016/0009-2614(95)01310-5](https://doi.org/10.1016/0009-2614(95)01310-5): GMH.
- [ORCA 7 manual](https://www.faccts.de/docs/orca/7.0/manual/), section 5.35 and the `AutoDeltaSCF` part of section 8.3.
