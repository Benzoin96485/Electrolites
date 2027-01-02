# Natural populations, natural bond orbitals and NLMOs (J02)

`electrolites/nbo.py` computes natural atomic orbitals (NAO), natural charges, Wiberg indices, natural
bond orbitals (NBO), natural localized molecular orbitals (NLMO), donor-acceptor energies and deletion
energies. This is an independent implementation based on the articles and public manuals listed below.
It runs without the NBO program. ORCA 7 interfaces to the external program.

## Definition

**Natural atomic orbitals.** With the AO overlap $S$ and density $D$, $P=SDS$. For each atom and angular
momentum, $P$ and $S$ are averaged over the $2l+1$ components.

1. $\bar P^{(Al)}C=\bar S^{(Al)}C\,w$ gives pre-NAOs with occupancies $w$. The most occupied shells form
   the natural minimal basis (core and valence of the free atom), the others are Rydberg orbitals.
2. The minimal basis is orthogonalized between atoms with occupancy weights, $T=W(WSW)^{-1/2}$, $W=\mathrm{diag}(w)$.
3. The Rydberg orbitals are Schmidt-orthogonalized to the minimal basis, made natural again on
   each atom, and orthogonalized with their new weights.
4. The atomic blocks of $P$ are diagonalized once more.

Rydberg orbitals with an occupancy below 1e-4 make $WSW$ ill conditioned. They are orthogonalized
to the others and then symmetrically among themselves. This is the limit of small equal weights.
The natural charge is $Z_A-\sum_{i\in A}P_{ii}$ with $P$ in the NAO basis. For open shells the NAOs come from the
total density and are used for both spins.

**Separate orthogonalization of core orbitals.** `nao_method='reed'` is the preceding
1985 construction. The optional `nao_method='core_first'` implements the full-rank
standard sequence in Szczepanik (2026), section 2.1, steps iv–ix and Fig. 1.
The cores are orthogonalized with their occupation weights. Two successive projections
$C\gets C-U(U^TSC)$ remove their span $U$ from the valence functions. Apply the same
weighted orthogonalization to the projected valence functions, using the initial
symmetry-averaged pre-NAO weights. Project the Rydberg functions off the complete
minimal basis twice before step 3. The final naturalization in step 4 mixes valence
and Rydberg functions on an atom at fixed $l$ and leaves the cores fixed.
There is no reduced-basis first cycle as in the paper's separate frozen-NMB proposal.
The $10^{-4}$ split for the Rydberg occupations follows the 1985 paper in both methods.

No numerical rank reduction is attempted in the new sequence. The independent
implementation rejects $\lambda_{\min}(S)<10^{-12}\lambda_{\max}(S)$ in the pure
representation and checks the final metric orthonormality to $10^{-7}$. It cannot
model the removal of near-dependent Rydberg families for large or very diffuse bases.

**Wiberg index.** $W_{AB}=\sum_{i\in A,j\in B}P_{ij}^2$ for closed shells and
$2\sum(P^{\alpha2}_{ij}+P^{\beta2}_{ij})$ for spin densities.

**Natural bond orbitals.** The search works in the NAO basis, for each spin if there are two.

1. Core NAOs are core orbitals (CR). Eigenvectors of the atomic blocks with an occupancy above the
   threshold (1.90, or 0.95 per spin) are lone pairs (LP). By default the density is
   depleted by the occupancy times the orbital projector.
2. Eigenvectors of the two-atom blocks above the threshold are bonds (BD), in order of occupancy. A bond is
   accepted if its occupancy is still there after subtraction of the earlier bonds, each atom has a weight of at
   least 1 %, and each hybrid has at least 20 % outside the hybrids already found on its atom.
   Orbitals with equal occupancies (all bonds of a diatomic molecule, the lone pairs of an ion) are not defined by them.
   They are made eigenvectors of the mean NAO angular momentum, which separates $\sigma$ from $\pi$.
3. Missing pairs are filled with the most occupied remaining one-center orbitals.
4. The hybrids of each atom are orthogonalized symmetrically. The density in the space of the hybrids of a
   bond gives the bond and its antibond (BD*). The rest of each atom gives empty valence (LV) and Rydberg (RY)
   orbitals. Those with an occupancy below 1e-8 are chosen by energy if a Fock matrix is available.

An alternative `project_1c=True` removes every accepted core and lone pair $h$ by
$D\gets (I-hh^T)D(I-hh^T)$. It also removes the couplings to the accepted orbital. The
one-center projection follows the projective depletion described by Glendening et al. (2013).
Both searches start with identical NAOs. No change to natural charges follows from this switch.

The occupancy and projection defaults follow NBO 7 manual B.2 (B-16). The search strategy here
is independent. A low-occupancy result lowers the threshold to the next rejected occupancy,
down to 1.50. Trials then allow three-center bonds (3C) and alternative initial bonds.
The structure with the smallest non-Lewis occupancy is kept. Numerical choices include 1% atom
share, $10^{-6}$ occupancy ties and angular tie-breaking, and $10^{-8}$ for the empty-orbital
energy ordering. Candidate atom pairs have spin-scaled squared density link above 0.02.
Two links above 0.1 to a shared atom generate a triple. A link above 0.3 may seed another
trial. `structure` bypasses this screening. It specifies **all** desired pairs and bonds,
excluding cores. No version-specific search path is assumed.

**Donor-acceptor energy.** $E^{(2)}_{ij}=q\,F_{ij}^2/(\varepsilon_j-\varepsilon_i)$, with $q=2$ for closed shells
and 1 for one spin. Energies are positive when stabilizing.

**NLMO.** The default `polar` method gives the unitary matrix closest to the identity
that removes all elements $P_{ij}$ between Lewis and
non-Lewis orbitals: $T_L=U_LU_{LL}^T(U_{LL}U_{LL}^T)^{-1/2}$, with $U_L$ the most occupied eigenvectors
of $P$ in the NBO basis. The parent weights differ by up to 2e-4 percentage points in the
methylamine example below.

`jacobi` uses the sequence of largest Lewis/non-Lewis couplings from Reed and Weinhold (1985),
p. 1737, steps 1–4, 6–7. Pivots within 0.1% in magnitude with diagonal occupations within 0.5%
are processed together. We stop below $2\times10^{-12}$ for subsequent magnetic response work.
For simultaneous pivots the published step 5 averages products of rotations and reorthogonalizes.
Here a signed matrix $G$ contains the tied couplings only. For each singular pair of $G$ the
angle is $\frac12\operatorname{atan2}(2s,\alpha-\beta)$ for singular value $s$ and mean
participating occupations $\alpha,\beta$. This diagonalizes the local model with blocks
$\alpha I,G,G^T,\beta I$. It is a single Jacobi rotation for one pair and respects simultaneous
row/column permutations and sign changes in a tied group. Errors are raised on nonconvergence
or failure to recover the high-occupancy subspace. Correlated densities retain off-diagonal
terms inside each of the two subspaces.

**Deletions.** Elements of the NBO Fock matrix are set to zero, or orbitals are removed. The
matrix is diagonalized once, and the energy functional is evaluated once with the new density.
Single-pass removal of a high-occupancy Lewis orbital would invalidate the approximation
(NBO 7 manual B.5.2). The implementation rejects it, overlapping fragment definitions and
reuse after changing the SCF density or Fock matrix.

## Usage

```python
from electrolites import nbo

p = nbo.npa(mf)                    # charges, population, spin, wiberg, configuration(atom)
p7 = nbo.npa(mf, nao_method='core_first')
r = nbo.nbo(mf)                    # print(r.report())
o = r[0]                           # closed shell; r[0], r[1] = alpha, beta
o.kind, o.atoms, o.occupancy, o.energy, o.polarization(i), o.character(i)
o.second_order(threshold=0.5)      # inter_unit=True: only between molecules
o.nlmo()                           # coeff, occupancy, parent
o.nlmo(method='jacobi')            # alternative sequence of pair rotations
nbo.nbo(mf, project_1c=True)       # projective removal of core and lone pairs
nbo.nbo(mf, nao_method='core_first', project_1c=True)

nbo.nbo(mf, structure={'lone': {1: 2}, 'bond': {(0, 1): 2, (0, 2): 1, (0, 3): 1}})
nbo.delete(mf, r, elements=[(2, 10)])            # one coupling
nbo.delete(mf, r, lewis=True)                    # ideal Lewis structure
nbo.delete(mf, r, fragments=[[0, 2, 3], [1, 4]]) # all couplings between fragments

nbo.nbo(mf, ccsd.make_rdm1(ao_repr=True))        # other density
nbo.write_47('job.47', mf)                       # archive for the NBO program
archive = nbo.read_47('job.47', mf.mol)           # external or local archive
print(archive.npa().charges)
```

Atoms and orbitals count from 0. Core orbitals are implied in `structure`.

## Supported range

* Real AO density matrices, including RHF, UHF, ROHF, RKS and UKS objects from PySCF
  or GPU4PySCF. Open shells require alpha and beta densities. The algebra runs on the CPU.
* Spherical and Cartesian functions. Cartesian shells are split into pure functions.
* Neutral shell counts through element 118, effective cores and ghost atoms. The valence is
  $ns\,np$ for the p block, $(n-1)d\,ns$ for the d block and
  $(n-2)f\,(n-1)d\,ns$ for the f block. `valence={'Li': '1s1p'}` changes it. Natural charges of
  metals depend on this choice.
* Energies of the orbitals are given for the SCF density. For another density pass `fock`.
* Deletions need a converged SCF object and its Fock matrix. KS examples evaluate the same
  approximate functional on the modified density and have no variational interpretation.
* [FILE47 import and export](M3_NBO_ARCHIVE.md) follow section B.7 of the public NBO 7 manual.

See [natural chemical shielding](M3_NCS.md) for GIAO decompositions. Natural resonance theory,
steric and dipole analysis, bonds over more than three atoms, hybrid directions, complex densities
and periodic systems remain outside this implementation.

## Validation

Run `python -m pytest -q tests/test_nbo.py` and `python benchmarks/nbo.py`.

| Check | Agreement |
| --- | --- |
| Charges against JANPA 2.02 (separate program), water, formamide, SO2, LiF, NH4+, TiF4 | up to 4.2e-8 in the original SCF setup, 1.6e-7 reconverged |
| CH3NH2, RHF/3-21G, printed NBO 3.0 output: charges, core, bond and antibond occupancies | 5e-6 (all digits) |
| Same: NBO energies; Wiberg indices | 1e-5 Eh; 5e-5 (all digits) |
| Same: NLMO parent weights | 2e-4 % |
| Same: $E^{(2)}$ of bonds; of the lone pair | all digits; 0.03 kcal/mol (8.16 and 8.13) |
| Same: energy without non-Lewis orbitals; without couplings CH3 - NH2 | 1.4e-8; 6e-9 Eh |
| Benzene, RHF/STO-3G: non-Lewis occupancy at both thresholds (3.12524, 1.12524) | 1e-5 |
| CH3 radical, UHF/6-31G*: non-Lewis occupancy (alpha); bond polarization | 1e-5; 2e-4 |
| Rotation, translation and atom order, f functions, Cartesian d and f: occupancies; all $E^{(2)}$ | 1e-11; 4e-9 kcal/mol |
| Orthonormality; electron count; idempotency sum rule of the Wiberg indices | 1e-9 |
| NLMO density equals the SCF density | 1e-9 |
| H2, minimal basis, FCI: BD and BD* occupancies | 1e-8 |
| Lewis deletion equals the energy of the Lewis determinant (PBE0) | 1e-9 Eh |
| GPU4PySCF against PySCF input, water RHF and cation UHF, SCF gradient 1e-8: charges; NBO energies | 3e-9; 8e-8 Eh |
| `.47` file: first matrix elements of the printed sample; $C^TFC$ | 2e-6; 1e-7 |

The beta non-Lewis occupancy of CH3 is 0.00021 here and 0.00019 in the NBO 3.0 print. The cause of this and of the
0.03 kcal/mol for the lone pair was not found. Diborane gives four BD and two 3C bonds as printed, but
the geometry of the print is unknown, so the numbers were not compared.

### NBO 7 output in the ORCA manual

ORCA 7.0.0 skips the analysis without the external program. Its manual prints NBO 7 results.
The first comparison uses the default 1985 construction.

| Quantity | Here | NBO 7 |
| --- | --- | --- |
| CH2O, RHF/def2-SVP: charges of C, O, H | 0.3744, -0.5900, 0.1078 | 0.3727, -0.5913, 0.1093 |
| Core occupancies of C, O | 1.99966, 1.99976 | 1.99997, 1.99998 |
| Bond and lone-pair occupancies | | within 3.3e-4 |
| $E^{(2)}$ n(O) to CH* | 26.15 kcal/mol | 26.11 |
| CH3NH2, RHF/3-21G: charges of C, N | -0.4408, -0.8971 | -0.4459, -0.8985 |
| Energy change without non-Lewis orbitals | 0.06136 Eh | 0.04951 |
| Energy change without n(N) to CH* | 0.01125 Eh | 0.01106 |

The following controls change the orthogonalization sequence on the same SCF density
(`conv_tol=1e-12`, `conv_tol_grad=1e-8`). Values are maximum absolute differences
from the NBO 7 sample in each row. The search subtracts occupancies in both columns.

| Observable | `reed` | `core_first` |
| --- | ---: | ---: |
| CH3NH2 charges (e) | 5.1e-3 | 5.2e-4 |
| CH3NH2 core populations (e) | 7.8e-4 | 4.0e-6 |
| CH3NH2 energy without non-Lewis orbitals (Eh) | 1.2e-2 | 1.9e-6 |
| CH3NH2 energy without n(N) to CH* (Eh) | 1.9e-4 | 2.9e-5 |
| CH2O charges (e) | 1.8e-3 | 1.6e-4 |
| CH2O core populations (e) | 3.1e-4 | 3.6e-6 |
| CH2O listed bond and lone-pair populations (e) | 3.3e-4 | 9.8e-6 |
| CH2O total non-Lewis population (e) | 6.6e-4 | 5.8e-6 |
| CH2O n(O) to CH* $E^{(2)}$ (kcal/mol) | 0.037 | 0.0053 |

For methylamine, `core_first` yields C/N populations 1.999784 and 1.999829, or 1.99978
and 1.99983 to the precision of the NBO 7 table. In the same calculation the C/N
charges are −0.445819 and −0.898974. The reference gives −0.44588 and −0.89847.
Holding the cores fixed is material to this test. Allowing them to mix again in the
last step gives 1.999868 and 1.999890 and increases the absolute error of the energy
without non-Lewis orbitals to 0.00210 Eh. Turning on `project_1c` with the cores
fixed gives errors of 2.5e-5 and 1.4e-5 Eh for the two deletions. The charges do
not change. Thus the orthogonalization, one-center depletion and NLMO rotations
are kept as independent controls.

The discrepancies in charges and core populations occur before constructing the Lewis
structure. These comparisons cannot establish a particular undocumented core treatment.
Weinhold (2026) independently reports version-dependent NPA differences for the Gaussian
3.1 module and external NBO 7. The legacy sample here is from the **3.0 manual**.
Keep implementation, version, basis and chosen valence convention fixed in comparisons.

## Limits

* The Lewis structure is a choice. Equivalent structures (benzene, CO2, carboxylates) have the same non-Lewis
  occupancy, and the first in atom order is returned. For CO2 this is a triple and a single bond. Use `structure` for another one.
* $E^{(2)}$ and occupancies of a delocalized system describe the chosen structure. The perturbation
  formula is not reliable for small gaps. Pairs with a gap below 1e-3 Eh are returned as `nan`.
* The [FILE47 comparison](M3_NBO_ARCHIVE.md) covers two independent emitters and a beta Fock indexing
  error in Molden2AIM. The commercial NBO executable has not been tested.
* NBO energies are first order in the SCF error. With `conv_tol=1e-11` and the default gradient threshold, the
  cation above differs by 1.2e-6 Eh between CPU and GPU.
* Densities from CASSCF and transition-metal complexes were not compared with another NBO code. Only the
  charges of TiF4 were.

## Sources

* [Reed, Weinstock and Weinhold, J. Chem. Phys. **83**, 735 (1985)](https://doi.org/10.1063/1.449486),
  Eqs. 6–8 and appendix A11–A18. The Rydberg projection uses an orthonormal basis for the minimal span.
* [Reed and Weinhold, J. Chem. Phys. **83**, 1736 (1985)](https://doi.org/10.1063/1.449360),
  p. 1737 for the iterative block rotation.
* [Szczepanik, J. Comput. Chem. **47**, e70491 (2026)](https://pmc.ncbi.nlm.nih.gov/articles/PMC13552148/),
  section 2.1, Fig. 1, [DOI 10.1002/jcc.70491](https://doi.org/10.1002/jcc.70491).
  The full standard sequence is the source for `core_first`. The roadmap's external
  reading collection stores the open article as `papers/orca/jcc.70491.PMC13552148.html`.
* [Reed, Curtiss and Weinhold, Chem. Rev. **88**, 899 (1988)](https://doi.org/10.1021/cr00088a005),
  pp. 904–905, and the [authors' tutorial](https://nbo7.chem.wisc.edu/webnbo_css.htm),
  Eqs. 17–19 for the localized bond construction.
* [Glendening, Landis and Weinhold, J. Comput. Chem. **34**, 1429 (2013)](https://doi.org/10.1002/jcc.23266)
  on projective removal and [Weinhold, J. Comput. Chem. **47**, e70374 (2026)](https://doi.org/10.1002/jcc.70374)
  on version comparisons.
* [NBO 3.0 manual](https://www.ccl.net/cca/software/SOURCES/FORTRAN/nbo/nbo.man.shtml),
  [NBO 7.0 manual](https://nbo7.chem.wisc.edu/nboman.pdf), A.3, B.2–B.7 for printed results,
  projection defaults, Wiberg indices, deletion restrictions and archive format. ORCA 7.0
  manual sections 5.1.5 and 5.2 for sample comparisons.
* Stored external JANPA 2.02 results are identified in `benchmarks/data/nbo_reference.json`.
  The [JANPA article](https://doi.org/10.1016/j.comptc.2014.10.002) identifies the comparison
  program. The NAO procedure here is specified by the 1985 paper.
