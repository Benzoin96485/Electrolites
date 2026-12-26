# Natural populations, natural bond orbitals and NLMOs (J02)

`electrolites/nbo.py` computes natural atomic orbitals (NAO), natural charges, Wiberg indices, natural
bond orbitals (NBO), natural localized molecular orbitals (NLMO), donor-acceptor energies and deletion
energies. It is an own implementation of the published definitions. It does not contain, call or
need the NBO program. ORCA 7 has only an interface to that program.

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
The natural charge is $Z_A-\sum_{i\in A}P_{ii}$. For open shells the NAOs come from the
total density and are used for both spins.

**Wiberg index.** $W_{AB}=\sum_{i\in A,j\in B}P_{ij}^2$ for closed shells and
$2\sum(P^{\alpha2}_{ij}+P^{\beta2}_{ij})$ for spin densities.

**Natural bond orbitals.** The search works in the NAO basis, for each spin if there are two.

1. Core NAOs are core orbitals (CR). Eigenvectors of the atomic blocks with an occupancy above the
   threshold (1.90, or 0.95 per spin) are lone pairs (LP). Their density is subtracted.
2. Eigenvectors of the two-atom blocks above the threshold are bonds (BD), in order of occupancy. A bond is
   accepted if its occupancy is still there after subtraction of the earlier bonds, each atom has a weight of at
   least 1 %, and each hybrid has at least 20 % outside the hybrids already found on its atom.
   Orbitals with equal occupancies (all bonds of a diatomic molecule, the lone pairs of an ion) are not defined by them.
   They are made eigenvectors of the mean NAO angular momentum, which separates $\sigma$ from $\pi$.
3. Missing pairs are filled with the most occupied remaining one-center orbitals.
4. The hybrids of each atom are orthogonalized symmetrically. The density in the space of the hybrids of a
   bond gives the bond and its antibond (BD*). The rest of each atom gives empty valence (LV) and Rydberg (RY)
   orbitals. Those with an occupancy below 1e-8 are chosen by energy if a Fock matrix is available.

If a Lewis orbital stays below the threshold, the threshold is lowered to the next occupancy found, down to 1.50.
Then three-center bonds (3C) are allowed, and at last each strong bond is tried as the first
one. The structure with the smallest non-Lewis occupancy is kept.

**Donor-acceptor energy.** $E^{(2)}_{ij}=q\,F_{ij}^2/(\varepsilon_j-\varepsilon_i)$, with $q=2$ for closed shells
and 1 for one spin. Energies are positive when stabilizing.

**NLMO.** $T$ is the unitary matrix closest to 1 that removes all elements $P_{ij}$ between Lewis and
non-Lewis orbitals: $T_L=U_LU_{LL}^T(U_{LL}U_{LL}^T)^{-1/2}$, with $U_L$ the most occupied eigenvectors
of $P$. The original article uses a sequence of $2\times2$ rotations. The matrix above does not depend on
an order. The parent weights differ by up to 2e-4 % in the example below.

**Deletions.** Elements of the NBO Fock matrix are set to zero, or orbitals are removed. The
matrix is diagonalized once, and the energy functional is evaluated once with the new density.

## Usage

```python
from electrolites import nbo

p = nbo.npa(mf)                    # charges, population, spin, wiberg, configuration(atom)
r = nbo.nbo(mf)                    # print(r.report())
o = r[0]                           # closed shell; r[0], r[1] = alpha, beta
o.kind, o.atoms, o.occupancy, o.energy, o.polarization(i), o.character(i)
o.second_order(threshold=0.5)      # inter_unit=True: only between molecules
o.nlmo()                           # coeff, occupancy, parent

nbo.nbo(mf, structure={'lone': {1: 2}, 'bond': {(0, 1): 2, (0, 2): 1, (0, 3): 1}})
nbo.delete(mf, r, elements=[(2, 10)])            # one coupling
nbo.delete(mf, r, lewis=True)                    # ideal Lewis structure
nbo.delete(mf, r, fragments=[[0, 2, 3], [1, 4]]) # all couplings between fragments

nbo.nbo(mf, ccsd.make_rdm1(ao_repr=True))        # other density
nbo.write_47('job.47', mf)                       # archive for the NBO program
```

Atoms and orbitals count from 0. Core orbitals are implied in `structure`.

## Supported range

* Real densities of RHF, UHF, ROHF, RKS, UKS and ROKS objects from PySCF or GPU4PySCF, and any
  one-particle density in the AO basis. An open shell needs alpha and beta densities. The algebra runs on the
  CPU. C20H42 with 490 functions takes about 1.5 s.
* Spherical and Cartesian functions. Cartesian shells are split into pure functions.
* All elements, ECPs and ghost atoms. The valence is $ns\,np$ for the p block, $(n-1)d\,ns$ for the d block and
  $(n-2)f\,(n-1)d\,ns$ for the f block. `valence={'Li': '1s1p'}` changes it. Natural charges of
  metals depend on this choice.
* Energies of the orbitals are given for the SCF density. For another density pass `fock`.
* Deletions for all these SCF types. A density functional is not made for such densities.
* The `.47` file follows section B.7 of the public NBO 7 manual.

[Natural chemical shielding](M3_NCS.md) is a separate module.

Not implemented: natural resonance theory, steric and dipole analysis, bonds over
more than three atoms, hybrid directions, complex or periodic densities.

## Validation

`tests/test_nbo.py` (32 CPU tests, 20 s on 4 threads, and 2 GPU tests) and `python benchmarks/nbo.py`:

| Check | Agreement |
| --- | --- |
| Charges against JANPA 2.02 (separate open program): water, formamide, SO2, LiF, NH4+, TiF4 | 1e-9 |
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

| Quantity | Here | NBO 7 |
| --- | --- | --- |
| CH2O, RHF/def2-SVP: charges of C, O, H | 0.3744, -0.5900, 0.1078 | 0.3727, -0.5913, 0.1093 |
| Core occupancies of C, O | 1.99966, 1.99976 | 1.99997, 1.99998 |
| Bond and lone-pair occupancies | | within 3.3e-4 |
| $E^{(2)}$ n(O) to CH* | 26.15 kcal/mol | 26.11 |
| CH3NH2, RHF/3-21G: charges of C, N | -0.4408, -0.8971 | -0.4459, -0.8985 |
| Energy change without non-Lewis orbitals | 0.06136 Eh | 0.04951 |
| Energy change without n(N) to CH* | 0.01125 Eh | 0.01106 |

The SCF energy is the same. NBO 3.0 and JANPA agree with this module for the same molecules, so newer versions
of the NBO program appear to use a changed NAO procedure. The printed core occupancies (almost exactly 2) suggest
that the cores are treated differently. The public manual does not describe the change. It was not guessed, and the 1985 definition
is kept. The [shielding of the core orbitals](M3_NCS.md) shows the same change between NBO 4.0 and NBO 7.
Compare natural charges only between results of the same procedure.

## Limits

* The Lewis structure is a choice. Equivalent structures (benzene, CO2, carboxylates) have the same non-Lewis
  occupancy, and the first in atom order is returned. For CO2 this is a triple and a single bond. Use `structure` for another one.
* $E^{(2)}$ and occupancies of a delocalized system describe the chosen structure. The perturbation
  formula is not reliable for small gaps. Pairs with a gap below 1e-3 Eh are returned as `nan`.
* The `.47` file was compared with the printed sample, but not read by the NBO program. The manual gives no
  example of contraction coefficients for $l\ge2$.
* NBO energies are first order in the SCF error. With `conv_tol=1e-11` and the default gradient threshold, the
  cation above differs by 1.2e-6 Eh between CPU and GPU.
* Densities from CASSCF and transition-metal complexes were not compared with another NBO code. Only the
  charges of TiF4 were.

## Sources

* J. P. Foster, F. Weinhold, J. Am. Chem. Soc. 102, 7211 (1980), doi:10.1021/ja00544a007
* A. E. Reed, R. B. Weinstock, F. Weinhold, J. Chem. Phys. 83, 735 (1985), doi:10.1063/1.449486
* A. E. Reed, F. Weinhold, J. Chem. Phys. 83, 1736 (1985), doi:10.1063/1.449360
* A. E. Reed, L. A. Curtiss, F. Weinhold, Chem. Rev. 88, 899 (1988), doi:10.1021/cr00088a005
* K. B. Wiberg, Tetrahedron 24, 1083 (1968), doi:10.1016/0040-4020(68)88057-3
* T. Y. Nikolaienko, L. A. Bulavin, D. M. Hovorun, Comput. Theor. Chem. 1050, 15 (2014), doi:10.1016/j.comptc.2014.10.002 (JANPA)
* NBO 3.0 and NBO 7.0 program manuals (sample output, file format), ORCA 7.0 manual, sections 5.1.5 and 5.2

The articles themselves were not at hand. The formulas are the textbook ones, and the printed output confirms them.
