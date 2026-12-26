# Dipole energy of distant pairs in DLPNO

Pairs of localized orbitals that fail both the overlap test (`T_CUT_DO_IJ`)
and the dipole test (`T_CUT_PRE`) are not correlated explicitly. Their MP2
energy is estimated from transition dipoles. Up to this fix every such pair
was counted twice.

## Closed shells

At long range exchange vanishes, and an unordered pair $i<j$ has four spin
cases, each with the energy $-\sum_{ab} V_{ab}^2/\Delta_{ab}$. Hence

$$E_{ij} = -\frac{4}{R_{ij}^6}\sum_{ab}
\frac{[\mathbf d_{ia}\cdot\mathbf d_{jb}
-3(\hat{\mathbf R}\cdot\mathbf d_{ia})(\hat{\mathbf R}\cdot\mathbf d_{jb})]^2}
{\varepsilon_a+\varepsilon_b-f_{ii}-f_{jj}}, \qquad
E_{\rm dipole} = \sum_{i<j} E_{ij}.$$

`dip_e[i, j]` already held this complete pair energy, in both triangles, and
the whole matrix was summed. The tree code used a factor of two to reproduce
that sum. The same doubling was in the fragment ledger.

Now each unordered pair enters once in the energy (dense and hierarchical),
in both gradient codes and in the fragment, LED and HFLD tables. The
thresholds and the selection of distant pairs did not change.

## High-spin open shells

The factor four holds only for two doubly occupied orbitals. A doubly and a
singly occupied orbital have two spin cases, two singly occupied orbitals of
parallel spin have one. With $n_i$ the occupation number (2 or 1),

$$E_{ij} = \frac{n_i n_j}{4}\,E_{ij}^{\rm closed}.$$

ROHF and UHF/QRO references now use this factor. Before, these pairs were too
large by two (closed-closed), four (closed-single) and eight (single-single).
The tree code scales the transition dipoles by $\sqrt{n_i/2}$. The pair
selection still uses the unweighted bound, so domains and pair lists did not
change.

Two approximations of the open-shell dipole model remain: the denominators use
the average Fock matrix, and beta excitations into the singly occupied
orbitals are absent.

## Checks

`tests/test_dlpno_distant_pairs.py` compares with exact RI-MP2 pair energies,
not with another dipole formula. For two different molecules the canonical
orbitals stay on one molecule, so intermolecular pair energies are defined
without localization.

| $R$ (Å) | canonical pairs, H2O...NH3/6-31G (Eh) | dipole / canonical |
|---|---|---|
| 8 | -8.302e-7 | 1.093 |
| 10 | -2.221e-7 | 1.073 |
| 14 | -3.025e-8 | 1.049 |
| 20 | -3.632e-9 | 1.031 |
| 30 | -3.256e-10 | 1.011 |

These runs use the canonical orbitals and complete dipole domains. The
deviation falls as $1/R$, as expected for the missing dipole-quadrupole term.
The old sum converged to two.

For open shells the three pair types were compared separately with an explicit
sum over spin cases, using complete integrals. At 20 Å dipole / exact is 1.09
and 1.01 (closed-closed), 0.999 (closed-single, H atoms of CH3 in the plane
normal to the axis) and 1.047 (single-single, parallel p orbitals). When
symmetry removes the dipole coupling of a pair type, its exact energy falls as
$R^{-8}$ and gives no information about the factor.

Gradients agree with central differences for a rigid displacement of one
molecule with distant pairs active, within the test bound of 1e-8 Eh/bohr after
extrapolation. This holds for RHF and for a triplet ROHF, with the dense and
the tree sum. The dipole part is about 3e-7 Eh/bohr.

## ORCA 7.0.0

def2-SVP, NormalPNO, intermolecular pairs, in 1e-7 Eh. "Canonical" is
semicanonical MP2 on the same type of reference.

| system | method | canonical | ORCA | before | now |
|---|---|---|---|---|---|
| H2O...NH3, 8 Å | RHF | -19.02 | -17.28 | -36.87 | -18.44 |
| H2O...NH3, 10 Å | RHF | -5.02 | -4.57 | -9.61 | -4.81 |
| H2O...NH3, 14 Å | RHF | -0.673 | -0.613 | -1.272 | -0.636 |
| H2O...CH3, 10 Å | ROHF | -5.59 | -12.83 | -12.97 | -4.90 |
| H2O...CH3, 14 Å | ROHF | -0.747 | -1.713 | -1.726 | -0.654 |
| NH2...CH3 triplet, 10 Å | ROHF | -6.86 | -12.96 | -17.24 | -5.79 |
| NH2...CH3 triplet, 14 Å | ROHF | -0.909 | -1.712 | -2.269 | -0.764 |

For RHF, DLPNO-MP2 and DLPNO-CCSD of ORCA print the same value and count each
pair once. ORCA's UHF-DLPNO-MP2 also counts once (H2O...CH3 at 10 Å: -5.26
against -5.47 for canonical UHF-MP2). ORCA's high-spin DLPNO-CCSD prints about
twice the canonical value. It lists closed-closed pairs in both orders, which
suggests the same double count, but the program was not examined.

## Size of the change

The distant pairs are now less attractive, so total energies rise.
DLPNO-MP2/def2-SVP, artificial regular geometries, change of the total energy
in mEh (and of the interaction energy in kcal/mol, without counterpoise
correction, for the dimers).

| system | atoms | NormalPNO | TightPNO |
|---|---|---|---|
| water dimer, water octamer (compact) | 6, 24 | 0 | 0 |
| (H2O)27, 3.1 Å lattice | 81 | 0.082 | 0.017 |
| (H2O)64, 3.1 Å lattice | 192 | 0.618 | 0.258 |
| C20H42 | 62 | 0.009 | 0.004 |
| C40H82 | 122 | 0.027 | 0.014 |
| two C10H22 chains, 4.6 Å apart | 64 | 0.060 (0.037) | 0.002 (0.001) |
| two C20H42 chains, 4.6 Å apart | 124 | 0.223 (0.129) | 0.025 (0.010) |
| (H2O)27...(H2O)27 | 162 | 0.370 (0.129) | not run |
| C20H41 radical (ROHF) | 61 | 0.009 | 0.004 |

The change of the total energy grows with the number of distant pairs. The
same term enters DLPNO-CCSD and DLPNO-CCSD(T), LED and HFLD. Molecules without
distant pairs are unaffected. Do not mix energies from before and after the
fix in one reaction or interaction energy.

Numbers in `benchmarks/data` that were recorded before the fix keep the old
dipole term.
