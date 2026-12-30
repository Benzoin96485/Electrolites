# Dipole energy and prescreen of distant pairs in DLPNO

Pairs of localized orbitals that fail both the overlap test (`T_CUT_DO_IJ`)
and the dipole test (`T_CUT_PRE`) are not correlated explicitly. Their MP2
energy is estimated from transition dipoles. Up to this fix every such pair
was counted twice. The count and high-spin corrections were ported from
`2913712`, `5b8b6d2` and the relevant fragment rule in `02ff5bb`.
The separate collinear prescreen correction below changes which pairs
reach this approximation. The [ORCA 7 control runs](DLPNO_DISTANT_AUDIT.md)
give numerical evidence for both changes.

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
in the direct and adjoint gradients, and in the fragment, LED and HFLD
tables. This convention follows [Pinski et al., JCP 143, 034108
(2015), Eq. 17](https://doi.org/10.1063/1.4926879) and
[Pinski and Neese, JCP 150, 164102 (2019), Eqs. 13–14](https://doi.org/10.1063/1.5086544).
The latter sums over $i>j$. For each channel, the stationary value of
$8Mt+4\Delta t^2$ at $t=-M/\Delta$ gives $-4M^2/\Delta$.
This correction leaves the ordered multiplicities of explicitly
correlated pairs intact.

## Collinear prescreen

Step 2 before Eq. 17 of the 2015 paper uses a maximally aligned pair
of transition dipoles. Write $g_{ia}=\varepsilon_a-f_{ii}$ and
$T=I-3\hat{\mathbf R}\hat{\mathbf R}^{T}$. The eigenvalues of $T$ are
$1,1,-2$, so $(d_i^T T d_j)^2\le4\|d_i\|^2\|d_j\|^2$. The signed
estimate used at `T_CUT_PRE` is

$$ B_{ij}=-\frac{16}{R^6}\sum_{ab}
\frac{\|d_{ia}\|^2\|d_{jb}\|^2}{g_{ia}+g_{jb}}.$$

The local virtual channels belong to the two separate, orthonormalized
and semicanonical PAO domains. For positive denominators,
$|E_{ij}|\le |B_{ij}|$ holds within this dipole model. Higher multipoles
and overlap can make exact MP2 pairs larger. The DOI test remains active.
A pair advances to crude MP2 if either DOI or $|B_{ij}|$ exceeds its cut.
The subsequent MP2 and strong-pair cuts are independent decisions.

Previously the numerator used $(d_{ia}\cdot d_{jb})^2$ in place of the
product of squared norms. For $d_i=\hat{x},d_j=\hat{y}$ and
$\hat R=(\hat{x}+\hat{y})/\sqrt2$ this was zero, even though
$(d_i^T T d_j)^2=9/4$. With $R=g_i=g_j=1$ the actual dipole term is
$-4.5$ and the signed bound is $-8$.

The host and padded CUDA contractions force an explicit pair for
coincident centers or a nonpositive or nonfinite channel denominator.
The optional spatial hash requires positive individual gaps and a positive
finite cutoff. The inequality $g_i+g_j\ge2\sqrt{g_i g_j}$ bounds
$|B_{ij}|$ by $8a_i a_j/R^6$ with $a_i=\sum_a\|d_{ia}\|^2/\sqrt{g_{ia}}$.
The hash radius remains valid. Candidate pairs use the same collinear
bound as the dense routines. Calculations and derivatives of the
retained dipole tail always use the actual orientation.

## High-spin open shells

The factor four holds only for two doubly occupied orbitals. A doubly and a
singly occupied orbital have two spin cases, two singly occupied orbitals of
parallel spin have one. With $n_i$ the occupation number (2 or 1),

$$E_{ij} = \frac{n_i n_j}{4}\,E_{ij}^{\rm closed}.$$

ROHF and UHF/QRO references now use this factor. Before, these pairs were too
large by two (closed-closed), four (closed-single) and eight (single-single).
The tree code scales the transition dipoles by $\sqrt{n_i/2}$. The pair
selection uses the unweighted bound for every spin class. These weights
count occupied spin cases in the common spatial model. They are independent
of the total multiplicity label and do not constitute a spin projection.
General unrestricted alpha and beta orbital spaces need a separate model.

Two approximations of the open-shell dipole model remain. The denominators use
the average Fock matrix, and beta excitations into the singly occupied
orbitals are absent.

## Checks of pair counting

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

## Historical ORCA 7.0.0 comparison

These data were recorded before the collinear bound correction.
The new [controlled comparison](DLPNO_DISTANT_AUDIT.md) isolates the
high-spin discrepancy with an additional remote atom. The following
table uses def2-SVP, NormalPNO, intermolecular pairs, in 1e-7 Eh. "Canonical" is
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
against -5.47 for canonical UHF-MP2). The open-shell DLPNO-CCSD and
canonical totals here include different spin channels. A ratio of
totals cannot establish a multiplicity error by itself.

## Size of the change

For the same pair list, the corrected distant term is less attractive.
The historical changes below isolate counting and spin weights. Updated
prescreening can also move a pair into the explicit calculation.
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

The size of the change depends on both the number and orientation of distant pairs. The
same term enters DLPNO-CCSD and DLPNO-CCSD(T), LED and HFLD. Molecules without
distant pairs on either branch are unaffected. Do not mix energies from before and after the
fix in one reaction or interaction energy.

Numbers in `benchmarks/data` that were recorded before the fix keep the old
dipole term.
