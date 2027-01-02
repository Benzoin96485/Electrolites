# EDA-NOCV / ETS energy decomposition (J03)

`electrolites/eda_nocv.py` splits the interaction energy of two or more fragments
into electrostatic, Pauli, orbital and dispersion terms (Ziegler-Rauk extended
transition state method, ETS). The orbital term is resolved into natural orbitals
for chemical valence (NOCV). [Double hybrids](M3_EDA_DH.md) add the scaled
RI-MP2 interaction term and its relaxed or unrelaxed deformation density.

## Definition

Each fragment $X$ has a converged determinant with spin densities $P_X^\sigma$ and energy
$E_X$, at the geometry it has in the complex. The complete system has energy $E_{AB}$.

$$\Delta E_\mathrm{int} = E_{AB} - \sum_X E_X
 = \Delta E_\mathrm{elstat} + \Delta E_\mathrm{Pauli} + \Delta E_\mathrm{orb} + \Delta E_\mathrm{disp}$$

**Electrostatic.** Classical interaction of the frozen charge distributions,

$$\Delta E_\mathrm{elstat} = \sum_{X<Y}\Big[ \sum_{A\in X,B\in Y}\frac{Z_AZ_B}{R_{AB}}
 + \mathrm{Tr}\,P_X V_Y + \mathrm{Tr}\,P_Y V_X + \iint \frac{\rho_X(1)\rho_Y(2)}{r_{12}} \Big]$$

$V_X$ contains the effective core potential of $X$, if there is one.

**Pauli.** With $P=\sum_X P_X$ and $P_0$ the density of the determinant built from all occupied
fragment orbitals after Loewdin orthogonalization (per spin),

$$\Delta E_\mathrm{Pauli} = \Delta\tilde E_\mathrm{Pauli} + \Delta E^0_{XC},\qquad
\Delta\tilde E_\mathrm{Pauli} = E[P_0] - E[P],\qquad
\Delta E^0_{XC} = E_{XC}[P] - \sum_X E_{XC}[P_X]$$

$E_{XC}$ includes exact exchange for HF and hybrids. For VV10 functionals it includes the nonlocal
correlation.

**Orbital.** $\Delta E_\mathrm{orb} = E_{AB}-E[P_0]$, without the dispersion correction.
With $\Delta P = P_{AB} - P_0$,

$$\Delta E_\mathrm{orb} = \sum_\sigma \mathrm{Tr}\,\Delta P^\sigma F^\sigma_{TS},\qquad
F_{TS} = \int_0^1 F[P_0+\lambda\Delta P]\,d\lambda \approx \sum_q w_q F[P_0+\lambda_q\Delta P]$$

The NOCVs diagonalize $\Delta P^\sigma$, $\Delta P^\sigma S\psi_{\pm k} = \pm v_k\psi_{\pm k}$. $P_0^\sigma$ and
$P_{AB}^\sigma$ are projectors of equal rank, so the eigenvalues come in pairs with $0\le v_k\le 1$.
They are the sines of the principal angles between the two occupied spaces. The code builds the pairs
from the corresponding orbitals of these spaces, so that both members of a degenerate pair belong to
the same plane. Each pair gives

$$\Delta\rho_k = v_k(\psi_k^2-\psi_{-k}^2),\qquad
\Delta E_k = v_k\,(F_{TS,kk}-F_{TS,-k-k})$$

and the kinetic and potential parts of $\Delta E_k$.

**Dispersion.** Difference of the D3 or D4 corrections of the complex and the fragments. `res['adld']`
resolves it by atoms and atom pairs ([ADLD](M3_ADLD.md)). Set `adld=False` to omit this table.

**Quadrature.** Default: Simpson, $(F[P_0]+4F[P_{1/2}]+F[P_{AB}])/6$. Other choices are
`'midpoint'`, `'boole'` or a number of Gauss-Legendre points. `orbital` is always the exact energy
difference. `quadrature_residual` is `orbital` minus the sum over the pairs. It is not distributed
over the pairs. For HF the energy is quadratic in the density and every rule is exact.

**Counterpoise.** With `counterpoise=True` (default) the fragments use the basis functions and the
grid of the complete system. `bsse` $=\sum_X(E_X^{X}-E_X^{AB})\ge 0$, and
`interaction_uncorrected` $=E_{AB}-\sum_X E_X^{X}$. With `counterpoise=False` the fragments use
their own basis, grid and auxiliary basis. The frozen fragment densities are then evaluated a second time in
the complete system, and the small change of $\sum_X E_X$ is reported as `numerical`. It is part
of the sum. It is below 1e-8 Eh with counterpoise.

**Preparation.** `preparation` $=\sum_X(E_X^X[\text{complex geometry}]-E_X^X[\text{relaxed}])$ in the
fragment's own basis, and `total = preparation + interaction`. [Fragment relaxation](M3_EDA_PREPARATION.md)
accepts energies, coordinates or a request to optimize the isolated fragments.

## Usage

```python
from pyscf import gto, dft
from electrolites import eda_nocv

mf = dft.RKS(gto.M(atom=ethane, basis='def2-svp'), xc='pbe0').run(conv_tol=1e-10)
res = eda_nocv.eda(mf, [[0, 1, 2, 3], [4, 5, 6, 7]], spins=[1, -1])
print(eda_nocv.table(res))
res['nocv']['alpha']['eigenvalues'], res['nocv']['alpha']['energies']
eda_nocv.write_cube(res, 'pair0.cube', pair=0, channel='alpha')
eda_nocv.write_cube(res, 'pauli.cube', kind='pauli')
```

* `charges` and `spins` have one entry per fragment. `spins` are signed $N_\alpha-N_\beta$: `[1, -1]` is two
  doublets with opposite spin. The sums must match the complex.
* If every fragment is closed shell there is one channel, `'total'`, with doubled eigenvalues. Otherwise the channels are
  `'alpha'` and `'beta'`.
* `relaxed=[e_or_coords, ...]` adds the preparation energy (Eh, or coordinates in Bohr).
  `relaxed='optimize'` requests own-basis BFGS relaxation. `fragment_dm0` accepts SCF guesses.
  `res['fragments'][i]['mf_own']` is the fragment mean field, for example for an optimizer.
* `fragment_mf=[mf_a, None]` selects the state of a fragment: a converged UHF/UKS in its own basis,
  for example from `delta_scf.excite`. It is kept by maximum overlap (IMOM). Use this for
  fragments with a degenerate ground state. An eigenvalue $v=1$ usually means that a
  partly filled shell has the wrong orientation. In BH from B and H, the boron p electron
  perpendicular to the bond gives $v=1$, and the one along the bond does not.

## Supported range

RHF/RKS and UHF/UKS complexes; HF, LDA, GGA, meta-GGA, global and range-separated hybrids, VV10,
D3 and D4 as in PySCF; two or more fragments, charged, closed shell, high spin or spin flipped;
exact or density-fitted integrals; ECPs; PySCF and GPU4PySCF mean fields. The evaluation costs one
Fock build per fragment plus four with Simpson's rule, always in unrestricted form.

Not supported, with an error: ROHF/ROKS/GHF, fractional occupations, periodic systems, point-group symmetry objects,
solvent models other than PCM, X2C, external fields.
See [the PCM energy partition](M3_SOLVENT_CORR.md).

## Validation

`tests/test_eda_nocv.py` (19 tests, 34 s on 4 threads):

| Check | Agreement |
| --- | --- |
| Interaction energy against PySCF with ghost atoms; own-basis fragments | 1e-8 Eh |
| Sum of the terms = interaction energy | 1e-10 Eh |
| Electrostatic term by integrating one density in the other potential on a grid (no J matrix) | 2e-6 Eh |
| $E[P_0]$ from a Gram-Schmidt determinant through PySCF `energy_tot` (HF, PBE) | 1e-8 Eh |
| $\Delta E^0_{XC}$ from separate grid integrations (PBE) | 1e-9 Eh |
| NOCV spectrum against direct diagonalization of $S^{1/2}\Delta P S^{1/2}$; trace zero; orthonormal pairs; the pairs rebuild $\Delta P$ | 1e-7 or better |
| Rotation, translation and atom reordering; exchange of the spin-up and spin-down fragment | 1e-8 Eh |
| Water dimer at 60 Angstrom: the electrostatic term equals the dipole-dipole energy | 1e-7 Eh |
| Two H atoms at 40 Angstrom, parallel or opposite spin: all terms zero | 1e-9 Eh |

GPU4PySCF against PySCF (def2-SVP; ethane with HF, PBE0, TPSS and CAM-B3LYP, water dimer with B3LYP-D3(BJ) and
wB97M-V; direct and density-fitted; one run, not part of the test file): all terms agree to 1.3e-7 Eh, eigenvalues to
7e-7, and one pair density on a cube to 3e-7. The selected-state option was also run on the GPU for BH.

### Quadrature residual (Eh)

PBE/6-31G, coarse grid:

| System, fragments | midpoint | Simpson | Boole | Gauss 8 | Gauss 16 |
| --- | --- | --- | --- | --- | --- |
| N2, two quartets | 1.9e-3 | -1.9e-5 | -2.1e-6 | -5e-12 | 8e-15 |
| LiF, two ions | 2.7e-6 | 3.0e-5 | 4.4e-6 | -1.3e-7 | -1e-8 |
| LiH, two doublets | 2.6e-3 | -2.8e-3 | -8.4e-4 | 1.1e-5 | -1e-7 |

With a hydrogen atom as a doublet fragment, one spin density nearly vanishes in part of space. The
GGA potential is then not smooth along the path, and Simpson's rule can miss 2 kcal/mol. The
module warns above 1e-4 Eh. Use 8 or more Gauss points in this case.

### ORCA 7.0.0

`python benchmarks/eda_nocv.py` compares with stored ORCA output (def2-SVP, no RI, DefGrid3,
VeryTightSCF, or ExtremeSCF for ethane with HF, PBE and wB97X). ORCA prints $\Delta\tilde E_\mathrm{Pauli}$ as "Pauli Energy" and $\Delta E^0_{XC}$ on its own line (manual
section 5.37, equation 5.214). The numbers below confirm that this line includes exact exchange.
The table gives Electrolites minus ORCA in Eh.

| Case | interaction | elstat | $\Delta\tilde E_\mathrm{Pauli}$ | $\Delta E^0_{XC}$ | orbital (pair sum) | largest $v$ error |
| --- | --- | --- | --- | --- | --- | --- |
| Water dimer, HF | 1e-10 | -1e-8 | 5e-8 | -4e-8 | 3e-9 | 5e-7 |
| Water dimer, PBE | -1e-7 | -5e-9 | -6e-8 | -9e-8 | 4e-8 | 7e-7 |
| Water dimer, B3LYP-D3(BJ) | 1e-7 | -4e-8 | 3e-8 | 2e-7 | -3e-8 | 2e-6 |
| Li+...NH3, PBE | -5e-7 | -3e-8 | -4e-7 | -3e-7 | 3e-7 | 5e-6 |
| Li+...NH3, PBE, no counterpoise | -4e-7 | -1e-7 | -3e-7 | -5e-7 | 5e-7 | 4e-6 |
| Ethane, doublets, HF | 2e-11 | -2e-9 | 4e-8 | -2e-8 | -2e-8 | 2e-8 |
| Ethane, doublets, PBE | -4e-7 | 3e-9 | 5e-7 | -5e-7 | -7e-7 | 2e-7 |
| Ethane, doublets, PBE, Boole | -4e-7 | 3e-8 | 7e-7 | -5e-7 | -6e-7 | 2e-7 |
| Ethane, doublets, PBE0 | -3e-7 | 1e-7 | 3e-7 | -3e-7 | -6e-7 | 2e-7 |
| Ethane, doublets, wB97X | -1e-6 | -2e-7 | 4e-6 | -1e-6 | 2e-6 | 2e-6 |

The D3 term agrees to 1e-11 Eh. All printed pair energies and their kinetic parts agree within the two
printed decimals or 0.02 kcal/mol.

One difference in presentation: ORCA prints the quadrature value as "Orbital Energy". Its terms therefore
miss the interaction energy by the quadrature residual (5.5e-5 Eh for ethane/PBE with
Simpson's rule, 1.7e-4 Eh for wB97X). Electrolites reports the exact term and the residual separately.

The separate terms are linear in the density error, but the interaction energy is quadratic. Converge
the orbital gradient (`conv_tol_grad`), not only the energy. For ethane/HF, ORCA with VeryTightSCF differed from
Electrolites by 1e-6 Eh in the separate terms and by 2e-11 Eh in the sum. With ExtremeSCF, ORCA moved
to the Electrolites values within 5e-8 Eh.

HF, which needs no grid, agrees to 6e-8 Eh, so the remaining 1e-7 to 4e-6 Eh in the KS cases is
probably the integration grid. A finer grid for wB97X (level 9, unpruned) changed the separate terms here by up to
1.1e-5 Eh. The effect of the ORCA grid was not tested.

## Limits

* The terms depend on the chosen fragment states, and for polar bonds on the choice between ions
  and radicals. Only the sum is a physical energy difference.
* For counterpoise DFT, [check angular pruning at ghost centers](M3_EDA_GHOST_GRID.md).
  `refine_grid(mf, elements)` selects unpruned angular grids before SCF.
* [Metal benchmarks and fragment populations](M3_EDA_CHANNELS.md) cover d and f elements,
  degenerate subspaces and spin-resolved traces. Large molecules and VV10 with own-basis
  fragments have not been tested.
* ORCA comparisons use two fragments. See [PCM](M3_SOLVENT_CORR.md) and
  [double hybrids](M3_EDA_DH.md) for additional comparisons.

## Sources

* T. Ziegler, A. Rauk, Theor. Chim. Acta 46, 1 (1977), doi:10.1007/BF02401406
* M. P. Mitoraj, A. Michalak, T. Ziegler, J. Chem. Theory Comput. 5, 962 (2009), doi:10.1021/ct800503d
* A. T. Amos, G. G. Hall, Proc. R. Soc. A 263, 483 (1961), doi:10.1098/rspa.1961.0175 (corresponding orbitals)
* S. F. Boys, F. Bernardi, Mol. Phys. 19, 553 (1970), doi:10.1080/00268977000101561
* ORCA 7.0 manual, section 5.37
