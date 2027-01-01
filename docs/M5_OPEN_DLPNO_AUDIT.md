# Open-shell DLPNO-CCSD(T) against ORCA 7.0.0: where the differences come from

Part of F01. Gas phase, def2-SVP with def2-SVP/C, all electrons, UHF reference through
quasi-restricted orbitals (QROs), TightPNO. For NH₂ the two programs differed by 470 µEh in
the CCSD correlation energy. This is the sum of two truncation errors of opposite sign. ORCA is 179 µEh
**below** the canonical limit and this work was 290 µEh **above** it.

| NH₂, CCSD minus canonical RI-CCSD | µEh | Status |
|---|---:|---|
| ORCA TightPNO | −179.3 | |
| ORCA, complete virtual space for pairs of a doubly and a singly occupied orbital | +1.3 | proven cause |
| This work, before this audit | +290.4 | |
| with the core factor of the PNO cut (fixed here) | +213.1 | proven error, fixed |
| and core and valence orbitals localized separately (ORCA's orbitals) | +166.1 | proven, a choice |
| and the amplitudes into the SOMO in the pair density (diagnostic only) | +24.9 | proven, not changed |

"Canonical" is PySCF RI-UCCSD(T) of the same QRO determinant. ORCA with every cutoff at zero
agrees with it within 0.005 µEh for all six molecules below. The CCSD equations, the
determinant and the integrals of the two programs are therefore equivalent in this limit.

The names DOMO and SOMO mean doubly and singly occupied orbital. Pairs are *ij* (two DOMOs),
*ip* (DOMO and SOMO) and *pq* (two SOMOs).

## Reproduction

```bash
python -m benchmarks.dlpno_open_audit                     # all tables, from stored data
python -m benchmarks.dlpno_open_audit --orca DIR EXE      # new ORCA runs in DIR
python -m benchmarks.dlpno_open_audit --compute DIR       # this work, orbitals read from DIR
```

Each variant changes one setting of TightPNO. In our scans the PNO cutoff of the preceding LMP2
is always 0.01 times `T_CUT_PNO`. The molecules are NH₂ and planar CH₃ (doublets with a mirror plane
that the SOMO changes sign under), a bent CH₃ without symmetry, CH₂ and O₂ (triplets) and H₂O. For H₂O
this work uses the open-shell solver. ORCA uses its closed-shell code there.

## Components

| Part | Finding | Status |
|---|---|---|
| Reference energy | Equal within 0.005 µEh in all six molecules | proven |
| Determinant | The zero-cutoff CCSD energies agree within 0.005 µEh | proven |
| Semicanonical or QRO orbitals | `qro_fock='average'` and `'spin_blocks'` give the same energy for NH₂, CH₃, CH₂ and H₂O within 0.01 µEh. The occupied spaces are localized afterwards | proven for all-electron runs |
| Localized orbitals | ORCA localizes core and valence separately. Our solver mixed them: 47 µEh for NH₂ after the core fix | proven |
| Pair classes | All pairs are strong in both programs at TightPNO for the five molecules with up to 5 orbitals. O₂: ORCA drops 2 of 67 pairs, worth 0.02 µEh | proven |
| Initial pair energies | With ORCA's orbitals the `nev_doublet` model gives its three UMP2 spin sums within 0.001 µEh | proven for doublets |
| "Weak-pair" energy | ORCA's `E(CORR)(weak-pairs)` also contains the PNO correction. See below | proven |
| PNO correction | −1557.2 µEh in ORCA, +1.2 µEh here for NH₂ | proven |
| Strong-pair CCSD | ORCA loses 1376.4 µEh by the *ip* truncation in NH₂ | proven |
| Singles | `TCutPNOSingles 0` changes ORCA by less than 0.8 µEh. The same change here is at most 1.4 µEh | proven |
| Domains (`TCutDO`, `TCutMKN`) | Tightening changes ORCA by at most 0.6 µEh and this work by at most 0.4 µEh | proven |
| (T), truncated | Follows the same two PNO problems | likely |
| (T), zero cutoffs | ORCA stays 2 to 9 µEh (O₂: 82 µEh) away from canonical RI (T) | open |

## ORCA: the pairs of a DOMO and a SOMO

CCSD minus canonical RI-CCSD in µEh:

| ORCA 7.0.0 | H₂O | NH₂ | CH₃ | CH₃ bent | CH₂ | O₂ |
|---|---:|---:|---:|---:|---:|---:|
| TightPNO | 1.9 | −179.3 | −79.4 | 20.1 | −17.2 | −182.9 |
| `TCutPNO` 1e-8 | −1.1 | −179.9 | −82.5 | −45.2 | 1.0 | −143.9 |
| `TCutPNO` 1e-11 | −1.2 | −180.7 | −83.6 | −0.1 | 2.2 | −137.6 |
| all cutoffs 0, `TCutPNO` 1e-14 | 0.0 | −180.7 | −83.5 | 0.0 | 0.0 | −137.8 |
| `TCutPNO` 0 only | −1.4 | 0.0 | −0.2 | −0.2 | −0.1 | −0.1 |
| all cutoffs 0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| TightPNO, `TScaleTCutPNO_SomoDomo 0` | 1.9 | 1.3 | 2.8 | 3.3 | 1.9 | 13.6 |
| the same, `TCutPNO` 1e-8 | −1.1 | 0.8 | 1.1 | 0.9 | 0.9 | 10.5 |

* **A positive `TCutPNO` does not converge to the canonical limit** for NH₂, planar CH₃ and O₂, however
  small it is. Only exactly zero does.
* The keyword `TScaleTCutPNO_SomoDomo 0` keeps the complete virtual space of the *ip* pairs and
  changes nothing else. It removes the deviation in every open-shell molecule. We found the
  keyword in the program. The manual does not describe it.
* The reason was found earlier in the [hyperfine audit](DLPNO_HFC_ORCA7.md#which-pair-channel-is-lost).
  The *ip* pair density contains $t+t^T$ but not $t-t^T$, so directions that occur only in the
  antisymmetric amplitudes have zero occupation. With a mirror plane that separates *i* from *p*
  there are many of them. The bent CH₃ has no such plane and converges.
* ORCA adds the lost UMP2 energy as a correction. It is larger than the loss in CCSD, so the sum falls below
  the canonical energy:

| ORCA, default minus complete *ip* spaces (µEh) | Strong-pair CCSD | Correction | Sum |
|---|---:|---:|---:|
| NH₂ | 1376.4 | −1557.0 | −180.6 |
| CH₃ | 1342.9 | −1425.1 | −82.1 |
| CH₃ bent | 226.0 | −209.2 | 16.8 |
| CH₂ | 160.6 | −179.7 | −19.1 |
| O₂ | 1227.2 | −1423.6 | −196.4 |

**Independent check.** Our optional [`nev_doublet`](DLPNO_NEV_DOUBLET.md) model uses the same published pair
density with its own CCSD code. With ORCA's localized orbitals its CCSD energies differ from ORCA
by +0.6 (NH₂), +4.4 (CH₃) and +4.4 µEh (bent CH₃). It reproduces the negative deviation: −178.7 µEh
for NH₂ against −179.3.

**Weak pairs.** In NH₂ ORCA keeps 21 of 21 pairs and reports a pair screening error of zero, but
prints −1557.190 µEh as `E(CORR)(weak-pairs)`. This is its UMP2 PNO truncation error, 1557.190 µEh.
The −1.2 to −1.6 mEh in the earlier solvent runs with very small thresholds are the same term. No pair was weak.

This is a property of a published approximation as implemented in this version. Whether the authors
intended the behaviour at tiny cutoffs is not known to us.

## This work

CCSD minus canonical RI-CCSD in µEh. "Own" uses the localization of the solver, the other rows use ORCA's
localized orbitals.

| This work | H₂O | NH₂ | CH₃ | CH₃ bent | CH₂ | O₂ |
|---|---:|---:|---:|---:|---:|---:|
| own, before the fix | 85.9 | 290.4 | 132.1 | 48.1 | 66.5 | 225.0 |
| own, fixed | 1.6 | 213.1 | 68.6 | 8.4 | 21.0 | 145.5 |
| ORCA's orbitals | 2.7 | 166.1 | 64.9 | 7.3 | 17.5 | 128.3 |
| `T_CUT_PNO` 1e-8 | 0.6 | 18.8 | 8.5 | 1.0 | 17.1 | 47.0 |
| `T_CUT_PNO` 1e-11 | 0.0 | −0.8 | 4.4 | −0.2 | 15.9 | 8.6 |
| SOMO amplitudes in the density | 2.7 | 24.9 | 15.1 | 7.6 | 17.5 | 36.4 |
| and complete *pq* spaces | 2.7 | 24.9 | 15.1 | 7.6 | 1.5 | 27.7 |

### Fixed: `T_CUT_PNO_CORE_SCALE` was ignored

The closed-shell solver multiplies the PNO cutoff by `T_CUT_PNO_CORE_SCALE` (0.01) for pairs with a core
orbital. The open-shell CPU and GPU solvers ignored this option without a message. They are
documented to give the closed-shell pairs for a closed-shell molecule. In all-electron runs with identical
orbitals they did not. Open minus closed solver, CCSD:

| Same orbitals in both solvers | Before | After |
|---|---:|---:|
| H₂O, core and valence mixed | +63.6 µEh | +0.005 µEh |
| H₂O, localized separately | +3.1 µEh | +0.002 µEh |
| H₂O₂, localized separately | +6.9 µEh | −0.041 µEh |

The proof is this internal identity and does not use ORCA. Core orbitals are now identified by their
overlap with the canonical core space. Frozen-core energies do not change.
A mixed localization has no unique core orbital. In one run of H₂O₂ two orbitals shared one core with weights 0.52
and 0.48. The two solvers can then assign the factor to different orbitals, and repeated localizations gave
closed-shell energies 20 µEh apart. Separate localization of core and valence, as in ORCA, avoids
this. It is recommended for all-electron runs and can be supplied as `c_lmo`. All-electron open-shell
energies with truncated PNOs change, here by 40 to 84 µEh with the default localization. Two components of an
all-electron CCSD gradient of NH₂ (6-31G, steps 2e-3 and 1e-3 Bohr) still agree with finite differences of the energy,
within 1.2e-7 Eh/Bohr at the smaller step. In this small basis nearly all PNOs are kept.

### Fixed: a large `T_CUT_MKN` removed all pairs

The prescreening uses fitting domains with a Mulliken cutoff of 100 `T_CUT_MKN`. For `T_CUT_MKN=1e-2` this is 1.0,
so the domains were empty, every off-diagonal pair energy was zero and the pairs were dropped.
NH₂ lost 82 mEh without a message. The automatic value is now at most 0.1, the
value of all presets. No preset changes. An explicit `T_CUT_MKN_PRE` is used as given.

### Not changed: amplitudes into the SOMO

The PNOs come from amplitudes $t_{ij}^{ab}$ with two external indices. The β electrons can also be excited into a
SOMO $s$. These first-order amplitudes $t_{ij}^{as}$ are in the energy but not in the pair density. Their vectors in $a$ can
therefore be cut away, and the correction does not notice it. Adding

$$
D_{xy}\leftarrow D_{xy}+\tfrac12\sum_s\left[
t_{x_\alpha y_\beta}^{as}t_{x_\alpha y_\beta}^{bs}+t_{y_\alpha x_\beta}^{as}t_{y_\alpha x_\beta}^{bs}
+t_{x_\beta y_\beta}^{as}t_{x_\beta y_\beta}^{bs}\right]
$$

(halved for $x=y$) is the same density formula with the complete β virtual space. In NH₂ it keeps
one more PNO in two of the three valence *ip* pairs and reduces the error from 166.1 to 24.9 µEh. It vanishes for a closed shell.
The bent CH₃ and CH₂ do not change by more than 0.4 µEh.

This is a slow convergence and not a wrong limit: at `T_CUT_PNO` 1e-8 the present density gives 18.8 µEh.
It would change every truncated open-shell energy, so the default was left alone.
The class `SemiInternal` in the benchmark contains the tested version.

### Not changed: pairs of two SOMOs

The first-order amplitudes of a *pq* pair are antisymmetric and leave directions with zero occupation.
CCSD amplitudes use some of them. CH₂ stays 16 µEh high down to 1e-11, and keeping the complete space removes 16 of
17.5 µEh. ORCA keeps these spaces (its output says that they should not be truncated). The cost
of complete spaces for systems with many SOMOs and large domains was not studied.

## Triples

(T) minus canonical RI-UCCSD(T) in µEh:

| | H₂O | NH₂ | CH₃ | CH₃ bent | CH₂ | O₂ |
|---|---:|---:|---:|---:|---:|---:|
| ORCA, TightPNO (T1) | −0.1 | 53.1 | 69.4 | 8.3 | 3.6 | −65.7 |
| ORCA, complete *ip* spaces | −0.1 | −2.8 | −5.3 | −3.5 | −4.5 | −79.4 |
| ORCA, all cutoffs 0, `TCutTNO` 1e-14 | 8.8 | −3.0 | −2.9 | −1.7 | −3.3 | −82.0 |
| This work, tight | −6.4 | 15.8 | 6.6 | −1.4 | 0.6 | 27.8 |
| This work, SOMO amplitudes in the density | −6.4 | 1.8 | −0.9 | −1.5 | 0.7 | 3.0 |

* For NH₂ and CH₃ the *ip* spaces explain the error of ORCA (56 and 75 µEh), and the density above explains most of
  ours. The TNO cutoff changes either program by less than 5 µEh.
* ORCA with zero cutoffs does not reach the canonical value. `TNOScaleS 1`, `TNOScaleW 1` and `TCutIter 0` are
  set in that row. Leaving out the occupied-virtual Fock elements in the canonical formula makes the
  difference larger. The cause is open. For H₂O, `TCutMKN 0` alone moves ORCA from −0.1 to +7.5 µEh, so the
  agreement at TightPNO is partly a cancellation.
* Our (T) without truncation was compared with the canonical value earlier, for NH₂ and H₂O. This was not repeated
  here for the other molecules.

## Limits

* One basis set and molecules of up to four atoms. All pairs are close, so weak pairs, distant
  pairs and domain errors of large molecules are not tested.
* The ladder for NH₂ adds the changes in one order. Another order gives other single contributions.
* O₂ has degenerate π orbitals, and its Boys orbitals can rotate about the axis. Single O₂ values can depend on
  that rotation. The zero-cutoff values do not.
* `nev_doublet` covers one SOMO. For the triplets the statement about ORCA rests on its own
  *ip* keyword and on the canonical limit.
* Metals, several SOMOs on different centres and ROHF references were not compared.

## Sources

* ORCA 7.0 manual, sections on DLPNO coupled cluster (thresholds, core orbitals, open shells).
* M. Saitow, U. Becker, C. Riplinger, E. F. Valeev, F. Neese, J. Chem. Phys. 146, 164105 (2017),
  [10.1063/1.4981521](https://doi.org/10.1063/1.4981521), as described in
  [DLPNO_HFC_ORCA7](DLPNO_HFC_ORCA7.md) and [DLPNO_NEV_DOUBLET](DLPNO_NEV_DOUBLET.md).
  The article was not read again for this audit.
