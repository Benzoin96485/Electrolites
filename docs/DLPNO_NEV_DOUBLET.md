# Single-SOMO NEV-PNOs for DLPNO-CCSD and LED

The optional `cc_convention='nev_doublet'` starts the spin-orbital
CCSD equations in spin-free natural orbitals. The spin blocks of the
initial energy correction use UMP2. This extends the [HFLD NEV
construction](HFLD_NEV.md) to a correlated complex including all
intramolecular and diagonal DOMO doubles.

## Invocation

```python
from electrolites.dlpno_ccsd_t import DLPNO_CCSD_T
from electrolites.dlpno import led

d = DLPNO_CCSD_T(mf, pno='tight', auxbasis='def2-svp-ri', triples='t0',
                 fragments=[[0, 1, 2], [3, 4]], led=True,
                 led_localizer='boys_scdm', qro_fock='spin_blocks',
                 cc_convention='nev_doublet', cc_singles_scale=.03,
                 nev_somo='paper')
d.kernel()
s = d.solver
print(d.e, d.led.dispersion, s.nev_singles)
print(led.interaction(d, charges=[0, 0]).e_int)
```

Use a real ROHF or UHF doublet with one alpha SOMO and an active
doubly occupied orbital. Omit `qro_fock` for ROHF. With UHF, the
[spin-block QRO option](HFLD_QRO.md) is independent of the PNO choice
and the default is still `'average'`. Supply `triples=None` for CCSD.
The option also supports the existing semicanonical `'t0'` correction.
Automatic isolated open monomers inherit the SOMO convention, QRO
choice and singles scale. Closed monomers use the corresponding
[RHF unordered CC convention](DLPNO_CC_RANKS.md), iterative
LMP2 and the same singles scale. A one-electron monomer has zero
correlation. Explicit monomers are checked for method agreement.

For the host equations use
`electrolites.dlpno.reference_cpu.CPUUDLPNO` directly. Specify
`reference='qro'` for UHF and set `s.fragment_plan.led_requested=True`
before the calculation if analyzing with `led.decompose(s)`. The GPU
driver uses the existing GPU RI storage, indexed integral gathers
and metric factorization. Small pair matrices and density
diagonalizations are on the host. Building the spin frames, the
CC iteration and the batched diagonal projections use the GPU.
Neither the default high-spin model nor the RHF presets are changed.

## Construction and limits

[Saitow et al., JCP 146, 164105 (2017)](https://doi.org/10.1063/1.4981521),
Sections II B, II E, III B and Appendices A and B give the spin-free pair
spaces and an alternative UMP energy correction. The [one-SOMO
reduction](HFLD_NEV.md#reduction-to-one-somo) defines the PAO density
matrices and semilocal energy numerators used here.

* Assign atomic fitting domains by the signed gross Mulliken
  populations. Preserve the high-spin weighted distant-pair tail.
  For the remaining pairs perform **one refined domain calculation**
  per unordered spatial pair. The optional model skips the paper's
  crude guess pass. It does not inherit the two-pass RHF intersection,
  the unscaled ordered RHF cut or the coupled spin-orbital LMP2
  guess. It reports `LMP2_MODE='nev'`. Warm-up and separate MP2-PNO
  cutoffs have no role in this calculation.
* Screen DOMO–DOMO and DOMO–SOMO pairs using the semilocal NEV
  energy at `T_CUT_PAIRS` and 0.33 times that value, respectively.
  Diagonals always survive. Retain complete occupation clusters.
  The density already includes the open-shell spin normalization.
  Apply `T_CUT_PNO` directly with no extra factor of two. Occupation
  cuts are used without energy, trace or extra core scaling. For
  a non-diagonal with an empty space, keep its full perturbative
  energy. For a diagonal with no distinguishable surviving direction,
  use the full nonredundant PAO domain.
* Use Eqs. (53)–(57) for the spin-resolved UMP2 correction. Sum
  both opposite-spin orientations of a DOMO pair, counting its
  diagonal once. A pair involving the SOMO has only one allowed
  opposite-spin orientation. The alpha and beta virtual denominators
  use their separate Fock diagonals in a common spin-average frame.
  The beta space also includes the SOMO. For retained pairs, project
  **both** amplitudes and integrals and store the full-minus-projected
  loss. The CC iterations then use separate alpha and beta Fock
  eigenvectors within the selected spaces.
* Each discarded pair contributes its full UMP2 energy once via
  `sc_lmp2`, shared equally between its two directions. Remove it from
  the CC graph, so the CC sum has no additional singles product for
  that pair. The refined strong-pair correction is `pno_trunc`.
  `lmp2` includes all UMP2 terms and the separately stored dipole
  tail. The spin-resolved records in `s.nev_pairs[i, j]` use unordered
  active indices, \(i\le j\), and AA, combined AB/BA, BB order. The
  `nev` field is a screening energy for non-diagonals only. Its zero
  value on an always-retained diagonal does not indicate a zero
  UMP2 or CC contribution.
* Use `cc_singles_scale` in [0,1], default 0.03, times the ordinary
  PNO threshold. Zero retains the full singles domain. Eq. (103)
  supplies singles from the same density as diagonal doubles, so
  the spaces are nested. The formal SOMO diagonal supplies only
  alpha singles. See the [denominator sign investigation](DLPNO_SOMO_SIGN.md)
  for `nev_somo='paper'` and the separate `'removal'` comparison.
  No \(pp\) doubles or self-correlation term enters the energy.

In a diagonal DOMO space of singles rank \(m\), let \(V\) be the
first \(k\le m\) natural directions selected for doubles. Let \(Q_a\)
and \(Q_b\) rotate the alpha and beta singles frames to their respective
semicanonical bases. In these coordinates the doubles projectors are

\[
 P_a=Q_a^\mathsf{T}VV^\mathsf{T}Q_a,\qquad
 P_b=Q_b^\mathsf{T}\operatorname{diag}(VV^\mathsf{T},1)Q_b.
\]

The extra beta virtual orbital remains available even when it mixes
with the external orbitals. Embed the projected UMP2 seed into the
larger singles basis. Solve \(P_a R_{ab}P_b=0\) and reproject the
preconditioned update, since the denominator need not commute with
the projectors. The host uses the equivalent block-diagonal operation
in a full antisymmetric matrix. The GPU projects only the canonical
AB block in each batch and reconstructs BA by transpose. Disconnected
singles products are evaluated in the singles frame. This definition
can be checked against unrestricted CC in a full molecular basis.

This is an energy and LED option for standard RI with real orbitals.
It rejects standalone MP2, gradient requests, local sparse integrals,
iterative triples, flat restarts and partitioned HFLD. It has no
multireference energy or multiple-SOMO implementation. The CC
residual and triple approximations use the existing Electrolites
projection placement. Reproducing the pair traces does not imply
the same CC approximation or any guarantee of matching final totals.

## Independent checks

The three-electron H₂···H test uses a ROHF reference, full domains,
def2-SVP and def2-SVP/C. Removing all PNO cuts gives agreement with
canonical PySCF DF-UCCSD within 1.5e−11 Eh on the host. At a 1e−7
doubles cutoff and uncut singles, the DOMO diagonal retains 11
directions, while the physical DOMO–SOMO pair retains all 13. Thus
only the diagonal doubles projection can affect the unrestricted
amplitude equation. Transform the spin amplitudes back to the full
MO frames, evaluate a PySCF update, undo its denominators and
project its residual. The full AB diagonal residual has maximum
magnitude 8.10e−4. After projection it is 7.09e−13. The raw CC energy
agrees with the independent contraction within 2e−15 Eh. Tests check
the same limits on a single A100, zero-rank pairs, weak-only
interfragment pairs, rejection of invalid references and monomer
subtraction with a QRO doublet.

## Native comparisons

The [benchmark](../benchmarks/dlpno_nev_doublet.py) uses the
individual ORCA 7.0.0 occupied frames for 18 inputs, with overlaps
checked independently for the DOMOs and the SOMO. It compares 289
physical spatial pairs, 792 printed spin-pair rows and 92 singles.
AB and BA rows are summed before comparing against the combined
opposite-spin energy. We tested both SOMO conventions.

* All final strong-pair keys agree, including the two weak-pair
  controls. PAO and projected PNO totals for each spin channel
  agree within 0.388 and 0.318 nEh. The maximum individual
  grouped PAO spin-pair discrepancy is 0.126 nEh. The largest
  fraction error on a physical doubles pair is 7.97e−8.
* To compare with native PNO **counts**, add one beta virtual SOMO
  per pair, count both orientations of off-diagonal DOMO pairs,
  one of each DOMO–SOMO pair, and one formal \(pp\) entry.
  The IJ and IP totals agree in every case. For the water–OH
  TightPNO control these are 802 and 63. The PQ number has a
  [separate explanation](DLPNO_SOMO_SIGN.md).
* All 36 host/A100 calculations agree on selected ranks. Maximum
  absolute energy differences were 2.36e−10 Eh for CCSD, 1.23e−11
  for strong dispersion, 5.62e−14 for weak dispersion and 9.72e−13
  for T0. These compare independent host and device CC iterations.

The following signed discrepancies are Electrolites minus ORCA in
µEh. The two entries in each comparison use `paper / removal`.
The [complete record](../benchmarks/data/dlpno_nev_orca7.json)
includes all variants, individual spin totals and native warnings.

| System and cut | CCSD | Strong dispersion | Weak dispersion |
|---|---:|---:|---:|
| H₂···H tight | −0.061 / −0.064 | −0.003 / −0.005 | <0.00001 |
| He···OH tight | −4.609 / −4.593 | +0.009 / +0.009 | +0.00001 |
| He···NH₂ tight | −2.520 / −2.516 | +0.0002 / +0.0003 | −0.00008 |
| Li···He tight | −0.169 / −0.169 | −0.020 / −0.020 | +0.00017 |
| H₂O···OH original TightPNO | −5.798 / −4.358 | +0.232 / +0.228 | +0.00035 |
| H₂O···OH tied singles | −3.035 / −1.158 | +0.408 / +0.406 | +0.00035 |
| H₂O···OH pair cut 1e−4 | −45.336 / −45.046 | −2.197 / −2.201 | −0.00038 |

The original water–OH CCSD(T0) case in [the LED table](M2_LED.md)
had absolute differences of 218, 27.5 and 42.4 µEh in CCSD, T0 and
total dispersion, respectively. With this matched-frame convention
the corresponding T0 errors are +2.939 and +2.965 µEh. This comparison
changes the initial reference frame, pair density, occupation cuts
and treatment of the weak terms together. The sign-only variation
in the table isolates just the last auxiliary diagonal choice.
The 1e−4 control demonstrates a larger residual in converged CCSD
despite agreement in the perturbative terms. The evidence does not
isolate a unique cause. For He···OH and He···NH₂ the native code
reports virtual localization convergence warnings at `LocTolLed
1e-12`. The occupation trace and perturbative controls precede that
step. Their final dispersion values should be read with that caveat.

For the benchmark commands see [reproduction](DLPNO_SOMO_SIGN.md#reproduction).
For independent regression checks run
`python -m pytest -q tests/test_dlpno_nev_doublet.py tests/test_dlpno_led.py`.
