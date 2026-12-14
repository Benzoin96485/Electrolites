# M1-4: standalone DLPNO-MP2

This is item 4 of the M1 first implementation queue in the
[development plan](Electrolites_Next_Development_Plan.md), covering row D11.
The DLPNO-CCSD(T) drivers already computed a PNO-LMP2 energy as their first
correlated stage, but the only way to reach it was to run the CC as well.
`DLPNO_MP2` runs that stage alone. It covers localisation, dipole estimates
of the distant pairs, the crude semicanonical prescreening, the MP2 PNOs and
the iterative PNO-LMP2. It then returns before the CC PNOs, the CCSD or the
triples are built: the drivers stop at `stop_after = 'mp2'`.

```python
import electrolites
electrolites.enable('dlpno_mp2')
from electrolites.dlpno_mp2 import DLPNO_MP2

e = DLPNO_MP2(mf, pno='normal').kernel()   # or mf.DLPNO_MP2(pno='tight').kernel()
g = DLPNO_MP2(mf).nuc_grad_method().kernel()   # RHF or high-spin ROHF/QRO
```

## Energy

`corr = lmp2_iter + sc_lmp2 + dipole + pno_trunc`. Open shells also add
`singles`.

| term | meaning |
|---|---|
| `lmp2_iter` | the iterative PNO-LMP2 energy of the pairs that are kept |
| `sc_lmp2` | semicanonical MP2 energy of the pairs dropped at the crude prescreening (`T_CUT_PAIRS_MP2`) |
| `dipole` | dipole-approximation energy of the distant pairs (`T_CUT_DO_IJ`, `T_CUT_PRE`) |
| `pno_trunc` | the semicanonical MP2 energy lost at the MP2 PNO cut (`T_CUT_PNO_MP2`) |
| `singles` (open shell) | the RMP2 singles `Σ_σ Σ_ia |f_ia|² / (ε_i − ε_a)` in semicanonical orbitals (Knowles et al. 1991). It is computed exactly at O(ov) cost; `singles=False` turns it off. |

Weak pairs (`T_CUT_PAIRS`) only matter for the CC, so every pair that
passes the prescreening is a full LMP2 pair here.

The closed-shell `corr` is the same number as `e['lmp2']` from
DLPNO-CCSD(T). The open-shell doubles are the spin-orbital PNO-LMP2 of the
open-shell DLPNO on the ROHF or QRO determinant. A UHF enters through its
QROs, and the total energy is E(determinant) + `corr`.

## Validation

Run with `python tests/test_dlpno_mp2.py` on an A100-80GB.

| check | result |
|---|---|
| canonical limit (all thresholds off), water/cc-pVDZ RHF vs PySCF DF-RMP2 | −3.4e-12 Eh |
| canonical limit, CH3/cc-pVDZ ROHF: doubles vs semicanonical UMP2 doubles; singles vs `Σ t1 f` | doubles +6.1e-13, singles exact, total +9.0e-13 |
| UHF → QRO | runs. The QRO energy is 4.2e-3 Eh above the UHF and the singles are −2.46e-3. |
| call path: CCSD, CC PNOs and triples patched to raise | never reached (RHF and ROHF) |
| water dimer at 9 Å: decomposition | dipole term −1.06e-6, total error vs canonical −4.5e-7 |
| RHF analytic gradient vs central differences (h = 1e-3, 5e-4) | 1.4e-7 and 4.0e-8 Eh/bohr; 1.6 s |

Thresholds against canonical MP2:

| system | Loose | Normal | Tight | GPU time | canonical reference |
|---|---|---|---|---|---|
| alanine dipeptide/def2-SVP, RHF | +9.95e-4 (99.935 %) | +3.85e-4 (99.975 %) | +2.03e-4 (99.987 %) | 2.3–2.6 s | DF-RMP2, CPU 0.2 s |
| Ni dithiolene anion/def2-SVP, ROHF doublet | +2.78e-3 (99.918 %) | +1.43e-3 (99.958 %) | +8.41e-4 (99.975 %) | 22–34 s | semicanonical ROMP2, CPU 922 s |

Errors are in Eh, with the fraction of the canonical correlation energy
recovered in parentheses. The ROHF singles of the Ni case (−2.66e-3 Eh)
match the canonical value exactly. For a 20-atom molecule the GPU time is
the fixed cost of localisation, PNO set-up and the DF integrals.
DLPNO-MP2 only pays off for systems well beyond the range where canonical
DF-MP2 is still cheap.

## Limits

- The [high-spin gradient](DLPNO_OPEN_GRADIENT.md) includes the requested
  singles term with dense or local integrals. The local three-center
  integrals and LMP2 transpose products can run on a single GPU.
- The RHF gradient has the same scope as the DLPNO-CCSD(T) gradient: no
  ECP, X2C or solvent.
