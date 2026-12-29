# ORCA 7.0.0 triplet gradients and displaced energies

The [gradient implementation](M3_TRIPLET_CPCM.md) differentiates the
chosen root's own energy. In the ORCA 7.0.0 controls below, full TDHF
triplet gradients above T₁ differ from slopes of the same ORCA energies.
The differences have the sign and size expected from substituting a
lower excitation energy **only in the overlap derivative**. This is a
testable interpretation of these inputs. The ORCA source of the behavior
is unconfirmed. No ORCA-specific correction enters Electrolites.

## Inputs and state checks

The [replay script](../benchmarks/triplet_cpcm_orca.py) regenerates all
485 inputs and reads the [compact archive](../benchmarks/data/triplet_cpcm_orca7.json).
It uses the following geometries in Å, def2-SVP, no RI or COSX, no
frozen orbitals, no reuse of old orbitals, very tight direct SCF and
`EnGrad`. The default is four roots of each requested multiplicity,
`ETol 1e-12` and `RTol 1e-10`. The PBE and PBE0 controls use DefGrid3.

```text
O 0 0 0                 S 0 0 0
H 0.1 0.75 0.52         H 0.06 1.01 0.89
H 0 -0.78 0.6           H -0.08 -1.05 0.8
```

The solution cases request `CPCM(Water)`, `num_leb 110` and `LRCPCM 1`,
with `CPCMEq` explicit. See the
[ORCA 7 TDDFT manual, Sec. 5.7.7.1](https://www.faccts.de/docs/orca/7.0/manual/contents/spectroscopyproperties/tddft.html)
for differing defaults for energies and gradients. The water cavity
retains 238 points throughout the displacements. Every listed triplet
has identical equilibrium and optical results where both were run.
In contrast the TDHF S₁ O y gradient changes from +0.01628570 to
+0.01485223 Eh/bohr. TDA controls have their own `TDA true` solves.

The parser checks the exact input, program version, normal termination,
multiplicity, `IROOT` heading, selected density file, `DE(CIS)`,
reported coordinates, units and the full gradient in `calc.engrad`. It
cross-checks the state energy using `$CIS_Energies`, the multiplicity and
zero-based root number within that block, `FinalEnergy`, the gradient
array and the state labels of the dipole in `calc.property.txt`.

* In `hf-t2-eq/0`, `Triplet state ... YES`, `TRIPLET IROOT 2`,
  `calc.cispre.triplet.iroot2` and `DE(CIS) = 0.392499886 Eh (Triplet root 2)`
  agree. The ground energy is −75.969002606253 Eh and the selected
  total from `calc.engrad` is −75.576502719812 Eh. The dominant
  configuration stays 3a → 5a with weight ≥0.8753. The minimum gap to
  another computed triplet exceeds 0.0159 Eh.
* The generic `$CIS_Nuc_Gradient` metadata in that output say
  `Method "TDA/CIS"` and `Mult 1` even though the energy block reports
  `mode "RPA"` and the RPA dipole has `Mult 3` and `State 2`. The
  default `orca_2json calc.gbw` export for that input includes a single
  S₂ TD entry. The parser uses the exported **orbitals** and checks
  $C^T S C=I$. State identification uses the independent records above.
* For the tracked full-response inputs the last eight `calc.cis` records
  are labeled multiplicity three. Their energies repeat in pairs and
  match the four triplet excitations in the property file. For each
  pair $(p,m)$ the contraction $p:m=1$ holds, and the dominant T₂
  product $p_{ia}m_{ia}$ matches the printed weight. The extraction
  code checks this particular layout and rejects incompatible files.
* For each root build $T=O(p/\lVert p\rVert_F)V^T$ using occupied and
  virtual orbitals $O,V$. Match each of the four central states to
  all displaced states by $|(S_{01}^T T_0 S_{01}):T_1|$ using the
  cross-geometry AO overlap $S_{01}$. Across 36 displacements for each
  of water in solution, water in vacuum and H₂S in vacuum, the minimum
  matching overlap is 0.9998937 and the largest competing overlap is
  0.04149. No assignment changes. The corresponding energy lists also
  agree across inputs that differ only in `IRoot`. Separate six-root
  calculations give T₄ gaps of at least 0.0314 Eh on the tested y scans.

## Full vectors and units

Each of the nine coordinates has four independent displacements. The
input uses 0.529177210903 Å per bohr, and the gradient file labels its
components Eh/bohr. In order, the archive stores
$E(-h),E(-h/2),E(h/2),E(h)$ for $h=0.002$ bohr. The reference slope
is $(4g_{h/2}-g_h)/3$ with centered differences. For water T₂,
equilibrium LR-C-PCM, the signed values in Eh/bohr are

| Coordinate | ORCA analytic | Slope at 0.002 | Slope at 0.001 | Extrapolated |
|---|---:|---:|---:|---:|
| O x | 0.004348515 | 0.006177394 | 0.006177462 | 0.006177484 |
| O y | -0.064670768 | -0.078597063 | -0.078602761 | -0.078604660 |
| O z | 0.097514130 | 0.128306065 | 0.128305430 | 0.128305218 |
| H₁ x | -0.010933757 | -0.011553825 | -0.011553866 | -0.011553879 |
| H₁ y | -0.131052763 | -0.128570744 | -0.128569099 | -0.128568551 |
| H₁ z | -0.019179259 | -0.027897444 | -0.027896954 | -0.027896791 |
| H₂ x | 0.006585241 | 0.005376376 | 0.005376384 | 0.005376387 |
| H₂ y | 0.195723531 | 0.207173167 | 0.207173203 | 0.207173216 |
| H₂ z | -0.078334871 | -0.100409065 | -0.100408589 | -0.100408430 |

Changing `NRoots` to 2, 4 or 6 gives respective O y discrepancies
of +0.01393378, +0.01393389 and +0.01393387. The largest absolute
differences between the T₂ analytic vector and the T₁, T₃ and S₁
analytic vectors are 0.10660, 0.16020 and 0.12475. The corresponding
distances to their energy slopes are 0.10660, 0.16235 and 0.12475.
Substitution of any of these entire gradients fails. For TDHF T₁ and
S₁ the largest internal analytic versus slope errors are 3.29e−9 and
4.18e−9. Each analytic nine-vector in the full TDHF table below sums
to zero over atoms within 2e−12. Agreement with translation alone does
not rule out the observed problem.

## An excitation-energy hypothesis and independent T₄ predictions

Use the restricted normalization $P=p^T/\sqrt{2}, M=m^T/\sqrt{2}$.
The projected eigen-equations have response blocks
$F_P=\omega M-\Delta P$ and $F_M=\omega P-\Delta M$ where $\Delta$
multiplies each excitation by its orbital gap. Substituting them into
the [energy-weighted density](../electrolites/_td_response.py) isolates
the coefficient of $\omega$ in its diagonal orbital blocks,

$$
W_\omega=O(P^TM+M^TP)O^T+V(PM^T+MP^T)V^T,
\qquad b_u=-\operatorname{Tr}(W_\omega S_u).
$$

For each one-based triplet index $k$, predict a signed gradient error
$d_u=(\omega_{\lceil k/2\rceil}-\omega_k)b_u$ with no fitted scale
or sign. The competing prediction uses $\omega_{k-1}$. In a sequence
of repeated energies $(\omega_1,\omega_1,\omega_2,\omega_2,\dots)$,
taking entry $k$ instead of the corresponding pair would give precisely
the first substitution. The sequence is observable in these files.
Which data ORCA uses internally is unknown.

The water T₂ and T₃ results suggested this test. Both hypotheses coincide
for those two roots. **Before running any water T₄ gradient scan**, the
T₂ calculation already supplied all four sets of amplitudes. For O y
the predicted equilibrium T₄ discrepancies were −0.01552694 using
$\omega_2$ and −0.01203010 using $\omega_3$. The separately calculated
value is −0.01552701. In vacuum the predictions were −0.01694862 and
−0.01298301 and the observation was −0.01694862. The H₂S calculation
tests transfer to a different molecule and revisits the
[earlier H₂S T₂ observation](M3_TRIPLET_GRAD.md).

The table reports maximum absolute component errors in Eh/bohr. The
residual columns subtract the two predictions from the observed error
vector. The last two columns compare Electrolites with independently
displaced energies, once for each program.

| TDHF case | ORCA internal | Residual using ceil(k/2) | Residual using k−1 | Electrolites internal | Electrolites vs ORCA slope |
|---|---:|---:|---:|---:|---:|
| Water C-PCM T₂ | 3.08e−2 | 6.10e−8 | 6.10e−8 | 1.65e−10 | 3.53e−5 |
| Water C-PCM T₃ | 9.20e−3 | 3.00e−9 | 3.00e−9 | 1.10e−10 | 5.64e−5 |
| Water C-PCM T₄ | 3.50e−2 | 7.88e−8 | 7.89e−3 | 1.01e−10 | 1.15e−4 |
| Water vacuum T₂ | 3.04e−2 | 5.15e−8 | 5.15e−8 | 2.62e−10 | 1.68e−8 |
| Water vacuum T₃ | 9.59e−3 | 4.94e−9 | 4.94e−9 | 1.91e−10 | 3.13e−9 |
| Water vacuum T₄ | 3.66e−2 | 2.49e−8 | 8.56e−3 | 1.86e−10 | 6.64e−9 |
| H₂S vacuum T₂ | 4.29e−3 | 2.52e−8 | 2.52e−8 | 1.83e−9 | 4.63e−9 |
| H₂S vacuum T₄ | 3.71e−2 | 2.73e−7 | 2.21e−2 | 2.63e−9 | 6.46e−9 |

In vacuum the lowest four water TDHF energies relative to the reference
are 0.304208, 0.368569, 0.385477 and 0.440830 Eh. The T₂–T₃ gap is
0.016908 Eh and the two PySCF $\lVert Y\rVert_F$ are 0.07311 and
0.03836. For H₂S the first four energies are 0.227245, 0.234871,
0.281271 and 0.312941 Eh. The H₂S T₂ S y discrepancy is +0.0042916764
with prediction +0.0042916727. The C-PCM interprogram comparisons use
different cavities, with 245 points in PySCF ISWIG versus 238 in ORCA
at the same 110 directions per atom. Use each program's own slopes to
assess its derivatives.

### Hybrid and TDA controls

For PBE0 with equilibrium LR-C-PCM, the water O y errors at T₂ and
T₄ are +0.009362552 and −0.011449129 Eh/bohr. The same metric model
predicts +0.009358485 and −0.011454940 from the PBE0 orbitals and
amplitudes. Residuals are 4.07e−6 and 5.81e−6. At T₄ substituting
the previous level leaves 2.01e−3. These tests cover just the y
component. Independently displaced Electrolites energies at KS level 2
agree with its own analytic T₂ and T₄ gradients within 1.5e−10. For
the same PBE0 T₄ component ORCA TDA gives −4.41e−7 internal error.
All four HF TDA controls on that axis have errors below 5.2e−7.
Treat the model as a diagnostic for these ORCA 7.0.0 inputs. It does
not justify altering TDA results, applying a universal correction or
extrapolating to other versions.

An [independent vacuum reconstruction](M3_TRIPLET_VACUUM_REFERENCE.md)
uses RHF orbitals and four-index integrals. It resolves the displaced
eigenproblems without the archived excitation vectors. It obtains the
coefficient of the overlap term by differentiating a fixed-amplitude
metric, providing a separate test of the two energy choices.

## Running the checks

The replay below needs only the archived inputs and numerical data.
`predictions` evaluates both hypotheses for the eight complete vectors,
and `axis_predictions` covers the two PBE0 components.

```python
import json
from benchmarks.triplet_cpcm_orca import ARCHIVE, predictions, axis_predictions, probes

data = json.loads(ARCHIVE.read_text())
for row in predictions(data):
    print(row['case'], row['max_error'], row['residual'], row['previous_residual'])
for row in axis_predictions(data):
    print(row)
for row in probes(data):
    if row['case'].endswith('tda'):
        print(row['case'], row['gradient'], row['coarse'], row['fine'], row['error'])
```

To regenerate from raw ORCA files, use a fresh scratch directory
and set `ORCA_PATH` to the executable directory. This serial example
runs the whole suite. The collector uses PySCF to evaluate AO overlaps
and their derivatives for the exported orbitals.

```bash
set -eu
out="$SCRATCH/tdpcm-orca"
python -m benchmarks.triplet_cpcm_orca --write "$out"
for d in "$out"/*/*; do
    (cd "$d" && "$ORCA_PATH/orca" calc.inp > calc.out)
done
for name in hf-t2-eq hf-t2-vac h2s-t2-vac pbe0-t2-eq; do
    for d in "$out/$name"/*; do
        (cd "$d" && "$ORCA_PATH/orca_2json" calc.gbw > convert.log)
    done
done
python -m benchmarks.triplet_cpcm_orca --collect "$out"
```

For independent Electrolites energies, gradients and centered slopes
use the following commands. The [usage example](M3_TRIPLET_CPCM.md)
also compares full TDHF and TDA directly.

```bash
for k in 2 3 4; do
    python -m benchmarks.triplet_cpcm water-hf-eq water-hf-vac \
        --basis def2-svp --order 17 --state "$k" --fd all --step .002
done
for k in 2 4; do
    python -m benchmarks.triplet_cpcm h2s-hf-vac --basis def2-svp \
        --state "$k" --fd all --step .002
    python -m benchmarks.triplet_cpcm water-pbe0-eq --basis def2-svp \
        --state "$k" --level 2 --order 17 --step .002
done
python -m benchmarks.triplet_cpcm water-hf-eq --tda --basis def2-svp --order 17 --state 2
```
