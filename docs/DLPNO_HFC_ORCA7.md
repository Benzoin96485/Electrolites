# A near-zero PNO cutoff can change a doublet hyperfine tensor

For NH₂ and planar CH₃ radicals the ORCA 7.0.0 unrelaxed DLPNO-CCSD
hyperfine couplings at $T_{\rm CutPNO}=10^{-14}$ still differ from the
zero-cut values by up to 1.4894 and 2.8851 MHz. The program prints 100%
average retained trace for the DOMO/SOMO pair density. An independent
calculation reproduces the missing **initial pair energy**, including its
spin components. It also identifies a finite channel absent from that
density. The later CCSD and density stages have additional differences.

Use an explicit zero cutoff for small complete-space reference
calculations. These observations concern ordinary DLPNO-CCSD with a
single SOMO. The [property driver](M5_DLPNO_HFC.md) has its own
ordinary finite-cutoff model. This audit changes no default truncation
and makes no claim about ORCA HFC1 or HFC2.

## Matched orbital and fitting bases

[The input generator and parser](../benchmarks/dlpno_hfc.py) and the
[14 native records](../benchmarks/data/dlpno_hfc_orca7.json) extend the
historical F05 controls from 79581c4. All native calculations here were
rerun. All use UHF, very tight SCF, direct Coulomb and exchange, no
symmetry, no frozen core, unrelaxed density, all-electron cc-pCVDZ on C,
N or O and cc-pVDZ on H. The generator supplies every orbital shell
and the PySCF AutoAux fitting basis explicitly, overriding both basis
names on the command line. TCutPairs, TCutPreScr, TCutMKN and TCutDO
are zero. We use the final correlated tensor blocks, after the SCF
blocks. The labels $i,j$ refer to doubly occupied orbitals, $p$ to the
alpha SOMO. IP and IJ in the tables are ORCA's printed counts of PNOs.

Changing only TCutPNO from 0 to $10^{-11}$ gives the following results.
Energies are in microhartree and $A$ in MHz. The last column is the
largest absolute isotropic change over all nuclei.

| System | IP at 0 | IP at positive cut | Initial Viab loss | Final energy change | Max change in $A_{\rm iso}$ |
|---|---:|---:|---:|---:|---:|
| NH₂ | 96 | 56 | 819.5087 | +290.754093 | 1.4950 |
| CH₃, planar | 116 | 64 | 577.9328 | +369.003078 | 2.8814 |
| CH₃, out of plane | 116 | 114 | 0.0049 | +0.224344 | 0.0067 |
| H₂CO⁺ | 273 | 212 | 322.6946 | +94.946157 | 0.2473 |

The third row breaks the mirror symmetry and uses slightly unequal C–H
bonds. This is a useful negative control. The fourth row has two heavy
atoms and occupied orbitals with different reflection properties.

## Which pair channel is lost?

[The independent projection](../benchmarks/dlpno_hfc_projection.py)
forms complete virtual MO blocks directly with an auxiliary Coulomb
metric solve. It shares the spin-block QRO and Boys routines with the
energy driver. Its integrals, pair-density formation, spin resolution
and energy projection do not call the DLPNO or HFLD pair builders.
Core and valence occupied orbitals are localized separately.

The starting point is Appendix B, especially Eq. (B2), of
[Saitow et al., JCP 146, 164105 (2017)](https://pubs.aip.org/aip/jcp/article/146/16/164105/195109/A-new-near-linear-scaling-efficient-and-accurate).
The authors explicitly identify cancellation of the triplet contribution
there. In the [one-SOMO reduction](HFLD_NEV.md), diagonalize
$F=(F^\alpha+F^\beta)/2$ over the external space to obtain $\epsilon$.
Take $f_i=F_{ii}$ in the localized basis and define

\[
 K_{ab}=(ia|pb),\qquad
 t_{ab}=\frac{K_{ab}}{f_i+F^\alpha_{pp}-\epsilon_a-\epsilon_b},
 \qquad c_a=\frac{(ip|pa)-F^\alpha_{ia}}{f_i-\epsilon_a}.
\]

Writing $A=t+t^T$ and $B=t-t^T$, the density and initial external
energy have different supports. The colon in the equation denotes the
Frobenius product.

\[
 D_{ip}=\tfrac12AA^T+\tfrac23cc^T,\qquad
 E_{\rm Viab}=(2K-K^T):t
 =\tfrac14(K+K^T):A+\tfrac34(K-K^T):B.
\]

In particular, a vector annihilated by $A^T$ and $c^T$ can have
nonzero contraction with $B$. Project both factors in each energy
product with the retained eigenvectors $Y$ by $M\mapsto Y^TMY$.
One added SOMO per pair accounts for the printed IP counts. The core
ratio of 0.01 in this diagnostic is printed by the ordinary native
calculation. It is separate from the treatment of singles or any
HFC-specific preset.

For planar NH₂ and CH₃, the numerical reflection operator in spherical
AOs gives even $i$ and odd $p$ for each pair. In virtual parity blocks
$K$ and $t$ are off diagonal, so
$\mathrm{rank}(D_{ip})\le 2\min(n_+,n_-)+1$. Both examples saturate
this bound in all four pairs. NH₂ has $(17,6)$ and retains 13 of 23
external directions. CH₃ has $(21,7)$ and retains 15 of 28. A trace of
one can coexist with large discarded antisymmetric amplitudes. H₂CO⁺
has a different parity pattern and the same simple bound need not apply.

| System | Independent Viab loss | Independent / native αα | Independent / native αβ |
|---|---:|---:|---:|
| NH₂ | 819.507016 | 550.287069 / 550.2882 | 347.471653 / 347.4726 |
| CH₃, planar | 577.933495 | 387.828970 / 387.8285 | 205.594337 / 205.5938 |
| CH₃, out of plane | 0.004938 | 0.003315 / 0.0033 | 0.001619 / 0.0016 |
| H₂CO⁺ | 322.694679 | 215.985302 / 215.9853 | 129.775414 / 129.7754 |

All entries are losses in microhartree. The last two columns use
spin-diagonal UMP2 denominators in the same virtual basis. The αα
numerator is $K-K^T$ with the energy factor 1/2. The βi, αp excitation
includes $p$ on the beta virtual side. The ββ loss vanishes. The spin
sum can differ from Viab because the denominators and partially
internal channels differ.

The projected singlet contribution changes by less than
$2\times10^{-12}$ Eh in all four systems. Augmenting $Y$ by the column
space of $B$ using an SVD recovers Viab within $5\times10^{-17}$ Eh,
without fitting a weight to $B$. This is a diagnostic for the initial
pair energy only.

## Additional native controls

Each row changes one setting from the $10^{-11}$ run. The change in
final energy always uses the zero-cut run as baseline.

| System | Setting | IP | IJ | Viab loss (µEh) | Final change (µEh) | Heavy-atom $A_{\rm iso}$ (MHz) |
|---|---|---:|---:|---:|---:|---:|
| NH₂ | TCutPNO 1e−14 | 56 | 383 | 819.5087 | +290.538656 | 18.0705 |
| NH₂ | TCutPNOSingles 0 | 56 | 377 | 819.5087 | +290.718145 | 18.0749 |
| NH₂ | TScalePNO_Core 0 | 66 | 384 | 806.0526 | +298.601139 | 18.0925 |
| CH₃ | TCutPNO 1e−14 | 64 | 464 | 577.9328 | +368.755304 | 70.7660 |
| CH₃ | TCutPNOSingles 0 | 64 | 455 | 577.9328 | +368.944974 | 70.7770 |
| CH₃ | TScalePNO_Core 0 | 77 | 464 | 563.7009 | +376.207994 | 70.8497 |

Restoring only the core pair in the independent IP calculation predicts
806.050871 and 563.701644 µEh. Restoring the core spaces in ORCA
reduces the initial loss but increases the final energy difference.
The IP deficit persists when IJ is complete, and a smaller singles
threshold alone leaves the printed initial loss unchanged.

The orbital treatment also matters. Using average-Fock QROs yields
819.401289 and 576.670483 µEh for NH₂ and planar CH₃. Keeping spin-block
QROs but localizing the core with the valence instead gives 828.298458
and 585.035792 µEh. Both interventions preserve a large IP contribution
and degrade agreement with the native values. They do not remove the
reflection constraint.

## Limits on inference about the final density

[The second control](../benchmarks/dlpno_hfc_pair_cc.py) imposes the IP
restriction on conventional all-electron PySCF UCCSD. Both the residual
before Jacobi division and the trial update after division are projected
for αα and αβ IP doubles. All other amplitudes remain free. One column
uses the raw CC energy. A second subtracts the independently computed
diagonal-denominator UMP2 loss. A fixed-orbital, fixed-projector central
spin field at two step sizes gives the corresponding contact derivatives.
The steps are $1.5\times10^{-4}$ and half that, divided by the maximum
absolute AO contact matrix element when that value exceeds one.
The heavy-atom results change by at most 0.000011 MHz across steps.

| System | IP-only CC change (µEh) | With UMP2 correction (µEh) | IP-only contact (MHz) | With correction (MHz) | Native contact (MHz) |
|---|---:|---:|---:|---:|---:|
| NH₂ | +1126.954 | +229.195 | 16.10605 | 16.05020 | 18.0710 |
| CH₃ | +956.903 | +363.480 | 65.17318 | 65.00903 | 70.7623 |

Energy changes in these two columns are relative to unrestricted-space
UCCSD in the same calculation. Even with the UMP2 correction, the
projected energies differ from the positive-cut native results by
−61.55 and −5.53 µEh. The contacts also differ. The restrictions on
other pairs, singles, and treatment of corrections in a density may
matter. Agreement on the initial loss does not uniquely determine a
later CC or property implementation. No inference about private code
or the [2018 HFC presets](https://doi.org/10.1063/1.5027114) is needed
for the projection result.

## Zero-cut absolute comparisons

Here the native calculation has TCutPNO exactly zero. The local solver
uses the full PNO option and spin-block QROs. Each entry is a maximum
absolute discrepancy over all applicable atoms and Cartesian components.
The two CH₃ calculations differ in geometry as specified above.

| System | Local driver | Energy (Eh) | Isotropic HFC (MHz) | HFC matrix (MHz) | EFG matrix (a.u.) |
|---|---|---:|---:|---:|---:|
| NH₂ | CPU | 6.57e−9 | 0.000901 | 0.00105 | 1.73e−6 |
| NH₂ | A100 | 6.60e−9 | 0.000901 | 0.00105 | 1.73e−6 |
| CH₃, planar | CPU | 6.32e−9 | 0.00189 | 0.00221 | 3.87e−7 |
| CH₃, planar | A100 | 6.24e−9 | 0.00189 | 0.00221 | 3.88e−7 |
| CH₃, out of plane | CPU | 5.01e−9 | 0.00227 | 0.00257 | 6.15e−7 |
| CH₃, out of plane | A100 | 4.91e−9 | 0.00227 | 0.00257 | 6.15e−7 |
| H₂CO⁺ | A100, external reuse up to rank 64 | 1.19e−7 | 0.000884 | 0.000932 | 1.49e−6 |
| H₂CO⁺ | A100, external reuse up to rank 77 | 1.19e−7 | 0.000884 | 0.000932 | 1.49e−6 |

For NH₂ and both CH₃ structures CPU and A100 agree within 1.05e−10 Eh,
9.50e−7 MHz and 7.48e−10 a.u. in energy, HFC matrix and EFG matrix.
The conventional all-electron [PySCF UCCSD and Lambda
control](../benchmarks/dlpno_hfc_fields.py) for H₂CO⁺ gives
−113.905156303228 Eh and isotropic C, O and H couplings of
−102.496802, −36.249966 and 275.894084 MHz. ORCA gives
−113.905156422115 Eh and −102.4965, −36.2498 and 275.8932 MHz.

The two archived H₂CO⁺ local calculations agree with conventional UCCSD within
3.67e−12 Eh, 3.79e−8 MHz in the HFC matrix and 7.10e−11 a.u. in
the EFG. Their disagreement with native ORCA at zero cutoff is
larger. The initial Viab loss at positive cutoff does not explain
these zero-cut differences.

**Earlier resource boundary.** H₂CO⁺ has 46 AOs and 336 auxiliary functions.
A first full-space device run exhausted the 57,472 MiB host allocation
while other checks shared it. An isolated A100 repeat with the four
fused settings below obtained −113.905156303231 Eh for the parent
energy, 3.51e−12 Eh from conventional UCCSD. The host replay was in
CC iteration 34 near 12.1 GiB RSS. By 361 seconds the process reached
41.0 GiB. A 49 GiB guard stopped it at 49.30 GiB before the density
was available. Neither trial produced a local H₂CO⁺ tensor. These are
host RSS measurements and cannot establish a device memory limit.
The [memory audit](DLPNO_HFC_MEMORY.md) isolates the packing and
upload peaks. With early ring reduction and staged uploads the new
rank-64 and rank-77 runs finished at 33.25 and 25.62 GiB peak host RSS.

## Reproduction

The first five commands need no ORCA installation. The last command
writes and runs new inputs in fresh subdirectories. Use a scratch
directory with sufficient space and an absolute ORCA 7.0.0 executable
path. Omit the executable to parse existing results. The parser checks
each full input, the program version and normal termination.

~~~bash
python -m benchmarks.dlpno_hfc nh2 ch3 ch3_pyramidal --driver cpu
python -m benchmarks.dlpno_hfc nh2 ch3 ch3_pyramidal --driver gpu
python -m benchmarks.dlpno_hfc h2co --driver canonical
python -m benchmarks.dlpno_hfc_projection
python -m benchmarks.dlpno_hfc_pair_cc
python -m benchmarks.dlpno_hfc nh2 ch3 ch3_pyramidal h2co --controls \
    --native "$SCRATCH/f05-native" --orca "$ORCA_PATH/orca" \
    --output "$SCRATCH/f05-native.json"
~~~

The projection benchmark also accepts `--mix-core` to localize the core
and valence together, `--core-ratio 0` to retain every core IP direction,
and `--qro-fock average` for the standard spin-average QRO choice.
For the local H₂CO⁺ runs use the [guarded commands](DLPNO_HFC_MEMORY.md#reproduction-and-checks)
in a separate allocation with enough host memory. The first two fused
settings lines there describe the earlier four-control trial.
