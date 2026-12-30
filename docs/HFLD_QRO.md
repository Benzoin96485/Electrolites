# Frozen-core QROs in open-shell HFLD

This F04 check revisits the OH singles residual in
[the earlier two-fragment controls](M3_HFLD_LED.md#wateroh-and-larger-systems).
It separates a frozen-orbital choice from a second source of error due to
PNO truncation. All signed errors below are Electrolites minus ORCA 7.0.0.

## Selecting the orbitals

```python
from benchmarks.hfld_qro import inputs
from electrolites.hfld import HFLD

mf, groups, cuts = inputs('heoh')
d = HFLD(mf, groups, qro_fock='spin_blocks', strong_model='pair_domain',
         reference='scf', uhf_stability=None, **cuts)
d.kernel()
print(d.excitations.singles, d.weak, d.e_corr)
print(d.interaction([0, 0]).e_int)
```

The default `qro_fock='average'` preserves the earlier results. The optional
`'spin_blocks'` setting requires a real unrestricted density with the
molecular alpha and beta electron counts and at least as many alpha as
beta electrons. Pass the same keyword to
`electrolites.dlpno.ref_uhf.qro(mf)` for the orbitals alone, or to
`CPUUDLPNO(mf, reference='qro', ...)` and the UHF DLPNO energy drivers.
For an optimized ROHF reference keep the original orbitals.

In [LED](M2_LED.md), `DLPNO_CCSD_T(mf, led=True, fragments=groups,
qro_fock='spin_blocks')` passes the same convention to automatic
open-shell monomers, including the polar projection used for the
checked Boys start. Closed-shell fragments keep their RHF setup.
`led.interaction` rejects explicit open-shell monomers or snapshots
made with the other convention. [DID controls](M3_ADLD_DID.md) test
the resulting orbital shapes on the full grid.

HFLD always uses the QRO determinant for correlation on a UHF input.
The independent `reference` keyword controls the additive energy.
`'scf'` adds dispersion to UHF, while `'qro'` uses QRO for the complex
and the open-shell isolated fragments. The singles contribution to the
intermediate CC energy occupies the diagonal of `excitations.pairs`.
Only the inter-subsystem dispersion terms enter `e_corr`, consistent
with [Altun, Neese and Bistoni, JCTC 18, 2292 (2022), §2](https://doi.org/10.1021/acs.jctc.1c01295)
and the [ORCA 7 HFLD manual](https://www.faccts.de/docs/orca/7.0/manual/contents/spectroscopyproperties/hfld.html).

## Determining the spin convention

Diagonalize the spin-summed UHF density in the orthonormal AO metric.
Partition the descending natural orbitals at the beta and alpha electron
counts. A degeneracy **inside** any block leaves its projector invariant.
The new option rejects a gap below 1e−8 across either boundary. Within
the three blocks, diagonalize the following operators of the original UHF
solution in order of increasing eigenvalue.

| Block | Operator for spin_blocks | Operator for average |
|---|---|---|
| Doubly occupied | Fβ | (Fα + Fβ)/2 |
| Singly occupied | (Fα + Fβ)/2 | (Fα + Fβ)/2 |
| Virtual | Fα | (Fα + Fβ)/2 |

The occupied projectors, total QRO determinant energy and the subsequent
spin-dependent Fock operators built from that determinant are unchanged.
A frozen subset of the first block can have a different projector. This
also changes the active occupied space available to singles. In the
nonfragmented open-shell adjoint the frozen/active rotation now
differentiates the same UHF Fβ in this mode. The existing Sylvester solve
only needs a gap **between** frozen and active orbitals. Fragmented HFLD
gradients remain unavailable.

The block assignment is an independent reconstruction from ORCA files.
[Saitow et al., JCP 146, 164105 (2017), §II](https://doi.org/10.1063/1.4981521)
allows QRO references but does not establish this choice. The full text
of [Neese (2006)](https://doi.org/10.1021/ja061798a) remained unavailable
for this audit.

For each native input export the converged UHF orbitals Cσ, eigenvalues
εσ and overlap S from the GBW, and the spatial orbitals Q and energies
from the QRO file. The benchmark forms Bσ = Qᵀ S Cσ and reconstructs
Fσ in this frame as Bσ diag(εσ) Bσᵀ. The off-block Frobenius norm of
the spin-summed density is at most 2.30e−14 over five frozen-core runs.
The chosen operators have off-diagonal Frobenius norms below 9.5e−10 Eh
and diagonal errors below 6.1e−10 Eh in every block. The spin average
in the doubly occupied and virtual blocks instead gives off-diagonal
norms above 0.02 and 0.06 Eh. A doublet alone cannot determine the
singly occupied rotation. The two singly occupied orbitals of triplet
He···CH₂ give 7.86e−4 Eh with either separate spin and 5.73e−16 Eh
with the average. The all-electron jobs serve as energy controls only.
Their saved doubly occupied orbitals have undergone further localization.

## Energy controls

The calculations use def2-SVP and def2-SVP/C, direct UHF for the native
reference and a converged ROHF start for PySCF UHF. The original small
cutoffs, Boys localization and pair-domain model are held fixed.
Values are in µEh. The last two columns use spin_blocks.

| Contact | Singles, average | Singles, spin_blocks | Strong doubles | Dispersion |
|---|---:|---:|---:|---:|
| He···OH | +1.256079 | +0.018479 | +0.019260 | +0.010177 |
| H₂O···OH | +1.252653 | −0.020662 | +0.117075 | +0.047314 |
| He···NH₂ | +1.253002 | +0.028238 | +0.018875 | +0.002273 |
| He···CH₂ | +1.363274 | +0.028261 | +0.058217 | +0.032907 |
| He···OH, all electrons | | +0.018245 | +0.003522 | +0.010592 |
| H₂O···OH, all electrons | | −0.012812 | −0.242863 | +0.038330 |
| He···NH₂, all electrons | | +0.030275 | −0.016752 | +0.001078 |

The shift accounts for the approximately 1.25 µEh OH singles residual.
The remaining differences still exceed the earlier 10 nEh criterion for
some components. In a separate reversed-spin check, diagonalizing Fα in
the doubly occupied He···OH block increased the error to +2.533742 µEh.
Changing only the virtual rotation after selecting the Fβ core changed
the singles by less than 1e−6 µEh.

At normal cutoffs the water–OH error in singles decreases from +1.617374
to +0.346067 µEh. Weak dispersion and total dispersion still differ by
−8.869933 and −69.964158 µEh. Either setting TCutPairs to zero or
enabling UseFullLMP2Guess in the native input preserves its weak and
total dispersion. Removing DO and MKN screening changes the computed LD
error by less than 0.001 µEh. Changing only the PNO cutoff to zero
(with the initial PNO cutoff also zero in Electrolites) reduces the error
to +0.047882 µEh. This isolates the PNO issue from core selection.
The [doublet NEV-PNO model](HFLD_NEV.md) addresses the normal-cutoff
case and tracks energy contributions from empty virtual spaces.

Independent CPU and A100 solves at spin_blocks agree to 2.6e−11 Eh over
all eleven reported terms for ten frozen-core cases. The three
all-electron cases agree to 9.1e−9 Eh, with the largest discrepancy
in directed transfer for water–OH. The CPU path uses CPUUDLPNO with
curvature-checked Boys minima. The GPU path uses the ordinary HFLD
driver with boys_checked. The orbital tests also exercise a GPU4PySCF
density directly. A frozen-core CH₂⁺/STO-3G DLPNO-CCSD gradient on the
geometry of the open-shell gradient benchmark gives −0.02409318029
Eh/bohr for the first H z coordinate. Fresh energy differences at
4e−4, 2e−4 and 1e−4 bohr differ by 6.1e−9, 1.6e−9 and 1.1e−10 Eh/bohr.

## Reproduction

The [native archive](../benchmarks/data/hfld_qro_orca7.json) stores the
parsed energies and orbital checks. The driver generates each input from
the original LED controls, including the new held-out structures.
Use an empty scratch directory for a new native run.

```bash
names="heoh water_oh_limit henh2 hech2 heoh_all water_oh_all henh2_all"
names="$names water_oh_fixed pairs nodo pno lmp2 normal_tight normal_loose"
python -m benchmarks.hfld_qro $names --native "$SCRATCH/hfld-qro" \
    --orca "$ORCA_PATH/orca" --backend none --output "$SCRATCH/native.json"
CUDA_VISIBLE_DEVICES='' python -m benchmarks.hfld_qro heoh water_oh_limit henh2 hech2
python -m benchmarks.hfld_qro $names --backend gpu --mode spin_blocks
python -m pytest -q tests/test_hfld_qro.py tests/test_hfld_qro_gpu.py
```

Omit `--orca` to read an existing native directory, or omit both
`--native` and `--orca` to compare to the archive. The `lmp2` case
changes a native-only flag. Electrolites already uses iterative LMP2
for this model.
