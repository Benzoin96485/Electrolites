# Ni²⁺ RAS orbital convergence with full spin blocks in ORCA 7.0.0

**Finding.** For the restricted spaces below, the automatic CAHF step in
ORCA 7.0.0 appears to use a *complete* active-space trace for a spin block
when its requested root count exactly equals the restricted dimension and
all weights within that block are equal. For an incomplete space the two
traces differ. The final CI recovers the requested restricted-space energy
**at those orbitals**, with an appreciable orbital gradient. Normal process
termination and the convergence message before this last CI are insufficient
checks of stationarity.

The evidence is from the standalone RAS-CASSCF driver on Ni²⁺, Linux
x86-64, one process, def2-SVP and exact integrals. This is separate from the
[forward ligand-field model](M4_AILFT_THREE.md) and its radial parameters.
No conclusion about another release, CI solver or other automatic averaging
paths follows from this example.

## Native control

```text
! def2-SVP VeryTightSCF NoFrozenCore NoSym
%maxcore 2500
%casscf
 nel 16 norb 9 mult 3,1 nroots 30,35
 refs RAS(16: 4 1 / 5 / 0 0) end
 trafostep exact
 etol 1e-11 gtol 1e-7
 maxiter 150
 ActOrbs unchanged
end
* xyz 2 3
Ni 0 0 0
*
```

The orbital order is 3s, 3p and 3d after five doubly occupied orbitals.
At most one hole is allowed in 3s+3p. In a basis of *two missing electrons*
the full triplet and singlet counts are $\binom92=36$ and $\binom{10}2=45$.
Remove configurations with both holes in the first four orbitals to get
$36-6=30$ and $45-10=35$. Blocks have equal weight 1/2 and each root within
a block has equal weight, per the [manual, `3.15.3](https://www.faccts.de/docs/orca/7.0/manual/contents/modelchemistries/CASSCF.html).

The first and last RAS iterations report occupations 1.84524 (four orbitals)
and 1.72381 (five). In either spin block there are $4\times5=20$
cross-shell hole pairs. Hence the expected number of holes in the first
four orbitals is $(20/30+20/35)/2=13/21$, giving precisely those occupations.
Iterations 2–7 report `Skipping CI` and `Solving CAHF` for both blocks and
**1.77778 in all nine orbitals**, as in a complete space with 16 electrons.
The gradient convergence message occurs at iteration 7. The finalizing
step includes an orbital ordering warning about the chemical semi-core
electron count. This warning also occurs in the controls. Iteration 8
recomputes the densities, changing the energy by −0.80026332 Eh.

Changing only `nroots` gives the following. All five rows print 30 triplet
and 35 singlet roots, converge before the final CI and terminate normally.
"Skipped" lists the multiplicities whose CI is replaced in intermediate
iterations, determined from the per-block messages. Energies are Eh and
the last column is the final orbital gradient norm in Eh/rad.

| Requested | Skipped | Before printing | After final CI | Final norm |
|---|---|---:|---:|---:|
| 30,35 | both | −1503.090645729 | −1503.890909049 | 0.06038822 |
| 30,36 | triplet | −1503.567730382 | −1503.891040967 | 0.02386934 |
| 31,35 | singlet | −1503.413906590 | −1503.890999204 | 0.03851152 |
| 31,36 | neither | −1503.891064117 | −1503.891064117 | 1.45e−7 |
| 100,100 | neither | −1503.891064117 | −1503.891064117 | 1.45e−7 |

**Practical control for this executable.** Request one extra root in
*each* saturated block. Check the warnings that ORCA reduced the counts
to the intended numbers of CSFs. Confirm the printed weights, the absence
of skipped CI solves, and the final recomputed gradient. The [manual,
`3.15.16](https://www.faccts.de/docs/orca/7.0/manual/contents/modelchemistries/CASSCF.html)
shows oversized root requests for saturation in two-shell fits. The
dependence of the intermediate algorithm on the *requested* count is an
experimental observation here. We found no explicit switch in the
CASSCF chapter or the [OPI 3.0 block description](https://www.faccts.de/docs/opi/3.0/docs/contents/api/opi/input/blocks/block_casscf/index.html).
In separate runs, `CAHF false`, `DoCAHF false` and `UseCAHF false` inside
`%casscf` all failed at input parsing as unknown identifiers. The
[SCF method CAHF](https://www.faccts.de/docs/orca/7.0/manual/contents/modelchemistries/hftype.html)
has a distinct purpose.

## Fixed-orbital tests

Use the final `calc.gbw` from 30,35, `NoIter Moread`, `ActOrbs unchanged`
and `maxiter 1`. Native ORCA calculations on the very same orbitals give

| Fixed-orbital CI | Energy / Eh | Gradient norm / (Eh/rad) |
|---|---:|---:|
| One hole, 30,35 | −1503.890909049014 | 0.06038822 |
| Complete, 36,45 | −1503.090645729034 | 3.20e−8 |

The second calculation omits the `refs` restriction. Each result reproduces
one of the two energies and gradients in the original run. For a further
native check rotate zero-based MOs 22 and 9 by $\pm\theta$ before the
single RAS-CI step. Reverse their order for the negative angle. The largest
printed gradient element is +0.02559810. The observed derivatives use
$[E(+\theta)-E(-\theta)]/(2\theta)$ with $\theta$ in radians.

| Positive angle | Positive rotation / Eh | Reverse rotation / Eh | Derivative / (Eh/rad) |
|---:|---:|---:|---:|
| 0.01° | −1503.890904486153 | −1503.890913421568 | 0.025598079 |
| 0.02° | −1503.890899732996 | −1503.890917603795 | 0.025598034 |

[Independent orbital gradients](M4_AILFT_ORBITAL.md) on the imported
Molden orbitals give +0.025598096 for this element and 0.060388221 for
the restricted norm. The complete-space norm is $3.32\times10^{-8}$.
For each of the first three rows of the root-count table, we reconstructed
two averages on that row's own final orbitals.

* Restricting both blocks reproduces the **final** ORCA energy.
* Using complete traces only for the skipped blocks reproduces the
  **intermediate** ORCA energy.

All six discrepancies are below $3\times10^{-9}$ Eh. The gradient norm
differences are below $2\times10^{-8}$ Eh/rad. The s,p to d gradient
contribution is below $10^{-9}$ in each case. The residual is already
present outside the active-active rotations. Continuing the restricted
optimization from the 30,35 orbitals takes five accepted steps to
−1503.8910641185 Eh, a further lowering of 0.15507 mEh. The fixed-MO
difference of 0.80026 Eh compares different traces and is **not** the
orbital relaxation energy.

## Other count and weight controls

* Complete CAS(16,9) with 36,45 roots also takes the shortcut. Before
  and after the last CI the energy agrees to the nine decimals printed.
* In the one-hole space, 10,15 roots leave both blocks incomplete.
  No skipped CI occurs. The energy is −1505.731893301 Eh. Reducing
  the permitted holes to **zero** at those same counts saturates both
  blocks. The penultimate and last energies become −1503.090645729 and
  −1505.729678441 Eh with a final gradient norm of 0.16930.
* RAS(14: 3 1 / 5 / 0 0) with 25,30 roots in eight orbitals has the
  same issue. The change is −0.51535 Eh and the final norm is 0.04104.
* Explicit weights of 7 for each triplet and 6 for each singlet preserve
  equal block totals of 210 and reproduce the default 30,35 result.
  Adding $10^{-5}$ to root 0 and subtracting it from root 1 in each
  block suppresses the skips. This last test **changes** the objective
  and only diagnoses sensitivity to within-block equality.

## Reproduce

[Stored numbers and three orbital matrices](../benchmarks/data/ailft_orbital_orca7.json)
can be replayed without ORCA. [The driver](../benchmarks/ailft_orbital_orca.py)
also writes the input decks and checks outputs. Run at the repository root
with `orca` and `orca_2mkl` from ORCA 7.0.0 on `PATH`. The three deliberate
keyword probes must fail at parsing. The extractor checks their messages.

```bash
python -m benchmarks.ailft_orbital_orca
d=$(mktemp -d "$SCRATCH/ni-ras.XXXXXXXX")
python -m benchmarks.ailft_orbital_orca --decks "$d"
for job in ras both high triplet singlet valence zero smaller full equal unequal
do
    (cd "$d/$job" && orca calc.inp > calc.out 2>&1) || exit 1
done
for job in ras triplet singlet
do
    (cd "$d/$job" && orca_2mkl calc -molden) || exit 1
done
for job in fixed unrestricted pos1 neg1 pos2 neg2
do
    cp "$d/ras/calc.gbw" "$d/$job/seed.gbw"
    (cd "$d/$job" && orca calc.inp > calc.out 2>&1) || exit 1
done
for job in CAHF DoCAHF UseCAHF
do
    (cd "$d/$job" && orca calc.inp > calc.out 2>&1) && exit 1
done
python -m benchmarks.ailft_orbital_orca --collect "$d" --data "$d/result.json"
```
