# Pre-merge regression on 24 historically successful DFT labels

All three arms accepted the 24 historical successes. The 24 matched main and adaptive labels
passed both cross-run tolerances. Their largest energy and force-component differences were
9.09e-12 Eh and 3.84e-08 Eh/Bohr. The lowest occupied-space singular value exceeded
0.99999999. The largest absolute change in ⟨S²⟩ was 1.32e-08. The original production
energies and forces also agreed with all 24 current main labels within the cross-run
tolerances.

| Arm | Accepted / 24 | Outer iterations, total | GPU-hours | Median time per attempt (s) | GPU-seconds per accepted label |
| --- | ---: | ---: | ---: | ---: | ---: |
| Main | 24 | 1,763 | 0.560 | 63.8 | 84.0 |
| Research, disabled | 24 | 1,699 | 0.542 | 59.6 | 81.3 |
| Research, enabled | 24 | 1,405 | 0.751 | 105.2 | 112.6 |

The enabled arm consumed 34.1% more synchronized worker time than main across this panel.
For the gas-phase nonmetal triplet (08), it reduced the iteration count from 190 to 73. For
the solvated Pd quintet (23) the count fell from 152 to 68. The enabled arm used 20.3% fewer
outer iterations in total. Wall times also include the full-response stability checks and
analytic gradients.

| Comparison on matching occupied spaces | Pairs | Max abs. ΔE (Eh) | Max force difference (Eh/Bohr) | Max abs. Δ⟨S²⟩ |
| --- | ---: | ---: | ---: | ---: |
| Main vs. Research, disabled | 24 | 1.27e-11 | 9.34e-08 | 9.2e-09 |
| Main vs. Research, enabled | 24 | 9.09e-12 | 3.84e-08 | 1.32e-08 |
| Research, disabled vs. Research, enabled | 24 | 9.09e-12 | 7.75e-08 | 2.24e-08 |

## State checks

The largest independently rebuilt orbital-gradient norm among accepted adaptive labels was
9.56e-09. The smallest accepted full-response internal curvature was 0.0084855 on case 15,
with a Davidson residual norm of 0.00091. Two additional stability calculations on
unmodified main checkpoints gave 0.031687 for case 08 and 0.028754 for case 23. Both agreed
with the adaptive results at the displayed precision. These checks used independent
processes and the same full-response stability implementation.

## Cold-repeat control on the solvated Cu singlet

Case 17 (707 AOs, ε = 1.5) passed all three primary runs. Main and disabled required
different iteration counts (83 and 49). Two pairs of additional native cold starts examined
that difference. Following a rejected repeat, two further triplets included the adaptive
arm. The first two pairs shared a single GPU and the two triplets shared a second GPU. Four
final native pairs on a single four-GPU node fixed the Python hash seed to 0, used one GPU
per pair, and counterbalanced arm order. Each repeat started from MINAO.

| Run | Main cycles | Disabled cycles | Enabled cycles |
| --- | ---: | ---: | ---: |
| Primary | 83 | 49 | 48 |
| Repeat 1 | 57 | 45 (rejected) | — |
| Repeat 2 | 50 | 44 (rejected) | — |
| Repeat 3 | 53 | 52 | 67 |
| Repeat 4 | 52 | 45 (rejected) | 69 |
| Repeat 5 | 44 (rejected) | 44 (rejected) | — |
| Repeat 6 | 46 | 49 | — |
| Repeat 7 | 44 (rejected) | 56 | — |
| Repeat 8 | 65 | 54 | — |

Across these additional cold starts, main accepted 6/8, disabled accepted 4/8 and adaptive
accepted 2/2. All accepted repeat labels matched their primary arm in energy and force. The
rejected repeats reached the native DIIS criteria. GPU4PySCF 1.8.1 then applied its extra
diagonalization (triggered by the numeric level shift of zero), whose built-in convergence
test uses a relaxed energy-or-gradient condition. The returned orbital gradients were
1.05e-08–1.09e-08, above the production threshold of 1e-8. The worker withheld the nuclear
gradients in each case.

Main independently rebuilt the densities from the first two disabled rejections and
reproduced both above-threshold gradients. The occupied-space minimum singular value
exceeded 0.99999999 in every cold repeat, and ⟨S²⟩ was zero throughout. The 4 rejected
checkpoints examined and the accepted primary main checkpoint had lowest internal curvatures
of +0.375479 at the displayed precision. Main and the disabled branch activated the same 51
patches. Method resolution and fingerprints matched for 22 native SCF entry, iteration and
state-evaluation methods on the production Cu object.

In fixed-seed pair 5, the main and disabled arms independently stopped after 44 cycles on
the same GPU. Their rebuilt gradients were 1.05228e-8 and 1.05231e-8 respectively. Cold
starts on both revisions independently reproduced the native threshold rejection. The
adaptive worker accepted all three cold starts on this input under the original gates. The
repeat counts describe this near-threshold geometry. Estimating failure rates requires a
production-distribution cohort.

## Frozen inputs and comparison

The source cohort contained 4,257 successful production jobs. Within each of the eight
combinations of d-block presence, spin treatment and environment, the inputs were ordered by
AO dimension and split into thirds. A seeded hash of the production inventory ID selected
one geometry per third. The panel contains 12 RKS and 12 UKS inputs, 12 with d-block
elements and 12 without, and 12 in vacuum and 12 in C-PCM. The 24 geometry hashes are
distinct and exclude the earlier recovery and plateau panels. The manifest was frozen before
the first comparison (SHA-256
`b0bc84577d5a17cf82133d4709e09b3a795d6a1cd6cde371c4d7601c304f7d91`). The sample spans
224–950 AOs, including five inputs above 800 AOs. Seven use effective core potentials.

Each geometry underwent three cold starts from MINAO, in separate processes on the same
A100-SXM4-80GB. The six possible arm orders each occurred four times. The native arm used
main at `5298f0a181659a7c5fd5346119fcb1e8e2c6261c`. The other two used
`fa3e37ce4d925dbf95ee538817287c080187b4f8` with the adaptive switch unset or enabled. All
three called the production Enerzyme labeling entry point with the original input, using
PySCF 2.13.0 and GPU4PySCF 1.8.1. The harness verified molecular input and geometry hashes,
orbital and auxiliary basis provenance, electron counts, the intended patch set and the
saved checkpoint hashes.

Every job used ωB97M-V/def2-TZVPD, density fitting with def2-universal-jkfit, level-3 XC and
VV10 grids, a full-density Fock build, and the original charge, multiplicity and solvent.
The SCF budget was 200 outer iterations, with energy and orbital-gradient tolerances of
1e-12 Eh and 1e-8. The labeling worker independently checked the fresh orbital gradient and
generated an analytic nuclear gradient with grid and auxiliary-basis response for each
accepted label. The adaptive arm also required integer occupations, the target electron
counts, both its energy checks, and a resolved internal-stability result including VV10 and
static solvent response where applicable. Stability refers to the input RKS or UKS
variational space at fixed spin populations.

For two accepted labels, the prespecified tolerances were an absolute energy difference of
at most 1e-8 Eh and a largest Cartesian force-component difference of at most 1e-6 Eh/Bohr.
The magnitude of a force difference equals the corresponding gradient difference. The state
comparison used the singular values of the occupied-orbital overlap in the original AO
metric (`C_occ,A† S C_occ,B`), separately by spin, together with the change in ⟨S²⟩. The
electronic-state screen for this panel was a minimum singular value of 0.999 and |Δ⟨S²⟩| of
at most 0.001. All numerical differences are retained in the data.

Timings cover the synchronized worker call including the analytic gradient on success. The
per-arm timings exclude process startup, post-run diagnostics and separate curvature
calculations. Each arm used one GPU. The primary allocation reserved eight GPUs for 17 min
57 s (2.393 allocated GPU-hours). The equal weights across the eight chemistry strata
measure the cost on this panel. A production cost projection requires the frequencies and
runtimes in the intended queue.

## Per-geometry outcomes

| # | Inventory ID (prefix) | d-block element | Charge | Mult. | Solvent ε | AOs | Main cycles | Disabled cycles | Enabled cycles |
| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 01 | `bf0cbfc8b4ba` | — | 0 | 1 | gas | 353 | 26 | 26 | 26 |
| 02 | `e4346cb5f1e1` | — | 1 | 1 | gas | 706 | 27 | 27 | 28 |
| 03 | `44d735bbe30c` | — | -2 | 1 | gas | 811 | 32 | 34 | 36 |
| 04 | `6b2bfcc2d2b3` | — | 0 | 1 | 2.0 | 224 | 26 | 26 | 26 |
| 05 | `266620c124bc` | — | 0 | 1 | 16.0 | 414 | 27 | 27 | 27 |
| 06 | `6e50f0d6a4ee` | — | 0 | 1 | 4.0 | 876 | 33 | 30 | 33 |
| 07 | `938291db1fd4` | — | 0 | 2 | gas | 260 | 72 | 72 | 72 |
| 08 | `9026f62be4ea` | — | 0 | 3 | gas | 613 | 190 | 189 | 73 |
| 09 | `733fa5241446` | — | 0 | 2 | gas | 733 | 66 | 68 | 68 |
| 10 | `007a3f8a8e17` | — | -2 | 2 | 1.5 | 361 | 78 | 78 | 78 |
| 11 | `126bf2bb64cb` | — | 0 | 2 | 16.0 | 577 | 32 | 43 | 34 |
| 12 | `b931e31286b6` | — | 2 | 2 | 4.0 | 823 | 88 | 88 | 96 |
| 13 | `9edba547e045` | Cu | 0 | 1 | gas | 616 | 34 | 30 | 38 |
| 14 | `2fb166e1c12f` | Pt | 0 | 1 | gas | 678 | 61 | 58 | 60 |
| 15 | `2217f80051d7` | Os | 0 | 1 | gas | 950 | 88 | 79 | 81 |
| 16 | `d61b37410bf3` | Ag | 0 | 1 | 4.0 | 609 | 37 | 34 | 39 |
| 17 | `e8b89876e5c1` | Cu | -1 | 1 | 1.5 | 707 | 83 | 49 | 48 |
| 18 | `969ed0b898eb` | Zr | 4 | 1 | 200.0 | 839 | 143 | 141 | 73 |
| 19 | `a6e076202ecb` | Fe | 3 | 6 | gas | 512 | 33 | 33 | 34 |
| 20 | `3ab8a791b70e` | V | 2 | 2 | gas | 751 | 135 | 123 | 92 |
| 21 | `f680e21a7352` | Tc | 1 | 3 | gas | 773 | 101 | 94 | 117 |
| 22 | `d056e0314caf` | Tc | 0 | 4 | 16.0 | 599 | 66 | 65 | 63 |
| 23 | `8aad4a70fe0c` | Pd | 4 | 5 | 80.0 | 701 | 152 | 150 | 68 |
| 24 | `f24f78e014a0` | Fe | 3 | 6 | 16.0 | 769 | 133 | 135 | 95 |

Full inventory and input hashes, cross-run differences, state-overlap diagnostics, stage audits, cold repeats and fixed-density checks are in the [machine-readable results](../benchmarks/data/scf_positive24_20261205.json).
