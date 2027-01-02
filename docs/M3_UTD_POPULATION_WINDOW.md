# Spin-specific TDA and TD population windows

[Excited-state populations](M3_EXCITED_POPULATION.md) support two
independent lists of occupied and virtual orbitals and a pair mask per
spin. The solver retains a single coupled spin-conserving eigenproblem.
The alpha and beta spaces can have different sizes and orders. A mask
can even exclude every excitation of one spin. The corresponding
ground-state orbitals still relax.

```python
from pyscf import gto, scf
from electrolites import excited_population as ep

mol = gto.M(atom='N 0 0 -.1; H .03 .801 .547; H 0 -.821 .529',
            basis='6-31g', spin=1, verbose=0)
mf = scf.UHF(mol).run(conv_tol=1e-12, conv_tol_grad=1e-9)
td = mf.TDHF().set(nstates=3, conv_tol=1e-9)
roots = ep.solve_window(td, occupied=([4, 2], [3, 1]), virtual=([5, 9], [6, 7, 4]),
                        pair_mask=([[True, False], [True, True]],
                                   [[True, False, True], [False, True, True]]))
p = ep.analyze(roots, state=1, relaxed=True)
print(p['window']['pairs_by_spin'])
print(p['mulliken']['charges'], p['mulliken']['spin'])
```

The example retains three alpha and four beta pairs. The N atom has
Mulliken charge −0.697879 e and spin population 0.982686.

## Inputs and scope

* Each selection is an (alpha, beta) pair. Indices are zero-based
  absolute MO numbers. A boolean `pair_mask` is in list order. `None`
  leaves that spin unrestricted for the corresponding option. The
  combined selection must be nonempty.
* Instead of occupied and virtual lists, use inclusive bounds such as
  `orbwin=((2, 4, 5, 9), (1, 3, 4, 8))`. The last three bounds of
  each row can use −1 for HOMO, LUMO and last virtual respectively.
* Pass a fresh UHF or UKS TDA or full X,Y driver. For pure density
  functionals request the two-channel TDDFT action. Dense and iterative
  solvers are supported. State numbers start at one.
* Use real canonical molecular orbitals with occupied MOs first in each
  spin. Relaxation needs both complete bases, spherical AOs, conventional
  integrals, positive gaps and a converged, isolated root. The same XC
  restrictions as in [unrestricted populations](M3_EXCITED_POPULATION.md#relaxed-unrestricted-states)
  apply. Vacuum calculations can use [scalar ECPs](M3_EXCITED_POPULATION_ECP.md).
  All-electron [LR-C-PCM](M3_UTD_CPCM.md) can use Gaussian or point solute
  potentials, equilibrium or optical response.
* Native PySCF frozen masks retain their existing response path.
  The population calls also accept projected roots from `cis_d` and
  `dh_td`, including the GPU frozen-core projection. Only the parent
  excitation enters. Spin flip, localization, shifts, doubles corrections
  and discrete changes of selection are outside the model.

`window` includes `occupied`, `virtual`, `pair_mask`, `pair_count` and
`pairs_by_spin`. With `relaxed=True` the spin sub-dictionaries `alpha`
and `beta` give individual rotation norms, minimum gaps between different
selections and the excluded residual. The global `root_residual` tests
only retained pairs. `window['canonical_residual']` checks the complete
Fock operator including the static solvent. Tolerances are 1e-6 Eh for
the Fock matrix and 1e-7 Eh for gaps between inequivalently selected
same-occupation orbitals.

## Canonical rotations

For each spin embed the retained X,Y amplitudes in their full arrays.
Set `P = (X+Y)ᵀ` and `M = (X−Y)ᵀ`. The spin sum of `〈P,M〉` is one.
Evaluate the two residuals with the **coupled** kernel. Average the
channels for TDA, then project each residual onto excluded pairs of
that spin. The [canonical rotation derivation](M3_TD_WINDOW_GRAD.md#canonical-rotation-derivative)
applies separately to the rows and columns of each spin mask.

The unrestricted Lagrangian contains one half of each quadratic form
per spin. For `B_o = R_Pᵀ P + R_Mᵀ M` and `B_v = R_P Pᵀ + R_M Mᵀ`
this gives the symmetric density term

```text
D_ij = (B_ij − B_ji) / (2 (ε_j − ε_i))
```

for inequivalent orbital selections, zero otherwise. The two spins
have distinct D matrices. Both enter the common adjoint source before
solving for all occupied–virtual rotations. If a spin retains no pairs,
its direct transition density vanishes and the induced orbital response
can still be nonzero. In the closed-shell limit the two spin
contributions recover the spatial result for both singlets and triplets.

## Numerical checks

The [CPU tests](../tests/test_utd_population_window.py) compare
rectangles to independently built unrestricted A,B matrices with
complementary frozen indices, permute nonrectangular masks and reproduce
all eight singlet and triplet roots of a four-pair closed-shell limit.
Eleven cases test a common atom field and opposite spin fields with
independent SCF and TD solves at ±h and ±h/2. The operator is a
Mulliken, Löwdin or integrated Hirshfeld weight at fixed geometry.
Metric overlaps of normalized transition densities exceed 0.999.
Checks include UHF, PBE, PBE0 and TPSS, a completely masked beta sector,
vacuum, two LR solvent regimes, point solute potentials, a synthetic
scalar ECP and TeH₂⁺.

The outer field is 4e-5 au, reduced to 4e-6 for the narrow TeH₂⁺
selection. The largest fourth-order errors in the charge and spin
derivatives are 8.71e-8 and 1.84e-8 electrons. Eight independent
[A100 tests](../tests/test_utd_population_window_gpu.py) recompute
orbitals, dense and iterative projected roots, orbital relaxation and
all partitions. The largest array difference after root-phase alignment
is 5.57e-11 against CPU.

## ORCA field comparisons

The [104 ORCA 7.0.0 jobs](../benchmarks/data/utd_population_window_orca7.npz)
use UHF/def2-SVP, conventional J and K, `NoFrozenCore`, `EnGrad`,
`KeepDens` and `UPop true`. Each of eight centers adds twelve uniform
fields at ±5e-5 and ±2.5e-5 au along three axes. The lowest root is
followed across the stencil. The [extractor](../benchmarks/utd_population_window.py)
checks the printed windows, total energy, root number, multiplicity
label, dominant pair, field and origin. The smallest normalized
AO-metric overlap of excited-minus-ground unrelaxed spin densities is
0.999853. The smallest reported gap is 0.000721 Eh. Final SCF orbital
gradients are below 1.61e-9, and all final printed Davidson residuals
are below 1e-10.

| System | Selection | Alpha bounds | Beta bounds | Roots |
|---|---|---|---|---:|
| NH₂ | Both ends | 2,4,5,9 | 1,3,4,8 | 16 |
| NH₂ | Omit first virtual | 3,4,6,9 | 2,3,5,8 | 9 |
| TeH₂⁺ | Both ends | 10,12,13,17 | 9,11,12,16 | 16 |
| TeH₂⁺ | Omit first virtual | 11,12,14,17 | 10,11,13,16 | 9 |

The TeH₂⁺ core removes 28 electrons. For the charged molecule we
translate the printed dipole from the reported electric origin to the
coordinate origin of the field. The table compares maximum absolute
component differences from the negative derivative of the ORCA total
energy, extrapolated from the two central slopes.

| System | Printed dipole (e bohr) | Electrolites (e bohr) |
|---|---:|---:|
| NH₂ | 0.02785 | 2.35e-6 |
| TeH₂⁺ | 5.73921 | 1.61e-5 |

The largest change occurs for TeH₂⁺ with the first virtual omitted.
The alpha virtual gap across this boundary is only 0.000747 Eh.
The reported spin expectation ⟨S²⟩ is 2.6084 for TDA and 2.6348 for
TDHF, far from a pure doublet. These are strongly spin-contaminated
response tests. They do not identify a pure quartet or doublet.

| TeH₂⁺ y component (e bohr) | Printed at common origin | h | h/2 | Extrapolated | Electrolites |
|---|---:|---:|---:|---:|---:|
| TDA | −15.133584 | −9.987641 | −9.985543 | −9.984844 | −9.984829 |
| TDHF | −16.878051 | −11.141075 | −11.139407 | −11.138851 | −11.138835 |

For TDHF, the first H atom has a Mulliken charge and spin of
−5.902579 and 7.961583 from the exported ORCA relaxed density.
Our response gives −4.502039 and 9.876660. Direct local charge and
spin fields give −4.502039 and 9.876660. Such large derivatives are
sensitive to the selection boundary. The relaxed density need not be
positive, so these values should not be interpreted as literal electron
transfers. In NH₂ with both ends selected the TDHF N charge is
−0.378968 from the exported density and −0.350401 both here and from
independent local fields.

## Spin-resolved diagnostic

The [restricted diagnostic](M3_EXCITED_POPULATION_WINDOW.md#orbital-response-diagnostic)
suggests a test for UHF. Let Dσ contain only the occupied–occupied and
virtual–virtual rotation blocks of the orbital response, in the AO basis.
Let ΔZσ be twice the occupied–virtual block of the exported minus
calculated relaxed density in the canonical MO basis. For the coupled
UHF orbital matrix H = A+B, the tested change to the source is

```text
(H ΔZ)σ = Oσᵀ (1.5 J[Dα + Dβ] − K[Dσ]) Vσ .
```

When Dα and Dβ each equal half the spatial D, summing the two right
sides gives the earlier `3 J[D] − K[D]`. We examined the separate
spin J and K terms first on TeH₂⁺ and tested the displayed coefficients
without adjustment on NH₂. The predicted change is obtained by solving
the full coupled equation with independently built UHF A and B. The
exported density enters only the comparison. Maximum absolute errors
below span both windows, TDA and TDHF. Charge and spin errors cover
Mulliken, Löwdin and Hirshfeld. The latter applies common ORCA-profile
fractions to both AO densities on the same Gauss–Chebyshev grid.

| Quantity | NH₂ | TeH₂⁺ |
|---|---:|---:|
| Excitation (Eh) | 4.37e-10 | 1.03e-9 |
| Unrelaxed charge or spin | 1.38e-9 | 9.22e-9 |
| Relaxed charge | 0.02857 | 1.401 |
| Relaxed spin | 0.01357 | 1.916 |
| Residual of the displayed equation | 2.11e-9 | 1.07e-7 |
| Charge or spin after diagnostic change | 9.19e-10 | 2.05e-6 |

This numerical relation describes the tested UHF outputs. It does not
identify the cause inside ORCA or establish the same formula for UKS.
The production derivative keeps the full spin response supported by
the independent energy probes.

```bash
python -m benchmarks.utd_population_window
python -m benchmarks.utd_population_window --run-orca "$SCRATCH/uw-new" --write "$SCRATCH/uw.npz"
```

The first command uses the archive. For regeneration set `ORCA_PATH` to
the directory with `orca` and `orca_2json` and use a new work directory.
