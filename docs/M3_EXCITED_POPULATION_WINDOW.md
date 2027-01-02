# Populations in canonical orbital windows

A selected [TDA or full response](M3_EXCITED_POPULATION.md) can omit
occupied orbitals, virtual orbitals or individual pairs. The excitation
then depends on which orbitals define the boundary. The relaxed
population includes the derivative of these orbitals as well as the
response of the ground-state determinant.

```python
from pyscf import gto, scf
from electrolites import excited_population as ep

mol = gto.M(atom='O 0 0 0; H .1 .75 .52; H 0 -.78 .6',
            basis='6-31g', verbose=0)
mf = scf.RHF(mol).run(conv_tol=1e-12, conv_tol_grad=1e-9)
td = mf.TDHF().set(nstates=3, singlet=False, conv_tol=1e-9)
roots = ep.solve_window(td, occupied=[4, 2], virtual=[5, 9, 6],
                        pair_mask=[[True, False, True], [False, True, True]])
p = ep.analyze(roots, 2, relaxed=True, methods=('mulliken', 'lowdin', 'hirshfeld'))
print(p['window']['pair_count'], p['lowdin']['charges'])
print(p['root_residual'], p['window']['complement_residual'])
```

This four-pair example gives Löwdin charges −0.033936, −0.099474 and
+0.133409 e. The residual on retained pairs is below 1e-12. The residual
on excluded pairs is 0.10363. The latter contributes to the orbital
response even when the selected equation is fully converged.

## Selection and returned arrays

For separate alpha and beta selections, see
[unrestricted populations](M3_UTD_POPULATION_WINDOW.md).
Use a fresh restricted TDA or full X,Y driver with an isolated singlet
or Mₛ = 0 triplet. For pure KS full response use the two-channel TDDFT
driver. The [window solver](M3_TD_WINDOW_GRAD.md#use) accepts zero-based
absolute indices in either order and an optional boolean `pair_mask` in
that order. As an alternative, supply `orbwin=(i, j, a, b)` for inclusive
bounds. The solver leaves the original driver and SCF occupations intact.
The state argument of `analyze` and `densities` remains one-based.

Both population calls also accept solved restricted windows from
`td_window_grad`, `cis_d` and `dh_td`. They use only the parent singles
excitation. A native PySCF `td.frozen` count or list works directly.
Fixed native masks retain the original unrelaxed interface. For projected
roots and for relaxation with a frozen selection, `window` contains the
ordered `occupied` and `virtual` indices, a detached `pair_mask` or
`None` and the retained `pair_count`.

The selected root is embedded into full X,Y arrays with zeros in
excluded positions. This preserves the attachment, detachment,
transition, weight and fixed-orbital `difference` conventions.
`relaxed=True` adds the [canonical rotation derivative](M3_TD_WINDOW_GRAD.md#canonical-rotation-derivative)
to the occupied and virtual blocks before constructing the adjoint source.
All occupied–virtual rotations participate in the solve. The final
correction is in `orbital_response` with equal alpha and beta blocks.
No gradient calculation is required.

`root_residual` tests the retained equations. `window` adds
`complement_residual`, `canonical_residual`, and the minimum gap and
response norm in each sector. The default full Fock residual limit is
1e-6 Eh. Orbitals separated by at most 1e-7 Eh with different selection
masks cannot be differentiated this way. Equal masks are invariant under
rotation. The [tests](../tests/test_excited_population_window.py) reject
a window splitting a degenerate occupied pair in RbH.

The model requires complete canonical orbitals, conventional integrals,
real spherical AOs and a fixed selection. It excludes changes of root,
localized donors, doubles corrections and shifts. All-electron references
support vacuum and [equilibrium or optical LR-C-PCM](M3_TD_CPCM.md),
including point solute potentials. [Scalar ECPs](M3_EXCITED_POPULATION_ECP.md)
are supported for vacuum populations at fixed geometry. These checks do
not enable ECP nuclear derivatives.

## Independent local fields

At fixed geometry a local one-electron potential `f W_A` has derivative
`N_A = d(E_SCF + ω)/df`. For an AO selector `P_A`, Mulliken uses
`(P_A S + S P_A)/2` and Löwdin uses `S^(1/2) P_A S^(1/2)`.
Hirshfeld uses a direct weighted integral of the AO products on the
specified grid. Thirteen CPU checks rebuild the SCF and selected
eigenproblem at ±h and ±h/2, require absolute metric transition overlaps
above 0.999, and extrapolate the two central slopes. The outer field
step is 4e-5 au, reduced to 1e-5 for the narrow TeH₂ virtual boundary.
The maximum population error is 3.28e-8 e. Cases include HF, PBE,
PBE0, TPSSh and CAM-B3LYP, two LR solvent regimes, an ECP PBE0 model
and real def2-SVP TeH₂. Seven [A100 checks](../tests/test_excited_population_window_gpu.py)
solve SCF and TD independently, compare dense and iterative roots after
phase alignment, and test all AO and partition arrays within 2.13e-11
of CPU.

## Field checks with a Te core

The [archive](../benchmarks/data/excited_population_window_orca7.npz)
holds four ORCA 7.0.0 RHF/def2-SVP centers with the 28-electron Te
core and 48 field calculations. Each case uses `EnGrad`, `KeepDens`,
`UPop true`, `NoFrozenCore`, `NoRI` and `NoCOSX`. Two selections test
the first singlet of TDA and TDHF. For window 10,12,14,20, TDHF with
four roots failed explicitly after 100 iterations at zero field
(final printed residual 0.00304562). The archived series uses 11 roots
for that case and four for the others. No failed energy enters a slope.
The selected pair with largest amplitude stays the same over each
stencil with weight above 0.95. Within each calculation the smallest
reported root separation exceeds 0.0072 Eh. Final SCF orbital gradients
are below 2.11e-9 and printed TD residuals at most 2e-12.

For each axis, the negative slope of the ORCA total energy at h and
h/2 gives the corresponding dipole component. The table shows y in
e bohr. The extrapolation is `(4 μ(h/2) − μ(h))/3`. The outer step is
1e-4 au for 10,11,13,17 and 2e-5 au for 10,12,14,20.

| Window | Response | ORCA printed | μ(h) | μ(h/2) | Extrapolated | Electrolites |
|---|---|---:|---:|---:|---:|---:|
| 10,11,13,17 | TDA | −0.239812 | −0.229447 | −0.229449 | −0.229450 | −0.229450 |
| 10,11,13,17 | TDHF | −0.247947 | −0.241325 | −0.241329 | −0.241330 | −0.241330 |
| 10,12,14,20 | TDA | −0.952072 | −0.701263 | −0.701253 | −0.701250 | −0.701252 |
| 10,12,14,20 | TDHF | −0.890946 | −0.664562 | −0.664552 | −0.664549 | −0.664552 |

Across all twelve components the maximum discrepancies from ORCA energy
slopes are 0.250823 e bohr for ORCA's printed dipole and 2.68e-6 e bohr
for the full canonical response. The latter uncertainty includes SCF
convergence, finite steps and rounding of printed energies.

The first TDA singlet in 10,12,14,20 also gives the largest Mulliken
difference. For the last H atom, the ORCA relaxed density gives
+0.07917604 e. The calculated charge is −0.00980762 e. A direct local
Mulliken field on that H gives −0.00980765 e from independently solved
SCF plus excitation energies. Thus the difference is observable in a
separate perturbation from the dipole field.

## Orbital-response diagnostic

The [previous RHF window analysis](M3_TD_WINDOW_GRAD.md#a-test-of-the-rhf-orbital-equation)
proposed a change to the adjoint source of `Oᵀ (3 J[D] − K[D]) V` for
the rotation density `D`. The [benchmark](../benchmarks/excited_population_window.py)
applies that fixed hypothesis to the new TeH₂ cases and replays the
40 all-electron water and HCN windows. No fitted coefficients enter
the predictions. Hirshfeld uses common ORCA-profile weights at grid
level 3 on the two density matrices. The values below are maximum
absolute charge differences from the exported ORCA densities in e.

| Set | Density | Mulliken | Löwdin | Hirshfeld |
|---|---|---:|---:|---:|
| TeH₂ | Unrelaxed | 1.36e-9 | 1.13e-9 | 8.37e-10 |
| TeH₂ | Relaxed | 0.088984 | 0.058282 | 0.050750 |
| TeH₂ | Diagnostic prediction | 1.01e-8 | 7.67e-9 | 5.80e-9 |
| Water and HCN | Relaxed | 0.024278 | 0.020402 | 0.018675 |
| Water and HCN | Diagnostic prediction | 1.37e-7 | 3.97e-8 | 4.79e-8 |

The TeH₂ excitation energies agree to 4.44e-10 Eh. The unrelaxed AO
densities agree to 2.59e-9. The largest relaxed AO difference is
0.04659 and falls to 3.93e-8 under the source diagnostic. These checks
support the same numerical pattern for this scalar-ECP example as for
the all-electron controls. They cannot establish the internal cause or
extend the hypothesis to density functionals. Electrolites retains the
orbital derivative supported by the energy slopes.

```bash
python -m benchmarks.excited_population_window
python -m benchmarks.excited_population_window --all-electron
python -m benchmarks.excited_population_window --run-orca "$SCRATCH/win-new" --write "$SCRATCH/win.npz"
```

For regeneration use an empty directory and set `ORCA_PATH` to the
directory containing `orca` and `orca_2json`.
