# Canonical TDA and TD gradient windows with a scalar ECP

The [restricted](M3_TD_WINDOW_GRAD.md) and
[unrestricted](M3_UTD_WINDOW_GRAD.md) gradient interfaces accept
molecular scalar ECPs in vacuum. The index set includes all **explicit**
orbitals, using the valence occupation counts after core removal.
Projected TDA and TDHF/TDDFT roots are shared with
[excited-state populations](M3_EXCITED_POPULATION_ECP.md).

```python
from pyscf import gto, scf
from electrolites import excited_population as ep, utd_window_grad

mol = gto.M(atom='Te .12 -.13 .2; H .22 1.49 -.17; H -.36 -.15 1.79',
            charge=1, spin=1, basis='def2-svp', ecp={'Te': 'def2-svp'}, verbose=0)
mf = scf.UHF(mol).run(conv_tol=1.e-12, conv_tol_grad=1.e-9)
td = mf.TDHF().set(nstates=4, conv_tol=1.e-10)
roots = ep.solve_window(td, orbwin=((10, 12, 13, 17), (9, 11, 12, 16)))
result = utd_window_grad.analyze(roots)
print(result['energy'], result['gradient'], result['alpha']['virtual_min_gap'])
```

For neutral TeH₂ use RHF and `td_window_grad`, with a single `orbwin`
such as `(10, 11, 13, 17)`. Both solvers support permuted lists and
nonrectangular pair masks. The valence SCF basis remains complete.
The comparison between different selections presumes fixed orbital
membership as the nuclei move. A gap below `gap_tol` between equally
occupied orbitals with different selections makes that derivative
ambiguous. In this case the calculation stops. The
[full-space ECP driver](M3_TD_ECP_GRAD.md) uses the same equations
with all pairs active.

## Derivative and boundaries

Differentiate the canonical pair selection before constructing the
occupied–virtual source. Add the occupied–occupied and virtual–virtual
rotations to the total relaxed density for **every** one-electron
integral derivative. This includes the semilocal ECP derivative and
the ordinary core derivative with effective point charges. Keep these
rotations in the overlap weight too. A scalar ECP is a fixed one-body
operator and supplies no new TD kernel. For unrestricted roots the two
spin selections can differ, including a mask with one entire sector
inactive. Their total relaxed density couples to the same ECP.

The output units, tolerances and solvent restrictions follow the linked
drivers. ECP nuclear derivatives require conventional field-free SCF
and real spherical AOs in vacuum. An instance-specific `get_hcore` may
introduce extra terms in a nuclear derivative, so the ECP gradient
rejects it. The fixed-geometry population route continues to support
such local field checks. Spin–orbit ECPs, X2C, embedding, localization,
doubles corrections and derivatives across root crossings are outside
this implementation.

## Verification

[Finite-difference tests](../tests/test_td_window_ecp_grad.py) compare
the analytic gradient with independent SCF and projected roots along a
normalized Cartesian displacement. They match both spin transition
densities across geometries and check the full-space limit. For TeH₂
and TeH₂⁺ the outer steps are 0.0005 bohr for `both` and 0.0001 bohr
for `vlow`. The inner steps are half as large.

| System | State | Window | Absolute fourth-order error (Eh/bohr) |
|---|---|---|---:|
| TeH₂ | TDA | both | 1.84e−9 |
| TeH₂ | TDHF | vlow | 1.71e−8 |
| TeH₂⁺ | TDA | both | 2.43e−10 |
| TeH₂⁺ | TDHF | vlow | 3.58e−9 |

Eight synthetic checks exercise nonsorted, nonrectangular selections
and second roots with restricted HF, PBE, PBE0, TPSS and CAM-B3LYP.
The largest fourth-order discrepancy is 2.89e−10 Eh/bohr. The same
seven-AO synthetic open-shell model with UHF and full TD has an
indefinite projected A−B matrix. The solver rejects it before any
gradient is evaluated. It is excluded from the derivative comparison.

The [GPU tests](../tests/test_td_window_ecp_grad_gpu.py) independently
solve the SCF reference and both dense and iterative projected roots.
They check energies, gradients and relaxed AO densities, including
the narrow TeH₂ and TeH₂⁺ selections. The largest A100–CPU differences
are 5.39e−9 Eh/bohr for the gradients and 5.78e−8 for the density
matrix elements. Both occur in TeH₂⁺ TDHF for the `vlow` window.

## ORCA window controls

The [restricted archive](../benchmarks/data/td_window_ecp_grad_orca7.json)
and [unrestricted archive](../benchmarks/data/utd_window_ecp_grad_orca7.json)
use the four centers of each corresponding population experiment plus
80 displacements each. ORCA 7.0.0 uses conventional HF/def2-SVP,
28-electron Te ECP, `NoRI NoCOSX NoFrozenCore EnGrad KeepDens`, explicit
`OrbWin` and root 1. `both` truncates both occupied and virtual sectors.
`vlow` also omits the lowest virtual. The [input generator and
extractor](../benchmarks/utd_window_grad.py) retain the same Davidson
settings and electronic state checks at every displaced geometry.

| Molecule | Selection | Restricted or alpha | Beta |
|---|---|---|---|
| TeH₂ | both | 10,11,13,17 | |
| TeH₂ | vlow | 10,12,14,20 | |
| TeH₂⁺ | both | 10,12,13,17 | 9,11,12,16 |
| TeH₂⁺ | vlow | 11,12,14,17 | 10,11,13,16 |

Each TDHF case probes all nine coordinates. Each TDA case probes the
first H y coordinate. The four-point stencils use ±0.00025 and
±0.000125 bohr. The extractor matches the spin multiplicity label,
dominant occupied–virtual pair and normalized unrelaxed difference
density across geometries. The rectangular cross-geometry AO overlap
connects each displaced basis to the center. The energy in `calc.engrad`
must agree with the final single-point energy and the printed sum of SCF
and excitation energies.

The smallest overlap over all 168 calculations is 0.9999111. The
smallest reported root gap is 0.000906 Eh. Printed SCF orbital
gradients are below 2.10e−9 and final Davidson residuals below 1e−10.
The maximum deviations of the total energies at the eight centers
from the independently converged Electrolites energies are 8.12e−11 Eh
for TeH₂ and 1.41e−9 Eh for TeH₂⁺.

The next table compares each analytic gradient with the fourth-order
derivative of the **ORCA total energies**. The last column compares
all nine EnGrad components with the independent orbital-source
predictions from the [RHF](M3_TD_WINDOW_GRAD.md#a-test-of-the-rhf-orbital-equation)
and [UHF](M3_UTD_WINDOW_GRAD.md#orca-nuclear-displacements) diagnostics.
Entries are maximum absolute differences in Eh/bohr.

| Molecule | Model | Selection | ORCA EnGrad | Electrolites | Prediction vs EnGrad |
|---|---|---|---:|---:|---:|
| TeH₂ | TDA | both | 6.054e−4 | 2.14e−7 | 1.33e−9 |
| TeH₂ | TDHF | both | 6.127e−4 | 2.08e−7 | 1.33e−9 |
| TeH₂ | TDA | vlow | 6.493e−3 | 2.47e−7 | 2.77e−9 |
| TeH₂ | TDHF | vlow | 5.904e−3 | 2.43e−7 | 2.61e−9 |
| TeH₂⁺ | TDA | both | 2.508e−4 | 3.02e−8 | 1.36e−9 |
| TeH₂⁺ | TDHF | both | 2.382e−4 | 2.52e−7 | 1.36e−9 |
| TeH₂⁺ | TDA | vlow | 8.692e−2 | 9.77e−8 | 3.20e−7 |
| TeH₂⁺ | TDHF | vlow | 9.701e−2 | 2.79e−6 | 3.46e−7 |

The largest discrepancy is the first H y derivative in TeH₂⁺ TDHF
`vlow`. ORCA prints −0.554081425274 Eh/bohr. Central slopes are
−0.651678564054 and −0.651240727848, extrapolating to −0.651094782446.
Electrolites gives −0.651094878937. The 0.000747 Eh alpha virtual
gap across the mask boundary makes this root especially sensitive.
Its ⟨S²⟩ of 2.635 indicates strong spin contamination. In the `both`
selection ⟨S²⟩ stays near 0.782 and the effect is much smaller.
The neutral closed-shell tests show a discrepancy as well.

The same orbital-source changes used for the population and uniform-field
diagnostics reproduce the printed gradients without fitting nuclear
derivative data. The evidence supports keeping the full canonical
selection derivative in production. It cannot uniquely determine how
the native differences arise. No empirical correction is applied.

```sh
python -m benchmarks.utd_window_grad --system teh2
python -m benchmarks.utd_window_grad --system teh2p
python -m benchmarks.utd_window_grad --system teh2p --run-orca /path/to/fresh/scratch --write /tmp/replay.json
```

The first two commands use the archived energies, gradients and
population matrices. The last one regenerates a complete set using
`ORCA_PATH`, the directory containing `orca` and `orca_2json`.
