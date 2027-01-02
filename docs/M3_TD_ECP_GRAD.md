# Scalar-ECP TDA and TDHF/TDDFT gradients

`electrolites.td_ecp_grad` returns analytic derivatives of the total
valence SCF energy plus one isolated excitation in vacuum. The full
space of explicit occupied and virtual orbitals enters the response.
Use a native PySCF or GPU4PySCF root on the same conventional
molecular reference. For selected or frozen orbitals, see the
[canonical-window gradients](M3_TD_WINDOW_ECP_GRAD.md).

```python
from pyscf import gto, scf
from electrolites import td_ecp_grad

mol = gto.M(atom='Rb .15 .12 -.23; H -.16 .3 2.13', verbose=0,
            basis='def2-svp', ecp={'Rb': 'def2-svp'})
mf = scf.RHF(mol).run(conv_tol=1.e-12, conv_tol_grad=1.e-9)
td = mf.TDA().set(singlet=False, nstates=1, conv_tol=1.e-9).run()
row = td_ecp_grad.analyze(td, state=1)
print(row['gradient'], row['root_residual'])
```

`kernel` returns the NumPy gradient in Eh/bohr, shape `(natm, 3)`.
`analyze` also returns `energy` and `excitation` in Eh, `grid_gradient`,
the complete canonical Fock residual, the orbital and excitation residuals,
and the relaxed `density` and `difference` on the SCF device. The two AO
densities are spin summed for closed-shell singlets and triplets, or
separate alpha and beta blocks for spin-conserving UHF/UKS. See
[excited-state populations](M3_EXCITED_POPULATION_ECP.md) for the
corresponding spin blocks and electron counts. No core density is restored.

## Model and implementation

For fixed scalar effective core parameters the one-body ECP adds no
density-response kernel. Its explicit first derivative enters as

```text
dE_ECP = Tr[(D_SCF + ΔD_relaxed) dV_ECP].
```

The density includes all orbital-response terms and is summed over spin.
For each center the [contracted scalar integral](../electrolites/_scalar_ecp.py)
retains the original primitive list for the raising and lowering shells.
Translational invariance gives the potential derivative as the negative
sum of the two AO-center derivatives for that potential. This treats
different ECP centers separately. The
[contracted-shell diagnostic](../benchmarks/ecp_contracted_gradient.py)
motivates retaining the energy integral screening convention.

For the remaining one-electron terms a local copy of the molecule keeps
the effective point charges and omits only the semilocal ECP table.
Nuclear repulsion uses the same effective charges. Semilocal XC terms
use the ground-state grid. On CPU the moving partition follows the
SCF radius convention via [the grid view](../electrolites/_ecp_grid.py).
`grid_response=False` holds this quadrature fixed. On GPU the full SCF
and TD calculation, orbital response, J,K, ordinary core contractions
and XC derivatives run on the device. The explicit semilocal ECP
integral and its contraction with a host copy of the relaxed density
run on CPU. The workspace estimate includes the host auxiliary AO basis.

Use a one-based isolated root with complete real canonical MO bases,
spherical AOs, integer occupations and both occupied and virtual
orbitals. Unrestricted references require occupied orbitals first and
at least one of each occupation in both spins. Native pure KS Casida
roots with complete X,Y amplitudes can be analyzed directly. The
adjoint rebuilds both response channels and checks the residual.
The model excludes frozen orbital subsets, density fitting, orbital
localization, spin flip, solvent and embedding, spin–orbit ECPs, X2C,
nonlocal correlation and higher nuclear derivatives. An instance-level
custom core Hamiltonian can require an extra explicit derivative. Use
a field-free reference without such an override.

## Independent checks

[CPU tests](../tests/test_td_ecp_grad.py) use complete reoptimization at
±0.0005 and ±0.00025 bohr along a normalized random Cartesian direction.
Cross-geometry, spin-resolved transition-density overlaps identify the
same state at each point. Eight small synthetic checks include UKS and
restricted HF or KS, PBE, PBE0, TPSS, CAM-B3LYP and second roots.
A two-center Li₂ model checks simultaneous motion of two nonlocal
potentials. These synthetic tests verify derivatives and carry no
chemical interpretation. The largest fourth-order discrepancy for the
nine tests is 3.19e−10 Eh/bohr.

For def2-SVP with physical scalar ECPs the differences in Eh/bohr are
3.83e−10 for RbH triplet TDHF, 9.79e−10 for TeH₂⁺ TDHF and 1.31e−9
for HgH₂ singlet TDA with matched seven-place ECP parameters. Six
[A100 tests](../tests/test_td_ecp_grad_gpu.py) independently rebuild
the references and amplitudes for RbH, TeH₂, TeH₂⁺, HgH₂, UKS PBE0
and UKS TPSS. The largest CPU–GPU gradient difference is 1.07e−11
Eh/bohr.

## ORCA 7.0.0 controls

The [native archive](../benchmarks/data/td_ecp_grad_orca7.json)
contains 18 full-space centers with explicit input, energies, root
gaps, residuals and EnGrad vectors. The calculations use conventional
J and K, `NoFrozenCore` and explicit full OrbWin bounds. The
[extractor](../benchmarks/td_ecp_grad.py) checks the effective charge
and core size, AO metric, density spin traces, printed orbital ranges,
root number and total EnGrad energy. TDA numbers the first triplet
as state 5 after four singlets. TDHF restarts at 1. Both gradients
select triplet root 1. The smallest gap is 0.00421355 Eh. The
maximum printed residuals are 7.25e−9 for the SCF orbital gradient,
9.3e−11 for the TD root and 8.09e−11 for the Z vector.

| System | Centers | Core electrons removed | Maximum gradient difference (Eh/bohr) |
|---|---:|---:|---:|
| RbH | 4 | 28 | 1.078e−7 |
| TeH₂ | 4 | 28 | 3.04e−8 |
| TeH₂⁺ | 2 | 28 | 4.83e−9 |
| HgH₂ | 8 | 60 | 3.35e−8 |

The largest excitation discrepancy is 5.09e−10 Eh. The total energies
agree within 1.11e−10 Eh except for the four default Hg calculations.
The [Hg parameter precision experiment](M3_EXCITED_POPULATION_ECP.md)
explains this 6.06e−8 Eh offset. Matching the explicit `NewECP`
tables restores agreement for both TDA spin sectors. The production
path leaves the user-supplied parameters intact.

### RbH triplet TDA

For the largest discrepancy, six additional calculations displace
only H z. The leading pair stays `4a → 5a` and the normalized overlap
of each excited-minus-ground unrelaxed density with its central
counterpart is above 0.9999994. Central energy slopes use the total
energies printed in the ORCA EnGrad files.

| Estimate | H z derivative (Eh/bohr) |
|---|---:|
| ORCA EnGrad | −0.019403493262 |
| ORCA energy, ±0.002 bohr | −0.019403409000 |
| ORCA energy, ±0.001 bohr | −0.019403389500 |
| ORCA energy, ±0.0005 bohr | −0.019403387000 |
| Four-point, larger two steps | −0.019403382999 |
| Four-point, smaller two steps | −0.019403386167 |
| Electrolites | −0.019403385539 |

Both extrapolations are within 2.6e−9 Eh/bohr of the valence
Lagrangian result. The difference from ORCA EnGrad is about
1.1e−7 Eh/bohr. This is a small numerical discrepancy for one
geometry. These calculations cannot uniquely attribute it to
screening, iterative convergence or any individual derivative term.

```sh
python -m benchmarks.td_ecp_grad
python -m benchmarks.td_ecp_grad --run-orca /path/to/fresh/scratch --write /tmp/td-ecp.json
```

For the second command set `ORCA_PATH` to the directory containing
`orca` and `orca_2json`. A completed set of calculations can also
be re-extracted with `--extract`.
