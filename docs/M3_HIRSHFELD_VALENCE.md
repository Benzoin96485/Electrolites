# Neutral reference atoms in the site's effective core potential

For an ECP molecule, the reference atom can matter more than the integration
error. On LaO, the La charge is +0.642111 e with explicit-valence HF atoms
and +0.684002 e with the [ORCA 7 calibration](M3_HIRSHFELD_HEAVY.md).
Both use the same molecular density, effective nuclear charges and level-5
grid. The integrated electron count misses the AO trace by 1.64×10⁻⁷ e.

`proatoms='auto'` continues to use the calibrated model whenever all
elements are covered. To use the site's scalar core potential and actual
basis in every atom of the promolecule, request `'valence_hf'`.

```python
from pyscf import gto, scf
from electrolites import stockholder

mol = gto.M(atom='Rb 0 0 0; Cl 0 0 2.79', basis='def2-svp', ecp={'Rb': 'def2-svp'})
mf = scf.RHF(mol).run()
r = stockholder.hirshfeld(mf, proatoms='valence_hf', level=4)
print(r['charges'], r['proatoms'], r['electron_error'])
print(r['proatom_angular'], r['proatom_residual'])
```

## Definition and diagnostics

Use [Hirshfeld's stockholder rule](https://doi.org/10.1007/BF00549096).
Each isolated neutral atom retains its own contracted basis and scalar ECP
from the built molecule. Thus two sites of the same element can have
different reference densities. Subtract the filled core subshells from
PySCF's neutral `CONFIGURATION`. The
[atomic solver](https://pyscf.org/_modules/pyscf/scf/atom_hf.html) averages
the Fock matrix over magnetic components and spreads any partial occupation
evenly over them. One explicit electron uses the core Hamiltonian directly.
An all-electron partner uses the same prescription with zero core.

For occupation matrix `n`, orbital coefficients `C` and overlap `S` set
`A = C sqrt(n)`. The trace of `Aᵀ S A` must equal the effective nuclear charge
within 10⁻⁸. Reject a failed SCF or an element of `[Cᵀ F C, n]` larger than
5×10⁻⁸ Eh in magnitude. The tests compare six molecular integrations to a
separate full-density construction with PySCF's standard atom driver, and
one-electron Na to direct generalized diagonalization.

* `proatom_angular` reports explicit s, p, d, f electron counts for each
  neutral atom. `proatom_electrons` is the independently evaluated trace.
* `proatom_energy` and `proatom_residual` give the reference energies and
  maximum absolute commutator entries in Eh. A change in core model also
  changes the energy convention.
* The density of atom a is the squared norm of `AO_a(r) A_a`. Divide
  **all** site amplitudes at one point by their common maximum magnitude
  before squaring and normalizing. If all amplitudes vanish the weights
  are zero. Both spin channels use the resulting fractions. The orbital
  solve is on the CPU. With a CuPy density, AO evaluation, contraction,
  normalization, charge, spin and moments run on the device.

The model needs a known filled core, an adequate radial basis in each
occupied angular momentum and converged spherical atoms. No spin-orbit
term, core restoration, ghost, GTH, Cartesian or complex density is
included. The interval returned by `tail_bounds=True` is defined only
for the calibrated radial table. Incomplete calibration triggers a warning
and a single model for the entire molecule, `valence_hf` when any ECP is
present and the original `spherical_hf` otherwise. Request `orca7` to
fail on missing profiles. MBIS fits its own shells independently.

## Numerical controls

[Reproduce the checks](../benchmarks/hirshfeld_valence.py) from the repository
root with a single BLAS thread. Add `--gpu` for device integration of the
same densities.

```sh
python -m benchmarks.hirshfeld_valence --atoms
python -m benchmarks.hirshfeld_valence --level 1 3 5
for scale in 0.8 1 1.25
do
  python -m benchmarks.hirshfeld_valence --bonded --level 3 --scale "$scale" \
    --case Sg Bh Hs Nh Fl Mc Lv Ts Og
done
```

1. **Standard atomic bases**. All 50 Rb–Rn atoms with def2-SVP,
   Stuttgart RSC for Ce–Yb and CRENBL for Lu converge. Maximum trace
   error 2.14×10⁻¹⁴ e, residual 2.34×10⁻⁹ Eh.
2. **Molecular controls**. For 14 ECP systems from RbCl to RnH⁺, maximum
   electron-count errors at levels 1, 3 and 5 are 1.73×10⁻³, 8.25×10⁻⁵
   and 1.30×10⁻⁶ e. The final spin error is at most 9.15×10⁻⁹.
   LaO gives the largest difference from the calibrated model.
3. **Neutral reconstruction**. For each of the nine elements without a
   calibrated profile, put H at 3.5 bohr. Construct a sum of isolated
   densities and place one unit of spin on H. Integrating the resulting
   partition must recover the neutral atom populations. Spin can be shared.
   PySCF 2.13 lacks tabulated Treutler scales for these sites. Where the
   table runs out, the internally generated grid uses Gauss–Chebyshev
   radii, no radius adjustment or pruning, and two extra levels up to 9.
   Supplied grids are untouched. Maximum heavy-site charge errors at
   requested levels 1, 3 and 5 are 4.75×10⁻⁵, 1.64×10⁻⁶ and 2.18×10⁻⁷ e.
   For both this control and the 14 molecules, A100 and CPU charges agree
   within 7.11×10⁻¹⁵ e at level 3.
4. **Bonded, restricted controls**. Use the same geometries with zero or
   +1 charge to obtain an even number of electrons. Start RHF with the sum
   of neutral atoms and vary all heavy-site exponents by a common factor.
   All 27 calculations converge. Maximum charge-sum error 2.12×10⁻⁶ e,
   maximum A100 difference at scale 1 is 7.11×10⁻¹⁵ e.

| System | Heavy charge at 0.8 (e) | 1.0 | 1.25 |
|---|---:|---:|---:|
| SgH⁺ | +1.0283283 | +1.0243365 | +1.0287163 |
| BhH | +0.1690634 | +0.1639351 | +0.1672554 |
| HsH⁺ | +0.9452581 | +0.9376747 | +0.9374009 |
| NhH | +0.2507582 | +0.2512889 | +0.2555582 |
| FlH⁺ | +1.0967553 | +1.0968761 | +1.1086717 |
| McH | +0.1037601 | +0.1037107 | +0.1151909 |
| LvH⁺ | +0.9452003 | +0.9379688 | +0.9517370 |
| TsH | −0.0245526 | −0.0321093 | −0.0206061 |
| OgH⁺ | +0.8074775 | +0.7906450 | +0.7981738 |

The last two controls use **numerical even-tempered bases** and the scalar
part of PySCF's CRENBL (78-core Sg–Hs) or ECPDS92MDFBSO (92-core Nh–Og)
potential. They test integration and sensitivity only. In particular the
Og charge spans 0.01683 e and the stationary RHF energies also change.
These tests establish neither a chemical basis limit nor the physical
spin, stability or ORCA calibration of the nine systems.
