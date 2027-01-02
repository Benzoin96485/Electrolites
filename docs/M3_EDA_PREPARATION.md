# Fragment relaxation and preparation energies (J03)

[EDA-NOCV](M3_EDA_NOCV.md) can optimize fragments without moving the
adduct or altering the reference determinants used for its decomposition.

```python
from pyscf import gto, scf
from electrolites import eda_nocv

mol = gto.M(atom="H 0 0 0; He .3 .2 3.3; H 0 0 1.09", basis="6-31g")
mf = scf.RHF(mol).run(conv_tol=1.e-11)
r = eda_nocv.eda(mf, [[0, 2], [1]], counterpoise=True,
                 relaxed="optimize",
                 preparation_options={"gradient_tol": 3.e-6, "max_steps": 80})
print(r["interaction"], r["preparation_fragments"], r["total"])
print(r["optimizations"][0]["coords"])  # bohr, sorted atom indices
```

For each fragment take the energy at the adduct geometry minus the
relaxed energy, both in its own basis. The total energy change adds
the sum of these preparation energies to the chosen interaction energy.
With counterpoise (CP) only the interaction uses ghost functions.
All energies are in Hartree. An isolated atom contributes zero. For
a mixture of inputs give one entry per fragment in `relaxed`, for example
`["optimize", None, -1.1]` for a relaxation, a rigid fragment and a
supplied isolated energy. A coordinate array in bohr also works. Sorting
within each fragment follows the adduct's atom numbering.

The `optimizations` list appears when optimization is requested. A computed
entry contains atom indices, final coordinates and energy, initial and
final gradients (Eh/bohr), accepted BFGS steps and the number of energy
and gradient evaluations including the starting point. Other entries are
`None`. The solver stops when the **largest absolute Cartesian component**
is within tolerance. Atoms require no evaluation. Failed SCF, an uphill
result beyond roundoff or failure to meet the force threshold raises.

The first state is the own-basis reference at the complex geometry.
Optional `fragment_dm0` entries supply initial trial densities, in the
positive local spin orientation, with one matrix for RHF/RKS and a pair
for UHF/UKS. They do not constrain later occupations. The line search
uses one of the two most recent trial densities as the next SCF guess.
Each geometry has a fresh mean field with detached grids, auxiliary
basis and self-consistent PCM when applicable. KS gradients include
grid response when available. Check the chosen SCF program supports
gradients of the specified functional and corrections. Tight SCF
tolerances and stable grids are important at small force thresholds.

This is local optimization without constraints or a Hessian check.
Symmetric starting structures can remain at saddles. Follow possible
electronic state changes independently. For maximum-overlap fragments
and double hybrids provide the relaxed energy or coordinates explicitly.
The code refuses automatic relaxation in those cases.

## Independent checks

`tests/test_eda_preparation.py` includes an isolated hydrogen potential
minimum from scalar energy minimization, checks for rigid atoms and mixed
inputs, density fitting, PCM, a hybrid functional and replay of final
geometries. `tests/test_eda_preparation_gpu.py` compares a DF-HF and a
DF-PBE0 relaxation on an A100 to CPU results, including initial gradients.

`benchmarks/eda_preparation.py` compares seven adducts with ORCA 7.0.0
using def2-SVP, no RI, HF, PBE and PBE0. They include a water dimer,
two methyl radicals, Li⁺ and ammonia, chloride and water, two HF molecules
and He, OH and He, and HI with an ECP and He. The OH axis is aligned to
z for PySCF. A C₂ᵥ trial fixes the transverse orientation before the
unconstrained calculation. Without an oriented guess the ghost-basis
SCF can stall at the nearly degenerate OH solution.

| Largest absolute difference over 21 CPU cases | HF | PBE or PBE0 |
|---|---:|---:|
| Single fragment preparation, Eh | 1.19e−9 | 3.24e−7 |
| Sum for an adduct, Eh | 1.65e−9 | 5.73e−7 |
| Initial gradient component, Eh/bohr | 1.96e−7 | 1.46e−5 |
| Optimized pair distance, bohr | 1.99e−5 | 4.13e−5 |

There are 45 fragment entries, including 30 polyatomics, for each CP
setting. CP on and off give identical preparation energies. The largest
final gradient is 2.96e−6 Eh/bohr in Electrolites and 5.87e−6 in a fresh
ORCA gradient calculation. The ORCA optimization's own `.engrad`
mixes two steps in this test. See the
[gradient provenance check](ORCA7_DISCREPANCIES.md#geometry-optimization-and-the-final-gradient).
The A100 checks include open shells, an ECP, a three-fragment adduct
and DFT. They use the same threshold and reference file.

## Reproduction

From the repository root, replay the compact archive or calculate
preparation energies against it.

```sh
python -m benchmarks.eda_preparation --audit
python -m benchmarks.eda_preparation
python -m benchmarks.eda_preparation --cp
python -m benchmarks.eda_preparation --gpu --cp --case hi-hf spin-hf anion-hf trimer-pbe0 li_nh3-pbe
```

To rebuild it, set `ORCA` to the absolute path to the 7.0.0 executable.
Work in an empty scratch directory. Each phase uses only new decks.
Keep the native `.xyz`, `.property.txt`, `.engrad`, `calc.out` and `status`.

```sh
base=$(mktemp -d "$SCRATCH/eda.XXXXXX")
for stage in --write --write-final --write-controls; do
    python -m benchmarks.eda_preparation "$stage" "$base" || exit 1
    for job in "$base"/*; do
        if [ ! -e "$job/status" ]; then
            (cd "$job" && { "$ORCA" calc.inp >calc.out 2>&1 && echo 0 >status; }) || exit 1
        fi
    done
done
python -m benchmarks.eda_preparation --folder "$base" --archive "$base/record.json"
python -m benchmarks.eda_preparation --folder "$base" --audit
```

The archive contains 45 initial gradients, 30 converged optimizations,
30 gradients at their final and 30 at their preceding geometry, plus
two tighter gradients and four displacements for an independent energy
derivative. It contains no wavefunctions or full console output.
