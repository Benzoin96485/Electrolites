# Collinear multicenter magnetic exchange

[I09](Electrolites_Next_Development_Plan.md) now supports an isotropic
network of magnetic centers on the CPU and GPU. The existing
[two-center estimates](M1_EFG_HFC_BS.md) use their own spin projection
formulas. The network fit uses nominal spin lengths and signed product
states. No approximate spin projection is applied to the network.

## From a high-spin determinant

```python
from pyscf import gto, scf
from electrolites.exchange import multicenter_exchange

mol = gto.M(atom='H 0 0 0; H 0 0 2.4; H 2.35 0 1.1',
            spin=3, basis='def2-svp', verbose=0)
high = scf.UHF(mol).run(conv_tol=1e-12)
result = multicenter_exchange(high, [[0], [1], [2]], [.5]*3,
                              conv_tol=1e-11, min_spin=.5)
fit = result.fit
print(fit.signs, fit.energies, result.spin_square, result.spin_populations)
print(fit.pairs, fit.couplings, fit.J, fit.residuals, fit.dof)
```

Use a GPU4PySCF UHF or UKS reference to run the SCFs on the GPU.
The small linear fit runs on the CPU. The GPU module
`electrolites.broken_symmetry` also exports these functions. Each
center is a nonempty group of zero-based atom indices, with no overlap.
Atoms outside the groups are spectators. The starting determinant
must be converged with twice the sum of the supplied spins equal to
`mol.spin`. For each flip, start from the same high-spin density,
interchange alpha and beta on all AO rows and columns in the selected
centers, and reconverge with the required electron counts. A negative
total projection is reversed before SCF. The default set includes
the high-spin state, single flips and the double flip of every fitted
bond, dropping global reversals. Explicit `signs` can be supplied.

Every target sign must survive SCF. The magnitude of each center's
summed Mulliken spin population must exceed `min_spin` (default zero).
Inspect the populations and spin squares even when this test passes.
The test cannot rule out other SCF solutions with the same signs.

## From a table of total energies

```python
from electrolites.exchange import fit_exchange

f = fit_exchange([.5, 1.5], [[1, 1], [1, -1], [-1, 1]],
                 [-20., -20.006, -20.003], weights=[1, 2, 1])
print(f.offset, f.J, f.pair_energies, f.fitted, f.singular_values)
```

For the Hamiltonian `H = E0 − 2 Σ J_ij S_i · S_j`, the column of the
design matrix for bond ij is `−2 sign_i sign_j S_i S_j`. Positive J
favors parallel spins. A column of ones fits a common offset. The
solver subtracts the first total energy before weighted least squares
and rejects a rank-deficient system. Weights multiply the squared
errors. Optional `pairs` restricts the model to unique undirected
bonds given as zero-based center indices. Omitted bonds are zero.
The symmetric matrix and coupling vector are in cm⁻¹. Input energies,
offset, signed bond contributions, reconstructed energies and residuals
(observed minus fitted) are in Eh. The contributions partition the
fitted Hamiltonian by bond. Spin levels, projected properties and the
orbital decomposition of J are in [exchange analysis](M3_EXCHANGE_ANALYSIS.md).

## Checks against ORCA 7.0.0

The [16 determinant references](../benchmarks/data/exchange_orca7.json)
include the full high-spin input and each state's SCF insertion.
Insert the indicated lines immediately after `%scf`. The
[ORCA magnetic exchange manual](https://www.faccts.de/docs/orca/7.0/manual/contents/spectroscopyproperties/magnx.html)
describes the flip and final spin projection controls. Calculations use
UHF/def2-SVP with conventional J/K. States are matched by the signs of
their converged local populations. Both sets of total energies are fit
to the same model. The J differences below therefore test the input
determinants and their mapping, without assuming an ORCA network fit.

| System | States | Bonds | Residual degrees of freedom | Max CPU/GPU error vs ORCA energy (Eh) | Max difference of fitted J (cm⁻¹) | Max model residual (µEh) |
|---|---:|---:|---:|---:|---:|---:|
| H₃ | 4 | 3 | 0 | 2.17e-10 | 3.10e-5 | <1e-8 |
| Li₃ | 4 | 3 | 0 | 6.45e-11 | 4.67e-6 | <1e-8 |
| H₄ | 8 | 6 | 1 | 3.18e-10 | 3.16e-5 | 24.348 |

The two triangles interpolate exactly. H₄ exposes a measurable residual
of the pairwise model even though the input determinants agree closely.
Across all states the maximum absolute spin-square and population
differences are below 8e-7. An independent test builds the Hamiltonian
from tensor products of Pauli matrices. Separate CPU/GPU tests use
density-fitted UHF and PBE UKS on the H triangle. These small systems
do not establish accuracy for transition-metal exchange.

On one A100 40 GB, a second pass took 0.39, 0.57 and 0.33 s for the
respective high-spin SCFs and 1.21, 1.93 and 2.80 s for flips and fit.
The first GPU H₃ high-spin SCF took 2.70 s. These timings include
Python overhead and are specific to small serial state sets.

```bash
python benchmarks/multicenter_exchange.py
python benchmarks/multicenter_exchange.py --gpu --repeats 2
python -m pytest -q tests/test_multicenter_exchange.py tests/test_multicenter_exchange_gpu.py
python tests/test_efg_hfc.py
```
