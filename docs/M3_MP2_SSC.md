# Indirect nuclear spin-spin couplings of closed-shell MP2

The [operator conventions](M3_NMR.md#spin-spin-couplings) are shared with
`nmr.spin_spin`. Each tensor is indexed by nuclear pair, Cartesian component
of moment A, then component of moment B. `J` is in Hz and `K` in 10¹⁹ T²/J.
The isotropic keys give one third of the trace. Select contributions with
`terms` and use `total` for their sum. The `scf` and `corr` entries separate
the reference from the MP2 correction. Changing the nuclear g factors
rescales J and leaves K unchanged.

```python
from pyscf import gto, scf
from electrolites import mp2_ssc, nuclear_isotopes

mol = gto.M(atom="O 0 0 0; H 0 .76 .59; H 0 -.76 .59", basis="def2-svp")
mf = scf.RHF(mol).density_fit("def2-universal-jkfit").run(conv_tol=1.e-12)
x = mp2_ssc.kernel(mf, [(0, 1), (0, 2)], terms=("dso", "pso"),
                   frozen=1, auxbasis="def2-svp-ri",
                   g_factors={2: nuclear_isotopes.lookup("H", 2)})
print(x["J_iso"]["total"], x["corr"]["K"]["pso"])
```

Use a canonical real RHF determinant with a complete orbital space.
Omit both fits for conventional MP2. The correlation fit works independently
with conventional, RI-J or RI-JK SCF. `frozen` counts leading occupied
orbitals, and `c_os` and `c_ss` are fixed weights for the opposite-spin
and same-spin correlation energies. The in-core method requires dense
four-index arrays. CuPy references run orbital and doubles algebra on
the GPU. AO integrals and DSO quadrature use the host.

## Orbital terms

The diamagnetic term (DSO) contracts the product of the two Coulomb fields
with the relaxed MP2 density. The paramagnetic term (PSO) is a mixed
derivative with respect to independent imaginary one-electron operators
at the two sites. It reuses the stationary [magnetic energy curvature](M3_MP2_MAGNETIZABILITY.md)
with three right-hand sides per distinct site. Active-core rotations,
the static adjoint, both rotations of each electron pair and the doubles
response enter the derivative. Rigid-frame covariance and the reciprocity
condition $K_{AB}=K_{BA}^T$ are separate checks. The routine compares
the two PSO orders before averaging them.

The [independent energy check](../benchmarks/mp2_ssc.py) contracts two
vector potentials along distinct unit directions and differentiates the
energy with respect to their scalar product operator for DSO. For PSO it
reoptimizes complex orbitals and recomputes canonical doubles at positive
and negative relative signs of the two fields. Time reversal supplies the
other two signs. Both checks use increments 0.0015 and 0.00075 with
Richardson extrapolation. Tests include all-electron and frozen-core
water, peroxide and Cartesian HeH⁺ with exact, fitted and scaled models.

## ORCA 7.0.0 diagnostic

The [ten native requests](../benchmarks/data/mp2_ssc_orca7.json) use
asymmetric water, def2-SVP and `PrintReducedCoupling true`. The MP2 decks
request a relaxed density. Frozen-core conventional MP2 prints a prohibition
on frozen-core second derivatives and returns a zero process status
without normal termination. The other six MP2 requests finish normally.
Their final energies agree with the corresponding MP2 energies to
9×10⁻¹¹ hartree. Their spin-spin sections do not identify a separate
correlation correction.

| MP2 decks | Matched SCF deck | Largest change in printed K |
|---|---|---:|
| All-electron MP2, all-electron and frozen-core RI-MP2 without SCF fitting | RHF | 0 |
| Frozen-core RI-MP2 with RIJONX | RHF RIJONX | 0 |
| Frozen-core RI-MP2 with RIJK and dedicated RIJK-MP2 | RHF RIJK | 0 |

All 810 comparisons agree at four printed decimals across three pairs,
five terms and nine components. The independent SCF results reproduce
the printed DSO and PSO components to 5.80×10⁻⁵ and 4.93×10⁻⁵.
The corresponding MP2 corrections reach 0.01743 and 1.344 in magnitude.
An independent energy check on the same frozen-core RI-JK/RI-MP2 system
projects the first O–H pair onto (0.36, −0.48, 0.8) and (0.8, 0.48, −0.36).

| Term | K correction from energies | Absolute difference from analytic | Error with indices reversed |
|---|---:|---:|---:|
| DSO | 0.007172597 | 4.6×10⁻¹² | 0.002970 |
| PSO | −0.883159019 | 1.5×10⁻⁷ | 0.096724 |

The six outputs are consistent with reporting SCF couplings even on a
correlated energy job. They can serve as SCF controls. Inferring zero
MP2 corrections from them would conflict with the direct energy derivatives.
This observation is limited to these input settings and this program version.

```sh
python -m benchmarks.mp2_ssc --model ri --label native
python -m benchmarks.mp2_ssc_orca
python -m benchmarks.mp2_ssc_orca --run /path/to/orca --folder /fresh/scratch --save /tmp/ssc.json
pytest -q tests/test_mp2_ssc.py tests/test_mp2_ssc_gpu.py
```
