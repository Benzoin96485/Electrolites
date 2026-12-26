# Spin-orbit coupling between STEOM-CCSD states

Part of B03 and G11 of the [roadmap](Electrolites_Next_Development_Plan.md): state
interaction of the reference, singlets and triplets of
[STEOM-CCSD or IH-FSMR-CCSD](M3_STEOM.md) with the SOMF operators that
[SOC-TDDFT](M2_SOC_TD.md) and [ROCIS](M3_ROCIS_SOC.md) use. Code:
[`electrolites/steom_soc.py`](../electrolites/steom_soc.py).

## Use

```python
from electrolites import steom, steom_soc

model = steom.prepare(mycc, nroots=5, average="both")     # converged RHF-CCSD
s, t = model.solve(5), model.solve(5, triplet=True)
o = steom_soc.mix(model, s, t)              # or steom_soc.run(model, 5)
print(o.levels_cm, o.oscillator_strengths, o.weights)
print(o.soc)                                # couplings in Eh, basis o.labels
```

`method` selects the operator (`'exact'`, `'ri1x'`, `'1e'`, `'zeff'`, …), always
built from the total density of the SCF reference. `scale` multiplies it. The result
is the `Spectrum` object of [SOC-TDDFT](M2_SOC_TD.md).

## Model

The Hamiltonian $H_{KL}=\delta_{KL}\,\omega_K+\langle K|H_{SO}|L\rangle$ is
diagonalized. The CCSD ground state has energy zero. The states in the coupling
elements are spin-adapted single excitations with the right vectors $C$,

$$
|S\rangle=\tfrac{1}{\sqrt2}\sum_{ia}C_{ia}\,(a^\dagger_{a\alpha}a_{i\alpha}+a^\dagger_{a\beta}a_{i\beta})|0\rangle,
\qquad |T_{1}\rangle=\sum_{ia}C_{ia}\,a^\dagger_{a\alpha}a_{i\beta}|0\rangle ,
$$

and the reference is the Hartree-Fock determinant. $T$, $S$ and the left vectors do
not enter. This is Hermitian and is what the ORCA manual describes ("computed from
the right vector only"). Dipoles use the same states, so the strengths of
spin-allowed lines are the CIS-like ones, not those of
[`steom.properties`](M3_STEOM.md#transition-densities-and-dipoles).

Right vectors of different energies are not exactly orthogonal. They are treated as
orthonormal, and `metadata["overlap"]` holds the largest overlap (below 1e-5 for the
molecules here). Within a degenerate level the vectors are orthonormalized, so
the result does not depend on their choice.

## Validation

`python -m pytest tests/test_steom_soc.py` (5 tests, 4 s):

| Check | Result |
|---|---|
| H₄ without symmetry, STEOM and IH-FSMR: every SOC and dipole element and all levels against second-quantized operators in the 256-dimensional Fock space | < 1e-10 |
| Ne $2p\to3s$: ¹P and ³P split into levels with 5, 3, 1, 3 members, all described by one constant $A$ in intermediate coupling | < 1e-9 Eh |
| Same case: $A=\zeta_{2p}/2$ of the SOMF integrals. A 2e-4 weight of $2s\to np$ remains | 5e-4 relative |
| `scale=0`: spin-free energies and CIS-like strengths | < 1e-10 |
| Ground-state stabilization: second order in the coupling after averaging both signs. The rest falls by 4 when the operator is halved | < 1e-4 relative |
| Rotation and translation of the molecule | < 1e-8 Eh, < 1e-7 in $f$ |

**Accuracy of the model.** `python -m benchmarks.steom_env --fci` compares the 30
couplings of water (6-31G, O 1s frozen, five roots per spin) with full CI, using the same
operator. Values are $|\langle T|H_{SO}|S\rangle|$ in cm⁻¹.

| | $T_1$ to $T_5$ with $S_0$ | rms difference, all 30 |
|---|---|---:|
| Full CI | 39.8, 0, 58.1, 38.6, 43.3 | |
| Here | 39.4, 0, 57.8, 38.3, 40.9 | 3.2 |
| ORCA 7, `DoSimpleDens true` | 39.4, 0, 57.8, 38.3, 40.9 | 3.2 |
| ORCA 7, default density | 24.5, 0, 33.6, 30.8, 9.0 | 10.8 |

The largest coupling in full CI is 60 cm⁻¹. Doubles and the ground-state correlation are
the missing parts.

## Comparison with ORCA 7.0.0

`python -m benchmarks.steom_env`, cc-pVDZ, four roots per spin, `STEOMSOC true`,
`SOCFlags 1,4,3,0`, `DoSimpleDens true`. ORCA prints couplings to 0.01 cm⁻¹.

| | water (3,2) | formaldehyde (5,3), core frozen |
|---|---:|---:|
| Largest coupling, cm⁻¹ | 54.06 | 59.31 |
| Couplings, max difference, cm⁻¹ | 0.007 | 0.007 |
| Levels from the spin-free energies of ORCA, max difference, cm⁻¹ | 0.08 | 0.09 |
| Strengths, max difference (largest value) | 9e-6 (0.103) | 1.8e-5 (0.131) |

Spin-free energies are rounded to 1e-6 Eh (0.2 cm⁻¹) in the output, which limits
the comparison of levels.

* **Default density.** With `DoSimpleDens false`, the default, ORCA warns that SOC is only
  partially compatible with the new densities. Its couplings then differ by up to
  20 cm⁻¹ and every SOC-corrected strength is below 3e-7, also for dipole-allowed
  singlets. Full CI supports the simple form (table above). Use `DoSimpleDens true`.
  What ORCA evaluates in the default case was not determined.
* **IH-FSMR triplets.** ORCA gives 0.4218, 0.4996, 0.5069 and 0.5742 Eh for the triplets of
  water, all above its lowest singlet at 0.2979 Eh. Here they are 0.2724, 0.3572,
  0.3614 and 0.4376 Eh, close to EOM-EE-CCSD (0.2757, 0.3609, 0.3650, 0.4407 Eh). Our
  triplet matrix is checked against Fock-space matrices in [M3_STEOM](M3_STEOM.md#validation).
  The ORCA values are therefore not usable, and SOC between IH-FSMR states could not
  be compared.

## Limits

Closed-shell RHF reference, all electrons in the operator, no ECP or X2C. No spin-spin
coupling, no velocity gauge, no left vectors or correlated transition densities in
the couplings. Core excitations (`core=`) are accepted but SOC of core holes was not tested.
In a continuum the operator uses the density of the solvated SCF.

## Sources

* F. Neese, J. Chem. Phys. 122, 034107 (2005),
  [10.1063/1.1829047](https://doi.org/10.1063/1.1829047), SOMF operator.
* [ORCA 7 manual](https://www.faccts.de/docs/orca/7.0/manual/), section 5.11.9. It cites no article for
  this method.
