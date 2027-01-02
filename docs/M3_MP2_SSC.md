# Indirect nuclear spin-spin couplings of closed-shell MP2

The [operator conventions](M3_NMR.md#spin-spin-couplings) are shared with
`nmr.spin_spin`. Each tensor is indexed by nuclear pair, Cartesian component
of moment A, then component of moment B. `J` is in Hz and `K` in 10¹⁹ T²/J.
The isotropic keys give one third of the trace. Select contributions with
`terms` and use `total` for their sum. The `scf` and `corr` entries separate
the reference from the MP2 correction. Changing the nuclear g factors
rescales J and leaves K unchanged. The default uses point moments.
The `magnetization` option selects
[finite Gaussian moments](M3_MP2_GAUSSIAN_MOMENTS.md) at some or all sites.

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

## Fermi contact and spin dipolar terms

Select `fc` or `sd` separately to obtain the corresponding pure term.
Selecting both includes `fc_sd`. All five terms enter the default total.
The point magnetic moments are independent of any scalar charge radii.
A vanishing nuclear g factor zeroes the corresponding J values.

A real, collinear spin perturbation gives opposite orbital rotations for
alpha and beta. The RHF triplet equations include exchange. Their induced
Coulomb potential vanishes because the total first-order density is zero.
The curvature still contains terms from the second-order total density.
Writing $b$ for the variation of the first electron in the doubles numerator
and its Fock action, and $P$ for interchanging both excitation indices,
the two derivatives are

$$
t'_{\alpha\beta} = (b-Pb)/\Delta,\qquad
t'_{\alpha\alpha} = (b+Pb)/\Delta.
$$

The second derivative contracts each channel with the corresponding
spin weight, antisymmetrizing the same-spin channel. The static adjoint
is shared with the orbital terms. In the orbital curvature the mixed
rotations on different electrons cancel for J, retain their sign for K
and same-spin MP2, and reverse sign for opposite-spin MP2.
The raw FC and six dipolar responses are contracted over the common
electron spin direction. Both FC(A)–SD(B) and SD(A)–FC(B) enter with
unit weight. The sum is symmetric and traceless.

The [spin benchmark](../benchmarks/mp2_spin_ssc.py) solves the unrestricted
SCF equations and computes canonical alpha-alpha, beta-beta and alpha-beta
energies for each perturbation, without using analytic response matrices.
For 20 small cases with step 0.0007 and half that step the largest
differences for the correlated K projections were 1.30×10⁻⁷ for FC,
4.98×10⁻⁹ for SD and 6.72×10⁻⁹ for FC–SD. The tests include the same-spin
channel alone and the zero-correlation limit against `nmr.spin_spin`.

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

The SCF FC and SD terms agree with their printed values within 5×10⁻⁵.
The printed SCF cross term follows the [previously observed convention](M3_NMR.md)
of −½ times the sum of the two mixed derivatives. The largest absolute
difference between the analytic SCF tensor and −2 times that printed term
is 9.88×10⁻⁵. The raw discrepancy reaches 17.02. The independent
unrestricted energy slopes use increments of 0.00035 and 0.000175 for
this particular O–H projection.

| Term | SCF K from energy | MP2 correction from energy | Absolute error in analytic correction |
|---|---:|---:|---:|
| FC | −16.672498 | 5.555034 | 3.28×10⁻⁷ |
| SD | 1.304457 | −0.591078 | 2.39×10⁻⁸ |
| FC–SD | 10.182698 | −0.120099 | 2.34×10⁻⁷ |

The two individual cross slopes for the MP2 correction are −6.298578
and +6.178479. Their near cancellation and the zero trace make the full
tensor test important. The implementation keeps both derivatives and the
reference's signed nuclear g factors enter only in converting K to J.

The six outputs are consistent with reporting SCF couplings even on a
correlated energy job. They can serve as SCF controls. Inferring zero
MP2 corrections from them would conflict with the direct energy derivatives.
This observation is limited to these input settings and this program version.

```sh
python -m benchmarks.mp2_ssc --model ri --label native
python -m benchmarks.mp2_spin_ssc --model ri --label native --step .00035
python -m benchmarks.mp2_ssc_orca
python -m benchmarks.mp2_ssc_orca --run /path/to/orca --folder /fresh/scratch --save /tmp/ssc.json
pytest -q tests/test_mp2_ssc.py tests/test_mp2_ssc_gpu.py
```
