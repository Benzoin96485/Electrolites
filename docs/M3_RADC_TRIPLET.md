# Closed-shell triplet EE-ADC(2)

`electrolites.radc_triplet.solve` targets the $M_S=0$ component of
each triplet from a real, canonical RHF reference. It supports valence
and [core-excited triplets](M3_RADC_TRIPLET_CVS.md), conventional
or fitted correlation integrals, frozen occupied
and virtual orbitals, and host or CUDA execution. It needs the neutral
UADC equations in PySCF 2.13. adcc and ORCA are optional benchmark programs.

```python
from pyscf import gto, scf
from electrolites import radc_triplet, uadc_grad, uadc_population, adc_ops

mol = gto.M(atom="O 0 0 0; H 0 .75 .49; H 0 -.8 .52", basis="cc-pvdz")
mf = scf.RHF(mol).run(conv_tol=1.e-13, conv_tol_grad=2.e-10)
a = radc_triplet.solve(mf, 4, frozen=1, auxbasis="cc-pvdz-ri",
                       tol_residual=1.e-9, gpu=False)
print(a.E, a.residual, a.next_energy)  # hartree
t1 = uadc_population.solve(a, relaxed=True)[0]
print(t1.nto(spin_resolved=True).singular_values)
print(uadc_grad.kernel(a, index=0).gradient)  # total dE(T1)/dR, Eh/bohr
print(adc_ops.transient(a)["f_length"])       # T1 -> higher triplets
```

Omit `auxbasis` for conventional correlation with a conventional RHF.
A density-fitted mean field can also supply a fit. Specify a correlation
auxiliary basis explicitly to distinguish it from the SCF basis.
`frozen=1` freezes the lowest doubly occupied orbital. `frozen=[0, 3]`
freezes those two zero-based spatial orbitals in both spins.
`gpu=True` puts the UADC transformations, equations and eigensolver on
the device. Output arrays on the solver are on the host.

## Spin selection

The RHF spatial orbitals are duplicated into two spin blocks without
reoptimizing the determinant. For a closed shell with spin-independent
interactions a spin rotation by $\pi$ about $y$ commutes with the ADC
matrix. Its eigenvalue at $M_S=0$ is $(-1)^S$. Singles and doubles
on a singlet can carry $S=0,1,2$ only. The odd eigenspace therefore
isolates $S=1$ even when its energy coincides with a singlet. This
projection does not apply to a broken-symmetry reference.

For $o$ occupied and $v$ virtual active spatial orbitals let $n=ov$,
$m=\binom{o}{2}\binom{v}{2}$. Pair up the orthonormal
[UADC](M1_UADC_GPU.md) coordinates and use a difference divided by
$\sqrt{2}$ for each pair.

| Orbits under the rotation | Independent odd coordinates |
| --- | ---: |
| $\alpha$ and $\beta$ singles | $n$ |
| $\alpha\alpha$ and $\beta\beta$ doubles | $m$ |
| $\alpha\beta$ doubles $(ij,ab)$ and $(ji,ba)$ | $\binom{n}{2}$ |

The two fermionic interchanges in the mixed block have positive
combined sign. Fixed points are even. For the resulting isometry $Q$
we apply $Q^T M Q$ with a projected diagonal. The singles diagonal
includes the negative of the coupling to the spin partner. The doubles
block is diagonal at second order. Up to dimension 512 we reconstruct
the matrix from the singles columns and doubles energies. Larger
blocks use restarted symmetric Davidson with starts in each populated
sector. Every vector, including the extra root at the top of the
window when available, must pass the **full** residual test
$\lVert M Q x-\omega Q x\rVert$. Residuals alone cannot certify that
a low root in another spatial symmetry was found.

`U` holds the full spin-orbital columns. `X` contains opposite spin
transition blocks. The spin-summed ground-to-triplet electric dipole
and oscillator strength vanish. Use spin-resolved NTOs to inspect the
transition. Triplet-to-triplet moments can be nonzero. A negative gap
from an unstable closed-shell reference is retained as a signed
energy. [Optical analysis](M3_ADC_OPS.md) requires positive gaps.
There is no spin-orbit mixing or multiplicity factor of three in this
calculation.

`next_energy` gives the first additional Ritz value or infinity for a
complete space. `truncated_multiplet` warns of a split **spatial**
group within $10^{-8}$ Eh. Increase `nroots` for complete group
properties. For ammonia/6-31G the seventh and eighth gaps are both
0.5877131368 Eh. At seven requested roots the maximum discrepancy
against adcc was $2.95\,10^{-12}$ Eh in energy and **0.563** in an AO
spin transition element. With eight roots and one common orthogonal
alignment for both spins, the transition discrepancy was
$1.49\,10^{-10}$. A single vector in a degenerate space depends on
the diagonalizer.

## Independent checks

The [benchmark](../benchmarks/radc_triplet.py) builds the raising
operator by applying creation and annihilation operators to explicit
determinants. At $M_S=0$ it diagonalizes $S_-S_+$ and selects
eigenvalue 2. It does not use the spin-pair map. The adcc 0.17.0
comparison uses [triplet targeting](https://adc-connect.org/v0.15.0/calculations.html)
on the same RHF orbitals, with identical fitted integrals for RI cases.
We compare complete degenerate groups via aligned transition columns
and mean state densities.

| Control | Roots | Max gap error (Eh) | Max spin transition error (AO) | Max difference density error (AO) |
| --- | ---: | ---: | ---: | ---: |
| Determinants, small spaces | 34 | 1.14e-14 | 4.46e-14 | 2.29e-14 |
| adcc, small spaces | 34 | 7.78e-15 | 1.65e-11 | 1.16e-2 |
| adcc, larger spaces | 47 | 4.00e-15 | 1.01e-9 | 2.25e-3 |

We report the raw difference-density comparison. With $w_D$ the
squared norm of the adcc doubles block and $P_0^{(2)}$ its MP2
ground-state correction, the discrepancy obeys
$\Delta P_\mathrm{adcc}-\Delta P_\mathrm{here} = w_D P_0^{(2)}$
within $2.89\,10^{-11}$ and $4.10\,10^{-9}$ in the two sets. The
control uses adcc's own `mp2_diffdm` and excitation vector. The
unmodified determinant result supports the full reference subtraction
used here. See [UADC populations](M3_UADC_POPULATION.md) for the fixed
and relaxed density definitions.

Small spaces use STO-3G water (all electrons, frozen O 1s, and
cc-pVDZ-RI), LiH, HF, ammonia and methylene (last two frozen core), and
H₂/6-31G. Root counts in that order are 4, 4, 4, 6, 4, 5, 4, 3.
Larger cases are water/cc-pVDZ (6, full and frozen core RI), HF/6-31G
(6, frozen core), ammonia/6-31G (8), LiH/cc-pVDZ (8), H₂CO/6-31G
(4, frozen C and O 1s), CH₂/6-31G (4, frozen core and
def2-universal-jkfit) and H₂/cc-pVDZ (5).

With the same orbitals and options across all 81 roots, PySCF 2.13
and an A100 running GPU4PySCF 1.8.1 with the
[single-root correction](M1_ERI_SINGLE_ROOT.md) agreed to 2.56e-13 Eh
in the gaps, 1.96e-13 Eh in the extra root, 2.51e-10 in the AO spin
transition and 8.59e-10 in the mean difference density. The largest
electric oscillator strength from the ground state was below 1.3e-32.
At 1.6 Å in LiH/cc-pVDZ, using the legacy GPU integrals shifted one
of the first eight triplets by 8.52e-9 Eh. The corrected maximum at
a 1e-10 residual target is 2.15e-14 Eh.

[Derivative checks](../benchmarks/radc_triplet_grad.py) independently
displace the nuclei and apply static fields. Each point uses a fresh
RHF calculation and the adcc total energy, including the nuclear field
term. Spin transition overlap tracks the state. Symmetric derivatives
use steps 0.0004 and 0.0002 bohr or 0.0002 and 0.0001 au, followed by
Richardson extrapolation. The following maxima include the extra
undamped RHF iterations requested with `--tighten`.

| Controls | Points | Minimum overlap | Gradient (Eh/bohr) | Dipole (au) |
| --- | ---: | ---: | ---: | ---: |
| All coordinates and fields, eight small cases | 360 | 0.999979 | 6.13e-10 | 4.01e-10 |
| One coordinate and field component, six larger cases | 48 | 0.999993 | 4.13e-10 | 6.95e-10 |

Before tightening these 408 points, the LiH/STO-3G dipole differed by
$1.79\,10^{-7}$ au. With additional SCF iterations it differed by
$1.08\,10^{-11}$ au. LiH/cc-pVDZ changed from $5.15\,10^{-8}$ to
$3.78\,10^{-10}$ au. The analytic result and displacement steps were
held fixed.

```bash
python -m benchmarks.radc_triplet ammonia --frozen 1 --nroots 5 --determinants --adcc
python -m benchmarks.radc_triplet lih --basis cc-pvdz --nroots 8 --gpu --adcc
python -m benchmarks.radc_triplet_grad water --index 2 --fit --all --tighten
python -m benchmarks.radc_triplet_grad lih --basis cc-pvdz --roots 5 --tighten
python -m benchmarks.radc_triplet_orca "$SCRATCH/triplet-audit" --run --workers 4 \
    --write native.json --reference adcc.json
```

The last command requires ORCA 7.0.0 and adcc. The
[45 input controls](../benchmarks/data/radc_triplet_orca7.json) and
[spin and level-count references](../benchmarks/data/radc_triplet_adcc.json)
are included. See [spin labels and root selection](ORCA7_DISCREPANCIES.md#triplet-targeting-and-missing-low-roots-in-adc2)
for their interpretation.
