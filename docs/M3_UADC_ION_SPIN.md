# Total spin after electron removal and addition

Pass a UHF [charged ADC(2) window](M3_ADC_CHARGED.md) to
`electrolites.uadc_spin.analyze` to obtain the effective $S^2$ matrix
for every complete IP, EA or [CVS-IP](M3_ADC_CVS_IP_WINDOW.md) group.
A spin channel specifies which electron was added or removed.
States in one channel can have different total spins. At the UHF
limit of a closed shell this distinction resolves doublet and quartet
satellites within a single degenerate group.

## Example with an NH₂ radical

```python
from pyscf import gto, scf
from electrolites import adc_charged, uadc_spin

mol = gto.M(atom="N 0 0 0; H 0 .76 -.5; H .1 -.8 -.45",
            spin=1, basis="sto-3g", verbose=0)
mf = scf.UHF(mol).run(conv_tol=1.e-13)
a = adc_charged.solve(mf, "ip", 5)
for g in uadc_spin.analyze(a):
    print(g.indices, g.energies, g.by_projection)

core = adc_charged.solve(mf, "ip", 5, ncvs=1, correlate_core=False)
first, = uadc_spin.analyze(core, [0])
print(first.projection, first.matrix, first.excess(1))

attached = adc_charged.solve(mf, "ea", 5)
print(uadc_spin.analyze(attached, [0])[0].excess(0))
```

The HF determinant has $\langle S^2\rangle=0.75518272$ and
$M_S=1/2$. Here energies are final minus initial, in hartree.
The positive addition energy in this small basis indicates an
energy cost. The second and third IP roots have the same spin
projection and very different spin expectations.

| Sector | Root | Energy | Final $M_S$ | Effective $S^2$ |
|---|---:|---:|---:|---:|
| IP | 0 | 0.31588286 | 1 | 1.99950140 |
| IP | 1 | 0.36911947 | 0 | 1.13938994 |
| IP | 2 | 0.39797806 | 0 | 0.00050604 |
| EA | 0 | 0.27365213 | 0 | 0.00063706 |
| EA | 1 | 0.69669705 | 1 | 1.99989579 |
| CVS-IP | 0 | 15.09513716 | 1 | 1.99952170 |
| CVS-IP | 1 | 15.12145458 | 0 | 1.04316092 |

As in the [neutral calculation](M3_UADC_SPIN.md), `indices` selects
whole counted groups. The result gives `bare`, `first` and `second`
contributions in the signed column basis. `matrix` adds these orders,
`eigenvalues` gives its invariant principal values, and `mean` gives
its normalized trace. `excess(S)` subtracts $S(S+1)$ for one
integer or half-integer target compatible with the entire group.
Small negative excesses are possible for the truncated operator.

`projection` is the matrix of $S_z$. `by_projection` groups principal
values by $M_S$ after resolving the eigenspaces of `projection`.
Use it to pair a spin expectation with its conserved projection,
including after rotations of the supplied columns. The result has
no automatic spin assignment or spin purification. Energy groups
can include close but distinct energies according to the charged
solver's `margin`. A generic rotation of nondegenerate eigenvectors
can fail the residual check. Restrict rotations to equal-energy
subspaces.

The function accepts real, canonical, molecular UHF calculations
with complete original orbital bases, conventional or fitted
interactions, and separate frozen and core orbital masks for each
spin. A closed-shell determinant can be converted by `mf.to_uhf()`.
The spatial RHF solver stores only one doublet partner and uses a
different ADC metric. The low-level GPU `get_spin_square()` continues
to serve neutral states. The charged interface requires the checked
window, full property amplitudes and an unchanged reference.

## Operator and perturbation orders

The [Stahl, Banerjee and Sokolov construction](https://arxiv.org/pdf/2204.13164v2#page=4),
Eqs. (20)–(26), gives expectation values as matrix elements of
the transformed operator between charged configurations.
We use the [spin ladders and commutators](M3_UADC_SPIN.md#operator)
of the neutral implementation. The complete ladder intermediate can
extend beyond the selected core space. The input columns follow the
[charged phase convention](M3_ADC_ION_CONFIGURATIONS.md) with
primary and satellite sectors

| Process | Primary | Satellite | $M_S$ after α | $M_S$ after β |
|---|---|---|---|---|
| IP or CVS-IP | 1h | 2h1p | $m-1/2$ | $m+1/2$ |
| EA | 1p | 2p1h | $m+1/2$ | $m-1/2$ |

Here $m$ is the original spin projection. For the matrix $Y_s$ of
rows carrying net electron spin $s$, write $W_s=Y_s^T Y_s$.
The projections of the first moment and the ladder offset are

```math
 M=\sum_s m_s W_s,\qquad C=\sum_s m_s(m_s+1) W_s.
```

The individual solver columns may mix both spins inside an exact
degeneracy. Assigning an offset from each column's mean projection
alone loses the second moment. We form both matrices before adding
$C$ to the bare $S_-S_+$ block. Eigenvalues of $M$ must agree
with the spin counts of the charged group.

All primary–primary matrix elements include orders through two.
Primary–satellite elements include both the bare and first-order
terms. Satellite–satellite elements use the bare operator.
The [contraction generator](../electrolites/_uadc_spin.py) builds
the occupied and virtual ladder contributions directly. Per batch of
$k$ columns, the IP and EA vectors require $O(ko^2v)$ and $O(kov^2)$
entries, respectively. The MP doubles require $O(o^2v^2)$ entries
apart from temporary arrays and integrals. Batches preserve a complete
group even when larger than the normal width.

### Amplitudes particular to the spin observable

PySCF 2.13.0 IP/EA-ADC(2) Dyson moments need first-order doubles
and second-order singles. The two-body spin operator also has a
contribution $[S^2,T_2^{(2)}-T_2^{(2)\dagger}]$ between primary
states. The solver's existing placeholder for $T_2^{(2)}$ can
therefore leave a measurable error in a charged spin expectation.

A private ground-state amplitude build requests the full EE property
orders on the solver backend. It uses the original active masks,
correlation integral model and `correlate_core` choice. The IP
`include_double_core` switch acts on the input poles. The rebuilt
first-order doubles and second-order singles must agree with those
stored by the charged solver within $10^{-10}$. The original object,
its Dyson amplitudes and eigenvectors stay unchanged. There is no
additional diagonalization. This spin evaluation adds the cost of
the virtual ladder transformation even for IP.

## Resolving a degenerate satellite group

```python
mol = gto.M(atom="He 0 0 0; He 0 0 25", basis="6-31g",
            unit="Bohr", verbose=0)
mf = scf.RHF(mol).run(conv_tol=1.e-13).to_uhf()
a = adc_charged.solve(mf, "ip", 5, max_roots=24)
g, = uadc_spin.analyze(a, [4])
print(a.window_sizes, g.indices, g.by_projection, g.mean)
```

The fifth root belongs to a 16-dimensional group at 3.22811259 Eh.
The rank count gives windows 5 and 20. The default upper limit of 13
would truncate this group and the solver rejects it. The spin-square
spectrum in each of $M_S=\pm1/2$ contains six values of 0.75 and two
of 3.75. The group mean is 1.5. These counts include only the two
accessible spin projections of each quartet.

Further tests rotate four- and six-dimensional groups of H₂O with
frozen orbitals, including arbitrary combinations of the two spins.
The full $S_z$ and $S^2$ matrices transform by orthogonal congruence
and the spin-resolved principal values stay fixed. In the same IP
spectrum, roots 14 through 19 form one numerical group at the default
margin with spread $1.52\times10^{-6}$ Eh. Rotating all six as if
they were exactly degenerate fails the host residual check.

## Numerical validation

```sh
python -m pytest -q tests/test_uadc_ion_spin.py tests/test_uadc_spin.py
python -m pytest -q tests/test_uadc_ion_spin_gpu.py tests/test_uadc_spin_gpu.py
python -m benchmarks.uadc_ion_spin --tiny
python -m benchmarks.uadc_ion_spin --complete
python -m benchmarks.uadc_ion_spin --closed
python -m benchmarks.uadc_ion_spin --edges
```

Add `--gpu` to the [benchmark](../benchmarks/uadc_ion_spin.py) for
CUDA solves, amplitude transformations and spin contractions.
The determinant and density references run on CPU.

### Full Fock-space and closed-shell controls

For NH₂ in STO-3G the independent calculation forms both allowed
charged determinant sectors and each complete spin-raised sector.
Bit operations give the signs of the excitation strings. The
reference constructs the MP generators from Slater–Condon elements,
uses sparse matrix products for the nested commutators and obtains
the charged vectors by a separate
[determinant diagonalization](../benchmarks/radc_charged.py).
Each order, two linear combinations across all roots, the projections
and the principal values within every group are checked.

The small windows retain five roots each. Complete spectra use
frozen indices $((0,6),(0,1))$ and the nonprefix occupied
selection $((1,3),(2))$ for CVS-IP. Both suites include all four
combinations of the two core switches and conventional or fitted correlation.
The latter uses a conventional HF determinant, while conventional
correlation uses a fitted J/K reference.

| Case per backend | Roots | Maximum group error on CPU | Maximum group error on A100 |
|---|---:|---:|---:|
| 12 small windows | 60 | 8.20e−13 | 9.80e−13 |
| 12 complete spectra | 394 | 4.73e−13 | 2.23e−12 |

For water in six conventional and fitted closed-shell controls,
the UHF doublet partners match a separate RHF calculation within
$2.09\times10^{-14}$ Eh. Principal spin values differ from 0.75
by at most $2.45\times10^{-15}$ and both higher-order corrections
vanish within $3.30\times10^{-17}$.

### K shells and independent density formulas

Four conventional cc-pVDZ K-edge calculations give the following
principal values. CO⁺ retains the second K shell in the valence space.
The last column is the largest absolute shift over four poles from
zeroing just the second-order doubles in the density reference.

| Edge | HF $S^2$ | Pole $S^2$ | Shift |
|---|---:|---|---:|
| NH₂, N | 0.755990 | 1.999843, 1.036557, 2.043974, 1.043973 | 0.001553 |
| CH₂, C | 2.012864 | 3.751594, 1.828621, 0.832866, 1.737138 | 0.003332 |
| CO⁺, C | 1.008491 | 2.180236, 1.250843, 1.177046 (×2) | 0.016585 |
| CO⁺, O | 1.008491 | 1.090385, 2.089872, 1.177046 (×2) | 0.014974 |

Including the corresponding RI runs gives 32 K-edge poles per
backend. CPU and A100 principal values agree within
$2.01\times10^{-13}$. The largest effect from zeroing the second-order
doubles is 0.016606 at the fitted C edge.

An optional `python -m benchmarks.uadc_ion_spin --pyscf` comparison
requires PySCF's charged spin routines. The reported check used
the [IP](https://github.com/pyscf/pyscf/blob/307b0c86bafa740dd23e4630170beb429a759ce7/pyscf/adc/uadc_ip.py#L3221)
and [EA](https://github.com/pyscf/pyscf/blob/307b0c86bafa740dd23e4630170beb429a759ce7/pyscf/adc/uadc_ea.py#L3806)
density contractions from [PySCF change 3615](https://github.com/pyscf/pyscf/pull/3615).
The two modules were loaded separately alongside PySCF 2.13.0 and
passed as `reference` to `external` in the benchmark. The host 1-RDM
and charged solve used 2.13.0. Each density contraction receives
the same vectors and the reconstructed MP amplitudes. This isolates
the property formulas. The [upstream amplitude selection](https://github.com/pyscf/pyscf/blob/307b0c86bafa740dd23e4630170beb429a759ce7/pyscf/adc/uadc_amplitudes.py#L1029-L1032)
reserves the second-order doubles for EE at ADC(2).

For the same comparison with a separate copy of the two upstream
modules, run the following from a directory containing the two linked
files. Keep the installed package on the normal Python import path.

```python
from itertools import product
import uadc_ip, uadc_ea
from benchmarks.uadc_ion_spin import external

for (sector, core), fit, frozen in product(
        [("ip", False), ("ea", False), ("ip", True)], (False, True), (False, True)):
    module = uadc_ip if sector == "ip" else uadc_ea
    print(external(sector, fit, core, reference=module, frozen=frozen))
for name, fit in product(("NH2", "CH2", "carbon", "oxygen"), (False, True)):
    print(external("ip", fit, True, reference=uadc_ip, edge_name=name))
```

In addition to the K edges, this test covers 60 NH₂ poles in IP,
EA and CVS-IP with both integral models and both full and frozen
spaces. Diagonal expectations agree within $1.20\times10^{-14}$,
and spin projections from the electron counts agree within
$8.89\times10^{-16}$. Frozen and active orbital indices enter both
checks. The additional [odd-sector diagnostic](M3_UADC_SPIN.md#valence-numbers-and-the-2026-erratum)
isolates all contractions with one or three occupied indices.
The two formulations agree on those contributions within
$2.67\times10^{-15}$. In the first O K-edge pole of CO⁺ the
contribution is −0.09598451. Explicit interference of determinant
ladder maps checks this decomposition independently in STO-3G.

The [2022 article](https://doi.org/10.1063/5.0097333) and its
[preprint](https://arxiv.org/pdf/2204.13164v2#page=4) provide the
charged effective-operator construction. The supplementary geometries,
individual spin values and expanded density equations remain to be
verified. The [2026 erratum](https://pubmed.ncbi.nlm.nih.gov/42170879/)
refers to the 2024 neutral paper. Its full text was unavailable.
The odd-sector tests are algebraic controls. They establish neither
the scope nor the numerical contents of the erratum. No sector is
disabled in the public calculation.
