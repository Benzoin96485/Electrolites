# RI-CIS(D) for RHF singlets and triplets

[G05](Electrolites_Next_Development_Plan.md) adds a perturbative doubles
correction to a converged CIS excitation energy. The orbital energies,
CIS roots and singles amplitudes come from conventional RHF and its TDA
kernel. Only the correction uses resolution of the identity (RI).
All energies returned by [cis_d](../electrolites/cis_d.py) are in hartree.

## Usage

```python
import electrolites
from pyscf import gto, scf

electrolites.enable('cis_d')
from electrolites import cis_d

mol = gto.M(atom='O 0 0 0; H .05 .76 .60; H 0 -.81 .56', basis='def2-svp')
mf = scf.RHF(mol).run(conv_tol=1e-11, conv_tol_grad=1e-8)
td = mf.TDA()
td.singlet = True
td.run(nstates=3, conv_tol=1e-9, lindep=1e-16, max_cycle=150)
r = cis_d.analyze(td, auxbasis='def2-svp-ri')
scs = cis_d.rescale(r, (.333, 1.2, .43, 1.24))
print(r['cis'], r['excitation'], scs['excitation'])
```

Set `td.singlet = False` before solving for triplets. For GPU execution,
call `electrolites.patch('fastj', 'fastk', 'fastjk')` and create the
reference with `scf.RHF(mol).to_gpu()` before running SCF. The response
residual, three-index integrals and pair contractions then run on the
GPU. Scalars and the small arrays in the result return to the host.
Omitting `auxbasis` selects PySCF's `df.make_auxbasis(mol, mp2fit=True)`.
Use an explicit auxiliary basis to match a reference program.

Each output row keeps its **original CIS root index**. For example, the
third TiOCl₂ singlet falls below the first after correction. Reordering
only the energies would misassign transition properties.

| Result | Meaning |
|---|---|
| `cis`, `correction`, `excitation` | Bare CIS energies, weighted shifts and their sum |
| `components`, `channels` | Four unscaled columns in CTss, CTos, CUss, CUos order |
| `external`, `internal`, `v3`, `direct` | Same- and opposite-spin columns of XE, XI, V3 and U |
| `scaling`, `singlet`, `backend`, `auxbasis`, `naux` | Coefficients, spin, device and fitting information |
| `min_abs_denominator`, `root_residual` | Closest shifted denominator and largest absolute CIS residual per root |

The default coefficients are all one. `rescale` returns a new result
using the unscaled columns, so repeated reweighting needs no integrals,
SCF or response solves. Neither function changes the input TD object.

## Definition and spin conventions

[Rhee and Head-Gordon (2007), Eqs. 3–10 and 21–24](https://digital.library.unt.edu/ark:/67531/metadc925761/m2/1/high_res_d/949213.pdf)
give the CIS(D) and spin-scaled expressions. The coefficient order and
λ = 1 convention follow the [ORCA 7 manual, §5.7.10](https://www.faccts.de/docs/orca/7.0/manual/contents/spectroscopyproperties/tddft.html).
In [Head-Gordon et al. (1994), pp. 23–25](https://doi.org/10.1016/0009-2614%2894%2900070-0),
Eqs. (4b), (6a) and (8) define the MP2 amplitudes, the shifted
doubles resolvent and its numerator. In Eqs. (11)–(14), the product of
the ground-state doubles operator and the singles excitation generates
the triples. Subtracting the ground-state MP2 energy cancels the
disconnected part. A regression test adds a noninteracting spectator
with its own MP2 pairs and checks every component for a localized
excitation in both spin sectors. The 1994 numerical examples cover
singlets. The triplet checks below use separate determinant and ORCA
references.

Let $b=\sqrt{2}X$ be the unit-norm spatial CIS vector and $s$ be +1
for a singlet and −1 for a triplet. For each auxiliary index $P$,
let $L^P$ be the metric-orthogonalized three-index integrals and
$D^P=bL^P_{vv}-L^P_{oo}b$. Define

$$
A_{ijab}=\sum_P D^P_{ia} L^P_{jb},\qquad
B_{ijab}=\sum_P L^P_{ia} D^P_{jb},\qquad
\Delta_{ijab}=\epsilon_a+\epsilon_b-\epsilon_i-\epsilon_j .
$$

The direct terms use the bare excitation energy $\omega$. Both sums
run over ordered pairs.

$$
U_{\mathrm{ss}}=-\frac14\sum_{ijab}
\frac{[(A+B)_{ijab}-(A+B)_{ijba}]^2}{\Delta_{ijab}-\omega},
\qquad
U_{\mathrm{os}}=-\frac12\sum_{ijab}
\frac{[A_{ijab}+sB_{ijab}]^2}{\Delta_{ijab}-\omega}.
$$

The indirect terms $T=XE+XI+V3$ use **unshifted** MP2 denominators.
For $g_{ijab}=\sum_P L^P_{ia} L^P_{jb}$ and $h_{ijab}=g_{ijab}-g_{ijba}$,
the same- and opposite-spin amplitudes are $-h/\Delta$ and $-g/\Delta$.
XE and XI contract the virtual and occupied MP2 density terms with
$b^\mathsf{T} b$ and $bb^\mathsf{T}$. The V3 contractions use the
respective partners $h+s g$ and $g+s h$. The shift is the dot product
of the four coefficients with T(ss), T(os), U(ss), U(os).

## Scope and failure modes

The current implementation requires real canonical RHF orbitals for an
all-electron molecule in vacuum, a spherical basis and positive
excitation energies. The default uses all orbitals. For a leading
[frozen occupied core](M3_FROZEN_TD.md) use `cis_d.solve_frozen` before
analysis. The code rejects KS, unrestricted, full response, density-fitted
SCF, ECP, arbitrary orbital masks and solvent inputs.
For a double-hybrid response use [dh_td](M3_DH_TD.md), which checks
the RKS parent and supports TDA and full TDDFT. Corrections to
transition moments and analytic CIS(D) gradients remain open.

The code checks the CIS metric, convergence and residual against
`td.gen_vind()` (default `root_tol=1e-6`). A nonpositive orbital gap
or any |Δ − ω| at or below `denom_tol` (default 1e-8 Eh) raises an
error. There is no pole regularization or mixing of nearly degenerate
roots. Inspect denominators and root identities before interpreting a
large shift.

The CPU uses PySCF's in-core Cholesky fit. The GPU uses the existing
[RI integral engine](../electrolites/dfmp2_grad.py). Each retains the
full three-index MO factors and processes one root at a time. The
four-index work arrays scale as `block_size × nocc × nvir²` with four
occupied orbitals per block by default. Reducing the block size leaves
the storage cost of the three-index factors unchanged.

## Independent checks

The [LiH/STO-3G determinant test](../tests/test_cis_d.py) constructs
the four-index interaction from raw three-center integrals and the
inverse Coulomb metric. It normal-orders that interaction using the
original orbital energies. Projection of H|CIS⟩ onto double excitations
gives U. Acting with the singles operator on the ground-state MP2
vector gives the triples contribution to T, from which the MP2 energy
is subtracted. Separating the ground and excited pairs by spin checks
all four channels for roots 1 and 4 of both multiplicities to 1e-10 Eh.
The tests also exercise phase reversal, different block sizes, a
mismatched spin, convergence checks, pole detection and rescaling.

[The ORCA 7.0.0 data](../benchmarks/data/cis_d_orca7.json) contain the
inputs, scaling coefficients, component tables and excitation energies.
Use RHF, def2-SVP, def2-SVP/C, no frozen orbitals, no COSX and DCorr 4.
The [benchmark](../benchmarks/cis_d.py) solves four roots per spin with
the dense CIS solver and compares the first three with ORCA's three
requested roots. The 14 inputs give **18 distinct states and 84 energy
comparisons**. Water and formaldehyde each have the unscaled correction,
the example SCS coefficients and four separate unit-vector choices.
TiOCl₂ has the first two choices. Each input covers both multiplicities.

| Maximum absolute error against ORCA (Eh) | Values | CPU | GPU |
|---|---:|---:|---:|
| Unscaled excitation | 18 | 4.32e-7 | 4.56e-7 |
| SCS excitation | 18 | 4.31e-7 | 4.53e-7 |
| Single-channel excitation | 48 | 1.89e-7 | 1.89e-7 |
| XE, XI, V3, T and U by spin | 180 | 4.98e-6 | 4.98e-6 |
| Recovered bare CIS | 12 | 3.78e-9 | 3.69e-9 |
| Recovered individual T and U shifts | 48 | 1.86e-7 | 1.86e-7 |

Energies use the full precision of `totalEnergy` minus `e0` in the
`$CIS_Energies` block of ORCA's `calc.property.txt`. Each input was
checked against the multiplicities and six printed STATE energies.
The largest discrepancy occurs for the second TiOCl₂ singlet. The
component table agrees within its five-decimal printing precision.
The minimum absolute shifted denominator is 0.7037 Eh.

For water and formaldehyde, the sum of the four single-channel energies
minus the unscaled corrected energy equals three times the bare CIS
energy. Subtracting the recovered CIS energy from each single-channel
energy gives a higher precision check of both the ordering and signs.
The recovered channels reproduce ORCA's separate SCS calculation to
within 1.1e-14 Eh. These derived checks reuse the 84 energies above.

Across all four roots per spin, the two independently converged backends
agree within 4.73e-9 Eh for bare CIS, 3.02e-8 Eh for any individual T or
U channel and 7.07e-8 Eh for the unscaled corrected energies. Both
repetitions of the correction on each solved reference returned the same
four channels. The maximum CIS residual was 6.30e-13 Eh.

## Execution and memory

Perlmutter measurements used one A100 (40 GiB), four CPU threads and
the three patches above. Each molecule ran in its own process, first
singlets and then triplets. Each spin sector ran a new SCF and dense
CIS solve, then two corrections on the same four roots. The first
correction includes setup. Both calls rebuild the RI factors.

| Case | SCF + CIS (s) | First correction (s) | Repeat (s) |
|---|---:|---:|---:|
| H₂O singlets | 4.85 | 1.26 | 0.106 |
| H₂O triplets | 0.50 | 0.133 | 0.106 |
| TiOCl₂ singlets | 9.94 | 1.16 | 0.366 |
| TiOCl₂ triplets | 5.46 | 0.358 | 0.356 |

The monitor sampled every 0.2 s. Wall time includes process startup and
both spin sectors. Device memory includes allocator reservations and
the sampled peak is a lower bound. Host memory is the process high-water
mark observed during sampling.

| Case | AO / auxiliary | Wall (s) | GPU (MiB) | Host (MiB) |
|---|---:|---:|---:|---:|
| H₂O | 24 / 76 | 17.66 | 2434 | 1222 |
| TiOCl₂ | 81 / 315 | 22.58 | 2614 | 2208 |

For comparison, a separate eight-thread CPU run took 0.009 s on water
and 0.79–0.80 s on TiOCl₂ for each repeat correction. These small cases
measure the correction stage and do not establish a general speedup.

## Reproduction

```bash
python -m pytest -q tests/test_cis_d.py tests/test_cis_d_gpu.py
python -m benchmarks.cis_d --repeats 2
python -m benchmarks.cis_d --gpu --repeats 2
python -m benchmarks.dlpno_resource_monitor --interval .2 --output memory.json -- \
    python -m benchmarks.cis_d --gpu --repeats 2 tiocl2
```
