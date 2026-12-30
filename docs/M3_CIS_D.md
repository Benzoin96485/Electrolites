# RI-CIS(D) for RHF and UHF references

[G05](Electrolites_Next_Development_Plan.md) adds a perturbative doubles
correction to a converged CIS excitation energy. The orbital energies,
CIS roots and singles amplitudes come from RHF or UHF and its TDA
kernel. Choose conventional integrals (default) or a
[density-fitted SCF and response](M3_TD_DF.md). The doubles correction
uses an independent resolution of the identity (RI).
All energies returned by [cis_d](../electrolites/cis_d.py) are in hartree.
Open-shell references are described under [unrestricted references](#unrestricted-references).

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
| `parent_fit`, `jfit`, `jkfit`, `parent_residual` | SCF and response approximation, fitting basis and fitted canonical Fock check |
| `pair_mask`, `pair_count` | Window solutions only. Effective singles mask and number of retained pairs |
| `reference` | `'RHF'` or `'UHF'`. For UHF `singlet` is `None` |
| `s2`, `reference_s2` | UHF only: ⟨S²⟩ of each CIS root and of the reference |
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

## Unrestricted references

`cis_d.analyze` also accepts spin-conserving UHF TDA from PySCF or
gpu4pyscf. The result has the same keys and the same four channels.

```python
mol = gto.M(atom='O 0 0 0; H 0 0 .97', spin=1, basis='def2-svp')
mf = scf.UHF(mol).run(conv_tol=1e-12, conv_tol_grad=1e-9)
td = mf.TDA().run(nstates=8, conv_tol=1e-9)
r = cis_d.analyze(td, auxbasis='def2-svp-ri')
print(r['excitation'], r['s2'])
```

This prints 0.00239, 0.16270 and 0.30221 Eh for the first three roots,
with ⟨S²⟩ 0.757, 0.759 and 2.397. With `nstates=3` PySCF's Davidson
solver skipped the 4.65 eV root. With six roots and `conv_tol=1e-10`
one root stayed unconverged, which `analyze` rejects. Request extra
roots or check them with a dense solve. The
[benchmark](../benchmarks/ucis_d.py) provides `dense(mf, nroots)`.
For a frozen core pass a fresh response to `cis_d.solve_frozen(td, ncore)`
on CPU or GPU. The same number of the lowest orbitals is frozen in each
spin, see [frozen cores](M3_FROZEN_TD.md#unrestricted-parents).

The spin-orbital expressions are Eqs. (8), (11) and (14) of
[Head-Gordon et al. (1994)](https://doi.org/10.1016/0009-2614%2894%2900070-0):

$$
\omega^{(D)}=-\frac14\sum_{ijab}\frac{(u_{ij}^{ab})^2}{\Delta_{ij}^{ab}-\omega}
+\sum_{ia}b_i^a v_i^a ,
$$

$$
v_i^a=\frac12\sum_{jkbc}\langle jk\|bc\rangle
\left(b_i^b a_{jk}^{ca}+b_j^a a_{ik}^{cb}+2b_j^b a_{ik}^{ac}\right),
$$

with $a_{ij}^{ab}=-\langle ij\|ab\rangle/\Delta_{ij}^{ab}$ and the unit
vector $b$ over both spins. The three terms of $v$ are XE, XI and V3.
Each channel is labeled by the spin of its pair. In U this is the
doubly excited pair. In T it is the MP2 pair $a$. Same-spin means αα
plus ββ. The code evaluates each spin block with RI factors $L^\sigma$
in its own orbitals. For the opposite-spin pair $i a\in\alpha$,
$j b\in\beta$:

$$
u_{ia,jb}=\sum_P\left(D^{\alpha P}_{ia}L^{\beta P}_{jb}
+L^{\alpha P}_{ia}D^{\beta P}_{jb}\right),
\qquad D^\sigma=b^\sigma L^\sigma_{vv}-L^\sigma_{oo}b^\sigma .
$$

V3 contracts $a$ with $\Omega_{kc}=\sum_{jb}\langle jk\|bc\rangle b_j^b$,
the action of the TDHF B matrix on $b$. For $kc$ of spin σ,
$\Omega^\sigma=\sum_P(q^P_\alpha+q^P_\beta)L^{\sigma P}_{ov}
-\sum_P L^{\sigma P}_{ov}b^{\sigma\mathsf T}L^{\sigma P}_{ov}$ with
$q^P_\sigma=\sum_{jb}L^{\sigma P}_{jb}b^\sigma_{jb}$. The MP2 parts of XE
and XI do not depend on the root. They are formed once and contracted
with $b^{\sigma\mathsf T}b^\sigma$ and $b^\sigma b^{\sigma\mathsf T}$.
The occupied α block of the opposite-spin XI needs every α index, so
it is accumulated in a second pass over β strips. U and the pole check
loop over roots, as for RHF. `s2` is the CIS ⟨S²⟩ of the
[unrestricted spectra](M3_UXAS.md#choosing-windows-and-interpreting-results).

For a closed-shell UHF reference the spin blocks are equal. A singlet
has $b^\alpha=b^\beta=b/\sqrt2$ and an $M_S=0$ triplet
$b^\alpha=-b^\beta=b/\sqrt2$. The UHF channels then reduce to the RHF
expressions above. UHF TDA does not produce $M_S=\pm1$ triplets.

## Scope and failure modes

The RHF path requires real canonical RHF orbitals for an
all-electron molecule in vacuum, a spherical basis and positive
excitation energies. The default uses all orbitals. For a leading
[frozen occupied core](M3_FROZEN_TD.md) use `cis_d.solve_frozen` before
analysis. Use [solve_window](M3_TD_WINDOWS.md) for explicit occupied
and virtual lists, which can differ between alpha and beta. The code
also accepts [individual singles masks](M3_TD_PAIR_MASK.md) in these
lists. A mask leaves the full listed orbital spaces in the doubles sums.
The code rejects KS, ROHF, full response, ECP and solvent inputs.
For fitted parents choose either `cis_d.reference(mol, jfit=...)`
for exact exchange or `cis_d.reference(mol, jkfit=...)` to fit J and K.
For a double-hybrid response use [dh_td](M3_DH_TD.md), which checks
the RKS or [UKS](M3_DH_TD.md#open-shell-references) parent and supports
TDA and full TDDFT. Analytic state gradients and permanent dipoles use
`cis_d_grad` on conventional [RHF](M3_CIS_D_GRAD.md) and spin-conserving
[UHF](M3_UCIS_D_GRAD.md) references. For [absorption and ECD with
CIS(D) energy shifts](M3_DH_TD_STRENGTH.md) use `dh_td_strength`.
It retains the original CIS transition density.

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

## UHF checks

The [UHF tests](../tests/test_ucis_d.py) build FCI strings with
separate α and β orbitals in PySCF `direct_uhf`. Each Fock matrix of
the fitted normal-ordered Hamiltonian is diagonal in its own orbitals.
Projecting H|CIS⟩ onto αα, ββ and αβ doubles gives U(ss) and U(os).
The triples of the singles operator on the MP2 vector, minus the MP2
energy, give T. Roots 1, 4 and 6 of doublet NH₂ and triplet CH₂
(STO-3G) agree in all four channels within 1e-10 Eh, as do three roots
with one frozen orbital. The other tests compare:

- UHF from RHF orbitals of water with RHF singlets and $M_S=0$ triplets,
  all eight XE, XI, V3 and U columns within 1e-12 Eh;
- triplet CH₂ with the α and β electrons exchanged, within 1e-12 Eh;
- a noninteracting fragment with its own MP2 pairs, for random spin
  blocks of different sizes, within 1e-13 Eh;
- a rotation inside each exactly degenerate pair of planar CH₃,
  within 1e-10 Eh;
- strip sizes, phases and invalid inputs.

[The ORCA 7.0.0 UHF data](../benchmarks/data/ucis_d_orca7.json) store
the decks, ⟨S²⟩, the unscaled component table and the excitation
energies of the full, SCS and four single-channel runs. They use
UHF/def2-SVP, def2-SVP/C, no frozen orbitals, no COSX, DCorr 4 and
3 roots. The cases are OH, NH₂ and t-butyl doublets, triplet CH₂ and
closed-shell water. The t-butyl geometry is generated in the benchmark
and has 101 basis functions. Electrolites solves 5 dense CIS roots and
compares the first 3. Each case gives 18 energy comparisons, 90 over
the five cases.

| Maximum absolute error against ORCA (Eh) | Values | CPU | GPU |
|---|---:|---:|---:|
| Unscaled and SCS excitation | 30 | 4.88e-7 | 4.88e-7 |
| Single-channel excitation | 60 | 3.09e-7 | 3.09e-7 |
| XE, XI, V3, T and U by spin (5 decimals) | 150 | 4.98e-6 | 4.98e-6 |
| Recovered bare CIS | 15 | 6.99e-9 | 7.05e-9 |
| Recovered individual T and U shifts | 60 | 3.08e-7 | 3.08e-7 |
| ⟨S²⟩ (6 decimals) | 15 | 8.06e-6 | 8.06e-6 |

Water is the largest error in both tables, as in the RHF data.
The third OH and NH₂ roots are quartet-like (⟨S²⟩ 2.40 and 2.56) and
the water roots alternate between triplets and a singlet. ORCA and
Electrolites agree on each ⟨S²⟩. The
second and third t-butyl roots are degenerate and agree channel by
channel, as the rotation test requires. In ORCA's SCS output the
v(ext), v(int), v(3), Triples and u columns are scaled values in Eh
under an eV heading. The Final, Init. and Total columns are in eV. The
comparison uses the unscaled component table and the energies in
`calc.property.txt`. The minimum shifted denominator is 0.625 Eh and
the largest CIS residual 1.4e-12 Eh. Over all five solved roots the
separately converged CPU and GPU references agree within 2.3e-10 Eh
for corrected excitations and 8.9e-11 Eh for channels.

`python -m benchmarks.ucis_d --write DIR` writes the 30 decks.
`--read DIR` extracts the data after running ORCA in each directory.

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

For UHF, repeated corrections of 5 roots took 0.019–0.021 s for the
small cases and 1.80 s for t-butyl (101 / 318) on four EPYC 7763
threads. The pair GEMMs took 0.97 s of the t-butyl time and the RI
factors 0.21 s. One A100 took 0.17–0.20 s for the small cases and
0.25 s for t-butyl. The first GPU correction of a process took 0.86 s
for OH. Host high-water marks of the t-butyl processes, including SCF
and the dense CIS solve, were 945 MiB on the CPU and 1987 MiB with
the GPU.
The UHF loops hold one strip of `block_size × nocc × nvir²` per spin
block and, per root, the rotated factors $D^\sigma$ of both spins.
For the GPU t-butyl reference the SCF started from the CPU density with
`conv_tol=1e-9` and `conv_tol_grad=1e-7`. With 1e-12 the gpu4pyscf
energy kept rising by 1e-10 Eh per cycle and differed from the CPU
by 3.7e-9 Eh.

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
