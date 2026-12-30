# Canonical closed-shell CCSD(2)F12

[CCSDF12](../electrolites/ccsd_f12.py) adds a fixed-amplitude,
second-order geminal correction to a converged molecular RHF-CCSD
calculation. For UHF use [UCCSDF12](M5_UCCSD_F12.md). All energies
are in hartree.

```python
from pyscf import cc, gto, scf
from electrolites.ccsd_f12 import CCSDF12

mol = gto.M(atom='O 0 0 .37; H .78 0 -.18; H -.78 0 -.18', basis='aug-cc-pvdz')
mf = scf.RHF(mol).run(conv_tol=1e-12, conv_tol_grad=1e-8)
solver = cc.CCSD(mf, frozen=1).run(conv_tol=1e-11, conv_tol_normt=1e-9)
f12 = CCSDF12(solver, 'aug-cc-pvdz-optri', 'aug-cc-pvtz-ri', gamma=1.1).run()
print(f12.e_ccsd, f12.e_f12, f12.e_cabs, f12.e_tot)
f12.ccsd_t()
print(f12.e_t, f12.e_tot)
```

The CC solver supplies the conventional correlation energy, amplitudes,
orbital order and frozen core. Use PySCF CCSD or DF-CCSD on the CPU.
On a GPU, use Electrolites `DFCCSD` or GPU4PySCF `ccsd_incore.CCSD`
with `electrolites.patch('fastccsd')` and `electrolites.enable('ccsd_t')`.
In GPU4PySCF 1.8.1 the unpatched incore solver fails before the F12
step for frozen-core water. Its `_direct_ovvv_vvvv` slices the full MO
matrix at the active occupied count, so the virtual block and amplitudes
disagree by the number of frozen orbitals. The benchmark activates both
project implementations.

| Choice | Meaning |
|---|---|
| `approximation` | C by default. D omits the CABS-CABS exchange block in B and in the CABS singles calculation. |
| `ladder` | `'exact'` for four-center Coulomb exchange in the amplitude terms, `'df'` for a fit with `auxbasis`. By default the choice follows the CC solver. |
| `cabs_ladder` | False uses the standard approximation in the amplitude-dependent V terms. True restores the occupied-CABS products there. |
| `cabs`, `gamma`, `geminal`, `decontract`, `cabs_tol` | As in [MP2-F12](M5_MP2_F12.md). The default exponent is 1 bohr⁻¹. |
| `max_memory` | Target block size in MB for integral generation and the exact ladder. Dense three-index arrays and the CC amplitudes must still fit in memory. |

Both exact and density-fitted RHF are supported. A fitted SCF uses its
own fitting set for the enlarged Fock matrix. The F12 kernels use their
individual operator metrics and `auxbasis` in all cases. A DF-CCSD solver
can use yet another fitting set. Set it equal to `auxbasis` to compare
to [DLPNO-CCSD-F12](M5_DLPNO_CCSD_F12.md) at zero cutoffs. Integral
construction and CABS diagonalization run on the host. GPU solvers use
CuPy for pair contractions, including fitted ladders. Four-center exchange
uses the GPU for the ordinary ladder and the host for the enlarged
`cabs_ladder=True` diagnostic.

## Energy and sources

The direct canonical source is [J. Zhang, dissertation, chapter 4,
pp. 45–47](https://vtechworks.lib.vt.edu/server/api/core/bitstreams/0b557cdd-9865-4547-8336-cd4e2ae9a2db/content#page=59).
The chapter opening on p. 41 identifies the text reproduced with
permission from [Zhang and Valeev (2012)](https://doi.org/10.1021/ct3005547).
The [published supporting information, pp. 2–4](https://doi.org/10.1021/ct3005547.s001)
gives the spin-resolved intermediates. Equations (4.5)–(4.12) of the
dissertation use conventional CCSD, $\Lambda\simeq T^\dagger$, a
geminal-only first-order state and the strong-orthogonality projector.
Equations (4.13)–(4.19) give the spin weights and a six-Gaussian fit
to $-\exp(-\gamma r_{12})/\gamma$. Equations (4.20)–(4.31) specify
the canonical energy. The paper's computational settings (p. 48)
include robust fitting. Here each fitted operator uses its own metric,
as in the DLPNO control.

For comparison, [Kumar, Neese and Valeev (2020), pp. 6–9](https://arxiv.org/pdf/2008.03237#page=10)
give the following equivalent steps in the untruncated orbital limit.

| Equations | Calculation |
|---|---|
| (1)–(5) | Conventional CCSD and optional unscaled (T), plus independent reference and correlation corrections. |
| (6)–(14) | Projected geminal and the singlet and triplet cusp coefficients 1/2 and 1/4. |
| (15)–(18) | Twice the dressed V. Its terms are linear in singles and doubles, including the Fock coupling C contracted with doubles. |
| (19)–(23) | B and the occupied-Fock subtraction. In canonical orbitals the latter is $(\epsilon_i+\epsilon_j)X$. |
| Following (23) | Standard approximation, approximation D and spin sum. The opposite-spin sum includes $i\alpha,i\beta$ pairs. |

The earlier screened [Torheyden and Valeev functional, p. 3413](https://doi.org/10.1039/B803620A),
Eqs. (19)–(29), imposes the extended Brillouin condition and keeps
only doubles in Eq. (29) for RHF. The present singles and C terms follow
the later Eq. (4.22) and Kumar Eq. (16). No CCSD residual is modified.
The formula has neither a product of two singles amplitudes nor a
separate MP2-like quadratic doubles relaxation. CCSD-F12a/b, F12*,
scaled triples, gradients, open shells and noncanonical orbitals are
outside this interface.

### Spatial-pair contraction

Take an unordered active pair $i\ge j$. For the singlet use $\sigma=+1$,
for the triplet $\sigma=-1$. Apply $N_{ij}(1+\sigma P_{12})$, where
$N_{ii}=1/2$ and $N_{ij}=1/\sqrt{2}$ for distinct indices, to the
ordered product $|ij\rangle$ and to each amplitude matrix. Skip the
diagonal triplet. With occupied indices $i,j,m$, virtual $a,b$, orbital
basis (OBS) indices $p,q$ and CABS indices $a'$, the ordered matrices are

$$
 A^{(1)}_{ib}=t_j^b,\qquad A^{(1)}_{aj}=t_i^a,\qquad
 A^{(2)}_{ab}=t_{ij}^{ab}.
$$

Let $u$ be the normalized orbital pair, $w=c f|u\rangle$ its
unprojected geminal with the cusp coefficient $c$, and $A$ either
spin-adapted matrix. For the ladder compute
$K_{rs}=\sum_{pq}(rp|sq)A_{pq}$. The contribution is

$$
 2\bigg(\sum_{pq} A_{pq}\langle pq|g|w\rangle
       -\sum_{rs\in D} K_{rs} w_{rs}\bigg),\qquad g=r_{12}^{-1}.
$$

The first term uses the direct $gf$ kernel. In the standard approximation
$D$ includes all OBS products. The enlarged choice adds $ma'$ and
$a'm$ products, including frozen $m$. This choice affects only these
two ladders. For the amplitude-free $V$, $B$, $X$ and for the coupling
$2\sum_{ab}A^{(2)}_{ab}\langle ab|(F_1+F_2)Q|w\rangle$, the full
projector is always used. See the [canonical MP2 derivation](M5_MP2_F12.md)
for the C and D expressions.

```text
e_f12  = e_2v + e_b - e_xf + e_singles + e_doubles + e_coupling
e_corr = e_ccsd + e_f12 + e_t
e_tot  = mf.e_tot + e_corr + e_cabs
```

Each `pairs` row contains the unweighted terms for one normalized spin
state. Multiply by `weight` (singlet 1, triplet 3) when summing. The `v`
field is $V$ before the factor 2, `xf` includes the occupied energies
and `ladder` is the sum of `singles` and `doubles`. The separate `e_cabs`
correction involves the reference Fock matrix and no CCSD amplitudes.
Calling `ccsd_t()` includes the solver's conventional triples energy
once. Repeating `kernel()` returns to CCSD(2)F12.

## Independent controls

The [tests](../tests/test_ccsd_f12.py) include the following controls.

* Atomic He and valence Ne use direct radial moments for $f,gf$ and
  four-center Coulomb integrals. A dense spin-summed tensor independently
  evaluates each ladder and the Fock coupling. For both projector choices
  the tolerances are $10^{-8}$ and $3\times10^{-8}$ Eh with large
  fitting sets.
* A full ordered spatial contraction on distorted water checks the three
  amplitude-dependent terms within $10^{-11}$ Eh. Removing all DLPNO
  cutoffs reproduces each component within $3\times10^{-9}$ Eh and
  the total within $4\times10^{-9}$ Eh for both C and D with exact
  and fitted RHF.
* First-order doubles and zero singles recover the MP2 result after
  subtracting the CC ladder and explicitly supplying the MP2-only
  quadratic term in the test. Additional checks vary the two amplitude
  ranks independently, rotate a degenerate Ne shell, reduce the exchange
  block to one pair, turn off the geminal and separate He and H₂ by 200 Å.

## ORCA 7.0.0 controls

The [manual, §3.12.7](https://www.faccts.de/docs/orca/7.0/manual/contents/modelchemistries/mdci.html)
distinguishes RI for the F12 part from RI for the underlying CCSD.
The [benchmark](../benchmarks/ccsd_f12.py) uses the [archived RHF values](../benchmarks/data/ccsd_f12_orca7.json)
for He, Ne and H₂O with cc-pVnZ-F12 (n = D,T), frozen 1s for Ne and O,
the matching CABS, and cc-pV(n+1)Z/C. For He the CABS adds the orbital
primitives only. The compared triples energy is the unscaled line in
the native output.

```bash
python -m benchmarks.ccsd_f12
python -m benchmarks.ccsd_f12 --gpu
python -m benchmarks.ccsd_f12 --fitting --basis D
python -m benchmarks.ccsd_f12 --write-inputs "$D/orca"
for d in "$D/orca"/*; do (cd "$d" && "$ORCA_PATH/orca" calc.inp > calc.out); done
python -m benchmarks.ccsd_f12 --check-outputs "$D/orca"
```

All 18 native jobs reproduced all five archived fields to printed
precision. The 12 fitted C/D comparisons use four-center CCSD and a
four-center Coulomb ladder. The following maxima are absolute differences
in Eh from the native results.

| Backend | HF | CCSD correlation | F12 | CABS singles | (T) |
|---|---:|---:|---:|---:|---:|
| CPU | 9.75e−10 | 1.01e−9 | 1.46e−8 | 1.11e−10 | 3.65e−10 |
| 40 GB A100 | 9.76e−10 | 1.01e−9 | 1.46e−8 | 1.11e−10 | 3.65e−10 |

The largest F12 deviation occurs for Ne/T. For C, the values are
−0.0246621638 Eh here and −0.024662149252 Eh in ORCA. The cause remains
open. Several controls constrain it.

* Setting ORCA SCF `Thresh 1e-14 TCut 1e-16` preserves the result.
  Setting `%mdci STol 1e-11 end` with either SCF setting changes it to
  −0.024662149255 Eh.
* Using the full printed six-Gaussian coefficients in `geminal` changes
  the local result by $2.45\times10^{-11}$ Eh. All 85 complementary
  orbitals survive for `cabs_tol` from $10^{-9}$ to $10^{-7}$. The
  smallest absolute eigenvalue relative to the largest in any normalized
  auxiliary metric is $1.57\times10^{-6}$. Changing the metric threshold
  from $10^{-11}$ to $10^{-7}$ has no effect.
* On distorted 6-31G water, three GPU solver combinations (four-center,
  DF-CCSD, DF-CCSD with fitted RHF) reproduced CPU values to within
  $10^{-9}$ Eh for every component and (T). These tests include both
  Coulomb ladders and the restored projector.

The six unfitted ORCA runs serve as fitting controls. For H₂O/D with
four-center CCSD, differences in the F12 correction alone are

| F12 fitting basis | Four-center ladder | Fitted ladder |
|---|---:|---:|
| cc-pVTZ-RI | −3.83e−5 | +5.57e−5 |
| cc-pVQZ-RI | −8.10e−6 | +4.10e−6 |

The sign and size changes show why the ladder convention matters when
comparing calculations labeled RI. Even `ladder='exact'` fits the F12
kernels. A fully unfitted production path is outside this implementation.
