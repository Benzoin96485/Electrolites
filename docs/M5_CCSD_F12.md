# CCSD(T)-F12 for RHF and UHF references

[D06](Electrolites_Next_Development_Plan.md), second stage.
[ccsd_f12](../electrolites/ccsd_f12.py) adds a perturbative F12 correction
to a converged CCSD, the method called CCSD(2)<sub>F12</sub>. It is the
method behind ORCA's canonical F12 coupled cluster keywords. The spaces,
integrals and the intermediates V, X, B and C are those of
[MP2-F12](M5_MP2_F12.md).

## Usage

```python
from pyscf import cc, gto, scf
from electrolites.ccsd_f12 import CCSDF12

mol = gto.M(atom='O 0 0 .37; H .78 0 -.18; H -.78 0 -.18', basis='aug-cc-pvdz')
mf = scf.RHF(mol).run(conv_tol=1e-12, conv_tol_grad=1e-8)
mycc = cc.CCSD(mf, frozen=1).run(conv_tol=1e-10, conv_tol_normt=1e-8)
f12 = CCSDF12(mycc, cabs='aug-cc-pvdz-optri', auxbasis='aug-cc-pvtz-ri', gamma=1.1).run()
f12.ccsd_t()
print(f12.e_ccsd, f12.e_f12, f12.e_cabs, f12.e_t, f12.e_tot)
```

The first argument is any converged CCSD: PySCF `CCSD` or `UCCSD`, exact or
density-fitted, GPU4PySCF `CCSD`, or `DFCCSD` and `DFUCCSD` of this package.
Its frozen core and (T) are used. A GPU solver moves the F12 pair
contractions to the GPU.

| Argument | Meaning |
|---|---|
| `cabs`, `auxbasis`, `gamma`, `geminal`, `approximation`, `decontract`, `cabs_tol` | As for `MP2F12` |
| `ladder` | `'exact'` (four-center) or `'df'` integrals in the term with the CCSD amplitudes. `None` follows the solver |
| `cabs_ladder` | Keep the CABS products in that term. `False` (default) is the standard approximation |
| `relaxation` | Add the second-order relaxation of the doubles. Default `False` |
| `scale_triples` | Multiply (T) by E(CCSD-F12)/E(CCSD). Default `False` |
| `fit` | `'operator'` (default here) or `'robust'`, see Size consistency |

`e_corr = e_ccsd + e_f12 + e_t`, and `e_tot` adds the SCF energy and `e_cabs`.

## Definitions

The notation is that of the MP2-F12 document. The geminals have fixed
amplitudes and enter in second order on top of CCSD. $\hat\Lambda$ is
replaced by $\hat T^\dagger$. For a pair with first-order function
$|w_{ij}\rangle$ (Eqs. 15–21 of Kumar, Neese and Valeev):

$$
E^{\mathrm{F12}}_{ij}=2V+B-(\epsilon_i+\epsilon_j)X
+2\sum_{ab}t_{ij}^{ab}\left(V_{ab}+C_{ab}\right)
+2\sum_a\left(t_j^aV_{ia}+t_i^aV_{aj}\right),
\qquad V_{pq}=\langle pq|r_{12}^{-1}|w_{ij}\rangle .
$$

There is no product $t_i^at_j^b$. The terms are linear in the CCSD amplitudes.
In $V_{pq}$ the projector in $w$ removes $rs$ and $ma'$ products:

$$
V_{pq}=\langle pq|r_{12}^{-1}f|u\rangle-\sum_{rs}\langle pq|rs\rangle f_{rs}
-\Big[\sum_{ma'}\left(\langle pq|ma'\rangle f_{ma'}+\langle pq|a'm\rangle f_{a'm}\right)\Big],
$$

with the cusp amplitudes in $f_{rs}$. The standard approximation drops the
bracket in the terms with amplitudes, not in $V_{ij}$. The code contracts
the amplitudes first,
$K_{rs}=\sum_{pq}(rp|sq)A_{pq}$ with $A$ holding $t_{ij}^{ab}$, $t_j^b$ in
row $i$ and $t_i^a$ in column $j$. This is one exchange-type matrix per pair.

With `relaxation=True` each pair also gets
$-\sum_{ab}C_{ab}^2/(\epsilon_a+\epsilon_b-\epsilon_i-\epsilon_j)$, the
change of the doubles that the geminals cause. MP2-F12 contains this term.
The published CCSD(2)<sub>F12</sub> expression above does not.

The CCSD equations contain no geminal terms, so the solvers are used
unchanged and (T) is the conventional one. This differs from CCSD-F12a,
CCSD-F12b and CCSD(F12*), which add terms to the residual.

## What ORCA 7 computes

The manual (section 3.12.7) does not name the approximation. ORCA's output
shows the F12 correction after converged plain CCSD iterations. The formula
was identified by computing each term separately and comparing the sum:

| Keyword | Method |
|---|---|
| `F12-CCSD(T)`, `CCSD(T)-F12` | The formula above, standard approximation, approximation C, no density fitting. RHF only |
| `F12/RI-CCSD(T)`, `CCSD(T)-F12/RI` | The same. The F12 integrals are fitted. CCSD and the integrals in $K_{rs}$ are not |
| `CCSD(T)-F12D/RI` | The same with approximation D for B |

ORCA prints (T) unscaled and scaled by E(CCSD-F12)/E(CCSD). The scaled value
is `scale_triples=True`. `F12-RI-CCSD`, listed in the manual, is rejected
by ORCA 7.0.0. `RI-CCSD(T)` next to `CCSD(T)-F12/RI` gave the unfitted
CCSD energy.

**ORCA's UHF and RHF energies differ for the same closed-shell molecule.**
The UHF code adds the relaxation term for opposite-spin pairs only. The RHF
code has none.

| Closed shell, `F12/RI-CCSD(T)`, cc-pVDZ-F12 | ORCA UHF − RHF (Eh) | Opposite-spin relaxation, this code (Eh) |
|---|---:|---:|
| He | −9.528e-6 | −9.528e-6 |
| Ne | −4.1097e-4 | −4.1097e-4 |
| H₂O | −3.7492e-4 | −3.7491e-4 |

This implementation uses the published expression for both references.
Open-shell energies therefore differ from ORCA by that term (2.5e-4 Eh for
CH₃, 7.3e-4 Eh for O₂). It can be summed from `pairs`, as the benchmark does.

[Stored energies](../benchmarks/data/ccsd_f12_orca7.json) of He, Ne, H₂O, NH₂,
CH₃, triplet O₂ and H₂O with UHF, cc-pVDZ-F12, four also cc-pVTZ-F12, C and D.
Largest differences over the 22 runs:

| Quantity | Difference (Eh) |
|---|---:|
| CCSD correlation | 1.2e-9 |
| F12 correction, RHF | 1.5e-8 (Ne/cc-pVTZ-F12), 4e-9 for the others |
| F12 correction, UHF, with the opposite-spin relaxation | 1.5e-8 (O₂), 4e-9 for the others |
| CABS singles | 1.9e-9 |
| (T), scaled (T) | 1.4e-9 |

The two values of 1.5e-8 Eh were not explained. MP2-F12 has the same
difference for Ne.

`python -m benchmarks.ccsd_f12` repeats the comparison without ORCA.

## Validation

[Tests](../tests/test_ccsd_f12.py), 23 in 45 s on 4 threads and 4 more on a GPU:

- He and Ne with unfitted integrals from one-dimensional moments and a
  spin-summed expression without a pair loop. The amplitude terms agree
  within 1e-8 Eh (He) and 3e-8 Eh (Ne, valence) for large fitting sets, with
  and without the CABS products, for the exact and the fitted ladder.
- Without the geminal the energy is exactly CCSD.
- With first-order doubles, no singles and `relaxation=True`, all terms except
  $V_{ab}t^{ab}$ add up to MP2-F12 within 1e-11 Eh (H₂O, OH, C and D).
- UHF equals RHF for water, including (T). Exchanging the spins of OH changes
  nothing. Both within 1e-9 Eh.
- A random rotation of the active occupied orbitals and the amplitudes leaves
  the sums of V, X, B, the ladder and the coupling unchanged within 1e-9 Eh.
  The relaxation term and the orbital-energy factor of X need canonical
  orbitals and are not part of this test.
- Li and H₂ at 100 Å: additive within 5e-9 Eh.
- CPU and GPU agree within 1e-9 Eh, for RHF, UHF and both ladders.

### Size consistency

Fitting the F12 kernels with Coulomb-metric coefficients (`'robust'`, the
default of `MP2F12`) is not size consistent. The Coulomb metric puts a small
charge on a distant fragment, proportional to $1/R$, and the short-range
kernels act on it. Fitting each kernel in its own metric removes this.
The rest comes from $1/r_{12}$ in V.
E(He···H₂) − E(He) − E(H₂) of the F12 correction, 6-31G** with cc-pVDZ-RI
(`--distance`):

| R (Å) | `'operator'` (Eh) | `'robust'` (Eh) |
|---:|---:|---:|
| 30 | 1.2e-7 | 3.2e-6 |
| 100 | 1.1e-8 | 1.0e-6 |
| 300 | 1.1e-9 | 4.1e-7 |
| 1000 | 8e-11 | −9.2e-6 |

At 1000 Å the robust value is dominated by B. The cause of its growth was not
studied. The errors of the two fits against unfitted energies are similar.

### Fitting error

Difference from ORCA's `F12-CCSD(T)`, which fits nothing, in Eh (`--fitting`):

| cc-pVnZ-F12, fitting set | F12, exact CCSD and ladder | F12, exact CCSD, fitted ladder | CCSD + F12, all fitted |
|---|---:|---:|---:|
| Ne DZ, cc-pVTZ-RI | −2.3e-5 | 1.1e-4 | 6.7e-5 |
| Ne DZ, cc-pVQZ-RI | −1.1e-5 | 6.4e-6 | 9.0e-6 |
| Ne DZ, 1061 functions | −6.0e-8 | −5.5e-8 | −5.5e-8 |
| H₂O DZ, cc-pVTZ-RI | −3.8e-5 | 5.6e-5 | 4.0e-5 |
| H₂O DZ, cc-pVQZ-RI | −8.1e-6 | 4.1e-6 | 5.0e-6 |
| H₂O TZ, cc-pVQZ-RI | −3.0e-5 | 8.6e-5 | 6.1e-5 |

He agrees within 1e-9 Eh with more than 1000 functions. For the fitted ladder a set
two cardinal numbers above the orbital basis is advisable.

### Basis set limit

CCSD correlation energies in Eh, valence only for Ne and H₂O (`--limit`). The
reference is an $L^{-3}$ extrapolation of aug-cc-pVQZ and aug-cc-pV5Z.

| cc-pVnZ-F12, n = D, T, Q (He: D, T) | CCSD | CCSD-F12 | Extrapolated |
|---|---|---|---:|
| He | −0.03336, −0.03899 | −0.03999, −0.04158 | −0.04216 |
| Ne | −0.24406, −0.28506, −0.30185 | −0.29679, −0.30973, −0.31424 | −0.31628 |
| H₂O | −0.24637, −0.27724, −0.28904 | −0.28560, −0.29382, −0.29695 | −0.29863 |

The F12 energies approach the reference from above. At QZ the remaining
differences are 2.0e-3 Eh (Ne) and 1.7e-3 Eh (H₂O), against 1.44e-2 and
9.6e-3 Eh without F12. The extrapolation has its own error: for He it is 1.2e-4 Eh
below the exact nonrelativistic correlation energy, −0.04204 Eh. No published
CCSD limits were compared. `cabs_ladder` lowers the DZ energies by 2.0e-3 Eh
(Ne) and 1.5e-3 Eh (H₂O), the QZ energies by 1e-5 Eh or less. `relaxation`
lowers Ne by 4.5e-4, 1.3e-3 and 3.2e-4 Eh for D, T and Q.

## Cost

Beyond MP2-F12 the fitted ladder needs two matrix products per pair, about
$o^2Xn^3$ in total ($n$ orbital, $X$ fitting functions). The exact one needs one
exchange matrix per pair. Benzene/cc-pVDZ-F12 with cc-pVTZ-RI (234 orbital and
666 fitting functions, 15 active orbitals), one A100 and 32 CPU threads of
its node, seconds:

| | RI Fock matrix and CABS (CPU) | Fitting factors (CPU) | Exact ladder | Pairs |
|---|---:|---:|---:|---:|
| GPU, fitted ladder | 42.5 | 11.7 | – | 2.2 |
| GPU, exact ladder | 42.4 | 9.7 | 6.2 | 1.2 |
| CPU, fitted ladder | 42.5 | 11.3 | – | 33.5 |

The fitted CCSD took 4.5 s and (T) 3.6 s on the GPU, so the CABS Fock matrix
dominates. CPU and GPU F12 energies agree within 1e-14 Eh here. The two ladders differ
by 4.2e-4 Eh with this fitting set. The exact ladder is the reference for the
fitting error of that term.

## Limits

- The reference limits of MP2-F12 apply: real canonical RHF or UHF with
  four-center integrals in vacuum. ROHF, KS, density-fitted SCF, ECPs and X2C
  raise an error. The frozen core must be a number of orbitals.
- Only the perturbative method. CCSD-F12a, F12b and CCSD(F12*) are not
  implemented, because ORCA does not use them.
- $\hat\Lambda$ is replaced by $\hat T^\dagger$. The error grows when the
  CCSD state is a poor zeroth-order function. It was not measured.
- No densities, gradients or F12 contribution to (T). DLPNO is in
  [DLPNO-F12](M5_DLPNO_F12.md).
- Elements beyond Ne were not tested.

## Sources

- A. Kumar, F. Neese and E. F. Valeev,
  [arXiv:2008.03237](https://arxiv.org/abs/2008.03237),
  [J. Chem. Phys. 153, 094105 (2020)](https://doi.org/10.1063/5.0012753),
  Eqs. (1)–(23): energy expression, intermediates, standard approximation.
  Read in the open preprint.
- M. K. Kesharwani et al., [arXiv:1807.06058](https://arxiv.org/abs/1807.06058),
  Table 3: which terms the approximate CCSD-F12 methods contain.
- ORCA 7 manual, section 3.12.7, and ORCA 7.0.0 output.
- K. A. Peterson et al., [Mol. Phys. 113, 1551 (2015)](https://doi.org/10.1080/00268976.2014.985755):
  cited by ORCA's output for the scaling of (T).
- Original papers, not read for this work: E. F. Valeev,
  [doi:10.1039/b713938a](https://doi.org/10.1039/b713938a);
  M. Torheyden and E. F. Valeev,
  [doi:10.1039/b803620a](https://doi.org/10.1039/b803620a);
  E. F. Valeev and T. D. Crawford,
  [doi:10.1063/1.2939577](https://doi.org/10.1063/1.2939577);
  J. Zhang and E. F. Valeev,
  [doi:10.1021/ct3005547](https://doi.org/10.1021/ct3005547).
