# Canonical UHF CCSD(2)F12 and the ORCA spin comparison

[UCCSDF12](../electrolites/ccsd_f12.py) treats real canonical, molecular,
all-electron UHF references in vacuum. The amplitude solver may be
PySCF UCCSD, PySCF DF-UCCSD or Electrolites `DFUCCSD` on a GPU. The
[closed-shell interface](M5_CCSD_F12.md) describes the common
approximations, memory limits, decontraction, fitting sets and energy
fields. The frozen core must be the same integer count for both spins.
ROHF, spinors and spin-flip excitations are outside this interface.

```python
from pyscf import cc, gto, scf
from electrolites.ccsd_f12 import UCCSDF12

mol = gto.M(atom='O 0 0 0; H 0 0 .97', basis='6-31g', spin=1)
mf = scf.UHF(mol).run(conv_tol=1e-13, conv_tol_grad=1e-9)
solver = cc.UCCSD(mf, frozen=1).run(conv_tol=1e-11, conv_tol_normt=1e-9)
f12 = UCCSDF12(solver, cabs='6-31g**', auxbasis='cc-pvdz-ri').run()
print(f12.e_ccsd, f12.e_f12, f12.e_cabs, f12.e_tot)
f12.ccsd_t()
print(f12.e_t, f12.e_tot)
```

## Definition

The [2012 paper](https://doi.org/10.1021/ct3005547) was checked through
[Jinmei Zhang's authorized reproduction, Chapter 4, pp. 41 and 45–48](https://vtechworks.lib.vt.edu/server/api/core/bitstreams/0b557cdd-9865-4547-8336-cd4e2ae9a2db/content#page=55)
and the [ACS supplementary material, pp. 2–4](https://ndownloader.figshare.com/files/4130842)
([DOI](https://doi.org/10.1021/ct3005547.s001)). Dissertation Eq. (4.31)
has an undressed V for the beta-beta term. Exchanging alpha and beta
leaves the spin-orbital Eq. (4.22) invariant. Accordingly both like-spin
channels use the dressed V, as also written in the spin expansion after
Eq. (23) of [Kumar, Neese and Valeev](https://arxiv.org/pdf/2008.03237#page=13).
The 2008 [screened model, p. 3413](https://doi.org/10.1039/B803620A)
uses stronger assumptions. Its Eq. (29) omits the singles and coupling
terms restored by Zhang Eq. (4.22).

For an opposite-spin pair $i\alpha,j\beta$, the unprojected geminal is

$$
 w_{ij}=f(r_{12})\left(\tfrac38 |i_\alpha j_\beta\rangle+
                       \tfrac18 |j_\beta i_\alpha\rangle\right).
$$

The spin slots remain $\alpha,\beta$ for **both** spatial orders.
The product projector is
$Q_{\alpha\beta}=(1-O_\alpha)(1-O_\beta)-V_\alpha V_\beta$, with
$O$ and $V$ the occupied and virtual orbital projectors. Each acts
on its own electron. Consequently, reversing the spatial order under
the projector requires a separate integral in the same product basis.
Transposing the matrix would generally use the wrong occupied space.
The direct, two crossed and reversed contributions to X and B have
weights $9,3,3,1$ divided by 64. This follows from Eqs. (4.18),
(4.28)–(4.31) and SI Eqs. (11)–(14), (19)–(22).

The linear terms contract this $w$ once. The C matrix includes both
spin Focks, with the occupied rows and columns and all orbital-basis
products removed from $w$,

$$
 C_{ab}=(F_\alpha Q_{\alpha\beta}w+
          (Q_{\alpha\beta}w)F_\beta)_{ab}.
$$

The code evaluates the equivalent CABS blocks from SI Eqs. (15)–(18),
(27)–(30). It uses the same standard approximation in the amplitude
ladders as for RHF. The `cabs_ladder=True` control restores the
occupied-CABS parts there. The F12 kernels use their individual
operator metrics. The published illustration on Zhang p. 48 used
robust density fitting.

For a like-spin pair the triplet projector gives
$f(|ij\rangle-|ji\rangle)/(4\sqrt{2})$. The UCCSD same-spin doubles
are already antisymmetric. Halving these amplitudes before applying
$(1-P_{12})/\sqrt{2}$ avoids counting the virtual permutation twice.
Each same-spin pair with $i>j$ and each alpha-beta pair has unit
multiplicity. The total energy is the sum in Eq. (4.5), with optional
conventional unscaled (T). The F12 correction does not modify
the CC equations.

## Distinguishing a quadratic term

Equations (4.9)–(4.12) specify a geminal-only first-order state.
Equations (4.21)–(4.27) give $2\widetilde V+\widetilde B$ with the
CC amplitudes fixed. The only C term is linear in those amplitudes.
An independent variation of ordinary virtual doubles would instead
minimize a quadratic functional. For each real component $x$, the
minimum of $\Delta x^2+2 C x$ is $-C^2/\Delta$. The
[diagnostic benchmark](../benchmarks/uccsd_f12.py) therefore evaluates

$$
 Q_{\rm OS}=-\sum_{i\alpha j\beta}\sum_{ab}
 \frac{|C^{i\alpha j\beta}_{ab}|^2}
 {\epsilon_{a\alpha}+\epsilon_{b\beta}
 -\epsilon_{i\alpha}-\epsilon_{j\beta}} .
$$

The analogous $Q_{\rm SS}$ sums normalized like-spin pairs. These
diagnostics are in hartree and depend on the orbitals but no CC
amplitudes. Neither contributes to the production energy. The benchmark
builds the projector in the full RI product basis and applies both Fock
matrices directly, independently of the production C contraction.

## Native ORCA 7.0.0 evidence

The [20 UHF outputs](../benchmarks/data/uccsd_f12_orca7.json) retain
five energies and the printed SCF $\langle S^2\rangle$. The [RHF
controls](../benchmarks/data/ccsd_f12_orca7.json) are independent
native runs. Both use cc-pVnZ-F12 and the matched CABS, with cc-pV(n+1)Z/C
as the fitting basis. The method lines are `F12/RI-CCSD(T)` for C and
`CCSD(T)-F12D/RI` for D. The UHF inputs add `UHF`, including for the
closed-shell controls. The [ORCA manual, §3.12.7](https://www.faccts.de/docs/orca/7.0/manual/contents/modelchemistries/mdci.html)
documents fitting the F12 part separately. It does not specify a
different quadratic term by spin channel.

The table gives C results. $\delta$ denotes ORCA UHF minus the present
UHF correction. All columns after the basis are in hartree. The final
column instead uses the difference between two native runs.

| System | n | $\delta$ | $Q_{\rm OS}$ | $Q_{\rm SS}$ | $\delta-Q_{\rm OS}$ | ORCA UHF − RHF |
|---|---|---:|---:|---:|---:|---:|
| He | D | −9.52810e−6 | −9.52808e−6 | 0 | −2.25e−11 | −9.52806e−6 |
| He | T | −1.22251e−5 | −1.22251e−5 | 0 | −1.33e−11 | −1.22251e−5 |
| Ne | D | −4.10962e−4 | −4.10967e−4 | −3.40583e−5 | +4.86e−9 | −4.10966e−4 |
| Ne | T | −1.18317e−3 | −1.18318e−3 | −1.34160e−4 | +1.43e−8 | −1.18318e−3 |
| H₂O | D | −3.74914e−4 | −3.74915e−4 | −3.81085e−5 | +1.15e−9 | −3.74917e−4 |
| H₂O | T | −5.10878e−4 | −5.10876e−4 | −6.24474e−5 | −1.78e−9 | −5.10879e−4 |
| NH₂ | D | −2.71146e−4 | −2.71150e−4 | −2.61726e−5 | +3.25e−9 | — |
| NH₂ | T | −3.57786e−4 | −3.57787e−4 | −3.98040e−5 | +1.30e−9 | — |
| CH₃ | D | −2.51717e−4 | −2.51718e−4 | −2.75722e−5 | +7.10e−10 | — |
| O₂ | D | −7.25715e−4 | −7.25729e−4 | −9.28409e−5 | +1.47e−8 | — |

For the six closed-shell geometries and bases, native UHF gives
$\langle S^2\rangle=0.000000$. The SCF energies agree at printed
precision. For example, Ne/T has identical HF energies of
−128.543756545 Eh and CCSD correlations that differ by $10^{-9}$ Eh.
Its F12/C energies are −0.024662149252 Eh (RHF) and −0.025845329407 Eh
(UHF). The difference, −0.001183180155 Eh, is much larger than any of
the control discrepancies. For both C and D the native UHF−RHF
differences agree with $Q_{\rm OS}$ within $3\times10^{-9}$ Eh.

Across all 20 UHF runs the maximum absolute discrepancy in HF,
conventional CCSD, unscaled (T) or CABS singles is $1.90\times10^{-9}$
Eh. The maximum $|\delta-Q_{\rm OS}|$ is $1.53\times10^{-8}$ Eh
(O₂, n = D, approximation D). Including both probes instead leaves
$2.62\times10^{-5}$ to $1.34\times10^{-4}$ Eh for every system except
He, which has no like-spin pairs. Changing C to D preserves the
spin-specific shift.

This is evidence of an **RHF/UHF inconsistency in ORCA 7.0.0 for the
specified fixed-amplitude model**. The unrestricted energies behave
numerically as though an extra opposite-spin quadratic term were
included. The data cannot establish which internal code path or
intentional convention causes this behavior. No source-code attribution
is implied. The production implementation follows the cited equations
and preserves the closed-shell limit.

### Reproduction

```bash
python -m benchmarks.uccsd_f12
python -m benchmarks.uccsd_f12 --write-inputs "$D/orcau"
for d in "$D/orcau"/*; do (cd "$d" && "$ORCA_PATH/orca" calc.inp > calc.out); done
python -m benchmarks.uccsd_f12 --check-outputs "$D/orcau"
python -m pytest -q tests/test_ccsd_f12.py tests/test_uccsd_f12.py
```

The benchmark column `controls` gives each row's largest absolute
difference among HF, conventional CCSD, CABS singles and unscaled (T).
The two probe residuals use unrounded values. The closed-shell
comparison uses the same RHF orbitals in both spin spaces on the
Electrolites side. Reproduce the matching native RHF runs with the
[closed-shell script](M5_CCSD_F12.md).

### Additional controls

The [tests](../tests/test_uccsd_f12.py) also check the following.

* An independent triplet oxygen calculation with frozen 1s uses
  one-dimensional primitive Gaussian moments for the F12 kernels,
  explicit four-center Coulomb integrals and dense spin-dependent
  projectors. It treats both occupied orders for like spins. Each of
  $2V$, $B$, $X_F$, the coupling and the two ladders agrees within
  $10^{-7}$ Eh with a large fitting set. Both ladder choices and both
  projector settings are exercised.
* In OH/6-31G, exchanging spin labels changes the result by
  $2\times10^{-13}$ Eh for the default ladder. Omitting the beta-beta
  dressing only, a literal reading of dissertation Eq. (4.31), would
  change it by $1.28\times10^{-3}$ Eh under the same exchange.
* With first-order doubles and zero singles, subtracting the CC
  doubles ladder and supplying both spin probes recovers the MP2-F12
  expression. The like- and opposite-spin parts separately agree
  within $10^{-11}$ Eh.
* On closed-shell water the RHF and UHF amplitudes are solved separately.
  C and D, exact and fitted ladders, and both projector settings
  reproduce the restricted components within $10^{-9}$ Eh.
* The 40 GB A100 DF-UCCSD tests on OH include exact and fitted UHF
  references, both ladders, both projector settings, and conventional
  (T). The CPU and GPU agree to $10^{-9}$ Eh component by component.
  Comparisons to the native UHF calculations use four-center CPU
  UCCSD amplitudes.
