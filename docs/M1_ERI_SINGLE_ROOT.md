# Four-center GPU integrals at small Boys arguments

`fastmp2.get_int4c2e_ovov` and `fastmp2.get_int4c2e_ovpq` evaluate
the (ss|ss) and (ps|ss) classes locally. Here a **root** refers to a
Rys quadrature point. This also covers conventional ADC, EOM and
CCSD(T) computations that request these transformations. The
[transform](../electrolites/fastmp2.py) continues to use the legacy
Coulomb generator for higher angular momenta.

## Evidence for the change

With Li at the origin and H on z at 1.6 Å, cc-pVDZ, CPU libcint
and the GPU4PySCF 1.8.1 legacy `int4c2e` differed by more than
1e-11 in 32 entries of the 19⁴ AO Coulomb tensor on an A100.
One integral, (Li 2p_z H 2s|Li 2s H 2s), was 0.13390138260411394
on the CPU and 0.13390139380089625 on the device. Applying the eight
index permutations to stock data and using the Electrolites half
transform agreed within 1.2e-15 before the fix. Tightening the
screening tolerance from 1e-13 to 1e-20 and fully decontracting the
AO basis left the maximum discrepancy unchanged. A separate GPU J/K
reconstruction using AO unit matrices agreed with libcint within
1.43e-13. The maximum discrepancy after transformation to (occupied,
all, all, all) was 1.970e-7. The largest of the first eight triplet
EE-ADC(2) gaps shifted by 8.52e-9 Eh.

The [v1.8.1 dispatch](https://github.com/pyscf/gpu4pyscf/blob/v1.8.1/gpu4pyscf/lib/gint/nr_fill_ao_ints.cu#L45-L57)
sends the classes with angular sum 0 or 1 to
[specialized kernels](https://github.com/pyscf/gpu4pyscf/blob/v1.8.1/gpu4pyscf/lib/gint/g2e_root1.cu#L58-L71).
They use the zero-argument limit near $T=0$ with a boundary at
$3\times10^{-7}$. In particular the
[p-shell expression](https://github.com/pyscf/gpu4pyscf/blob/v1.8.1/gpu4pyscf/lib/gint/g2e_root1.cu#L254-L280)
fixes the transformed one-point root to 1/2 and its weight to 1 there.

For a direct test without SCF, place A at the origin and B at
(1.2, −0.7, 0.85) bohr. Use normalized primitive pairs
$(A_{1+\delta},B_1)$ and $(A_1,B_1)$, all s or with the first AO
replaced by a Cartesian p function. The CPU expression in
[the benchmark](../benchmarks/eri_sp.py) uses
$F_m(T)={}_1F_1(m+1/2;m+3/2;-T)/(2m+1)$. Neither integral backend
is needed to evaluate this expression.

| δ | T | Maximum legacy error over s and three p components | Local evaluation |
|---:|---:|---:|---:|
| 0.0012 | 2.385103e-7 | 7.5832e-9 | 9.72e-17 |
| 0.0014 | 3.245904e-7 | 8.83e-15 | 9.72e-17 |

At δ = 0.0012, substituting $F_0=1$ and $F_1=1/3$ reproduces the
legacy result within 3e-17. The controlled crossing of the threshold
distinguishes this issue from screening or a basis normalization error.

## Computation

For Gaussian exponents $a,b,c,d$ let $p=a+b$, $q=c+d$,
$\rho=pq/(p+q)$, $P=(aA+bB)/p$, $Q=(cC+dD)/q$ and
$T=\rho|P-Q|^2$. Up to the common prefactor, the s integral is $F_0(T)$
and the p contribution on A is
$(P-A)F_0(T)-(\rho/p)(P-Q)F_1(T)$. The second pair uses the same
formula with the pair labels exchanged. The
[device kernel](../electrolites/_eri_sp.py) evaluates both functions
by the integrated exponential series through degree 11 below
$T=1/8$, and uses erf and a recurrence above. It uses the optimizer's
segmented basis and retained shell pairs, including the half weights
for equal shells and equal pair classes. It recomputes only the
one-point blocks, before the MO contractions. No host AO integral
tensor, edit to the shared library or change to the original RHF
reference is required.

## Signed range separation

In both transformation APIs, `omega=None` inherits `mol.omega`.
An explicit zero selects the Coulomb operator. Positive values give
$\mathrm{erf}(\omega r)/r$ and negative values give
$\mathrm{erfc}(|\omega| r)/r$. The sign follows the PySCF convention.
A private molecule holds the selected value for GPU J/K builds.
These builds contract symmetric orbital-pair densities in batches,
then project the resulting Coulomb matrices onto the other MO pair.
An integral optimizer for the full Coulomb kernel cannot be reused
for these signed builds. This path costs one J contraction per pair.
It has been tested for real molecular bases with angular momenta
through d for range separation. The range cost and memory behavior
can differ from the full Coulomb path.

On the LiH geometry, the legacy routine at $\omega=+0.4$ gave the full
1.64866467705 for (Li 1s Li 1s|Li 1s Li 1s). The separate long- and
short-range results are 0.43156714304 and 1.21709753401. These sum
to the full value. For the single-Gaussian test above at δ = 0.0006,
both signs give the bare zero-argument expression in the legacy routine
to 5e-17. The specialized one-point code has no range factor. The
other angular classes can have different behavior. Never use a uniform
rescaling of the final tensor. This issue was exposed by an explicit
range argument. The conventional ADC tests above use full Coulomb.

| ω (bohr⁻¹) | Legacy max AO error | Corrected max AO error | Corrected max (occupied, all, all, all) error |
|---:|---:|---:|---:|
| 0 | 1.120e-8 | 1.35e-13 | 1.25e-12 |
| +0.4 | 1.2171 | 1.58e-12 | 7.93e-12 |
| −0.4 | 0.4316 | 1.27e-12 | 7.84e-12 |

With the corrected transformation the maximum error in the eight
LiH triplet gaps above is 2.15e-14 Eh relative to the CPU solve on
the same orbitals at a residual target of 1e-10.

## Separating the MP2 transformation and integral errors

For glycine/def2-TZVP the [MP2 test](../tests/test_mp2.py) compares
all 10,890,000 occupied–virtual pair elements (20 × 165 × 20 × 165).
It first holds the AO integrals fixed by disabling only the replacement
of the s and p blocks for one call per layout. The stock and blocked
transformations then agree within 2.32e-14. The original 1e-12 bar
for that check also applies between layouts in production.

With the same GPU RHF orbitals, a separate out-of-core CPU libcint
transformation of all elements gave a maximum error of 3.18e-9
for the stock generator. Across 146 entries the absolute error
exceeded 1e-9. With the correction, the maximum fell to 6.00e-12,
below the 1e-11 bar for this independent comparison. Changing from
automatic batching to batches of 5 or host output with batches of 7
changed the corrected result by at most 6.25e-15. The water/cc-pVDZ
MP2 correlation energy differed by 5.0e-11 Eh from CPU MP2.

The raw comparison is specific to GPU4PySCF 1.8.1. The tests check
the analytic primitive formulas and independent CPU results so a
future fix in that library can pass unchanged.

```sh
python -m benchmarks.eri_sp --legacy
python tests/test_mp2.py
python -m pytest -q tests/test_eri_sp.py tests/test_eri_sp_gpu.py tests/test_eri_stack_gpu.py
```

For larger angular momenta the half transformation now uses
[tiled Hermite Coulomb blocks](M1_ERI_HERMITE.md). The single-root
correction and its independent CPU checks still apply.
