# Regularized OO-RI-MP2 and a one-electron control

`OOMP2` supports κ, σ and σ² with RHF, UHF and
[high-spin ROHF](M3_OOMP2_ROHF.md). For example, optimize
σ² with both a core and spin scaling on an open-shell reference.

```python
from pyscf import gto, scf
from electrolites.oomp2 import OOMP2

mol = gto.M(atom='O 0 0 0; H .1 .2 .95', basis='6-31g', spin=1, verbose=0)
mf = scf.UHF(mol).run(conv_tol=1.e-12, conv_tol_grad=1.e-9)
oo = OOMP2(mf, 'def2-svp-ri', frozen=1, sigma2=.75, c_os=1.2, c_ss=1/3)
oo.conv_tol_grad = 1.e-8
oo.run()
assert oo.converged
print(oo.e_tot, oo.dipole(unit='AU'), oo.gradient())
```

The numerical parameter illustrates the interface. The σ² energy uses
$r=1-\exp(-\sigma \Delta^2)$ with $\sigma$ in Eh⁻², as in
[Shee et al., Eqs. (4)–(7)](https://escholarship.org/content/qt4fb4h7h6/qt4fb4h7h6.pdf?t=rlpurp#page=9).
The [blocked Gaussian divided difference](M3_REGMP2_RESPONSE.md)
supplies the exact Fock derivative at **each trial determinant**.
This lets σ² use the same [orbital and nuclear gradients](M3_OOMP2.md)
as the other regularizers. Converge the optimization before requesting
a property. The test suite checks the spin-orbital sum and its
directional derivative away from stationarity, reoptimizes under
electric fields and nuclear displacements, and compares A100 and CPU
results. No fitted parameter is inferred from an ORCA total energy.

## One electron

Two independent UHF examples use def2-SVP and def2-SVP/C. For H₂⁺ the
second H is at (0.1, 0.2, 1.16) Å relative to the first. H₃²⁺ has
one H at the origin and the others at (0, 0.2, 0.7) and (0.2, 0, 1.8)
Å. The only occupied spin orbital can have no distinct partner.
Antisymmetry forces all doubles amplitudes to vanish for every set of
orbitals. The full energy therefore reduces to HF at every step. An
HF stationary determinant must remain stationary under regularization
and the density must still integrate to one.

For κ = 0.55, ORCA 7.0.0 prints zero RI-MP2 correlation energy for both
systems. The optimized reference nevertheless moves. These quantities
come from native output only. The trace uses the native overlap $S$ and
the final `pmp2re` density exported by `orca_2json`.

| System | Initial SCF / Eh | Final / Eh | Increase / µEh | Tr(SD) |
|---|---:|---:|---:|---:|
| H₂⁺ | −0.59682143746645 | −0.596820346720 | 1.09075 | 0.999955713441 |
| H₃²⁺ | −0.20052292212780 | −0.200522382411 | 0.53972 | 0.999980448056 |

Bare, σ = 0.9, σ² with parameter 0.9 and κ = 100 controls on each
molecule retain the SCF energy within $10^{-10}$ Eh and the particle
count within $10^{-12}$. In the library, the physical κ, σ and σ²
optimizers also preserve both densities and the HF nuclear gradients
in this limit. The issue is observable with only one occupied orbital
and persists for a nonlinear geometry with no axial degeneracy.

## An independent diagnostic of the optimized orbitals

The [fixed-orbital diagnostic](M3_REGMP2_RESPONSE.md#same-spin-κ-exchange)
reproduces the same-spin κ **energy** at given orbitals. To test the
**orbital equations**, we examine the occupied and virtual blocks of
the exported density separately. The following order-dependent
construction is implemented solely in the [small benchmark](../benchmarks/oomp2.py).
It describes the observed numbers. It does not identify a particular
source-code operation in the external program.

Let $K_{ijab}=(ia|jb)$, $w=1-\exp(-\kappa\Delta)$ and let $i,j$ and
$a,b$ follow the ascending occupied and virtual semicanonical energies.
For the same spin, define

$$t=-w(K_{ijab}-K_{ijba})/\Delta,\quad
  u=-w(1-w)K_{ijba}/\Delta.$$

Use $T^o=t+[a<b]u$ in the occupied density and $T^g=t+[a>b]u$ in
the derivative with respect to the fitted integrals. The virtual
density uses $T^v_{ijab}=T^g_{ijab}$ for $i>j$, $-T^g_{jiab}$ for
$i<j$ and zero for $i=j$. The indicator is one when the inequality
holds. Opposite spins use the same $-wK/\Delta$ for all three
contractions. For example, the same-spin density blocks are

$$P_{ik}=-\frac12\sum_{jab}T^o_{ijab}T^o_{kjab},\quad
 P_{ac}=\frac12\sum_{ijb}T^v_{ijab}T^v_{ijcb}.$$

Their trace difference is $\tfrac12(\|T^v\|^2-\|T^o\|^2)$.
With one electron $T^v=0$ but the $i=j$ part of $T^o$ can still
contribute. This predicts the sign of the one-electron deficit.
For larger molecules the sign can switch. At κ = 1.45 the NH₂ trace
is 9.000029640892. Unrestricted closed-shell water at κ = 0.55 gives
10.000398933 electrons.

The orbital replay uses the previously isolated [factor of one
half](M3_OOMP2.md#comparison-with-orca-700) in the two $F_{vo}P$
terms. For RHF and for σ and σ² it uses ordinary amplitude products
with a single damping factor per amplitude and no index-order change.
The physical optimizer differentiates the full regularizer. The
diagnostic cannot be used to obtain an energy derivative.

## Verification and archive

The [60-case archive](../benchmarks/data/oomp2_regularization.json)
contains 48 converged energies and 12 explicit `EnGrad` rejections for
regularized water and NH₂. ORCA disables the requested frozen core in
`OO-RI-MP2`, so the comparison uses all electrons. The additional κ
checks cover H₂⁺, H₃²⁺, HeH⁺, HeH, H₃, a second NH₂ geometry, triplet
CH₂ and UHF water at 0.55, 0.81 and 1.45.

* Reevaluate at exported orbitals, after correcting the small metric
  mismatch between programs. The diagnostic reproduces the density
  blocks within $4.13\times10^{-9}$ and the largest absolute
  occupied-virtual residual is $1.11\times10^{-7}$ Eh. The full
  derivative at the same orbitals reaches 0.0060 Eh.
* Start again from an independent SCF guess, with no native orbitals.
  The largest total and reference energy differences are
  $2.86\times10^{-9}$ and $3.07\times10^{-9}$ Eh. Errors in the count
  and spin trace are below $2.1\times10^{-12}$ and $1.3\times10^{-12}$.
  Comparing dipoles at the same center of mass gives a maximum error
  of $8.1\times10^{-9}$ $e a_0$. The coordinate shift uses the actual
  electronic trace. The nuclear dipole fixes the digits omitted in
  the printed origin and is checked against it.

```sh
python -m pytest -q tests/test_oomp2.py tests/test_oomp2_regularization.py
python -m benchmarks.oomp2_regularization
```

For the matrix comparison generate inputs with `--write DIR`, run
`orca case.inp >case.out 2>&1` in each directory and run
`orca_2json case.gbw -json` for the successful energies. Retain
`case.property.txt`. Invoke the [collector](../benchmarks/oomp2_regularization.py)
with `--read DIR --save results.json`. The library has no dependency on
these native programs or on their data.
