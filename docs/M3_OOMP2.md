# Regularized and orbital-optimized RI-MP2 (D03)

`electrolites.oomp2` provides density-fitted MP2 for RHF, UHF and high-spin ROHF
references with κ, σ and σ² regularization and spin-component scaling.
Both `MP2` and `OOMP2` return an energy, relaxed one-particle density,
dipole moment and analytic nuclear gradient. [The fixed-orbital method](M3_REGMP2_RESPONSE.md)
relaxes the HF constraint through an adjoint and supports
[high-spin ROHF](M3_REGMP2_ROHF.md). `OOMP2` optimizes the orbitals,
including a [common spatial basis for ROHF](M3_OOMP2_ROHF.md).

## Use

```python
from pyscf import gto, scf
from electrolites.oomp2 import MP2, OOMP2

mol = gto.M(atom='O 0 0 0; H .1 .75 .52; H 0 -.78 .6', basis='def2-svp')
mf = scf.RHF(mol).run(conv_tol=1e-12)            # or UHF, or .density_fit()

mp = MP2(mf, auxbasis='def2-svp-ri', kappa=1.1).run()
print(mp.e_tot, mp.e_corr, mp.e_os, mp.e_ss)
print(mp.dipole(), mp.gradient(), mp.response_diagnostics)

oo = OOMP2(mf, auxbasis='def2-svp-ri', kappa=1.45, frozen=0).run()
print(oo.converged, oo.e_tot, oo.e_ref)
print(oo.dipole(), oo.gradient())                # Debye, Hartree/Bohr
dm = oo.make_rdm1()                              # AO basis, per spin for UHF and ROHF
```

* Give at most one of `kappa`, `sigma` (both in 1/Hartree) and `sigma2`
  (1/Hartree²). There is no default value. Shee et al. use κ = 1.1 for
  fixed orbitals. Lee and Head-Gordon recommend κ = 1.45 for optimized ones.
* `c_os` and `c_ss` scale the opposite- and same-spin energies. SCS-MP2 is
  `c_os=6/5, c_ss=1/3`. SOS-MP2 is `c_os=1.3, c_ss=0`.
* `frozen` is the number of lowest occupied orbitals per spin that are not
  correlated.
* `oo.conv_tol_grad` (1e-6) bounds the largest orbital-gradient element.
  Use 1e-7 or smaller for finite differences. `oo.kernel(mo_coeff)` starts
  from other orthonormal orbitals, with the occupied ones first.
* A GPU4PySCF reference selects the GPU code path. See the limits below.

## Definition

With $`\Delta=\varepsilon_a+\varepsilon_b-\varepsilon_i-\varepsilon_j`$ and
fitted integrals, the spin-orbital energy is

```math
E_2=-\frac14\sum_{ijab}\frac{|\langle ij\Vert ab\rangle|^2}{\Delta}\,r(\Delta),
\qquad
r_\kappa=(1-e^{-\kappa\Delta})^2,\quad
r_\sigma=1-e^{-\sigma\Delta},\quad
r_{\sigma^2}=1-e^{-\sigma\Delta^2}.
```

The κ form damps both the amplitude and the integral, so the factor is
squared in the energy. The σ form damps only the amplitude, so it appears
once. These are the definitions of the ORCA 7.0.0 manual, section 3.10.18
(`RegMP2Type` 0, 1 and 2).

`OOMP2` makes $`E[C]=E_\mathrm{HF}[C]+E_2[C]`$ stationary. The energies
$`\varepsilon`$ are the eigenvalues of the active occupied and virtual blocks
of the Fock matrix of the current determinant. For ROHF, select the
active orbitals after diagonalizing the full occupied blocks. No singles
term is included in the optimized functional.
The same energy follows from the functional $`2\langle t|K\rangle-\langle
t|f^{-1}|t\rangle`$ with $`f=-r/\Delta`$, which is stationary at $`t=fK`$.

**One-particle density.** The derivative with respect to the Fock matrix
contains a divided difference of $`f`$. For one spin case,

```math
D_{ij}=\frac{\partial E_2}{\partial F_{ij}}
=-\sum_{kab}K_{ik}^{ab}K_{jk}^{ab}\,f[\Delta_{ik}^{ab},\Delta_{jk}^{ab}],\qquad
f[x,y]=\frac{f(y)-f(x)}{y-x},
```

and $`D_{ab}`$ has the opposite sign. Without a regularizer $`f[x,y]=1/(xy)`$
gives the usual product of amplitudes. With $`r=\sum_c w_c e^{-c\Delta}`$ and
$`h=y-x`$,

```math
f[x,y]=\frac1y\left(\frac{r(x)}{x}-\sum_{c\ne0}w_c\,
\frac{e^{-ch}-1}{h}\,e^{-cx}\right).
```

Here $`h`$ is a difference of two orbital energies and does not depend on the
summation indices. Each exponential therefore costs one matrix product. The
code evaluates $`h\ge0`$ only and uses the symmetry for the rest, which
avoids overflow and division by small differences. For σ², the exponent
also depends on the summed indices. A [blocked Gaussian divided
difference](M3_OOMP2_REGULARIZATION.md) handles each trial determinant.

**Orbital gradient.** Define $`\Gamma=\partial E_2/\partial B`$ for the fitted
integrals $`B_{ia}^Q`$ and the Fock response $`G[D]=J[D]-K[D]`$. Per spin,

```math
Y_{pq}=2(FD)_{pq}+2n_q\,(F+G[D])_{pq}
+\delta_{q\in i}\sum_{aQ}B_{pa}^Q\Gamma_{qa}^Q
+\delta_{q\in a}\sum_{iQ}B_{ip}^Q\Gamma_{iq}^Q ,\qquad
g_{pq}=Y_{pq}-Y_{qp}.
```

The occupied-virtual rotations are optimized by limited-memory BFGS with
energy backtracking. RHF and UHF also optimize the core-active rotations.
ROHF uses [frozen eigenspace constraints](M3_OOMP2_ROHF.md#energy-and-constraints)
which contribute to the orbital gradient, density and energy-weighted density.

**Properties of OOMP2.** At the stationary point the density
$`\gamma=\gamma_\mathrm{ref}+D`$ is the derivative with respect to the core
Hamiltonian, without a response equation. The nuclear gradient contracts
$`\gamma`$, the two-electron reference terms, $`\Gamma`$ and the
energy-weighted density $`W=\tfrac14(Y+Y^T)`$ with derivative integrals.

## Validation

All in def2-SVP with the def2-SVP/C auxiliary basis or smaller bases
(`tests/test_oomp2.py`, 53 CPU and 4 GPU tests, plus
49 native and one-electron controls in `tests/test_oomp2_regularization.py`).

| Check | Result |
|---|---|
| Energy at random nonstationary orbitals against explicit spin-orbital sums, RHF and UHF, seven parameter sets | below 1e-9 Eh |
| Orbital gradient along random directions, finite differences with two steps | below 1e-7 Eh |
| Fixed-orbital energies against the same sums, and PySCF's native DF-MP2 | below 1e-9 and 1e-10 Eh |
| RHF = UHF for a closed shell: energy, density, nuclear gradient | 1e-10, 1e-6, 1e-7 a.u. |
| Dipole against finite fields (0.004, 0.002 a.u., extrapolated) | below 1e-6 a.u. |
| Nuclear gradient against energies at two steps, exact and fitted SCF, frozen core | below 1e-6 Eh/Bohr |
| κ, σ → ∞ gives OO-MP2; zero scaling gives Hartree-Fock | 1e-9, 1e-10 Eh |
| Minimal-basis H2 against the closed one-term formula | 1e-9 Eh |

**Stretched H2.** RHF orbitals, cc-pVDZ, energies in Hartree:

| R / Bohr | RHF | OO-MP2 | κ-OO-MP2 (1.45) |
|---:|---:|---:|---:|
| 1.4 | -1.128709 | -1.155119 | -1.153977 |
| 4 | -0.906781 | -0.963646 | -0.935688 |
| 6 | -0.815990 | -0.944315 | -0.848614 |
| 10 | -0.758400 | collapses | -0.792800 |
| 20 | -0.732376 | collapses | -0.762363 |

The unregularized functional is unbounded when the gap closes. The optimizer
then stops with `converged=False`. The regularized energy stays finite, but
it does not dissociate correctly: two hydrogen atoms give -0.998557 in this
basis. A symmetry-broken UHF start reaches that value.

## Comparison with ORCA 7.0.0

Water and NH2, exact SCF integrals (`NoRI`) or RI-JK, `ExtremeSCF`. The
inputs and results are in `benchmarks/data/oomp2_orca7.json`. Run
`python -m benchmarks.oomp2` to repeat the comparison without ORCA.

**Fixed orbitals.** MP2, frozen core, SCS, SOS, κ, σ and σ² agree within
2e-10 Eh for RHF and UHF, with one exception. `VeryTightSCF` instead of
`ExtremeSCF` moves the ORCA energies by up to 3e-8 Eh.

*UHF with κ.* ORCA is 3.2e-4 Eh lower for NH2. The opposite-spin part
agrees. The same-spin part of ORCA violates two identities:

* Closed-shell water gives -76.154442793 Eh with UHF and -76.154203769 Eh
  with RHF.
* For triplet H2 at 1.5 Å the damped energy (-0.000857 Eh) exceeds the
  undamped one (-0.000753 Eh) in magnitude. The definition above cannot do that.

[An extra damping factor on one exchange product](M3_REGMP2_RESPONSE.md#same-spin-κ-exchange)
accounts for the differences in 100 single points within 1.30e−9 Eh.
The rotation control also distinguishes the two energy expressions.

**Optimized orbitals.** The present energies are lower by 5e-8 Eh
(`OO-RI-MP2`), 2e-7 Eh (`RIJK-OO-MP2`) and 1.4e-6 Eh (κ, RHF). The energy
expressions are the same, but ORCA stops at slightly different orbitals.
Changing one group of terms in the present orbital gradient reproduces ORCA:

```math
2\sum_j F_{aj}D_{ji}-2\sum_b D_{ab}F_{bi}\quad\text{is weighted by}\quad
\tfrac12\ (\texttt{OO-RI-MP2}),\qquad 0\ (\texttt{RIJK-OO-MP2}).
```

| Water | total energy | reference energy | dipole z / a.u. |
|---|---:|---:|---:|
| ORCA `OO-RI-MP2` | -76.162323783 | -75.957800534 | 0.7800081 |
| weight ½ | -76.162323783 | -75.957800534 | 0.7800081 |
| weight 1 (`OOMP2`) | -76.162323842 | -75.957786285 | 0.7798272 |
| ORCA energies in finite fields | | | 0.7798277 |
| ORCA `RIJK-OO-MP2` | -76.162245468 | -75.957759193 | 0.7802973 |
| weight 0 | -76.162245468 | -75.957759193 | 0.7802973 |
| weight 1 (`OOMP2`) | -76.162245701 | -75.957731047 | 0.7799375 |
| ORCA energies in finite fields | | | 0.7799391 |

The same replay reproduces NH2, SCS and σ within 2e-10 Eh. For κ, ORCA in
addition forms $`D`$ and $`\Gamma`$ from amplitudes with one factor
$`1-e^{-\kappa\Delta}`$, which is not the derivative of its κ energy. With
this change the RHF replay agrees within 1e-10 Eh. The UHF κ energy of NH2 also
contains the same-spin difference above and is 1.3e-4 Eh below `OOMP2`. The ORCA manual states
that only single-point energies are tested for regularized MP2.
[Independent replay of 48 optimized energies](M3_OOMP2_REGULARIZATION.md)
also reproduces the UHF κ electronic and spin traces. On H₂⁺, the
native optimized energy changes with κ despite zero doubles energy.

The numerical derivatives of the ORCA energies agree with the present dipole
and gradient, not with the analytic ORCA values. For
$`\partial E/\partial y_{H1}`$ in water with RIJK, the ORCA energies give
-0.0387248, `OOMP2` -0.0387251 and the analytic ORCA gradient
-0.0385820 Eh/Bohr. The largest differences from analytic ORCA gradients are
2e-5 (`OO-RI-MP2`) and 3e-4 Eh/Bohr (`RIJK-OO-MP2`).

*Frozen core.* `OO-RI-MP2` switches the frozen core off with a warning.
`RIJK-OO-MP2` keeps it and does not optimize the core-active rotations.
`OOMP2` does, and is lower by 2.7e-5 Eh for water and 9.9e-5 Eh for NH2. These
are two different definitions of the core. A replay with the lowest
eigenvectors of the whole occupied Fock block as core gives the ORCA energies
within 1e-8 Eh. Its reference energy and dipole still differ by up to 5e-7 Eh
and 5e-5 a.u. This remainder is not explained.

## Limits

* ROHF uses a highest-weight determinant. Kohn-Sham orbitals, solvent,
  QM/MM, periodic systems, complex orbitals, fractional occupations and frozen
  virtual orbitals raise an error.
* [Fixed-orbital response](M3_REGMP2_RESPONSE.md) requires separated occupied
  and virtual levels, a separated frozen core and tightly converged HF.
  [`dfmp2_grad`](M2_DFUMP2_GRAD.md) also supports unregularized calculations.
* A nonpositive $`\Delta`$ raises an error. During the optimization the step is
  shortened instead.
* The optimizer finds a stationary point with a decreasing energy. It does not
  test the orbital Hessian, and several solutions can exist for UHF.
* The CPU path keeps the AO three-index integrals in memory, subject to
  `mf.max_memory`. Each iteration costs one $`O(N^5)`$ MP2 step per spin pair
  and two J/K builds. No timing on large molecules was made.
* The nuclear gradient excludes X2C and SCF references with fitted Coulomb and
  exact exchange. ECPs were not tested.
* On one A100 GPU, water and NH2 with exact and fitted SCF agree with the CPU
  within 4e-11 Eh (energies), 3e-12 Debye and 3e-11 Eh/Bohr. Larger molecules
  and GPU memory limits were not tested.

## Sources

* R. C. Lochan, M. Head-Gordon, J. Chem. Phys. 126, 164101 (2007),
  [10.1063/1.2718952](https://doi.org/10.1063/1.2718952): orbital-optimized
  opposite-spin MP2.
* F. Neese, T. Schwabe, S. Kossmann, B. Schirmer, S. Grimme, J. Chem. Theory
  Comput. 5, 3060 (2009),
  [10.1021/ct9003299](https://doi.org/10.1021/ct9003299): OO-RI-MP2.
* J. Lee, M. Head-Gordon, J. Chem. Theory Comput. 14, 5203 (2018),
  [10.1021/acs.jctc.8b00731](https://doi.org/10.1021/acs.jctc.8b00731):
  regularized orbital-optimized MP2.
* J. Shee, M. Loipersberger, A. Rettig, J. Lee, M. Head-Gordon, J. Phys. Chem.
  Lett. 12, 12084 (2021),
  [10.1021/acs.jpclett.1c03468](https://doi.org/10.1021/acs.jpclett.1c03468):
  κ, σ and σ² regularizers.
* ORCA 7.0.0 manual, sections 3.10.3, 3.10.17 and 3.10.18.

The divided-difference density was derived here and checked numerically. It is
consistent with Eqs. (41), (47) and (59) of Lee and Head-Gordon.
