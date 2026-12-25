# Densities, dipoles and gradients of MPn, QCI, CI and coupled-pair methods

Item E04 of the [development plan](Electrolites_Next_Development_Plan.md), with the open
gradient part of D08 and E02. [cc_family_grad](../electrolites/cc_family_grad.py) computes
relaxed one-particle densities, dipole moments and analytic nuclear gradients for every
method of [cc_family](M5_CC_FAMILY.md): MP2, MP3, MP4(SDQ), MP4, CCD, QCISD, QCISD(T),
CID, CISD, CEPA(0), CEPA(1), ACPF and AQCC, for RHF and UHF references, with or without a
frozen core, with exact or fitted correlation integrals.

## Usage

```python
from pyscf import gto, scf
from electrolites import cc_family_grad

mol = gto.M(atom='N 0 0 0; H 0 .8 .63; H 0 -.8 .63', basis='cc-pvdz', spin=1)
mf = scf.UHF(mol).run(conv_tol=1e-12, conv_tol_grad=1e-8)

r = cc_family_grad.kernel(mf, 'QCISD(T)', frozen=1)
print(r.e_tot, r.converged)
print(r.de)                 # hartree/bohr
print(r.dipole)             # debye
dma, dmb = r.dm1            # relaxed AO densities

r = cc_family_grad.kernel(mf, 'ACPF', frozen=1, auxbasis='cc-pvdz-ri')
r = cc_family_grad.kernel(mf, 'CEPA(1)', frozen=1, localize=True)
r = cc_family_grad.kernel(mf, 'MP3', gradient=False)          # density and dipole only
```

Check `r.converged`. It covers the amplitudes, the multipliers and the orbital response, and
`r.residual` is the largest of their residuals. Converge the SCF tightly: the gradient assumes
stationary orbitals. A GPU4PySCF reference (`mf.to_gpu()`) runs on the GPU and needs `auxbasis`.

### What to use for CCSD and CCSD(T)

These gradients existed before and are not repeated here.

| Code | Reference | Integrals | Relaxed density |
|---|---|---|---|
| PySCF `cc.CCSD(mf).nuc_grad_method()` | RHF, UHF | exact, CPU | not returned |
| PySCF `grad.ccsd_t`, `grad.uccsd_t` | RHF, UHF | exact, CPU | not returned |
| [DFCCSD](M2_DFCCSD_GRAD.md), [DFCCSD(T)](M2_DFCCSD_T_GRAD.md) | RHF | fitted, GPU | `prel` |
| [DFUCCSD](M2_DFUCCSD_GRAD.md), [DFUCCSD(T)](M2_DFUCCSD_T_GRAD.md), [ROHF](M2_ROCCSD_GRAD.md) | UHF, ROHF | fitted, GPU | `prel` |

All of them support a frozen core. GPU4PySCF itself has CCSD energies only. PySCF also has
gradients of MP2 and CISD, used as references below.

## Equations

Let $\langle\lambda|x\rangle=\sum\lambda_i^a x_i^a+\frac14\sum\lambda_{ij}^{ab}x_{ij}^{ab}$ over spin
orbitals, $V=\langle ij\Vert ab\rangle$, and $L$, $Q$, $\Delta$ the linear terms, the quadratic
terms and the shift of `cc_family`. All iterative methods use

$$G=\langle V|t\rangle+\langle\lambda|V-Dt+L(t)+Q(t,t)-\Delta(t)\,t\rangle\;(+E_{(T)}).$$

$\partial G/\partial\lambda=0$ gives the amplitudes and $\partial G/\partial t=0$ the multipliers.
$L$ is symmetric, so $\langle\lambda|L$ is the residual code applied to $\lambda$. The transpose
of $Q$ is new.

**Shifts.** For CID, CISD, ACPF and AQCC, $\Delta=gE_c$ with the $g$ of
[M5](M5_CC_FAMILY.md). The derivative of $E_c$ adds $-g\langle\lambda|t\rangle V$ to the
multiplier equations, whose solution is $\lambda=t/(1+g\langle t|t\rangle)$. For CEPA(0),
$\lambda=t$. For CEPA(1) the shift term is $\sum_i e_iw_i$ with
$w_i=\sum_a\lambda_i^at_i^a+\frac14\sum_{jab}\lambda_{ij}^{ab}t_{ij}^{ab}$, and its derivative is
$(w_i+w_j)V_{ij}^{ab}$ besides $\Delta\lambda$.

**MP3 and MP4** are stationary in the first-order $t$ and the second-order $x=(s,d)$ with

$$G_3=\langle V|t\rangle+\langle t|Lt\rangle+\langle\lambda|V-Dt\rangle,\qquad
G_4=G_3+2\langle t|Lx\rangle-\langle x|Dx\rangle+\langle t|Q(t,t)\rangle\;(+E_{4,T}[t]).$$

For MP3, $\lambda=t+2d$. No equations have to be iterated.

**Triples.** $E_{(T)}[t_1,t_2]$ is linear in $t_1$. QCISD(T) uses $2t_1$ and MP4 uses
$t_1=0$. Their derivatives with respect to $t$, the Fock matrix and the integrals come from
the CCSD(T) codes of PySCF (host) and `dfuccsd_t_grad` (GPU). They include the off-diagonal
Fock elements, so occupied and virtual orbitals need not stay canonical when the molecule moves.

**Densities.** $D_{ij}$, $D_{ab}$ and $\Gamma$ are the derivatives of $G$ with respect to
$f_{ij}$, $f_{ab}$ and $(pq|rs)$, so $E_c=\sum D_{pq}f_{pq}+\sum\Gamma_{pqrs}(pq|rs)$.
`r.e_density` is this sum.

**Orbital response.** With $dC=CU$, $T_{pq}=\partial G/\partial U_{pq}$ is

$$T_{pq}=X_{pq}+2(fD)_{pq}+2\,\delta_{q\in occ}\,g[D]_{pq},$$

where $X$ comes from $\Gamma$ and $g[D]$ is the Fock response of the reference. The multipliers
of the orbital conditions are additional elements of $D$ and follow from $T_{pq}=T_{qp}$:

- frozen core and active orbitals ($f_{ci}=0$): in closed form,
  $D_{ci}=-(X_{ci}-X_{ic})/2(\epsilon_c-\epsilon_i)$;
- occupied and virtual orbitals ($f_{ai}=0$): the coupled-perturbed equations;
- CEPA(1) only, among the active occupied orbitals, see below.

The gradient is the contraction of $D$, $\Gamma$ and $-\frac12T$ with the derivatives of the
Hamiltonian and overlap integrals, plus the reference part. The dipole moment uses the relaxed
density $D^{HF}+D$.

**CEPA(1)** depends on the choice of the active occupied orbitals.

- `localize=False`: the orbitals are canonical. $f_{ij}=0$ adds
  $D_{ij}=-(X_{ij}-X_{ji})/2(\epsilon_i-\epsilon_j)$. For degenerate levels the energy has no
  derivative and a `ValueError` is raised.
- `localize=True`: Foster-Boys orbitals satisfy $r_{ij}\cdot(r_{ii}-r_{jj})=0$, where $r$ is the
  dipole matrix. Each pair has a multiplier $y_{ij}$, obtained from the linear equations
  $T_{ij}=T_{ji}$. These conditions also contribute the derivatives of the dipole integrals. If
  localized orbitals can rotate freely without changing the Boys sum, as the bonds of N₂ about
  the axis, the least-squares solution is used, and an error is raised if there is none.

## Cost

The multipliers cost as much as the amplitudes, or nothing for MP3 and MP4. The $v^4$ density
scales like one iteration. With exact integrals the AO density takes $N^4/4$ numbers (RHF) or
twice that (UHF), with fitted ones a few $N_\mathrm{aux}N^2$ arrays. The host triples hold
several arrays of size $o^3v^3$ and are meant for small molecules. A run above `max_memory`
stops with a `MemoryError`.

Water dimer in cc-pVTZ ($N=116$, frozen core), wall time in seconds. "Total" includes the
energy, with tighter thresholds than the energy run. The CPU node was shared (8 threads), so
these times are only indicative.

| Method, reference | Integrals | Energy | Total | Peak memory |
|---|---|---:|---:|---:|
| MP3, RHF | exact | 2.5 | 14 | 2.6 GB |
| QCISD, RHF | exact | 20 | 56 | 2.7 GB |
| QCISD, RHF | fitted | 15 | 38 | 2.2 GB |
| QCISD, UHF | exact | 56 | 148 | 4.1 GB |
| QCISD, UHF | fitted | 40 | 93 | 2.6 GB |
| QCISD, RHF / UHF | fitted, one A100 | 0.9 / 1.3 | 11 / 13 | |
| QCISD(T), RHF / UHF | fitted, one A100 | 1.0 / 1.4 | 14 / 16 | |

The CCSD gradient of PySCF, with exact integrals and its own closed-shell code, took 21 s in
total. QCISD(T) on the host took 52 s for the dimer in cc-pVDZ ($N=48$), nearly all of it in the
triples.

## Validation

[Tests](../tests/test_cc_family_grad.py):

- **Finite differences.** All methods for H₂O (RHF) and NH₂ (UHF), and most for triplet CH₂,
  in 6-31G with exact or fitted integrals and with or without a frozen core. Gradients along a
  random direction and dipoles along a random field agree with energy differences. The errors
  scale as the square of the step, about $5\times10^{-8}$ Eh/bohr at 0.002 bohr and $2\times10^{-6}$ a.u. at a
  field of 0.0005 a.u. The tests extrapolate two steps and require $1.5\times10^{-7}$.
- **Exact limit.** For H₂ in cc-pVDZ, CISD, QCISD, QCISD(T), ACPF, AQCC and CEPA(1) give the
  gradient of full CI (PySCF CASCI) to $4\times10^{-10}$ Eh/bohr and its relaxed density to
  $10^{-9}$. Triplet H₂ agrees with differences of the FCI energy.
- **PySCF.** MP2 and CISD gradients differ by up to $4\times10^{-7}$ Eh/bohr with the default
  response threshold of PySCF, and by $3\times10^{-10}$ (MP2) and $3\times10^{-9}$ (CISD) when it is
  tightened. An HBr MP2 gradient with a frozen core also agrees.
- **Identities.** The energy from the densities agrees with that of the amplitudes to $10^{-10}$, the
  density traces to $10^{-13}$, and the sum of the forces vanishes to $10^{-13}$. The
  torque is limited by the SCF convergence. The transpose of $Q$ and the integral derivatives of
  $L$ and $Q$ satisfy their bilinear identities for random amplitudes.
- RHF and UHF agree to $10^{-10}$ for a closed shell, for canonical CEPA(1) too.
- GPU and host agree to $2\times10^{-9}$ Eh/bohr and $3\times10^{-9}$ in the density for ten methods,
  RHF and UHF, exact and fitted SCF, with and without a frozen core.
- Single runs outside the test file: Cartesian basis functions and a ΔSCF determinant (host) also
  agree with finite differences.

### ORCA 7.0.0

ORCA has analytic gradients for MP3, MP4(SDQ), MP4, CID, CCD, CISD and CEPA(0) (AUTOCI, RHF and
UHF). It refuses them for QCISD in AUTOCI and for all methods of the MDCI module, which leaves
numerical gradients for QCISD, QCISD(T), CEPA/1, ACPF and AQCC. The
[benchmark](../benchmarks/cc_family_grad.py) covers H₂O and NH₂ in cc-pVDZ.
All 38 gradients agree within $10^{-8}$ Eh/bohr, the energies within $4\times10^{-10}$ Eh, and the 28
relaxed dipoles of the analytic runs within $4\times10^{-9}$ a.u. The numerical gradients of ORCA were
extrapolated from two steps.

The thresholds of ORCA matter. With `VeryTightSCF` and the default Z-vector tolerance its analytic
gradients are up to $2\times10^{-5}$ Eh/bohr away. The response equations then stop at a largest
residual of $2\times10^{-5}$ (H₂O, MP3), and the HF gradient of NH₂ alone is off by
$7\times10^{-6}$. `ExtremeSCF` with `%method Z_Tol 1e-10` removes the difference.

## Limits

- RHF and UHF in vacuum. ROHF, Kohn-Sham, solvent, X2C and periodic references are refused.
- No frozen virtual orbitals, and no fractional occupations.
- GPU: fitted integrals only, no CEPA(1), aufbau occupations only.
- Fitted integrals need an auxiliary basis without linear dependences.
- The gradient ignores that localized orbitals may jump to another solution along a path.
- Frozen and active occupied orbitals closer than $5\times10^{-4}$ Eh are refused.
- `r.dm1` is a derivative density. Its natural occupations can be slightly negative or above one.
- No second derivatives, no spin-dependent properties beyond the spin density itself, and no
  geometry-optimizer interface.
- Not tested: external point charges, elements beyond Br and
  molecules larger than the water dimer in cc-pVTZ.

## Sources

- N. C. Handy, H. F. Schaefer, J. Chem. Phys. 81, 5031 (1984), [doi:10.1063/1.447489](https://doi.org/10.1063/1.447489) (Z-vector method)
- J. Gauss, D. Cremer, Chem. Phys. Lett. 150, 280 (1988), [doi:10.1016/0009-2614(88)80042-3](https://doi.org/10.1016/0009-2614(88)80042-3) (QCISD gradients)
- J. Gauss, J. F. Stanton, R. J. Bartlett, J. Chem. Phys. 95, 2623 (1991), [doi:10.1063/1.460915](https://doi.org/10.1063/1.460915) (coupled-cluster gradients)
- S. F. Boys, Rev. Mod. Phys. 32, 296 (1960), [doi:10.1103/RevModPhys.32.296](https://doi.org/10.1103/RevModPhys.32.296) (localization)
- Definitions of the methods: [M5](M5_CC_FAMILY.md#sources)

The equations were derived here from the energy expressions of `cc_family` and checked by the
tests above. The articles were not consulted.
