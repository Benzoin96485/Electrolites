# Parametrized CCSD, Brueckner CCD and orbital-optimized CCD

Item E02 of the [development plan](Electrolites_Next_Development_Plan.md).
[pccsd](../electrolites/pccsd.py) computes energies of RHF and UHF references with exact or
fitted integrals and a frozen core, on the CPU or the GPU.

| `method` | Orbitals | Singles | $(\alpha,\beta)$ |
|---|---|---|---|
| `pccsd/1a` | Hartree-Fock | $e^{T_1}$, as in CCSD | $(-1,1)$ |
| `pccsd/2a` | Hartree-Fock | $e^{T_1}$, as in CCSD | $(-3/2,1)$ |
| `pccsd` | Hartree-Fock | $e^{T_1}$, as in CCSD | `parameters=(alpha, beta)` |
| `bccd` | Brueckner | none | CCD |
| `ooccd` | stationary CCD Lagrangian | none | CCD |

## Usage

```python
from pyscf import gto, scf
from electrolites import pccsd

mol = gto.M(atom='O 0 0 0; H .1 .76 .6; H 0 -.8 .55', basis='cc-pvdz')
mf = scf.RHF(mol).run(conv_tol=1e-12, conv_tol_grad=1e-8)

r = pccsd.kernel(mf, 'pCCSD/1a', frozen=1)
print(r.e_tot, r.e_corr, r.converged)
r = pccsd.kernel(mf, 'pccsd', parameters=(-1, 1.25), auxbasis='cc-pvdz-ri')
r = pccsd.kernel(mf, 'bccd', frozen=1)
r.mo_coeff                                  # Brueckner orbitals per spin
```

The arguments and the result are those of [cc_family](M5_CC_FAMILY.md). `e_corr` is the
difference from the Hartree-Fock energy, also for the rotated orbitals. Use `mf.to_gpu()` for
the GPU. Check `r.converged`.

## Equations

**pCCSD.** In spin orbitals the four connected products of doubles in the CCSD doubles
equation are

$$A=-\tfrac12 P_{ij}\sum v^{kl}_{cd}t^{ab}_{ik}t^{cd}_{jl},\quad
B=\tfrac14\sum v^{kl}_{cd}t^{ab}_{kl}t^{cd}_{ij},\quad
C=-\tfrac12 P_{ab}\sum v^{kl}_{cd}t^{ac}_{ij}t^{bd}_{kl},\quad
D=P_{ij}\sum v^{kl}_{cd}t^{ac}_{ik}t^{bd}_{jl}.$$

$P$ antisymmetrizes the free labels, and $v$ is antisymmetrized. pCCSD replaces

$$A+B+C+D\ \rightarrow\ \tfrac12(1+\alpha)A+\alpha B+\beta(C+D).$$

All terms with $T_1$, the singles equation and the energy expression stay those of CCSD.
For two electrons $\frac12A+B=0$ and $C+D=0$, so every choice is exact. All terms are complete
diagrams, so the energy is size consistent and invariant to rotations among occupied or
virtual orbitals. The equation is written in spin orbitals and holds for UHF without change.

Limits: $(1,1)$ is CCSD. With $\beta=0$ only an energy shift is left,
$-\frac12\sum_k(\eta_i^kt_{kj}^{ab}+\eta_j^kt_{ik}^{ab})$ for $\alpha=0$ (an orbital-invariant
relative of CEPA(1)), $-\frac12\sum_{kl}\omega_{ij}^{kl}t_{kl}^{ab}$ for $\alpha=-1$ (of CEPA(2)),
where $\eta_i^k=\frac12\sum v^{kl}_{cd}t^{cd}_{il}$ and $\omega_{ij}^{kl}=\frac12\sum v^{kl}_{cd}t^{cd}_{ij}$.
$(1,0)$ is the analogue of CEPA(3). These are not the CEPA($n$) of `cc_family`, which use
diagonal shifts and no products of singles.

**Brueckner CCD.** The occupied orbitals are rotated by $e^{K}$, $K=\sum\kappa_{ia}(a^\dagger i-i^\dagger a)$,
until the singles residual of CCSD vanishes at $T_1=0$. The energy is $E_\mathrm{ref}+\frac14\sum v\,t$
in these orbitals.

**Orbital-optimized CCD** makes

$$L=E_\mathrm{ref}+\langle0|(1+\Lambda_2)e^{-T_2}(H-E_\mathrm{ref})e^{T_2}|0\rangle$$

stationary with respect to $T_2$, $\Lambda_2$ and $\kappa$. The multipliers are exact. There is no simplified
variant. The densities come from [cc_family_grad](M6_CC_FAMILY_GRAD.md).

Frozen core orbitals are not rotated. $E_\mathrm{ref}$ and the Fock matrix use the Coulomb and
exchange matrices of the SCF object, `auxbasis` concerns the correlation integrals.

## Implementation

The doubles residual is the one of `cc_family`, with integrals dressed by $T_1$
(or in rotated orbitals) formed from three-index factors. Exact integrals enter through a
Cholesky decomposition (`cd_tol` = 1e-11), as in [cc_triples](M5_CC_TRIPLES.md). $K$, $T_2$ and
$\Lambda_2$ are iterated together. Cost per iteration $O(o^2v^4)$, plus $O(N_\mathrm{aux}v^4)$ to form the
$v^4$ integrals in batches. Memory: factors of size $N_\mathrm{aux}N^2$ per spin (twice that during dressing) and
the $o^2v^2$ arrays of `cc_family`.

Water dimer, cc-pVTZ, RHF, frozen core (8 occupied, 14 to 15 iterations, 8 threads of a shared node,
one run each):

| Integrals | pCCSD/1a | BCCD | OOCCD |
|---|---:|---:|---:|
| `cc-pvtz-ri` | 15 s | 14 s | 64 s |
| exact | 46 s | 41 s | 208 s |

## Validation

[Tests](../tests/test_pccsd.py), energies in hartree:

- With random $T_1$ and $T_2$, the singles and doubles equations equal the projection of
  $e^{-T}He^{T}$ in an FCI-vector code, with $A+B+C+D$ replaced by the scaled spin-orbital terms,
  to $10^{-9}$. Six parameter pairs, BeH and triplet CH₂ (UHF), LiH (RHF). The sum $A+B+C+D$ equals the
  determinant result too. The two shifts above are recovered for $(0,0)$ and $(-1,0)$.
- $(1,1)$ equals PySCF's RCCSD and UCCSD to $10^{-9}$, exact and fitted, amplitudes to $10^{-7}$.
- H₂ and triplet H₂ equal FCI to $10^{-8}$ for six parameter pairs and for BCCD.
- RHF and UHF agree to $10^{-9}$. Two LiH at 300 Å are additive to $2\times10^{-8}$.
- BCCD equals PySCF's sequence of CCSD calculations to $10^{-8}$ (H₂O, triplet CH₂).
- The CCD energy of PySCF in the optimized orbitals equals OOCCD to $10^{-8}$. Its derivative
  along a random rotation, from two step sizes, is below $10^{-7}$ and
  above $10^{-5}$ in Brueckner orbitals.
- Fitted energies approach the exact ones with the auxiliary basis.
- GPU and host agree to $10^{-8}$ for pCCSD/1a, BCCD and OOCCD, exact and fitted, RHF and UHF.

### ORCA 7.0.0

The [benchmark](../benchmarks/pccsd.py) covers H₂O (RHF, UHF), NH₂ and CN (UHF, $\langle S^2\rangle=1.15$ for CN)
in cc-pVDZ, with and without a frozen core. Largest differences in total energy:

| Method | H₂O | NH₂ | CN |
|---|---:|---:|---:|
| pCCSD/1a, /2a | 2.6e-9 | 1.9e-9 | 9.0e-9 |
| BCCD | 2.9e-10 | 6.3e-10 | 6.5e-10 |
| OOCCD | 3.0e-10 | 3.7e-10 | 4.1e-10 |

ORCA lists its parameter sets as pCCSD(−1,1,1) and pCCSD(−1.5,1,1), with a third input parameter
`pCCSDEF` that is 1 for both. Setting it to 0 with the other two at 1 changes the ORCA energy by −6e-7 (H₂O)
and −5e-6 Eh (NH₂). The manual does not say which term it scales, and the 2010 article has
two parameters only. It is not offered here.

## Limits

- Energies only. No pCCSD gradients or densities.
- No triples: (T) corrections for these methods are left out. ORCA's `BCCD(T)` gave
  a triples energy of −0.031 (frozen core) and −0.019 Eh (all electrons) for H₂O, against about −0.003 Eh for CCSD(T),
  and did not finish for NH₂, so it was no usable reference.
- Canonical RHF or UHF orbitals of a converged SCF in vacuum. ROHF, Kohn-Sham, GHF, solvent and periodic
  references are refused.
- The rotated orbitals start from Hartree-Fock. Other stationary points are not searched for.
- The accuracy of the parameter sets was not benchmarked here.

## Sources

- L. M. J. Huntington, M. Nooijen, J. Chem. Phys. 133, 184109 (2010), [doi:10.1063/1.3494113](https://doi.org/10.1063/1.3494113) (pCCSD, consulted)
- L. M. J. Huntington, A. Hansen, F. Neese, M. Nooijen, J. Chem. Phys. 136, 064101 (2012), [doi:10.1063/1.3682325](https://doi.org/10.1063/1.3682325) (thermochemistry, not consulted)
- N. C. Handy, J. A. Pople, M. Head-Gordon, K. Raghavachari, G. W. Trucks, Chem. Phys. Lett. 164, 185 (1989), [doi:10.1016/0009-2614(89)85013-4](https://doi.org/10.1016/0009-2614(89)85013-4) (Brueckner doubles, not consulted)
- C. D. Sherrill, A. I. Krylov, E. F. C. Byrd, M. Head-Gordon, J. Chem. Phys. 109, 4171 (1998), [doi:10.1063/1.477023](https://doi.org/10.1063/1.477023) (optimized orbitals, not consulted)
