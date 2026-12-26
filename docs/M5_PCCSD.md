# Parametrized CCSD, Brueckner CCD and orbital-optimized CCD

Item E02 of the [development plan](Electrolites_Next_Development_Plan.md).
[pccsd](../electrolites/pccsd.py) computes energies of RHF and UHF references with exact or
fitted integrals and a frozen core, on the CPU or the GPU.

| `method` | Orbitals | Singles | $(\alpha,\beta,\gamma)$ |
|---|---|---|---|
| `pccsd/1a`, `pccsd/1b` | Hartree-Fock | yes | $(-1,1,1)$, $(-1,1,-1)$ |
| `pccsd/2a`, `pccsd/2b` | Hartree-Fock | yes | $(-3/2,1,1)$, $(-3/2,1,-1)$ |
| `pccsd` | Hartree-Fock | yes | `parameters=(alpha, beta)` or `(alpha, beta, gamma)` |
| `bccd`, `bccd(t)` | Brueckner | none | CCD |
| `ooccd` | stationary CCD Lagrangian | none | CCD |

## Usage

```python
from pyscf import gto, scf
from electrolites import pccsd

mol = gto.M(atom='O 0 0 0; H .1 .76 .6; H 0 -.8 .55', basis='cc-pvdz')
mf = scf.RHF(mol).run(conv_tol=1e-12, conv_tol_grad=1e-8)

r = pccsd.kernel(mf, 'pCCSD/1a', frozen=1)
print(r.e_tot, r.e_corr, r.converged)
r = pccsd.kernel(mf, 'pccsd', parameters=(-1, 1.25), auxbasis='cc-pvdz-ri')   # gamma = 1
r = pccsd.kernel(mf, 'bccd(t)', frozen=1)
r.parts                                     # 'sd' and 't'
r.mo_coeff                                  # Brueckner orbitals per spin
```

The arguments and the result are those of [cc_family](M5_CC_FAMILY.md). `e_corr` is the
difference from the Hartree-Fock energy, also for the rotated orbitals. Use `mf.to_gpu()` for
the GPU. Check `r.converged`. Without convergence `bccd(t)` omits the triples.

## Equations

**pCCSD.** In spin orbitals the four connected products of doubles in the CCSD doubles
equation are

$$A=-\tfrac12 P_{ij}\sum v^{kl}_{cd}t^{ab}_{ik}t^{cd}_{jl},\quad
B=\tfrac14\sum v^{kl}_{cd}t^{ab}_{kl}t^{cd}_{ij},\quad
C=-\tfrac12 P_{ab}\sum v^{kl}_{cd}t^{ac}_{ij}t^{bd}_{kl},\quad
D=P_{ij}\sum v^{kl}_{cd}t^{ac}_{ik}t^{bd}_{jl}.$$

$P$ antisymmetrizes the free labels, and $v$ is antisymmetrized. pCCSD replaces

$$A+B+C+D\ \rightarrow\ \tfrac12(1+\alpha)A+\alpha B+\beta(C+D).$$

The article of 2012 adds a third parameter for the products of $T_1$ and $T_2$ in the singles
equation,

$$E=-\tfrac12\sum v^{kl}_{cd}t^{ad}_{kl}t^c_i,\quad
F=\sum v^{kl}_{cd}t^{da}_{li}t^c_k,\quad
G=-\tfrac12\sum v^{kl}_{cd}t^{cd}_{il}t^a_k,\qquad
E+F+G\ \rightarrow\ \gamma(E+F)+G.$$

All other terms with $T_1$, including the cubic one of the singles equation, and the energy
expression stay those of CCSD.
For two electrons $\frac12A+B=0$, $C+D=0$ and $E+F=0$, so every choice is exact. All terms are complete
diagrams, so the energy is size consistent and invariant to rotations among occupied or
virtual orbitals. The equation is written in spin orbitals and holds for UHF without change.

Limits: $(1,1,1)$ is CCSD. With $\beta=0$ only an energy shift is left,
$-\frac12\sum_k(\eta_i^kt_{kj}^{ab}+\eta_j^kt_{ik}^{ab})$ for $\alpha=0$ (an orbital-invariant
relative of CEPA(1)), $-\frac12\sum_{kl}\omega_{ij}^{kl}t_{kl}^{ab}$ for $\alpha=-1$ (of CEPA(2)),
where $\eta_i^k=\frac12\sum v^{kl}_{cd}t^{cd}_{il}$ and $\omega_{ij}^{kl}=\frac12\sum v^{kl}_{cd}t^{cd}_{ij}$.
$(1,0)$ is the analogue of CEPA(3). These are not the CEPA($n$) of `cc_family`, which use
diagonal shifts and no products of singles.

**Brueckner CCD.** The occupied orbitals are rotated by $e^{K}$, $K=\sum\kappa_{ia}(a^\dagger i-i^\dagger a)$,
until the singles residual of CCSD vanishes at $T_1=0$. The energy is $E_\mathrm{ref}+\frac14\sum v\,t$
in these orbitals.

**BCCD(T)** adds the connected triples of Handy et al.,

$$E_\mathrm{T}=\tfrac1{36}\sum\frac{|W_{ijk}^{abc}|^2}{\epsilon_i+\epsilon_j+\epsilon_k-\epsilon_a-\epsilon_b-\epsilon_c},\qquad
W=\mathcal A\Big[\sum_e t_{jk}^{ae}\langle bc\Vert ei\rangle-\sum_m t_{im}^{bc}\langle ma\Vert jk\rangle\Big],$$

the fourth-order formula with the BCCD doubles. The occupied and the virtual orbitals are first
rotated among themselves so that $f_{ij}$ and $f_{ab}$ are diagonal, which leaves BCCD unchanged and defines
$\epsilon$. There is no term with $T_1$, which is zero, or with $f_{ia}$, which is not. The energy comes from the (T) kernels used for
CCSD(T). With exact integrals the GPU version needs no host step, as the kernel takes the Cholesky factors.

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

(T) adds one step of order $o^3v^4$ and takes 4 s for the dimer below with fitted integrals.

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
  to $10^{-9}$. Six parameter sets, BeH and triplet CH₂ (UHF), LiH (RHF). The sums $A+B+C+D$ and
  $E+F+G$ equal the determinant results too. The two shifts above are recovered for $(0,0)$ and $(-1,0)$.
- $(1,1,1)$ equals PySCF's RCCSD and UCCSD to $10^{-9}$, exact and fitted, amplitudes to $10^{-7}$.
- H₂ and triplet H₂ equal FCI to $10^{-8}$ for six parameter sets and for BCCD(T), whose triples vanish. H₂ at 3 Å
  does so for pCCSD/1b.
- The BCCD(T) triples equal the formula above, coded from all spin-orbital integrals without the (T) kernels, to
  $10^{-10}$ (LiH, BeH, triplet CH₂ with a frozen core). For LiH and BeH they more than halve the error against FCI.
- RHF and UHF agree to $10^{-9}$. Two LiH at 300 Å are additive to $2\times10^{-8}$.
- BCCD equals PySCF's sequence of CCSD calculations to $10^{-8}$ (H₂O, triplet CH₂).
- The CCD energy of PySCF in the optimized orbitals equals OOCCD to $10^{-8}$. Its derivative
  along a random rotation, from two step sizes, is below $10^{-7}$ and
  above $10^{-5}$ in Brueckner orbitals.
- Fitted energies approach the exact ones with the auxiliary basis.
- GPU and host agree to $10^{-8}$ for pCCSD/1b, BCCD(T) and OOCCD, exact and fitted, RHF and UHF.

### ORCA 7.0.0

The [benchmark](../benchmarks/pccsd.py) covers H₂O (RHF, UHF), NH₂ and CN (UHF, $\langle S^2\rangle=1.15$ for CN)
in cc-pVDZ, with and without a frozen core. Largest differences in total energy:

| Method | H₂O | NH₂ | CN |
|---|---:|---:|---:|
| pCCSD/1a, /2a | 2.6e-9 | 1.9e-9 | 9.0e-9 |
| pCCSD/1b, /2b as published | 3.6e-9 | 3.9e-9 | 1.0e-2 |
| pCCSD/1b, /2b with the cubic term scaled | 3.9e-9 | 7.7e-10 | 2.4e-8 |
| BCCD | 2.9e-10 | 6.3e-10 | 6.5e-10 |
| OOCCD | 3.0e-10 | 3.7e-10 | 4.1e-10 |

**Third parameter.** ORCA (`pCCSDEF`) applies $\gamma$ to one more term of the singles equation,
$-\sum v^{kl}_{cd}t_i^ct_k^at_l^d$. With this term scaled as well (`scaled_cubic_term` in the benchmark) all
energies agree. The article scales only $E$ and $F$, and this module follows it. The extra term does not vanish for two electrons:
for H₂ at 3 Å in cc-pVDZ, ORCA's pCCSD(−1,1,−1) gives −0.999521982 Eh and FCI, CCSD and this module −0.999550619 Eh.
The difference is negligible for small $T_1$ and reaches 0.01 Eh for CN, where $\max|t_1|=0.38$ here. The sets
with $\gamma=1$ are not affected.

**BCCD(T).** The ORCA triples are not those of the formula above. In cc-pVDZ, in Eh:

| | BCCD(T) here | CCSD(T) | ORCA BCCD(T) |
|---|---:|---:|---:|
| H₂O, frozen core | −0.003149 | −0.003078 | −0.031377 |
| HF (0.92 Å), all electrons | −0.002027 | −0.001943 | −0.015050 |
| Ne, all electrons | −0.001112 | −0.001056 | −0.009462 |
| N₂ (1.1 Å), frozen core | −0.012385 | −0.011933 | −0.038630 |

The BCCD energies agree, and both programs give zero for H₂. A perturbative correction ten times that of CCSD(T) is not
plausible for Ne. Terms with $f_{ia}$ or with the rotation $K$ in place of $T_1$ are too small to explain it. The
cause was not found. The UHF calculation for NH₂ stops with an error in ORCA. The check of BCCD(T)
is therefore the independent code in the tests.

## Limits

- Energies only. No pCCSD gradients or densities.
- No OOCCD(T) and no (T) for pCCSD. For optimized orbitals the triples
  need a definition from the literature that was not available (Bozkaya and Schaefer below). ORCA's
  `OOCCD(T)` prints −0.003397 Eh for H₂O with a frozen core.
- Canonical RHF or UHF orbitals of a converged SCF in vacuum. ROHF, Kohn-Sham, GHF, solvent and periodic
  references are refused.
- The rotated orbitals start from Hartree-Fock. Other stationary points are not searched for.
- $\gamma=-1$ lowers the energy of CN by 0.010 Eh relative to $\gamma=1$. The authors advise to watch the $T_1$ diagnostic. Inspect `r.t1`.
- The accuracy of the parameter sets was not benchmarked here.

## Sources

- L. M. J. Huntington, M. Nooijen, J. Chem. Phys. 133, 184109 (2010), [doi:10.1063/1.3494113](https://doi.org/10.1063/1.3494113) (pCCSD, consulted)
- L. M. J. Huntington, A. Hansen, F. Neese, M. Nooijen, J. Chem. Phys. 136, 064101 (2012), [doi:10.1063/1.3682325](https://doi.org/10.1063/1.3682325) ($\gamma$ and the four sets, consulted)
- N. C. Handy, J. A. Pople, M. Head-Gordon, K. Raghavachari, G. W. Trucks, Chem. Phys. Lett. 164, 185 (1989), [doi:10.1016/0009-2614(89)85013-4](https://doi.org/10.1016/0009-2614(89)85013-4) (Brueckner doubles and BD(T), consulted)
- C. D. Sherrill, A. I. Krylov, E. F. C. Byrd, M. Head-Gordon, J. Chem. Phys. 109, 4171 (1998), [doi:10.1063/1.477023](https://doi.org/10.1063/1.477023) (optimized orbitals, not consulted)
- U. Bozkaya, H. F. Schaefer III, J. Chem. Phys. 136, 204114 (2012), [doi:10.1063/1.4720382](https://doi.org/10.1063/1.4720382) (triples for optimized orbitals, not consulted)
