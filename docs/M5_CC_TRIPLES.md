# CC2, CC3, CCSDT-n, CCSDT and CISDT

[E03](Electrolites_Next_Development_Plan.md) adds ground-state energies of
the iterative coupled-cluster models next to CCSD, and closed-shell CC2
excitation energies, in [cc_triples](../electrolites/cc_triples.py).

The [determinant solver](M5_PROJECTED_TRIPLES.md) gives independent
CPU and CUDA solutions for RHF, UHF and high-spin ROHF for all triples
models below. The tables on this page describe `IterativeCC`.

## Usage

```python
from pyscf import gto, scf
from electrolites.cc_triples import IterativeCC

mol = gto.M(atom='O 0 0 0; H 0 .757 .587; H 0 -.757 .587', basis='cc-pvtz')
mf = scf.RHF(mol).run(conv_tol=1e-11, conv_tol_grad=1e-8)

cc3 = IterativeCC(mf, 'cc3', frozen=1).run()                   # exact integrals
print(cc3.e_corr, cc3.e_tot, cc3.converged)

cc2 = IterativeCC(mf, 'cc2', frozen=1, auxbasis='auto').run()  # fitted integrals
omega, r1 = cc2.excitation_energies(4)                         # singlets, hartree
```

Methods: `cc2`, `cc3`, `ccsdt-1a`, `ccsdt-1b`, `ccsdt-2`, `ccsdt-3`, `ccsdt-4`, `ccsdt`, `cisdt`.
Use `scf.RHF(mol).to_gpu()` for the GPU.

| Reference | CC2 | CC3, CCSDT-n, CISDT | CCSDT | CC2 singlet excitations |
|---|---|---|---|---|
| RHF | CPU, GPU | CPU, GPU | CPU, GPU | CPU, GPU |
| UHF | CPU, GPU | CPU | CPU (PySCF) | no |

`frozen` follows PySCF: a number of lowest orbitals or a list, which may
contain virtual orbitals. `auxbasis=None` uses exact integrals, `'auto'`
PySCF's MP2-fitting set, any other value that fitting basis. The choice
concerns the correlation part. The Fock matrix is that of the SCF object.

## Equations

$F$ is the Fock operator, $V=H-F$, and $\hat X=e^{-T_1}Xe^{T_1}$.
The energy is $E=\langle 0|He^{T_1+T_2}|0\rangle$. $\langle\mu_n|$ are
$n$-fold excited determinants.

CC2:

$$\langle\mu_1|\hat H+[\hat H,T_2]|0\rangle=0,\qquad
\langle\mu_2|\hat H+[F,T_2]|0\rangle=0 .$$

All models with triples share

$$\langle\mu_1|e^{-T_1-T_2}He^{T_1+T_2}+[H,T_3]|0\rangle=0,\qquad
\langle\mu_2|e^{-T_1-T_2}He^{T_1+T_2}+[X,T_3]|0\rangle=0 .$$

$X=H$ in CCSDT-1a and $X=\hat H$ in the others. The triples equation is
$\langle\mu_3|[F,T_3]+S|0\rangle=0$ with

| Model | $S$ |
|---|---|
| CC3 | $[\hat H,T_2]$ |
| CCSDT-1a, -1b | $[V,T_2]$ |
| CCSDT-2 | $[V,T_2]+\tfrac12[[V,T_2],T_2]$ |
| CCSDT-3 | $e^{-T_1-T_2}He^{T_1+T_2}$ |
| CCSDT-4 | $e^{-T_1-T_2}He^{T_1+T_2}+[V,T_3]$ |

CCSDT uses $\langle\mu_3|e^{-T}He^{T}|0\rangle=0$ with $T=T_1+T_2+T_3$.
CCSDT-4 is the first model in which $T_3$ couples to itself, through the
bare $H$ without products with $T_1$ or $T_2$. Like CCSDT it stores $T_3$ and costs $O(o^3v^5)$.

Ground-state CISDT seeks the lowest eigenvalue of $H$ in the reference
and excited determinants through triples. An iterative solution with
intermediate normalization follows the reference and can converge to a
higher root.
With intermediate normalization, $C=C_1+C_2+C_3$ and $H_N=H-E_\mathrm{HF}$,

$$\langle\mu_n|H_N(1+C)|0\rangle=E_c\,c_{\mu_n},\qquad E_c=\langle0|H_NC_2|0\rangle .$$

It is variational and not size consistent.

CC2 excitation energies solve $A(\omega)r_1=\omega r_1$, the CC2 Jacobian
with the doubles eliminated:
$r_2=[\hat H,R_1]_{\mu_2}/(\omega-\Delta_{\mu_2})$. Each root is iterated to
self-consistency in $\omega$ and followed by overlap.

## Implementation

All integrals are factors, $(pq|rs)=\sum_P B^P_{pq}B^P_{rs}$. "Exact" means
a pivoted Cholesky decomposition of the full AO integral matrix until the
largest neglected diagonal is below `cd_tol` = 1e-11. $T_1$ is absorbed by
transforming $B$, so no dressed four-index array over all orbitals is made.

- **CC2** forms the doubles for a batch of occupied orbitals, contracts them
  and discards them. Cost $O(N^5)$. Storage is the factors plus
  $O(n_o n_v^2)$ per occupied orbital in the batch. No $o^2v^2$ or $v^4$
  array is stored.
- **RHF CC3 and CCSDT-n** build $T_3$ for a batch of occupied triples
  $i\le j\le k$, add it to the singles and doubles residuals and discard it.
  Cost $O(o^3v^4)$, storage $O(ov^3+o^2v^2)$ plus the factors.
- **RHF CCSDT, CCSDT-4 and CISDT** store $T_3$ and its residual for $i\le j\le k$. Work arrays
  need $O(o^2v^3+v^4)$. `t3_storage='host'` keeps $T_3$ in host memory for a
  GPU run ('auto' decides from the free memory). `diis_t3=False` drops $T_3$
  from the DIIS vectors, which are kept in host memory.
- **UHF CCSDT** is PySCF's `uccsdt.UCCSDT` with our integrals. UHF CC3 and
  CCSDT-n use PySCF's UCCSD residuals and intermediates with the $T_3$
  equation above. CISDT takes its singles and doubles from [cc_family](M5_CC_FAMILY.md). They store $v^4$ integrals and all $T_3$ spin blocks, so
  they suit small systems. A GPU reference is moved to the CPU.

PySCF also has a closed-shell CCSDT. It served as a reference here. The
present code replaced it on the CPU because it was faster in both cases
timed (below), and because PySCF has no GPU version.

`batch`, `max_memory`, `conv_tol`, `conv_tol_normt`, `max_cycle` and
`diis_space` are attributes. Array sizes are estimated before the iterations,
and a `MemoryError` is raised if they do not fit.

## Validation

The tests contain an independent engine. It builds $H$, $F$ and all
excitation operators as matrices between Slater determinants and evaluates
the equations above as written, without any derived contraction.

| Check | Largest deviation (Eh) |
|---|---|
| All models, H₆ (RHF) and H₆⁺ (UHF), STO-3G, against the engine (CISDT: diagonalization) | < 1e-9 |
| CC2 singlet excitations, H₆, against the complex-step Jacobian of the engine | < 1e-8 |
| H₂: all triples models against full CI; H₃: CCSDT, CISDT against full CI | < 1e-9; < 1e-8 |
| RHF against UHF, all models | < 1e-9 |
| Two LiH at 900 Å against twice one LiH (CC2, CC3, CCSDT-2, CCSDT-4, CCSDT) | < 1e-9 |
| CCSDT against PySCF, exact and fitted, H₂O (RHF) and triplet NH (UHF) | < 1e-8 |
| GPU against CPU: RHF, all models, exact and fitted, T3 on device and host; UHF CC2 and CC3 | < 1e-9 |

H₆ has three occupied and three virtual orbitals and no symmetry. This
matters: water in STO-3G has two virtual orbitals and did not detect an
error in the redundant part of closed-shell $T_3$ during development.

**Perturbation order.** With $F+\lambda V$, the difference from CCSDT was
measured at $\lambda$ = 0.2 and 0.1 (H₆). The exponent is 3.06 for CC2
(expected 3) and 5.18 to 5.19 for CC3 and CCSDT-1a, -1b, -2, -3
(expected 5: all are correct through fourth order). The tests confirm 6 for
CCSDT-4 (6.29 measured) and 4 for CISDT, within 0.35.

**ORCA 7.0.0** (AUTOCI, exact integrals, cc-pVDZ, frozen core) for H₂O (RHF
and UHF), NH₂ and triplet CH₂. The energies of
[the benchmark](../benchmarks/cc_triples.py) agree as follows.

| Model | Largest difference (Eh) |
|---|---|
| SCF | 1.0e-10 |
| CC2 | 9.8e-11 |
| CC3 | 1.0e-9 |
| CCSDT-1a | 1.0e-9 |
| CCSDT-2, CCSDT-3 | 1.0e-9 |
| CCSDT-4 (UHF) | 1.8e-10 |
| CISDT | 8.3e-10 |
| CCSDT | 8.6e-10 |

ORCA's `CCSDT-1` is CCSDT-1a. CCSDT-1b differs from it by up to
1.4e-6 Eh in these molecules. ORCA offers CCSDT-1 to -4 for UHF
references only and does not list CCSDT-1b outside its MRCC interface. No
ORCA reference was used for the excitation energies.

**Timing** of the iterations with `auxbasis='auto'` and frozen core
(`python -m benchmarks.cc_triples --time [--gpu]`), one A100 against 8 CPU
threads on a shared, loaded node, so the CPU times are only indicative. The
energies of both runs agree within 1e-9 Eh.

| Calculation | Active occupied, virtual | Cycles | GPU | CPU |
|---|---|---|---|---|
| H₂O CC3/cc-pVQZ | 4, 110 | 12 | 8.1 s | 66 s |
| H₂O CCSDT/cc-pVQZ | 4, 110 | 15 | 27.8 s | 263 s |
| C₆H₆ CC2/cc-pVTZ | 15, 243 | 9 | 0.2 s | 7.6 s |
| C₆H₆ CC3/cc-pVDZ | 15, 93 | 14 | 163 s | 1581 s |

On the CPU, exact-integral CCSDT took 25 s against 51 s in PySCF for
H₂O/cc-pVTZ, and 2.0 s against 4.1 s for N₂/cc-pVDZ (8 threads, similar but
not identical convergence paths).

## Limits

- Canonical, converged RHF or UHF orbitals with real coefficients. ROHF, DFT
  orbitals, solvent models and periodic systems raise a `ValueError`.
- Energies only: no gradients, densities, triplet or open-shell excitation
  energies, transition moments, or CC3 excitations.
- Exact integrals need the full AO integral matrix in host memory. Use a
  fitting basis for larger molecules.
- One GPU. The fitting error of `auxbasis='auto'` was not surveyed.
- CC2 roots that cross while $\omega$ is iterated can be missed. Collapse of
  two roots onto one state raises an error.

## Sources

- CC2: Christiansen, Koch, Jørgensen, Chem. Phys. Lett. 243, 409 (1995),
  [doi:10.1016/0009-2614(95)00841-Q](https://doi.org/10.1016/0009-2614(95)00841-Q).
- RI-CC2: Hättig, Weigend, J. Chem. Phys. 113, 5154 (2000),
  [doi:10.1063/1.1290013](https://doi.org/10.1063/1.1290013).
- CC3: Koch, Christiansen, Jørgensen, Sanchez de Merás, Helgaker,
  J. Chem. Phys. 106, 1808 (1997),
  [doi:10.1063/1.473322](https://doi.org/10.1063/1.473322).
- CCSDT-1: Lee, Kucharski, Bartlett, J. Chem. Phys. 81, 5906 (1984),
  [doi:10.1063/1.447591](https://doi.org/10.1063/1.447591); Urban, Noga,
  Cole, Bartlett, J. Chem. Phys. 83, 4041 (1985),
  [doi:10.1063/1.449067](https://doi.org/10.1063/1.449067).
- CCSDT-2, -3: Noga, Bartlett, Urban, Chem. Phys. Lett. 134, 126 (1987),
  [doi:10.1016/0009-2614(87)87107-5](https://doi.org/10.1016/0009-2614(87)87107-5).
- CCSDT: Noga, Bartlett, J. Chem. Phys. 86, 7041 (1987),
  [doi:10.1063/1.452353](https://doi.org/10.1063/1.452353).

The article on CCSDT-2 and -3 was consulted. It does not define CCSDT-4. The definition used
here, with the full $\langle\mu_3|[H,T_3]|0\rangle$, is stated in J. Schnabel, L. Cheng, A. Köhn,
J. Chem. Phys. (2021), [doi:10.1063/5.0062098](https://doi.org/10.1063/5.0062098) and
[arXiv:2107.00103](https://arxiv.org/abs/2107.00103), section III, and the ORCA energies
confirm it. [Koch et al. (1997), Eqs. 87–89 and following paragraph](https://trygvehelgaker.no/Publications/JChemPhys_106_01808_1997.pdf#page=8)
give CC3 and both CCSDT-1 changes. The [projection checks](M5_PROJECTED_TRIPLES.md)
also compare all three models against full-space commutators.
The remaining historical references identify the methods and were
not used to establish the CCSDT-4 prescription.
