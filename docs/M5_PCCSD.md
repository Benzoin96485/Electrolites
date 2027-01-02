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
| `ooccd`, `ooccd(t)`, `ooccd(at)` | stationary CCD Lagrangian | none | CCD |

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

The 2010 article gives these products and weights on pp. 184109-3–4, Eqs. (5) and (8).
The 2012 article (pp. 064101-3–4, Eqs. (7)–(10)) adds a third parameter for the products of $T_1$ and $T_2$ in the singles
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

**BCCD(T)** adds the connected triples of Handy et al. (1989), p. 190, Eq. (55).
Here the denominator is occupied minus virtual, absorbing the minus sign in their convention.

$$E_\mathrm{T}=\tfrac1{36}\sum\frac{|W_{ijk}^{abc}|^2}{\epsilon_i+\epsilon_j+\epsilon_k-\epsilon_a-\epsilon_b-\epsilon_c},\qquad
W=\mathcal A\Big[\sum_e t_{jk}^{ae}\langle bc\Vert ei\rangle-\sum_m t_{im}^{bc}\langle ma\Vert jk\rangle\Big].$$

Here $\mathcal A=(1-\pi_{ij}-\pi_{ik})(1-\pi_{ab}-\pi_{ac})$ with $\pi$
denoting a swap. The factors complete antisymmetrization because each term
already changes sign under $j\leftrightarrow k$ and $b\leftrightarrow c$.
This is the fourth-order formula with BCCD doubles. The occupied and the virtual orbitals are first
rotated among themselves so that $f_{ij}$ and $f_{ab}$ are diagonal, which leaves BCCD unchanged and defines
$\epsilon$. There is no term with $T_1$, which is zero, or with $f_{ia}$, which is not. The energy comes from the (T) kernels used for
CCSD(T). The device triples kernel takes the Cholesky or fitted factors directly.
The exact AO integral build, pivoted Cholesky decomposition and initial factor
transformation are on the host. Amplitude iterations, semicanonicalization and
triples contractions operate on the GPU for GPU4PySCF references.

**Orbital-optimized CCD** makes

$$L=E_\mathrm{ref}+\langle0|(1+\Lambda_2)e^{-T_2}(H-E_\mathrm{ref})e^{T_2}|0\rangle$$

stationary with respect to $T_2$, $\Lambda_2$ and $\kappa$. In the notation of
[Sherrill et al.](https://vergil.chemistry.gatech.edu/static/pdfs/sherrill_1998_oo-ccd.pdf)
(1998), pp. 4173–4175, Eqs. (4)–(6), (18), (23)–(29) and (35), the multiplier is
the solution $z$ of $A_a^\dagger z=-E_a$, where $A$ is the CCD residual and
$a$ is the doubles vector. Consequently $dE/d\kappa=\partial E/\partial\kappa+
z^\dagger\partial A/\partial\kappa$ at the solution. Here we evaluate this
derivative in the current local rotation frame, using the densities from
[cc_family_grad](M6_CC_FAMILY_GRAD.md). The fixed-point iteration updates the
total occupied–virtual rotation, doubles and multipliers together. It tests
stationarity without asserting a minimum. The module provides energies only.
The perturbative triples `ooccd(t)` and `ooccd(at)` are described [here](M5_COUPLED_PAIR.md).

Frozen core orbitals are not rotated. $E_\mathrm{ref}$ and the Fock matrix use the Coulomb and
exchange matrices of the SCF object, `auxbasis` concerns the correlation integrals.

## Implementation

The doubles residual is the one of `cc_family`, with integrals dressed by $T_1$
(or in rotated orbitals) formed from three-index factors. Exact integrals enter through a
Cholesky decomposition (`cd_tol` = 1e-11), as in [cc_triples](M5_CC_TRIPLES.md). $K$, $T_2$ and
$\Lambda_2$ are iterated together. Cost per iteration $O(o^2v^4)$, plus $O(N_\mathrm{aux}v^4)$ to form the
$v^4$ integrals in batches. Memory: factors of size $N_\mathrm{aux}N^2$ per spin (twice that during dressing) and
the $o^2v^2$ arrays of `cc_family`.

(T) adds one step of order $o^3v^4$. The following development measurements
predate this audit. The fitted (T) step took 4 s. The water dimer used cc-pVTZ,
RHF, frozen core (8 occupied, 14 to 15 iterations, 8 threads of a shared node,
one run each).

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
  $10^{-10}$ (LiH, BeH, frozen-core triplet CH₂ and three equivalent water inputs).
  For LiH and BeH they more than halve the error against FCI.
- RHF and UHF agree to $10^{-9}$. Two LiH at 300 Å are additive to $2\times10^{-8}$.
- BCCD equals PySCF's sequence of CCSD calculations to $10^{-8}$ (H₂O, triplet CH₂).
- The CCD energy of PySCF in the optimized orbitals equals OOCCD to $10^{-8}$. Its derivative
  along a random rotation, from two step sizes, is below $10^{-7}$ and
  above $10^{-5}$ in Brueckner orbitals.
- Away from stationarity, for independent random $T_2$ and $\Lambda_2$, the orbital
  derivative agrees to $10^{-9}$ with the explicit determinant contraction
  $\langle0|(1+\Lambda_2)e^{-T_2}[H,K]e^{T_2}|0\rangle$ for LiH and triplet CH₂.
- Fitted energies approach the exact ones with the auxiliary basis.
- GPU and host agree to $10^{-8}$ for pCCSD/1b, BCCD(T) and OOCCD, exact and fitted, RHF and UHF.

The `--gpu` comparison below starts independent PySCF 2.13.0 and GPU4PySCF
1.8.1 references. On an NVIDIA A100-SXM4-80GB, all nine energies agreed
within $8.9\times10^{-11}$ Eh. The four BCCD(T) corrections agreed within
$3.1\times10^{-15}$ Eh. SCF thresholds (energy, orbital gradient) were
$(10^{-13},10^{-9})$ on the host and $(10^{-12},10^{-7})$ on the GPU.
An initial tighter GPU run on stretched LiH with the PySCF default basis
did not converge. The comparison uses the matched basis described below.
All correlation calculations required $|\Delta E|<10^{-11}$ Eh and
$\|\Delta t\|<10^{-9}$.

| System, cc-pVDZ | Method | Cycles | Host seconds | A100 seconds |
|---|---|---:|---:|---:|
| H₂ 3.00 Å | pCCSD/1b | 14 | 0.037 | 0.31 |
| H₂O, original | BCCD(T) | 14 | 0.113 | 11.98 |
| H₂O, H lines exchanged | BCCD(T) | 14 | 0.121 | 3.67 |
| H₂O, 90° rotation | BCCD(T) | 14 | 0.119 | 3.51 |
| NH₂, UHF | BCCD(T) | 18 | 0.396 | 4.56 |

These are individual wall times for correlation, excluding SCF, with one
host thread. They include initialization and device synchronization. The
first call can incur compilation overhead. The host was faster on these
small examples.

### ORCA 7.0.0

The [benchmark](../benchmarks/pccsd.py) covers H₂O (RHF, UHF), NH₂ and CN (UHF, $\langle S^2\rangle=1.15$ for CN)
in cc-pVDZ, with and without a frozen core. Largest differences in total energy:

| Method | H₂O | NH₂ | CN |
|---|---:|---:|---:|
| pCCSD/1a, /2a | 2.7e-9 | 2.0e-9 | 9.1e-9 |
| pCCSD/1b, /2b as published | 3.6e-9 | 3.9e-9 | 1.05e-2 |
| pCCSD/1b, /2b with the cubic term scaled | 3.8e-9 | 5.6e-10 | 2.4e-8 |
| BCCD | 2.9e-10 | 6.3e-10 | 6.5e-10 |
| OOCCD | 3.0e-10 | 3.8e-10 | 4.2e-10 |

#### Third parameter and the cubic singles term

The 2012 article puts $\gamma$ on $E+F$ alone. For RHF H₂ (3 Å, cc-pVDZ)
the exact energy is −0.999550618597 Eh from FCI. The published pCCSD energy
is independent of $\gamma$ to better than $10^{-10}$ Eh, as Eq. (9) requires.
ORCA 7.0.0 gives a shift of $+2.864\times10^{-5}$ Eh at $\gamma=-1$.
To test one explanation, the benchmark function `scaled_cubic_term` adds

$$-(\gamma-1)\sum_{klcd}v^{kl}_{cd}t_i^ct_k^at_l^d$$

to the singles residual and solves all amplitudes again. The cubic term at
unit weight equals the singles projection of $[[[H,T_1],T_1],T_1]/6$.
The determinant test verifies this independently of the dressed-Fock
implementation. The diagnostic is separate from the library method.

With $(\alpha,\beta)=(-1,1)$ the following are ORCA total energies in Eh.
The intermediate values and $\gamma>1$ test the same expression away from
the published presets. LiH at 2.70 Å includes all four electrons.

| $\gamma$ | ORCA H₂ | ORCA LiH | Published LiH |
|---:|---:|---:|---:|
| −1.0 | −0.999521982421 | −7.968565439966 | −7.968576184977 |
| −0.5 | −0.999529104523 | −7.968567763845 | −7.968575848778 |
| 0.0 | −0.999536251122 | −7.968570105139 | −7.968575512833 |
| 0.5 | −0.999543422387 | −7.968572464109 | −7.968575177140 |
| 1.0 | −0.999550618491 | −7.968574841027 | −7.968574841695 |
| 1.5 | −0.999557839605 | −7.968577236166 | −7.968574506498 |

The largest absolute differences between this diagnostic and ORCA are
$1.08\times10^{-10}$ Eh for H₂ and $6.79\times10^{-10}$ Eh for LiH.
The evidence is consistent with scaling the extra cubic term. It does not
identify a unique internal implementation. The difference increases with
large singles amplitudes, reaching about 0.01 Eh for CN with
$\max|t_1|\simeq0.38$. Both models coincide at $\gamma=1$.

**Basis check.** ORCA 7.0.0 `PrintBasis` gives 0.1144 for the Li d exponent in
cc-pVDZ. PySCF 2.13.0 `gto.basis.load('cc-pvdz', 'Li')` gives 0.1239. At
2.70 Å the two defaults already give RHF energies of −7.931027745773
and −7.930984429528 Eh. The benchmark verifies the ORCA exponent in the
output and selects 0.1144 in PySCF for all LiH comparisons. The change is
local to those comparisons. Neither basis library is modified.

#### BCCD(T) and invariance to atom order and orientation

For cc-pVDZ, the following are triples corrections in Eh. The CCSD(T)
control uses PySCF. The ORCA column uses RHF triples Algorithm 1.

| | BCCD(T) here | CCSD(T) | ORCA BCCD(T) |
|---|---:|---:|---:|
| H₂O, frozen core | −0.003149 | −0.003078 | −0.031377 |
| HF (0.92 Å), all electrons | −0.002027 | −0.001943 | −0.015050 |
| Ne, all electrons | −0.001112 | −0.001056 | −0.009462 |
| N₂ (1.1 Å), frozen core | −0.012385 | −0.011933 | −0.038630 |

Atom order and the Cartesian frame cannot change Eq. (55). In the absence
of external fields they preserve all distances and the occupied and virtual
subspaces up to a common rotation, permutation and phase convention. The
fully contracted energy is invariant, including rotations within any
degenerate semicanonical subspace. We therefore repeated the same H₂O
calculation with just these changes. The ORCA RHF energy is constant within
$3\times10^{-13}$ Eh. The printed BCCD energy is −76.237278711 Eh throughout.

| Water input change | ORCA BCCD(T) correction | ORCA CCSD(T) correction |
|---|---:|---:|
| Original and exact repeat | −0.031376706 | −0.003078119 |
| Exchange the two H lines | −0.023638322 | −0.003078119 |
| Put the O line second | −0.047481207 | −0.003078119 |
| Invert all coordinates | −0.033633324 | −0.003078119 |
| $(x,y,z)\to(y,z,x)$ | −0.014610372 | −0.003078119 |
| $(x,y,z)\to(-y,x,z)$ | −0.016302915 | −0.003078119 |

The ORCA BCCD(T) correction spans 0.032870835 Eh. Here it is
−0.003148797994 Eh with a spread below $10^{-14}$ Eh. An independent
spin-orbital sum over $i<j<k$ checks the original, H swap and 90° rotation
to $10^{-10}$ Eh without either production triples kernel.
For all-electron HF (0.92 Å), the original input, reversed H/F order and
rotation from $z$ to $x$ give ORCA corrections −0.015049737, −0.012192549
and −0.006225535 Eh, respectively. For LiH (1.55 Å), reorienting from $z$ to $x$ changes
−0.000013617 to −0.000027736 Eh. The corresponding values here are
−0.002026871700 and −0.000009923210 Eh, invariant under these changes.
Both programs give zero at the printed precision for H₂ and for two
H₂ molecules at 100 Å separation. These controls show no evidence of
a finite spurious correction in the separated two-electron fragments.

For the forced UHF water and UHF NH₂ inputs, ORCA converges BCCD, enters
`UHF TRIPLES CORRECTION (Algorithm 1)`, then reports `BLAS-ERROR` and
`INCOMPATIBLE MATRICES OR VECTORS FOUND`. The CCSD(T) controls finish normally.
Across the 18 BCCD(T) inputs including these two, the BCCD energies agree
within $1.1\times10^{-9}$ Eh. The 18 ordinary CCSD(T) controls agree on
the corrections within $2.1\times10^{-9}$ Eh. This isolates the observed
behavior to the tested ORCA 7.0.0 Brueckner triples path. It does not
establish which contraction causes the problem or how other versions behave.

#### Reproducing the audit

The [53-case driver](../benchmarks/pccsd_audit.py) and
[ORCA 7.0.0 archive](../benchmarks/data/pccsd_orca7_audit.json) separate the
SCF, pre-triples, unscaled triples and final energies. The two UHF diagnostic
records retain the converged SCF and base energies. Across all 53 cases, the
SCF energies match to $1.6\times10^{-9}$ Eh. Use one thread for small cases.

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m benchmarks.pccsd
python -m benchmarks.pccsd_audit
python -m benchmarks.pccsd_audit --gpu
python -m pytest -q tests/test_pccsd.py tests/test_cc_family.py tests/test_cc_family_grad.py
```

To repeat ORCA in fresh scratch directories, set `ORCA_PATH` to the
directory containing the executable. The extractor checks the input,
version, convergence, selected parameters, Li exponent, energies and
the two known UHF failure signatures.

```bash
run_dir=$(mktemp -d "$SCRATCH/e02.XXXXXXXX")
python -m benchmarks.pccsd_audit --inputs "$run_dir"
for job in "$run_dir"/*; do
    (cd "$job" && "$ORCA_PATH/orca" calc.inp > calc.out 2>&1) || echo "Inspect $job/calc.out"
done
python -m benchmarks.pccsd_audit --extract "$run_dir" > "$run_dir/results.json"
python -m benchmarks.pccsd_audit --data "$run_dir/results.json"
```

## Limits

- Energies only. No pCCSD gradients or densities.
- No (T) for pCCSD.
- Canonical RHF or UHF orbitals of a converged SCF in vacuum. ROHF, Kohn-Sham, GHF, solvent and periodic
  references are refused.
- The rotated orbitals start from Hartree-Fock. Other stationary points are not searched for.
- $\gamma=-1$ lowers the energy of CN by 0.010 Eh relative to $\gamma=1$. The authors advise to watch the $T_1$ diagnostic. Inspect `r.t1`.
- The accuracy of the parameter sets was not benchmarked here.

## Sources

- L. M. J. Huntington, M. Nooijen, J. Chem. Phys. 133, 184109 (2010), [doi:10.1063/1.3494113](https://doi.org/10.1063/1.3494113) (pCCSD, consulted)
- L. M. J. Huntington, A. Hansen, F. Neese, M. Nooijen, J. Chem. Phys. 136, 064101 (2012), [doi:10.1063/1.3682325](https://doi.org/10.1063/1.3682325) ($\gamma$ and the four sets, consulted)
- N. C. Handy, J. A. Pople, M. Head-Gordon, K. Raghavachari, G. W. Trucks, Chem. Phys. Lett. 164, 185 (1989), [doi:10.1016/0009-2614(89)85013-4](https://doi.org/10.1016/0009-2614(89)85013-4) (Brueckner doubles and BD(T), consulted)
- C. D. Sherrill, A. I. Krylov, E. F. C. Byrd, M. Head-Gordon, J. Chem. Phys. 109, 4171 (1998), [doi:10.1063/1.477023](https://doi.org/10.1063/1.477023) ([full text](https://vergil.chemistry.gatech.edu/static/pdfs/sherrill_1998_oo-ccd.pdf), optimized orbitals, consulted)
- U. Bozkaya, H. F. Schaefer III, J. Chem. Phys. 136, 204114 (2012), [doi:10.1063/1.4720382](https://doi.org/10.1063/1.4720382) (triples for optimized orbitals, not consulted)
