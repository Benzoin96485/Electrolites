# MP3, MP4, QCISD, CISD and coupled-pair energies

Items D08 and E02 of the [development plan](Electrolites_Next_Development_Plan.md).
[cc_family](../electrolites/cc_family.py) computes correlation energies of an
RHF or UHF determinant with one spin-blocked residual and a few switches.

| `method` | Singles | Products of amplitudes | Shift $\Delta$ |
|---|---|---|---|
| `mp2`, `mp3`, `mp4(sdq)`, `mp4` | in $E_4$ | in $E_4$ | |
| `ccd` | no | yes | 0 |
| `qcisd`, `qcisd(t)` | yes | yes | 0 |
| `cid`, `cisd` | no, yes | no | $E_c$ |
| `cepa(0)` (LCCSD) | yes | no | 0 |
| `cepa(1)` | yes | no | pair energies, see below |
| `acpf` | yes | no | $2E_c/n$ |
| `aqcc` | yes | no | $g_AE_c$, $g_A=1-(n-3)(n-2)/(n(n-1))$ |
| `acpf/2` | yes | no | singles $g_AE_c$, doubles $2E_c/n$ |
| `nacpf` | yes | no | singles $4E_c/n$, doubles $2E_c/n$ |
| `ncepa/1`, `ncepa/2`, `ncepa/3` | yes | no | pair energies, see below |
| `cpf/1` to `/3`, `ncpf/1` to `/3` | yes | no | [coupled-pair functionals](M5_COUPLED_PAIR.md) |

Here $n$ is the number of correlated electrons.

## Usage

```python
from pyscf import gto, scf
from electrolites import cc_family

mol = gto.M(atom='N 0 0 0; H 0 .8 .63; H 0 -.8 .63', basis='cc-pvdz', spin=1)
mf = scf.UHF(mol).run(conv_tol=1e-12, conv_tol_grad=1e-8)

r = cc_family.kernel(mf, 'QCISD(T)', frozen=1)
print(r.e_tot, r.e_corr, r.parts, r.converged)      # parts: sd, t
r = cc_family.kernel(mf, 'MP4', frozen=1)            # parts: e2, e3, e4_s, e4_d, e4_q, e4_t
r = cc_family.kernel(mf, 'ACPF', frozen=1, auxbasis='cc-pvdz-ri')
r = cc_family.kernel(mf, 'CEPA(1)', frozen=1, localize=True)
```

`frozen` counts the lowest orbitals of each spin. Without `auxbasis` the
integrals are exact. With it, all correlation integrals are fitted and the
Fock matrix stays that of the SCF. A GPU4PySCF reference (`mf.to_gpu()`) runs
the iterations on the GPU. Check `r.converged`: iterative methods return the
last energy if they fail, and `qcisd(t)` then omits the triples.

## Equations

With canonical spin orbitals and $D_{ij}^{ab}=\epsilon_i+\epsilon_j-\epsilon_a-\epsilon_b$,

$$D_i^a t_i^a = L_i^a(t)+Q_i^a(t)-\Delta_i t_i^a,\qquad
D_{ij}^{ab}t_{ij}^{ab} = \langle ij\Vert ab\rangle+L_{ij}^{ab}(t)+Q_{ij}^{ab}(t)-\Delta_{ij}t_{ij}^{ab},$$

and $E_c=\frac14\sum\langle ij\Vert ab\rangle t_{ij}^{ab}$. $L$ holds all connected
terms linear in $t_1$ and $t_2$, $Q$ the connected parts of
$\langle D|H\,\frac12T_2^2|0\rangle$ and $\langle S|H\,T_1T_2|0\rangle$.

**QCISD(T).** The (T) energy of canonical HF orbitals is $E_4[t_2]+E_{ST}[t_1,t_2]$
and is linear in $t_1$. CCSD(T) uses it as is, QCISD(T) counts $E_{ST}$ twice, and
$E_{4,T}$ of MP4 is $E_4$ of the first-order doubles. All three use the existing
(T) kernels.

**MP4.** The parts are linked. `e4_q` includes the renormalization term
$-E_2\langle\Psi_1|\Psi_1\rangle$, and `mp4(sdq)` is the sum without `e4_t`.

**CEPA(1).** With the spin-orbital pair energies
$\varepsilon_{ij}=\frac12\sum_{ab}\langle ij\Vert ab\rangle t_{ij}^{ab}$ and
$e_i=\sum_k\varepsilon_{ik}$, the shifts are $\Delta_i=e_i$ and
$\Delta_{ij}=\frac12(e_i+e_j)$. For closed shells this is the topological matrix of
Ahlrichs et al., and RHF and UHF agree. CEPA(1), NCEPA, CPF and NCPF are the only methods here that
depend on the choice of occupied orbitals. `localize=True` takes Foster-Boys active
occupied orbitals of each spin, as ORCA does. Freeze the core in that case, otherwise
core and valence orbitals are localized together. CEPA(2) and CEPA(3) are left out:
their closed-shell shifts depend on how the spin adaptation is done.

**NCEPA.** These variants of Wennmohs and Neese double the singles shift. NCEPA/1 has $\Delta_i=2e_i$ and
$\Delta_{ij}=\frac12(e_i+e_j)$ in spin orbitals. For UHF references of NCEPA/2 and NCEPA/3 see [this page](M5_COUPLED_PAIR.md). For closed shells, with the energies
$\varepsilon_{ij}$ of the spatial pairs, $E_c=\sum_{i\le j}\varepsilon_{ij}$,

| | $\Delta_i$ | $\Delta_{ij}$ |
|---|---|---|
| NCEPA/1 | $\varepsilon_{ii}+\sum_k\varepsilon_{ik}$ | $\bar\Delta_{ij}=\frac14(\varepsilon_{ii}+\varepsilon_{jj})+\frac14\sum_k(\varepsilon_{ik}+\varepsilon_{jk})$ |
| NCEPA/2 | $2\varepsilon_{ii}$ | $\varepsilon_{ij}$ |
| NCEPA/3 | $2\sum_k\varepsilon_{ik}$ | $2\bar\Delta_{ij}-\varepsilon_{ij}$ |

$\bar\Delta$ is the sum over pairs with the topological matrix in Eq. (3.135) of the
[ORCA 7.0 manual, §3.12](https://www.faccts.de/docs/orca/7.0/manual/contents/modelchemistries/mdci.html).
Variant 1 is the mean of 2 and 3. The spin-orbital form of variant 1 extends this
choice to UHF. Its open-shell check against the MDCI energies is given below.
The [spin-orbital shifts of variants 2 and 3](M5_COUPLED_PAIR.md) differ from the table
for a closed-shell UHF too.

**Counting diagonal pairs.** For a spatial pair $(kk)$, both indices contribute to
the Kronecker deltas of the topological matrix. Applying Table 3.47 directly to a
single copy of each spatial pair in the sums of the *doubles* shifts would lose
$(\varepsilon_{ii}+\varepsilon_{jj})/4$ for NCEPA/1 and twice that for NCEPA/3.
An independent [single-pair check](../benchmarks/pccsd_audit.py) distinguishes
these readings. For RHF H₂ at 1.50 Å in cc-pVDZ, $E_c=\varepsilon_{11}$ and
the shifts for all three variants are $(2 E_c,E_c)$. In the complete
$|i\alpha,j\beta\rangle$ space, solve
$(H-E_\mathrm{HF})c=E_c\,\mathrm{diag}(1,2 I_S,d I_D)c$, ordered by excitation
rank, retaining finite roots for $d=0$.

| RHF NCEPA | $d$ with just one diagonal contribution | Energy with this $d$ (Eh) | Energy with $d=1$ (Eh) | ORCA 7.0.0 (Eh) |
|---|---:|---:|---:|---:|
| /1 | 0.5 | −1.064236906880 | −1.061378464675 | −1.061378463470 |
| /2 | 1 | −1.061378464675 | −1.061378464675 | −1.061378463470 |
| /3 | 0 | −1.067819844264 | −1.061378464675 | −1.061378463470 |

Thus the executable supports the topological counting used here. The ambiguity
concerns the translation of the manual's sums into unordered spatial pairs.
The same [input generator and archive](M5_PCCSD.md#reproducing-the-audit)
include NACPF (−1.061378463779 Eh) and ACPF/2 (−1.061534948688 Eh). In this
two-electron case ACPF/2 recovers the FCI energy −1.061534949632 Eh.

**ACPF, ACPF/2, NACPF and AQCC** make $E=\langle\Psi|H-E_0|\Psi\rangle/(1+g_S\langle S|S\rangle+g_D\langle D|D\rangle)$
stationary, with $g_S$ and $g_D$ the factors of $E_c$ in the table.
For ACPF/2 the single-reference reduction of Gdanitz §2.6, Eq. (39), gives
$g_S=4[1-1/(2(n-1))]/n=g_A$ and $g_D=2/n$. The NACPF choice and the
functional appear in the manual after Eq. (3.131) and in Eq. (3.132).

## Cost

Each iteration scales as $o^2v^4+o^3v^3$, triples as $o^3v^4$. Exact integrals take
$N^4/4$ numbers for RHF and three times that for UHF ($N$ active orbitals), fitted ones
$N_\mathrm{aux}N^2$ per spin. About 20 (RHF) or 60 (UHF) arrays of size $o^2v^2$ are
held, mostly by DIIS. `cc_family.memory` gives the estimate, and a host run above
`max_memory` stops before it starts. RHF computes only the $\alpha\beta$ doubles, but does
not use the full spin adaptation of a dedicated closed-shell code.

QCISD of the water dimer in cc-pVTZ ($o=8$, $N=114$, 15 to 16 iterations, 8 cores of a shared node):

| Reference, integrals | Time | Peak memory | Estimate |
|---|---:|---:|---:|
| RHF, exact | 21 s | 2.3 GB | 2.9 GB |
| RHF, `cc-pvtz-ri` | 12 s | 2.0 GB | 2.6 GB |
| UHF, exact | 54 s | 3.3 GB | 3.9 GB |
| UHF, `cc-pvtz-ri` | 43 s | 2.4 GB | 2.9 GB |

QCISD(T) adds 3 to 4 s for RHF and 16 to 20 s for UHF. One NVIDIA A100 took 0.6 s for the
fitted RHF QCISD and 0.8 s with triples.

## Validation

[Tests](../tests/test_cc_family.py), energies in hartree:

- $L$, $Q$ and every shift with random amplitudes equal the projections
  $\langle S,D|H|\Psi\rangle$ of an FCI-vector code to $10^{-9}$ (BeH and triplet CH₂ with
  UHF, LiH with RHF, with and without a frozen core). The two codes share only the orbitals.
- MP2, MP3, MP4(SDQ) and MP4 equal the determinant Rayleigh-Schrödinger series, without
  triples for SDQ, to $10^{-9}$ for the same systems.
- RHF QCISD, (T), CCD and CISD and UHF CISD equal PySCF to $10^{-8}$ or better.
- RHF and UHF agree to $10^{-9}$ for a closed shell, and all methods but CEPA(1), NCEPA, CPF and NCPF are
  invariant to the localization.
- Two electrons: CISD, QCISD, QCISD(T), CEPA(1), ACPF, ACPF/2 and AQCC equal FCI, for the singlet
  and, for CISD, QCISD(T) and CEPA(1), the triplet. CEPA(0) does not. NACPF and NCEPA are not
  exact either once singles contribute, because their singles shift is twice $E_c$.
- Two H₂ at 200 Å are additive to $2\times10^{-8}$ for MP4, CCD, QCISD(T), CEPA(0),
  ACPF and localized CEPA(1) and NCEPA. CISD and AQCC are not, as expected. ACPF is additive only for
  identical fragments, not in general.
- Fitted MP2 equals PySCF's DF-MP2, and fitted QCISD(T) approaches the exact result with
  the auxiliary basis. GPU and host agree to $10^{-8}$.

### ORCA 7.0.0

The [benchmark](../benchmarks/cc_family.py) covers H₂O (RHF), NH₂ and CN (UHF) in cc-pVDZ,
with and without a frozen core. The MDCI module gives CISD, QCISD, QCISD(T), CEPA/1, ACPF,
AQCC, ACPF/2, NACPF and NCEPA, AUTOCI gives MP3, MP4, CCD, QCISD, CISD and CEPA(0). All converged
energies from integral-direct SCF runs agree within $1.3\times10^{-7}$. The largest differences, up to
$1.2\times10^{-7}$ for CEPA(0) and $4\times10^{-8}$ otherwise, are those of CN, which has a
spin-contaminated reference ($\langle S^2\rangle=1.15$).
H₂O and NH₂ agree within $2\times10^{-8}$. For H₂O the RHF code of AUTOCI is $2\times10^{-8}$
away from its own UHF code in MP3, MP4 and CCD, and the latter agrees with this module to
$2\times10^{-9}$.
Of the 22 ACPF/2, NACPF and NCEPA runs, the 21 converged MDCI results agree
within $1.7\times10^{-8}$ Eh. The largest difference is ACPF/2 for all-electron CN.

Three observations on ORCA:

- **UHF AUTOCI with stored integrals.** Adding `Conv` changes the UHF energies: MP3 by
  −0.058 Eh for closed-shell H₂O, where RHF and UHF must agree, and by −0.036 Eh for NH₂.
  CISD falls 0.003 Eh (NH₂) below the MDCI result, and therefore below the variational minimum. Without
  `Conv` everything agrees. `TrafoType RITrafo` gave energies close to the wrong ones for NH₂. Use
  direct SCF for these references.
- **CEPA/1 and NCEPA with a correlated core.** ORCA localizes core and valence orbitals separately for
  H₂O and for the α spin of NH₂, but together for the β spin of NH₂. Repeating this choice
  reproduces its energies to $10^{-8}$. Localizing all orbitals together changes them by
  $3\times10^{-7}$.
- CEPA/1 and NCEPA/1 of CN with a correlated core do not converge in ORCA (default settings, 100
  iterations). They converge here, without an ORCA value to compare.

## Limits

- Relaxed densities, dipoles and gradients are in [cc_family_grad](M6_CC_FAMILY_GRAD.md).
- RHF and UHF in vacuum. The implementation rejects ROHF, Kohn-Sham, GHF, solvent
  and periodic references, fractional occupations and noncanonical orbitals.
- The host triples hold the $ov^3$ integrals in memory, and with exact integrals the GPU
  runs them on the host.
- A large $t_1$ makes QCISD(T) unreliable. For the symmetric water dimer cation in cc-pVDZ
  ($\max|t_1|=0.62$) the triples contribution is +0.006 Eh, against −0.006 Eh in CCSD(T).
  Inspect `r.t1`.
- CEPA(0) has no protection against small denominators. Its CN energy lies 0.1 Eh below
  the other methods, and its amplitudes converge slowly.
- ACPF/2, NACPF, NCEPA, CPF and NCPF have energies only. CPF/2 and /3 of a UHF are refused.
- CISDT is implemented by [the triples drivers](M5_PROJECTED_TRIPLES.md).
- [MP5](M5_MP5.md) has its own energy and gradient driver. Parametrized CCSD,
  Brueckner CCD, BCCD(T) and orbital-optimized CCD are in [pccsd](M5_PCCSD.md).

## Sources

- C. Møller, M. S. Plesset, Phys. Rev. 46, 618 (1934), [doi:10.1103/PhysRev.46.618](https://doi.org/10.1103/PhysRev.46.618)
- R. Krishnan, J. A. Pople, Int. J. Quantum Chem. 14, 91 (1978), [doi:10.1002/qua.560140109](https://doi.org/10.1002/qua.560140109) (MP4)
- J. A. Pople, M. Head-Gordon, K. Raghavachari, J. Chem. Phys. 87, 5968 (1987), [doi:10.1063/1.453520](https://doi.org/10.1063/1.453520) (QCISD, QCISD(T))
- J. F. Stanton, J. Gauss, J. D. Watts, R. J. Bartlett, J. Chem. Phys. 94, 4334 (1991), [doi:10.1063/1.460620](https://doi.org/10.1063/1.460620) (spin-orbital intermediates)
- R. Ahlrichs, P. Scharf, C. Ehrhardt, J. Chem. Phys. 82, 890 (1985), [doi:10.1063/1.448517](https://doi.org/10.1063/1.448517) (topological matrix)
- R. J. Gdanitz, R. Ahlrichs, Chem. Phys. Lett. 143, 413 (1988), [doi:10.1016/0009-2614(88)87388-3](https://doi.org/10.1016/0009-2614(88)87388-3) (ACPF)
- P. G. Szalay, R. J. Bartlett, Chem. Phys. Lett. 214, 481 (1993), [doi:10.1016/0009-2614(93)85670-J](https://doi.org/10.1016/0009-2614(93)85670-J) (AQCC)
- F. Wennmohs, F. Neese, Chem. Phys. 343, 217 (2008), [doi:10.1016/j.chemphys.2007.07.001](https://doi.org/10.1016/j.chemphys.2007.07.001) (coupled-pair shifts)

- R. J. Gdanitz, Int. J. Quantum Chem. 85, 281 (2001), [doi:10.1002/qua.10019](https://doi.org/10.1002/qua.10019) (ACPF-2, consulted)

The new shifts were checked against Gdanitz (2001), p. 287, Eq. (39), and
[ORCA 7.0 §3.12](https://www.faccts.de/docs/orca/7.0/manual/contents/modelchemistries/mdci.html),
Eqs. (3.130)–(3.135) and Table 3.47, with the counting convention above.
The remaining articles are background references.
