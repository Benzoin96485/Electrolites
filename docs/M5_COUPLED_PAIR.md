# Open-shell NCEPA, coupled-pair functionals and OOCCD(T)

Item E02 of the [development plan](Electrolites_Next_Development_Plan.md). Energies only.

| `method` | Module | References |
|---|---|---|
| `ncepa/2`, `ncepa/3` | [cc_family](../electrolites/cc_family.py) | RHF ([previous work](M5_CC_FAMILY.md)), UHF (new) |
| `cpf/1` (alias `cpf`) | cc_family | RHF, UHF |
| `cpf/2`, `cpf/3` | cc_family | RHF |
| `ncpf/1` (alias `ncpf`), `ncpf/2`, `ncpf/3` | cc_family | RHF, UHF |
| `ooccd(t)`, `ooccd(at)` | [pccsd](../electrolites/pccsd.py) | RHF, UHF |

All take exact or fitted integrals, a frozen core, and run on the CPU or the GPU.

## Usage

```python
from pyscf import gto, scf
from electrolites import cc_family, pccsd

mol = gto.M(atom='C 0 0 0; H 0 .99 .33; H 0 -1 .32', basis='cc-pvdz', spin=2)
mf = scf.UHF(mol).run(conv_tol=1e-12, conv_tol_grad=1e-8)

r = cc_family.kernel(mf, 'NCEPA/3', frozen=1, localize=True)
r = cc_family.kernel(mf, 'CPF/1', frozen=1, localize=True)

r = pccsd.kernel(mf, 'OOCCD(T)', frozen=1)
r.e_tot, r.parts                 # parts: sd, t
r.gradient, r.converged          # largest orbital derivative dE/dK_ia
```

`localize=True` uses Foster-Boys occupied orbitals of each spin. It matters for all
coupled-pair methods here: their energies change under rotations of occupied orbitals.

## Pair shifts

With $\Delta_P=\sum_QT_{PQ}\varepsilon_Q$, a coupled-pair variant is a topological matrix $T$.
The [ORCA 7.0 manual, §3.12](https://www.faccts.de/docs/orca/7.0/manual/contents/modelchemistries/mdci.html)
gives for variant 1, Eq. (3.135),

$$T^{(1)}_{ij,kl}=\frac{\delta_{ik}+\delta_{il}}{2n_i}+\frac{\delta_{jk}+\delta_{jl}}{2n_j},$$

with $n=1$ for spin orbitals and $n=2$ for closed shells. A single of orbital $i$ counts as
$P=(ii)$. Variant 2 is $T^{(2)}_{PQ}=\delta_{PQ}$ and variant 1 is the mean of 2 and 3, so
$T^{(3)}=2T^{(1)}-T^{(2)}$. The N variants double the rows of the singles and set the columns
of the singles to zero, Eqs. (3.136)–(3.139).

**UHF NCEPA.** In spin orbitals, with $\varepsilon_{ij}=\frac12\sum_{ab}\langle ij\Vert ab\rangle t_{ij}^{ab}$
and $e_i=\sum_k\varepsilon_{ik}$,

| | $\Delta_i$ | $\Delta_{ij}$ |
|---|---|---|
| NCEPA/1 | $2e_i$ | $\frac12(e_i+e_j)$ |
| NCEPA/2 | 0 | $\varepsilon_{ij}$ |
| NCEPA/3 | $4e_i$ | $e_i+e_j-\varepsilon_{ij}$ |

The doubles are Eq. (3.130) and the text below it. The singles of variants 2 and 3 follow from
the matrices above: no spin orbital holds the pair $(ii)$, so $T^{(2)}$ gives no singles shift.
The manual tabulates only the closed-shell shifts and refers to Hansen et al. (2011) for UHF.
That article was not available. The singles shifts are therefore a derivation from the manual,
confirmed by the ORCA energies below, and not a quotation.

Spatial pairs (RHF) and spin-orbital pairs (UHF) give different variants 2 and 3, also for a
closed shell. For H₂O in cc-pVDZ (frozen core) the UHF form of NCEPA/2 is 0.5 mEh lower. Use
UHF throughout when comparing closed and open shells. Variant 1 agrees between the two.

## Coupled-pair functionals

CPF makes the functional of Eqs. (3.133) and (3.134) stationary,

$$E_c=2\sum_P\frac{\langle P|H|0\rangle}{N_P}+\sum_{PQ}\frac{\langle P|H-E_0|Q\rangle}{\sqrt{N_PN_Q}},\qquad
N_P=1+\sum_QT_{QP}\langle Q|Q\rangle ,$$

where $|P\rangle$ is the part of the singles or doubles with the occupied label $P$, including its
amplitudes. With $\varepsilon_P$ the contribution of $P$ to $E_c$ (the second sum divided by rows),
$\partial E_c/\partial N_P=-\varepsilon_P/N_P$, and the stationarity condition is

$$\langle\Phi_P|H|0\rangle+\sqrt{N_P}\sum_Q\frac{\langle\Phi_P|H-E_0|Q\rangle}{\sqrt{N_Q}}
=\Delta_PC_P,\qquad \Delta_P=N_P\sum_QT_{PQ}\frac{\varepsilon_Q}{N_Q}.$$

These are the CPF and NCPF shifts of Table 3.47. Two points need care:

- **Order of the indices.** For NCPF $T$ is not symmetric. The manual writes $N_P$ with $T_{PQ}$.
  The shifts of its table are the derivative of the functional only if $N_P$ has $T_{QP}$, as
  above. This reading is used: it satisfies both statements of the manual, that the
  functional is stationary and the table of shifts. With $T_{PQ}$ in $N_P$ the H₂O energy
  (NCPF/1, frozen core) changes by −0.06 mEh and that of H₂CO by −0.7 mEh, away from ORCA.
  For CPF $T$ is symmetric and there is no ambiguity.
- **Singles in CPF/1.** The table omits $\varepsilon_i$ from the singles shift of CPF/1, but has it in
  CPF/2 and CPF/3. The functional gives $\varepsilon_i/N_i$ with weight 1, which also is the mean of
  CPF/2 and CPF/3. The functional is used.

CPF/2 and CPF/3 of a UHF are refused. The spin-orbital value of $T^{(2)}$ for a single with itself was
not found in a source, and ORCA 7 has no CPF to compare with. NCPF does not use this element.

`t1` and `t2` of the result are $C$, without the factors $N_P^{-1/2}$.

**Properties.** CPF/1, /2 and /3 (RHF) and CPF/1 (UHF) equal FCI for a singlet pair of electrons:
all $N_P$ are $1+\langle S+D|S+D\rangle$. NCPF and NCEPA do not, because of their singles. All
methods are size consistent with localized orbitals. None is invariant to rotations of
occupied orbitals. All are invariant to rotations of virtual orbitals.

## OOCCD(T)

The orbitals and amplitudes are those of [OOCCD](M5_PCCSD.md). The triples are not part of the
orbital optimization. In orbitals that diagonalize $f_{ij}$ and $f_{ab}$,

$$E_T=\tfrac1{36}\sum\frac{(W[x]+V[x])\,W[t]}{\epsilon_i+\epsilon_j+\epsilon_k-\epsilon_a-\epsilon_b-\epsilon_c},\qquad
V[x]=\mathcal A\,f_{ia}x_{jk}^{bc},$$

$$W[x]=\mathcal A\Big[\sum_ex_{jk}^{ae}\langle bc\Vert ei\rangle-\sum_mx_{im}^{bc}\langle ma\Vert jk\rangle\Big],$$

with $\mathcal A$ as for [BCCD(T)](M5_PCCSD.md). $f_{ia}$ does not vanish for optimized orbitals.

- `ooccd(t)`, the symmetric correction, has $x=t_2$.
- `ooccd(at)`, the asymmetric correction, has $x=\lambda_2$, the multipliers of the CCD Lagrangian.

The asymmetric form is the fourth-order Lagrangian of Pathak et al. (2022), Eqs. (9b), (12) and (13),
at its stationary point. It contains $V$ through $f_{ia}\lambda_{jk}^{bc}$. The symmetric form is the usual (T)
correction for orbitals with $f_{ia}\ne0$ and no $T_1$, as also coded in the
[DFOCC module of Psi4](https://github.com/psi4/psi4/blob/master/psi4/src/psi4/dfocc/ccsd_triples.cc)
(the lines for `V[ijk]`). Both names come from Bozkaya and Schaefer (2012). That article was not
available. Its asymmetric energy for BH, quoted by Pathak et al., is reproduced below. For the
symmetric form no published number was found.

The symmetric correction uses the (T) kernels of CCSD(T). The asymmetric one has its own loop
over occupied triples, $O(o^3v^4)$, and holds the integrals $(be|ic)$, one array of
$ov^3$ numbers for RHF and four for UHF.

## Validation

[Tests](../tests/test_coupled_pair.py), energies in hartree:

- With random amplitudes the functional equals, to $10^{-9}$, the explicit sum over pairs of FCI
  vectors with $T$ coded from the equations above (BeH and frozen-core triplet CH₂ with UHF, LiH with RHF).
  Its numerical derivative equals the amplitude equations to $10^{-8}$, for NCPF too.
- UHF shifts of NCEPA/2 and /3 equal explicit spin-orbital pair sums.
- H₂: CPF equals FCI to $10^{-9}$ for RHF and UHF.
- RHF and UHF agree to $10^{-9}$ for CPF/1 and NCPF/1 of H₂O.
- BeH and H₂ at 200 Å are additive to $2\times10^{-8}$ for UHF, two H₂ for CPF/2 and /3.
- Both triples corrections equal the spin-orbital formula, coded from all integrals
  without the production kernels, to $10^{-10}$ (BeH, LiH, CH₂). They also equal
  $\langle X_2|H|T_3\rangle$ with $T_3$ from the projection of $HT_2|0\rangle$ on the triples in the
  determinant space. There $f_{ia}$ enters through $H$ and $V$ is not coded.
- The orbital derivative `r.gradient` is below $10^{-7}$ in all these cases.
- The triples are independent of spin formalism, atom order and orientation to $10^{-10}$, zero for
  H₂ and additive for two LiH at 300 Å.
- BH, 2.4 bohr, DZP: OCCD −25.22559167 and `ooccd(at)` −25.22691292. Pathak et al., Table 1, give
  −25.22559167 and −25.22691329, and quote −25.225592 and −25.226913 from Bozkaya and Schaefer.
  The symmetric form gives −25.227005. The article does not list the exponents of its DZP basis.
  The polarization exponents (B d 0.5, H p 1.0, Cartesian d) were identified by a scan for the
  OCCD energy. The triples were not used for this. The sp functions
  are those of Dunning (1970) and Dunning and Hay (1977) as tabulated in the EMSL library and Psi4.
- GPU and host agree to $10^{-8}$, exact and fitted integrals.

Errors against FCI, all electrons, 6-31G, in mEh:

| | CCSD(T) | OOCCD | OOCCD(T) | `ooccd(at)` |
|---|---:|---:|---:|---:|
| BeH, 1.35 Å (UHF) | 0.210 | 0.484 | 0.193 | 0.201 |
| LiH, 1.6 Å | 0.0015 | 0.0120 | 0.0019 | 0.0021 |
| HF, 1.6 Å | 0.694 | 4.35 | 0.819 | 1.08 |

Wall times for the water dimer, cc-pVTZ, RHF, frozen core, `cc-pvtz-ri`, 8 threads of a shared
node, one run each: CPF/1 16 s (CEPA(1) 16 s), OOCCD 64 s, `ooccd(t)` 89 s, `ooccd(at)` 146 s.

### ORCA 7.0.0

The [benchmark](../benchmarks/coupled_pair.py) covers H₂, H₂O, NH₃ and H₂CO (RHF) and H₂, H₂O, NH₂, CH₂ and CH₃
(UHF) in cc-pVDZ, with all electrons and with a frozen core. Largest differences:

| Method | RHF | UHF |
|---|---:|---:|
| NCEPA/1, /2, /3 | | 6.0e-9 |
| NCPF/2 | 2.3e-6 | 6.2e-9 |
| NCPF/1, /3 | 2.7e-6 | 1.8e-6 |
| OOCCD | 1.1e-9 | |
| OOCCD(T) | not comparable, see below | not in ORCA |

ORCA 7 refuses CPF/1, /2 and /3 with the message that they are no longer supported. CPF has no
external reference here.

**NCPF.** The RHF differences have one explanation that fits all 21 energies to $1.6\times10^{-8}$:
ORCA doubles the whole row of the singles, $T_{i,k}=2T^{\mathrm{CPF}}_{i,k}$, where Eq. (3.139) of its manual
has $T_{i,k}=0$. `singles_row` in the benchmark tests this. For H₂ it also reproduces the printed
norm of the singles and the largest amplitude. The library follows the published equation. The
effect is of fourth order in the singles amplitudes. For UHF NCPF/1 and /3 the difference is of the same size
(at most $1\times10^{-7}$ except for stretched H₂), but the same rule in spin orbitals does not
remove it. This part is open.

**OOCCD(T).** The ORCA triples correction changes with the orientation and the order of the atoms. For
frozen-core H₂O, in Eh:

| Input | ORCA OOCCD(T) | ORCA CCSD(T) | `ooccd(t)` |
|---|---:|---:|---:|
| Original | −0.003397459 | −0.003078119 | −0.003179551 |
| H atoms exchanged | −0.004918344 | −0.003078119 | −0.003179551 |
| Inverted | −0.003936248 | −0.003078119 | −0.003179551 |
| $(x,y,z)\to(y,z,x)$ | −0.003928732 | −0.003078119 | −0.003179551 |
| $(x,y,z)\to(-y,x,z)$ | −0.004098096 | −0.003078119 | −0.003179551 |

A correct energy cannot depend on these choices. The same behavior was found for
[BCCD(T)](M5_PCCSD.md). ORCA 7.0.0 is therefore no reference for OOCCD(T), while its OOCCD
agrees to $1.1\times10^{-9}$. The cause inside ORCA was not identified.

```bash
python -m benchmarks.coupled_pair
python -m pytest -q tests/test_coupled_pair.py
```

## Limits

- Energies only. No densities or gradients of the new methods.
- Canonical RHF or UHF orbitals in vacuum, as in `cc_family`. No ROHF or Kohn-Sham reference.
- CPF is checked by internal identities and FCI only. The original article was not available.
  The functional is taken from the ORCA manual.
- MCPF and VCEPA are not included.
- Near degeneracies were not tested. A coupled-pair functional can fail there.
- Without convergence the triples are omitted. Check `r.converged`.

## Sources

Consulted:

- ORCA 7.0 manual, [§3.12](https://www.faccts.de/docs/orca/7.0/manual/contents/modelchemistries/mdci.html), Eqs. (3.130)–(3.139) and Table 3.47
- H. Pathak, T. Sato, K. L. Ishikawa, Front. Chem. 10, 982120 (2022), [doi:10.3389/fchem.2022.982120](https://doi.org/10.3389/fchem.2022.982120) (OCCD(T) Lagrangian, BH energies)
- A. E. DePrince III, D. A. Mazziotti, [arXiv:1009.0047](https://arxiv.org/abs/1009.0047) (spin-orbital CEPA/1, /2, /3 shifts of the doubles, Table I)

Original articles, not consulted:

- R. Ahlrichs, P. Scharf, C. Ehrhardt, J. Chem. Phys. 82, 890 (1985), [doi:10.1063/1.448517](https://doi.org/10.1063/1.448517) (CPF)
- F. Wennmohs, F. Neese, Chem. Phys. 343, 217 (2008), [doi:10.1016/j.chemphys.2007.07.001](https://doi.org/10.1016/j.chemphys.2007.07.001) (NCEPA, NCPF)
- A. Hansen, D. G. Liakos, F. Neese, J. Chem. Phys. 135, 214102 (2011), [doi:10.1063/1.3663855](https://doi.org/10.1063/1.3663855) (UHF shifts)
- U. Bozkaya, H. F. Schaefer III, J. Chem. Phys. 136, 204114 (2012), [doi:10.1063/1.4720382](https://doi.org/10.1063/1.4720382) (OCCD(T))
