# Local STEOM-CCSD and EOM-CCSD in a polarizable continuum

Part of C06 and G11 of the [roadmap](Electrolites_Next_Development_Plan.md): vertical excitation
energies in C-PCM and SMD with the local closed-shell methods. Code:
[`electrolites/local_excited_pcm.py`](../electrolites/local_excited_pcm.py). It connects the solvated
ground state of [`dlpno_pcm`](M5_DLPNO_PCM.md) to [`local_steom_pair`](M3_LOCAL_STEOM_PAIR.md),
[`local_steom`](M3_LOCAL_STEOM.md) and [`local_ee_pair`](M3_LOCAL_EE_PAIR.md). The scheme is that of
[canonical STEOM](M3_STEOM_PCM.md).

## Use

```python
from pyscf import scf
from electrolites import dlpno_pcm, local_excited_pcm

mf = scf.RHF(mol).PCM()                         # or .SMD(), or the GPU4PySCF classes
mf.with_solvent.eps = 80.151
mf.run(conv_tol=1e-12, conv_tol_grad=1e-8)
r = dlpno_pcm.kernel(mf, 'ptes-half', pno='tight')

m = local_excited_pcm.prepare(r, 5)             # options of local_steom_pair.prepare
s = m.solve(5)                                  # triplet=True, method='ih-fsmr'
w = s.energies + m.shifts(s, eps=1.3328**2)     # vertical absorption

e = local_excited_pcm.excitations(r)            # EE-EOM-CCSD
x = e.solve(e.model.local_space(), 5)
w = x.energies + e.shifts(x, eps=1.3328**2)
```

* `form='expanded'` uses `local_steom` on back-transformed amplitudes. `bt=True` then gives bt-PNO
  STEOM. A converged `steom_pcm.CCSD` is also accepted there.
* `backend='gpu'` runs the contractions on the device. Mean field, ground state and excited states
  can be on the host or on the device independently.
* `m.model` is the object of the gas-phase module, for example for dipole moments.
* A DLPNO-CCSD solver that was run on a solvated SCF is accepted as the scheme `pte`.

## Equations

$V[D_0]$ is the reaction field of the SCF density and $B$ its linear part, as in
[M3_STEOM_PCM](M3_STEOM_PCM.md#equations).

**Ground-state field.** $V[D_0]$ is part of the Fock matrix in the DLPNO equations, the CIS
selection of active orbitals, the IP, EA and singles equations, the MP2 amplitudes of weak pairs
and the residuals of omitted configurations. These equations give $\omega^0_k$. The amplitudes
follow the coupling scheme of `dlpno_pcm.kernel`. The singles field of `ptes-half` and `ptes`
acts on the amplitudes only.

**Response to the excitation.** $\omega_k=\omega^0_k+\tfrac12\mathrm{Tr}\,P_kB[P_k]$. `eps` is
the refractive index squared for a vertical transition. Without it $B$ has the static constant, for a
solvent in equilibrium with the excited state. The density $P_k$ is one of

* `density='singles'` (default): $-CC^T$ for the holes and $C^TC$ for the particles, with the
  normalized right singles $C$. For STEOM and IH-FSMR this is the whole vector. For EE the doubles are
  dropped.
* `density='unrelaxed'`, EE singlets only:
  $(P_k)_{pq}=\langle L_k|e^{-T}E\,e^{T}|R_k\rangle-\langle 0|(1+\Lambda)e^{-T}E\,e^{T}|0\rangle$ with
  $E=\sum_\sigma a^\dagger_{q\sigma}a_{p\sigma}$, symmetrized. Solve with
  `properties='fixed_t_bra'` or `'fixed_t'`, which supplies $L_k$ and $\Lambda$.

The two densities can give different shifts. For water in 6-31G (ε = 1.776) the first three EE singlets
have −9.5, −10.4, −10.2 mEh with `singles` and −6.5, −7.8, −6.7 mEh with `unrelaxed`. The first is the
choice of ORCA.

**SMD.** The CDS energy is a constant of the density. It is in the reference energy once and
in no excitation energy or shift. The optical constant changes only the response of the bulk. The
cavity stays that of the solvent.

`m.model.total_energies` adds $\omega^0_k$ to $E_{\rm SCF}$ plus the connected correlation energy of the amplitudes
in $V[D_0]$. It contains neither the shift nor the explicit singles term `r.e_field`.

## Where the field could be lost

| Route | Result before this work |
|---|---|
| `from_dlpno`, `back_transform` on the host, from a solvated SCF or from `dlpno_pcm` | correct |
| `back_transform(backend='gpu')` from a solvated SCF | **gas-phase Fock matrix without a warning**, orbital energies wrong by 29 (PCM) and 34 mEh (SMD) for water |
| `back_transform(backend='gpu')` from `dlpno_pcm`, or from any SCF with a user-defined core Hamiltonian | error |
| `DFCCSD` directly on a solvated GPU4PySCF SCF | error, unchanged |

The first failure came from a Fock build that took $h$ and the two-electron part but not the separate
solvent term of GPU4PySCF. This build, in `ccsd_t.py`, now adds it, and the reconstruction transfers the
complete one-electron operator. `prepare` and `excitations` also compare the Fock matrix with the orbital
energies of the SCF and raise an error above 1e-4 Eh.

## Validation

`python -m pytest tests/test_local_excited_pcm.py tests/test_local_excited_pcm_gpu.py`. Water, 6-31G,
unless noted.

| Check | Limit of the test |
|---|---|
| No truncation: $\omega^0$ and both shifts against `steom_pcm`, STEOM and IH-FSMR, singlets and triplets, pair and expanded forms | 2e-8 Eh |
| Truncated spaces: STEOM and EE against the gas-phase modules with $h+V[D_0]$ as an external operator | 1e-8 Eh |
| STEOM shift against $G[D_0+P]-G[D_0]-\mathrm{Tr}\,V[D_0]P$, with $P$ summed over determinants | 1e-10 Eh |
| C-PCM: ratio of optical to static shift | 1e-9 |
| $\epsilon=1$: gas-phase energies, no shift | 1e-8 Eh |
| EE without truncation: $\omega^0$ and static `singles` shift against PySCF EOM-EE-CCSD on the amplitudes in the field | 2e-7 Eh |
| `unrelaxed` EE density of H₄, every element in the space of 256 determinants, with $T$ and $0.8\,T$ | 1e-10 |
| SMD: $\omega^0$, and the total energy minus the electrostatic one equals CDS | 1e-8 Eh |
| SMD: static and optical shift against finite changes of the density | 1e-10 Eh |
| GPU contractions against CPU, same ground state | 2e-8 Eh |
| SCF, CCSD and excited states on GPU against CPU | 2e-7 Eh, observed 7e-10 |
| Shifts with GPU4PySCF against PySCF, C-PCM and SMD | 1e-8 Eh |

## Truncation errors

`python -m benchmarks.local_excited_pcm --errors`: error relative to canonical RI-STEOM-CCSD,
def2-SVP, C-PCM(water), core frozen, active spaces (3,2), (5,3) and (3,3). Largest absolute value over four
states, µEh:

| | PNO level | $\omega^0$, vacuum | $\omega^0$, solution | optical shift |
|---|---|---:|---:|---:|
| Water, singlets / triplets | normal | 167 / 101 | 103 / 98 | 2 / 2 |
| | tight | 30 / 39 | 22 / 49 | 0.3 / 1 |
| Formaldehyde | normal | 1371 / 970 | 1313 / 897 | 128 / 112 |
| | tight | 765 / 588 | 1230 / 891 | 124 / 118 |
| Formamide | normal | 2015 / 2811 | 1083 / 2173 | 203 / 340 |
| | tight | 1722 / 1794 | 347 / 1362 | 96 / 309 |

The solvent does not increase the truncation error systematically. The error of the optical shift is at most
0.34 mEh. Individual solvatochromic shifts of $\omega^0$ can still be wrong by more than 1 mEh, because the vacuum
and solution errors of a state do not cancel (fourth singlet of formamide: 2015 and 149 µEh at the
normal level). States were compared by their order.

## Comparison with ORCA 7.0.0

`python -m benchmarks.local_excited_pcm`: def2-SVP, C-PCM(water) on the rebuilt ORCA cavity,
`DoSolv true`, four roots per spin. SCF energies agree within 0.002 µEh. Largest absolute differences in µEh
with negligible thresholds:

| ORCA method, active space | | $\omega^0$, vacuum | $\omega^0$, solution | optical shift |
|---|---|---:|---:|---:|
| bt-PNO-STEOM-CCSD, equal number of canonical orbitals | water | 20 | 20 | 0.5 |
| | formaldehyde | 44 | 42 | 2.6 |
| | formamide | 26 | 28 | 2.9 |
| bt-PNO-EOM-CCSD, singlets | water | 75 | 74 | 1.0 |
| | formaldehyde | 15 | 15 | 6.0 |
| STEOM-DLPNO-CCSD, orbitals selected by CIS | water | 245 | 290 | 6 |
| | formaldehyde | 52 | 1291 | 136 |
| | formamide | 204 | 383 | 127 |

* **Solvent terms.** In the first two methods the differences in $\omega^0$ are the same in vacuum and in solution.
  They are differences of the gas-phase methods, see [M3_LOCAL_STEOM](M3_LOCAL_STEOM.md). The shifts
  agree for singlets and triplets. This also shows that ORCA uses the normalized singles of the right vector for EOM.
* **Active space of STEOM-DLPNO-CCSD.** ORCA includes the linear response of the solvent with the
  *static* constant in the CIS step that selects the active orbitals: adding $2(ia|B|jb)$ to our singlet matrix
  reproduces its 24 CIS energies within 0.6 µEh. We use CIS in the fixed field $V[D_0]$, as in
  the canonical code. With the occupation threshold 0.005 this changes the active space from (4,3) to
  (5,3) in formaldehyde and from (3,4) to (3,3) in formamide. With the orbitals of the modified CIS the sizes agree
  with ORCA, and the largest difference in $\omega^0$ falls to 98 µEh in formamide and to 660 µEh in formaldehyde.
  Such orbitals can be passed as `active=(holes, particles)`.
* **Open.** In water the modified CIS does not reduce the difference (303 µEh). The ORCA DLPNO energies depend there on
  the order of the two hydrogen atoms: the third triplet in vacuum moves by 222 µEh, while bt-PNO-STEOM does
  not change. Our difference for this state is 245 µEh for one order and 23 µEh for the other. The cause inside ORCA was not found, and the remaining 660 µEh
  in formaldehyde are not explained.
* **Default thresholds.** The differences reach 0.3 mEh (water), 1.0 mEh (formaldehyde) and 1.3 mEh (formamide) in $\omega^0$ and
  0.03, 0.12 and 0.10 mEh in the shift. The programs truncate differently.
* ORCA skips some roots. The comparison assigns each of its roots to the closest one here, in energy and shift.
* IH-FSMR, SMD and the `unrelaxed` density were not compared with ORCA. ORCA prints no triplets for
  bt-PNO-EOM-CCSD, and its "R0 correction" for STEOM is not implemented.

## Limits

* Closed-shell RHF references with the PCM and SMD models of `solvent_corr`. Open shells are refused.
* No solvent field that is self-consistent with the excited state, no linear-response term in the excitation
  energies, no gradients, no emission.
* `unrelaxed` densities omit orbital and amplitude relaxation and are not available for triplets or STEOM.
* Shifts of the members of a degenerate level depend on the vectors chosen.
* Core excitations, several GPUs and systems larger than formamide were not tested in solution.

## Sources

* [ORCA 7 manual](https://www.faccts.de/docs/orca/7.0/manual/), sections 5.11.8, 5.12.3 and 5.14.
* The sources of [M3_STEOM_PCM](M3_STEOM_PCM.md), [M5_DLPNO_PCM](M5_DLPNO_PCM.md) and
  [M3_LOCAL_STEOM](M3_LOCAL_STEOM.md).
