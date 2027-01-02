# STEOM-CCSD and IH-FSMR-CCSD in a polarizable continuum

Part of C06 and G11 of the [roadmap](Electrolites_Next_Development_Plan.md): vertical
excitation energies with the reaction field of the ground state and a
perturbative response of the solvent to the excitation. Code:
[`electrolites/steom_pcm.py`](../electrolites/steom_pcm.py), built on
the reaction field of [`solvent_corr`](M3_SOLVENT_CORR.md) and [`steom`](M3_STEOM.md).

## Use

```python
from pyscf import scf
from electrolites import steom_pcm

mf = scf.RHF(mol).PCM()
mf.with_solvent.eps = 80.151
mf.run(conv_tol=1e-12)
cc = steom_pcm.CCSD(mf, scheme="ptes-half", frozen=1).run()

model = steom_pcm.prepare(cc, nroots=5)                 # options of steom.prepare
r = model.solve(5)                                      # method="ih-fsmr", triplet=True
w = r.energies + steom_pcm.shifts(model, r, eps=1.3328**2)   # vertical absorption
```

Spin-orbit coupling with shifted energies: pass
`dataclasses.replace(r, energies=w)` to [`steom_soc.mix`](M3_STEOM_SOC.md).

## Equations

The polarization energy is $G[D]$, with $V[D+d]=V[D]+B[d]$ as in
[M3_SOLVENT_CORR](M3_SOLVENT_CORR.md#equations).

**Ground-state reaction field.** Orbitals and Fock matrix contain $V[D_0]$ of the SCF
density. $\bar H$, the IP and EA equations and the singles matrix are those of
the vacuum method with this Fock matrix, and their eigenvalues are $\omega^0_k$.
The amplitudes $T$ come from the coupling scheme of `steom_pcm.CCSD`, named as in
[M3_CC_PCM](M3_CC_PCM.md):

* `pte`: $T$ and $\bar H$ belong to the same Hamiltonian.
* `ptes-half` (the choice of ORCA): half of the field of the singles density acts on $T$ but not on
  $\bar H$. The result differs from `pte` by 0.03 mEh in water and by 0.26 to 0.37 mEh in
  formaldehyde.

**Response to the excitation.** The ORCA manual gives for IH-FSMR (eqs. 5.97 to 5.100)

$$
\omega_k=\omega^0_k+\tfrac12\,\mathrm{Tr}\,P_kB[P_k],\qquad
(P_k)_{ij}=-(CC^T)_{ij},\quad (P_k)_{ab}=(C^TC)_{ab},
$$

with the difference density $P_k$ from the normalized right vector $C$. This is the part of
$G[D_0+P_k]$ that is quadratic in $P_k$. The linear part is already in $\omega^0_k$.

* `eps` = refractive index squared: the slow part of the solvent keeps the
  polarization of the ground state and only its electrons respond (nonequilibrium, vertical absorption).
* `eps=None`: the static constant, for a solvent in equilibrium with the excited state at the
  same geometry.

The states and transition moments do not change. For STEOM the manual gives no
formula. That ORCA uses the same one is inferred from its numbers, see below.

## Validation

`python -m pytest tests/test_steom_pcm.py` (9 tests):

| Check | Result |
|---|---|
| $\omega^0$ against a vacuum calculation with $V[D_0]$ as an explicit one-electron operator, both methods and spins | < 1e-8 Eh |
| Shift against $G[D_0+P]-G[D_0]-\mathrm{Tr}\,V[D_0]P$, with $P$ summed over determinants | < 1e-10 Eh |
| C-PCM: ratio of optical to static shift is that of $(\epsilon-1)/\epsilon$ | < 1e-9 |
| Amplitude equations of the three schemes against the spin-orbital Newton solver of `cc_pcm` | energies < 2e-9 Eh, norm of $T_1$ < 1e-8 |
| $\epsilon=1$: vacuum energies, no shift | < 1e-8 Eh |
| HF in one sphere of radius $a$: shift against $-\tfrac12\frac{\epsilon-1}{\epsilon}\lvert\Delta\mu\rvert^2/a^3$ | 0.7 % at 20 bohr, 0.1 % at 40 bohr |

## Comparison with ORCA 7.0.0

`python -m benchmarks.steom_env`: C-PCM(water), cc-pVDZ, `DoSolv true`, four singlets, on the
rebuilt cavity of ORCA (302 points on C). Maximum differences:

| | STEOM, water | IH-FSMR, water | STEOM, formaldehyde, core frozen |
|---|---:|---:|---:|
| SCF energy, Eh | 4e-10 | 4e-10 | 8e-10 |
| CCSD correlation energy (`ptes-half`), Eh | 2e-9 | 2e-9 | 6e-9 |
| $\omega^0$, µEh | 3.3 | 3.0 | 6.3 |
| Shift with $\epsilon=n^2$, µEh | 0.6 | 0.1 | 0.5 |
| Range of the shift, mEh | −7.4 to −10.7 | −7.4 to −10.8 | −3.3 to −12.9 |

The differences in $\omega^0$ are those of the vacuum method. ORCA applies the optical constant, prints it
as the "fast" term and has no static variant. For STEOM it prints a second table, "R0
correction", for states with a ground-state component. It differs by at most 0.23 mEh here and is not
implemented, because its definition is not documented.

## Limits

RHF references with PCM (C-PCM, COSMO, IEF-PCM, SS(V)PE). SMD gives $\omega^0$ and both
shifts. They were tested with the [local methods](M3_LOCAL_EXCITED_PCM.md), which use the same functions. Shifts of the members of a degenerate
level depend on the vectors chosen. Not implemented: a reaction field that is self-consistent with the
excited state, a shift from correlated densities, linear-response terms, emission, gradients. Triplet shifts use
the same formula and were not compared with ORCA.

## Sources

* [ORCA 7 manual](https://www.faccts.de/docs/orca/7.0/manual/), sections 5.11.8 and 5.12.3, and the
  sources of [M3_SOLVENT_CORR](M3_SOLVENT_CORR.md).
