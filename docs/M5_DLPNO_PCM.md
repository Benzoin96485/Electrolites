# DLPNO-CCSD(T) in a polarizable continuum

Part of C06 of the [roadmap](Electrolites_Next_Development_Plan.md): ground-state
DLPNO-CCSD, (T0) and iterative (T) free energies for RHF, high-spin ROHF and UHF
references in PCM or SMD. Code: [`electrolites/dlpno_pcm.py`](../electrolites/dlpno_pcm.py),
with the GPU residuals in
[`electrolites/dlpno/singles_field_gpu.py`](../electrolites/dlpno/singles_field_gpu.py).

## Use

```python
from pyscf import scf
from electrolites import dlpno_pcm

mf = scf.RHF(mol).PCM()                 # or ROHF, UHF, .SMD(), or the GPU4PySCF classes
mf.with_solvent.eps = 78.3553
mf.run(conv_tol=1e-12, conv_tol_grad=1e-8)
r = dlpno_pcm.kernel(mf, 'ptes-half', pno='tight', triples='t1')
r.e_tot, r.e_ref, r.e_ccsd, r.e_t, r.e_field
```

| `scheme` | Field of the singles in the amplitude equations, $\alpha$ | Explicit energy | ORCA `CPCMccm` |
|---|---:|---:|---|
| `pte` | 0 | none | 0 |
| `pte(s)` | 0 | $\tfrac12 s\cdot B[s]$ | 1 |
| `ptes-half` | 1/2 | $\tfrac12 s\cdot B[s]$ | 2, default |
| `ptes` | 1 | $\tfrac12 s\cdot B[s]$ | none |

`e_field` is already part of `e_ccsd`. `driver` is `'cpu'` or `'gpu'` and follows the mean
field by default. Other arguments are the thresholds of `dlpno/options.py`, `frozen_core`,
`auxbasis`, `localizer`, `c_lmo` and `qro_fock`.

To compare schemes, pass the orbitals of the first run to the others:
`c_lmo=r.solver.orb.C_lmo`. In a symmetric molecule several local spaces can be equivalent
up to rounding. H₂O₂ with `pno='tight'` gave two energies 65 µEh apart in repeated runs with the
same Boys functional, more than ten times the singles term.

## Equations

The notation is that of [M3_CC_PCM](M3_CC_PCM.md): $V[D_0]$ is the reaction field of the SCF
density, $B$ its linear part.

**Reference.** All schemes use the Fock matrix $F_0$ that contains $V[D_0]$ as a fixed
one-electron operator. Domains, pair classes, weak-pair energies, PNOs, TNOs and denominators
come from $F_0$. Therefore `pte` is the vacuum method with the operator $h+V[D_0]$.

**Singles density.** The singles $t_i^{a}$ live in the PNOs $\tilde a_{ii}$ of the diagonal pair
$ii$. With $|\tilde a_{ii}\rangle=\sum_\mu|\tilde\mu\rangle d^{ii}_{\mu a}$ in PAOs,

$$
s=\tfrac12(x+x^T),\qquad
x=n\sum_i\sum_{a\in ii}|i\rangle\,t_i^{a}\,\langle\tilde a_{ii}|,
$$

with $n=2$ for a closed shell. For open shells $n=1$ and the sum runs over spin orbitals. The
$\beta$ virtuals then also contain the singly occupied orbitals. No further truncation is made.

**Amplitudes.** The potential $v=\alpha B[s]$ has occupied, mixed and virtual blocks. They are
projected on the PNO space of every strong pair, dressed with $T_1$ like the Fock matrix and
added to the CCSD residual. $v$ is rebuilt from the new singles in each iteration. The
MP2 amplitudes of weak pairs are not changed.

**Energy.** $E=E_{\rm ref}+E_{\rm CCSD}[F_0]+\tfrac12 s\cdot B[s]+E_{(T)}$. The projected energy
$E_{\rm CCSD}[F_0]$ does not contain $v\cdot t_1$. (T) uses the amplitudes of the scheme and
the orbitals and orbital energies of $F_0$.

**UHF.** The quasi-restricted orbitals are made from the UHF density. $E_{\rm ref}$ is the energy of
their determinant in the fixed field of the UHF density, including $G[D_0]-V[D_0]\cdot D_0$.

The ORCA manual defines the three native schemes (eqs. 2.100 to 2.108) but not the PNO
projection of the singles density. The choice above is ours. We had no access to the article on this
subject (see Sources) and do not claim that it makes the same choice.

## Fock matrix of each path

| Path | Source of $F_0$ |
|---|---|
| CPU, closed shell | `get_fock` of a new host SCF object with $h+V[D_0]$ |
| GPU, closed shell | $SC\epsilon C^TS$ with the solvated orbitals and orbital energies |
| CPU and GPU, open shell | $h+V[D_0]$ of the same object and new $J$, $K$ |

`mf.DLPNO_CCSD_T` of a solvated RHF is the `pte` scheme. For a solvated ROHF or UHF it raises an
error, because the open-shell drivers rebuild the Fock matrices without the field. The gas-phase
gradient methods of all these objects raise an error for a solvated reference.

The host object is built anew, because converting a GPU4PySCF solvent object can lose the field.

## Validation

`python -m pytest tests/test_dlpno_pcm.py`. Canonical limit means that every local truncation is off.

| Check | Limit of the test |
|---|---|
| `pte` with (T) and normal PNOs against a separately converged vacuum SCF with $h+V[D_0]$ in the unchanged DLPNO solver, RHF, ROHF, UHF | 1e-8 Eh |
| Closed shell, canonical limit, against RI-CCSD of `steom_pcm` and PySCF (T) | 1e-9 Eh |
| Open shell, canonical limit, against PySCF RI-UCCSD of the same determinant iterated in the singles field | 1e-9 Eh |
| The two rows above with $B$ multiplied by 10 (`ptes`) and 4 (`ptes-half`) | 1e-9 Eh |
| Field term and differences between schemes against `cc_pcm` (exact integrals), closed and open solver on H₂O, cc-pV5Z-RI fitting basis | 1e-9 Eh |
| Total energy in the same comparison, limited by the fitting basis | 1e-6 Eh |
| $v$ in truncated PNO spaces is the derivative of $\tfrac12 s\cdot B[s]$ | relative 1e-11 |
| $\epsilon=1$ gives the vacuum energy, RHF and UHF | 1e-8 Eh |
| SMD and density-fitted SCF: $E_{\rm ref}$ equals the SCF energy | 1e-9 Eh |
| GPU driver against CPU driver, same mean field and orbitals | 1e-8 Eh |
| GPU4PySCF mean field against PySCF | 1e-7 Eh |

Without truncation, the two drivers agree within 2e-11 Eh for H₂O and NH₂ in all four schemes. For
the water dimer (normal PNOs) and the ethyl radical (loose PNOs) in cc-pVDZ with the same
localized orbitals the largest differences are 3e-10 Eh in CCSD and 3e-9 Eh in (T).

For NH₂ in 6-31G with normal PNOs the two drivers differ by 2.8e-7 Eh. The unchanged gas-phase
drivers with the field as an external operator show the same difference, so it is not a solvent
term. It disappears with `T_CUT_PNO_MP2=0`, which the GPU test uses.

## Comparison with ORCA 7.0.0

`python -m benchmarks.dlpno_pcm`: DLPNO-CCSD(T1), def2-SVP, all electrons, $\epsilon=78.3553$, on the
[rebuilt ORCA cavity](M3_SOLVENT_CORR.md). "tight" is TightPNO of each program. "full" removes the
truncations here and uses very small thresholds in ORCA. Solvent shifts of the correlation energy and
singles terms in µEh, this work / ORCA:

| | CCSD shift, `pte` | CCSD shift, `ptes-half` | Singles term, `pte(s)` | Singles term, `ptes-half` | (T) shift, `pte` |
|---|---:|---:|---:|---:|---:|
| H₂O, full | 850.933 / 850.934 | 843.073 / 843.062 | −3.175 / −3.175 | −3.323 / −3.323 | 109.94 / 109.43 |
| H₂O, tight | 853.56 / 849.36 | 845.54 / 841.45 | −3.266 / −3.182 | −3.419 / −3.330 | 110.09 / 108.72 |
| H₂O₂, full | 1024.482 / 1024.489 | 1013.389 / 1013.365 | −4.634 / −4.633 | −4.801 / −4.801 | 130.85 / 130.80 |
| H₂O₂, tight | 1025.46 / 1020.72 | 1014.60 / 1009.92 | −4.582 / −4.554 | −4.746 / −4.718 | 130.09 / 130.59 |
| NH₂, full | 692.49 / 607.46 | 687.08 / 603.11 | −1.894 / −1.523 | −2.002 / −1.606 | 85.60 / 58.42 |
| NH₂, tight | 685.99 / 687.72 | 681.95 / 683.70 | −1.318 / −1.379 | −1.389 / −1.453 | 84.01 / 82.79 |

* **Closed shells.** Without truncation the CCSD energies agree within 0.06 µEh. This supports the
  definition of all three schemes. With TightPNO the shifts differ by up to 5 µEh, and the
  CCSD energies already differ in vacuum (0.3 µEh for H₂O, 92 µEh for H₂O₂).
* **(T).** Without truncation ours is the canonical RI value. ORCA differs by 8.8 µEh (H₂O)
  and 1.2 µEh (H₂O₂) in vacuum. Its thresholds may not remove every approximation. The cause was
  not established. The shifts differ by 0.5 and 0.05 µEh.
* **NH₂, full.** The ORCA output still has a weak-pair part of −1.2 to −1.6 mEh, so this is not the
  canonical limit. Canonical ORCA UHF-QRO CCSD(T) without RI gives a CCSD shift of 688.717 µEh, a singles
  term of −1.871 and a (T) shift of 85.485. A PySCF UCCSD(T) of our determinant in our
  field, also without RI, gives 688.717, −1.871 and 85.485. With RI it gives our values in the table.
  The [gas-phase audit](M5_OPEN_DLPNO_AUDIT.md) explains the CCSD part: ORCA loses
  antisymmetric pair amplitudes for any positive `TCutPNO`. These canonical runs are not part of
  the stored data.
* **NH₂, absolute values.** With TightPNO the CCSD energies differ by 470 µEh in vacuum
  and 468 µEh in solution. The [gas-phase audit](M5_OPEN_DLPNO_AUDIT.md) traces this to the pair spaces of a doubly and a singly
  occupied orbital in both programs, and to a core factor that our solver ignored when these data were made.
* **NH₂, reference.** The ORCA reference energy is 14.688 µEh higher in solution and equal in vacuum.
  ORCA keeps the solvation energy of the UHF density for the QRO determinant:
  $E_{\rm gas}[D_{\rm QRO}]+G[D_{\rm UHF}]$ reproduces its value to 2e-4 µEh. Our energy adds
  $V[D_0]\cdot(D_{\rm QRO}-D_{\rm UHF})=-14.688$ µEh, as required for the operator that defines
  the correlation energy.

## Limits

* Densities, dipole moments and gradients of closed shells are in
  [M5_DLPNO_PCM_GRAD](M5_DLPNO_PCM_GRAD.md). Open shells have energies only. Local STEOM and EOM use these amplitudes in
  [M3_LOCAL_EXCITED_PCM](M3_LOCAL_EXCITED_PCM.md). `pted` raises an error.
* References: converged molecular RHF, high-spin ROHF or UHF with real orbitals and integer occupations.
  KS, GHF, X2C, QM/MM, periodic systems, fragments and frozen solvent fields are refused.
* For a UHF reference the limit is the canonical CCSD of the QRO determinant, not of
  the UHF determinant that `cc_pcm` uses. The UHF row against `cc_pcm` is therefore a closed-shell molecule.
* SMD was tested for the reference energy and a run of `ptes`, not against ORCA.
* The singles term was not studied as a function of system size. The largest system was the water dimer,
  on one GPU. Timings, several GPUs and large molecules were not tested.
* ORCA was compared for one dielectric constant and one basis set.

## Sources

* ORCA 7 manual, [implicit solvation](https://www.faccts.de/docs/orca/7.0/manual/contents/essentials/solvationmodels.html),
  eqs. 2.100 to 2.108.
* M. Caricato, J. Chem. Phys. 135, 074113 (2011), [10.1063/1.3624373](https://doi.org/10.1063/1.3624373),
  for `ptes` with the full field, as used in [M3_CC_PCM](M3_CC_PCM.md).
* Not available to us: M. Garcia-Ratés, U. Becker, F. Neese, J. Comput. Chem. 42, 1959 (2021),
  [10.1002/jcc.26726](https://doi.org/10.1002/jcc.26726), which describes the coupling in the
  DLPNO framework.
