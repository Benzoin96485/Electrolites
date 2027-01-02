# Densities, dipole moments and gradients of DLPNO-CCSD(T) in a continuum

Part of C06/F02 of the [roadmap](Electrolites_Next_Development_Plan.md): first derivatives of the
closed-shell free energies of [M5_DLPNO_PCM](M5_DLPNO_PCM.md) for a solute in equilibrium with PCM or
SMD. Code: [`electrolites/dlpno_pcm_grad.py`](../electrolites/dlpno_pcm_grad.py).

## Use

```python
from pyscf import scf
from electrolites import dlpno_pcm, dlpno_pcm_grad

mf = scf.RHF(mol).PCM()                 # or .SMD(), density_fit(), or the GPU4PySCF classes
mf.with_solvent.eps = 78.3553
mf.run(conv_tol=1e-12, conv_tol_grad=1e-8)
r = dlpno_pcm.kernel(mf, 'pte', pno='tight')
p = dlpno_pcm_grad.kernel(r, gradient=True)
p.gradient                              # dG/dR in Eh/bohr, shape (natm, 3)
p.dipole, p.dm                          # relaxed
p.dipole_unrelaxed, p.dm_unrelaxed      # fixed orbitals, None with triples
```

| | `pte` | `pte(s)` | `ptes-half` | `ptes` |
|---|---|---|---|---|
| Relaxed density, dipole, gradient | yes | yes | yes | yes |
| The same with (T0) or iterative (T) | yes | yes | yes | yes |
| Unrelaxed density and dipole, CCSD only | yes | yes | yes | yes |

`pted` raises an error in `dlpno_pcm.kernel`. Open shells raise an error here.

The densities are spin summed, in the AO basis, and include the reference. The dipole is minus the
derivative for a uniform field that acts on the solute. It contains the nuclei but not the
apparent surface charges. `backend='cupy'` runs the amplitude adjoint on a GPU,
`ri_backend='gpu'` the three-center integrals, and `response_backend='gpu'` the Coulomb and
exchange terms. `components` holds the parts of the gradient and `diagnostics` the residuals.

The adjoint needs amplitude residuals below 1e-8. It converges them again to 1e-9, also after an energy
with the default thresholds.

## Equations

The notation is that of [M3_CC_PCM](M3_CC_PCM.md) and [M5_DLPNO_PCM](M5_DLPNO_PCM.md): $D_0$ is the SCF
density, $G[D_0]$ its polarization free energy, $V[D_0]$ the reaction field, $B$ the linear part of
$V$, $s$ the symmetrized singles density in the PNOs, and $(a,b)$ the feedback and the explicit
energy of the scheme: $(0,0)$, $(0,1)$, $(\tfrac12,1)$, $(1,1)$ for the columns of the table.

**Lagrangian.** The gas-phase local adjoint ([DLPNO_LOCAL_ADJOINT](DLPNO_LOCAL_ADJOINT.md))
differentiates the implemented energy, including both PNO generations, TNOs, weak and distant pairs,
localization and PAO metric. Pair lists, domains and ranks stay fixed. Its energy graph takes the
orbitals and the Fock matrix $F_0$ as input. In solution $F_0=h+V[D_0]+J-\tfrac12K$.

**Singles field.** For $a\neq0$ or $b\neq0$ the operator $v=B[s]$ is a node of this graph. $a\,v$ enters the
$T_1$-dressed Fock blocks of the CCSD residual and $\tfrac12 b\,s\cdot v$ enters the energy. $s$ depends on
$T_1$, the PNOs, the LMOs and the PAOs, and the reverse sweep follows all of them. Because $B$ is
self-adjoint, the adjoint of the node is $B$ again. The cotangent $z=\partial L/\partial v$ at fixed $s$
collects the amplitude multipliers and $\tfrac12 b\,s$.

**Orbital response.** The sweep gives sources for the orbitals, $F_0$ and the overlap. The
localization and coupled-perturbed equations of the gas phase then change in one place. The Fock
matrix follows a density change $x$ as

$$
\delta F = J[x]-\tfrac12K[x]+B[x].
$$

The result is the relaxed correlation density $p=\partial L/\partial h$ and $D=D_0+p$.

**Gradient.** With $q^x$ for the derivative at fixed AO densities,

$$
E^x = E^x_{\rm HF,\,integrals}+L^x_{\rm integrals}[p,\dots]
     +\underbrace{G^x[D_0]+p\cdot V^x[D_0]}_{\text{all schemes}}+\underbrace{z\cdot B^x[s]}_{b\neq0}.
$$

The first two terms are the gas-phase expressions with solvated orbitals and orbital
energies. The braces contain the motion of the cavity with the atoms, the switching
function, the surface integrals and, for SMD, the CDS term. They are evaluated by the function that
`cc_pcm` uses. The polarization identity turns them into PCM gradients of shifted densities.

**Unrelaxed density.** $F_0$ has no occupied-virtual block, so the local equations omit it. Its
derivative is still part of the density at fixed orbitals. It comes from a zero operator
that is added to the dressed blocks. With truncated PNOs, the PNOs still respond to changes of the
occupied and virtual blocks of $F_0$. This is a choice: another program can keep the PNOs fixed.
With (T) the occupied-virtual block would need further terms, and no unrelaxed density is given.

## Reaction field in each route

| Object | Before | Now |
|---|---|---|
| `dlpno_pcm` result, `.solver.nuc_grad_method()`, closed or open shell | Silent: without $B$ and every cavity term. H₂O: error 0.021 Eh/bohr | raises |
| `solvent_corr.in_field(mf)` in `CPUDLPNO`, `LocalDLPNO`, `DLPNO_CCSD_T` | No check for this object | the energy is `pte`, the gradient raises |
| Solvated RHF in `DLPNO_CCSD_T`, `DLPNO_MP2` | raised | raises |
| Solvated ROHF or UHF in the gas-phase open-shell drivers | raised | raises |

The host object of `dlpno_pcm` keeps $V[D_0]$ in its core Hamiltonian and has no solvent object, so the old
check did not see it. The check now runs on the object before a conversion from the GPU. $F_0$ is not rebuilt
from the GPU4PySCF object: the adjoint uses the host object with $h+V[D_0]$, and the GPU
supplies only $J$ and $K$. `to_cpu()` of a GPU4PySCF `in_field` object kept the field.

## Validation

`python -m pytest tests/test_dlpno_pcm_grad.py`

| Check | Limit of the test |
|---|---|
| Truncated PNO and TNO spaces, `pte` with iterative (T), `ptes-half`, density-fitted SCF and SMD: gradient along one displacement of all atoms, two steps and extrapolation | 2e-8 Eh/bohr |
| `pte` with iterative (T): relaxed dipole along one field, two steps | 1e-7 e bohr |
| No truncation, cc-pV5Z-RI, against `cc_pcm`: relaxed and unrelaxed density, dipole, gradient | 1e-6 |
| Differences between schemes in the same comparison | 1e-8 |
| $\epsilon=1$ against the gas-phase adjoint gradient | 1e-8 Eh/bohr |
| Sum of forces | 1e-10 Eh/bohr |
| Mean field, energy and derivatives on the GPU against the host | 1e-6 |

### Finite differences

`python -m benchmarks.dlpno_pcm_grad fd`, 6-31G, cc-pVDZ-RI, $\epsilon=78.3553$, C-PCM, 110 Lebedev points.
Error of the analytic derivative along one random unit displacement of all atoms (1e-9 Eh/bohr) and of the
dipole along one random field (1e-9 e bohr). Each point has its own SCF, localization and local spaces.
The last column of each block extrapolates the two steps. "default" is `pno='normal'`.

| Molecule, thresholds, method | Gradient, $h$ = 1e-3 | 5e-4 | Extrapolated | Dipole, $h$ = 1e-3 | 5e-4 | Extrapolated |
|---|---:|---:|---:|---:|---:|---:|
| H₂O₂, default, `pte` | 191.1 | 50.5 | 3.6 | 2609 | 657 | 6 |
| H₂O₂, default, `pte` with (T1) | 190.9 | 51.1 | 4.4 | 2689 | 676 | 5 |
| H₂O₂, tight, `pte` | 190.9 | 50.1 | 3.1 | 2616 | 658 | 5 |
| H₂O₂, tight, `pte` with (T1) | 191.3 | 50.7 | 3.9 | 2698 | 678 | 5 |
| (H₂O)₂, default, `pte` | −1.9 | −0.2 | 0.4 | 5762* | 1426 | −19 |
| (H₂O)₂, default, `pte` with (T1) | −1.7 | 1.0 | 1.9 | 5928* | 1458 | −31 |
| (H₂O)₂, default, `ptes-half` | −1.6 | 1.2 | 2.1 | 5771* | 1427 | −21 |
| (H₂O)₂, tight, `pte` | −1.0 | 1.3 | 2.0 | 4737* | 1187 | 3 |
| (H₂O)₂, tight, `ptes-half` | −1.4 | 0.9 | 1.6 | 4755* | 1192 | 4 |

The mean number of PNOs is 10.2 (default) and 11.6 (tight) for H₂O₂, and 8.7 and 10.3 for the
dimer, where 34 and 46 of the 64 ordered pairs are strong.

The errors above 1e-8 fall with the square of the step, so they belong to the difference formula. The other
gradient errors are at the numerical noise of the energies. The pairs, domains,
PAO columns and ranks were those of the reference point at every point except where marked with *.

### Tight thresholds against canonical CCSD

`python -m benchmarks.dlpno_pcm_grad canonical`, `pte`, 6-31G, cc-pV5Z-RI. Largest
difference from `cc_pcm`, which uses exact integrals.

| | H₂O, gradient (Eh/bohr) | dipole (e bohr) | H₂O₂, gradient | dipole | (H₂O)₂, gradient | dipole |
|---|---:|---:|---:|---:|---:|---:|
| loose | 8.3e-5 | 5.3e-4 | 5.1e-4 | 4.7e-4 | 2.6e-4 | 1.4e-3 |
| default | 4.1e-6 | 4.8e-6 | 5.4e-5 | 1.6e-4 | 4.6e-5 | 7.9e-4 |
| tight | 4.1e-6 | 4.8e-6 | 3.6e-5 | 1.3e-4 | 3.1e-5 | 1.3e-4 |
| very tight | 4.1e-6 | 4.8e-6 | 1.4e-7 | 9.3e-9 | 2.3e-5 | 1.3e-4 |
| no truncation | 1.4e-7 | 1.9e-7 | 1.4e-7 | 9.3e-9 | 1.3e-7 | 2.6e-7 |

The last row is the fitting error. Larger spaces reduce the gradient error, but the `tight`
errors of 3e-5 Eh/bohr are truncation errors, far above the numerical errors of the derivative.

### Translation and rotation

The forces add to zero within 1e-13 Eh/bohr. The torque does not vanish, because the Lebedev grids of
PySCF do not rotate with the molecule. For water the DLPNO, `cc_pcm` and SCF gradients give 8.6e-5,
8.6e-5 and 9.2e-5 Eh with 110 points per atom, and 4.3e-5, 4.3e-5 and 4.5e-5 Eh with 302 points.
With $\epsilon=1$ the torque is below 1e-8 Eh.

### GPU

Water, 6-31G, `pte`, `ptes` and `ptes-half`, with and without iterative (T). With the same mean field the
largest difference in the gradient, density or dipole is 2e-12 between the energy drivers and 6e-13
between the adjoint backends. With a GPU4PySCF mean field it is 7e-11. For this small molecule the GPU
was slower.

## Comparison with ORCA 7.0.0

ORCA 7.0.0 has no analytic gradient for DLPNO-CCSD. `EnGrad` stops with "Analytic Gradient of the single
reference correlation methods (MDCI) not implemented". It also rejects `Density relaxed` in this
module. It offers unrelaxed densities of closed shells in all three schemes.

`python -m benchmarks.dlpno_pcm_density`: DLPNO-CCSD, def2-SVP, all electrons, settings and cavity of
[M5_DLPNO_PCM](M5_DLPNO_PCM.md). Largest dipole component in e bohr and largest difference in 1e-6 e bohr:

| | Scheme | This work, unrelaxed | ORCA, unrelaxed | Largest difference | This work, relaxed |
|---|---|---:|---:|---:|---:|
| H₂O, full | `pte` | 0.873012 | 0.873011 | 0.8 | 0.870661 |
| | `pte(s)` | 0.872196 | 0.872196 | 0.8 | 0.870642 |
| | `ptes-half` | 0.871212 | 0.871211 | 0.8 | 0.870614 |
| H₂O, tight | `pte` | 0.872609 | 0.872879 | 270 | 0.870594 |
| | `pte(s)` | 0.871785 | 0.872063 | 278 | 0.870575 |
| | `ptes-half` | 0.870802 | 0.871075 | 273 | 0.870549 |
| H₂O₂, full | `pte` | 0.778678 | 0.778675 | 3.1 | 0.776217 |
| | `pte(s)` | 0.777906 | 0.777903 | 3.0 | 0.776193 |
| | `ptes-half` | 0.776968 | 0.776964 | 3.2 | 0.776158 |
| H₂O₂, tight | `pte` | 0.779026 | 0.778861 | 1025 | 0.776379 |
| | `pte(s)` | 0.778253 | 0.778092 | 1078 | 0.776356 |
| | `ptes-half` | 0.777326 | 0.777160 | 1122 | 0.776324 |

* **Full spaces.** The dipoles agree within 3.2e-6 e bohr in all three schemes, while the
  schemes change them by 1e-3. This supports the multipliers of each scheme. The cause of the remaining
  3e-6 for H₂O₂ was not established.
* **TightPNO.** The largest component differs by up to 2.8e-4 e bohr. Both programs truncate differently,
  and our definition includes the PNO response to $F_0$. Which of these matters was not established.
  For H₂O our relaxed dipole is closer to its own limit (7e-5) than our unrelaxed one (4e-4).
* **H₂O₂, tight.** The differences of 1e-3 are in components that vanish by symmetry. Equivalent local
  spaces of this C₂ molecule can be selected differently ([M5_DLPNO_PCM](M5_DLPNO_PCM.md)). The stored
  comparison hit a selection that breaks the symmetry. A repeated `pte` run gave zero for these
  components and 0.779088 for the third. ORCA has up to 4.5e-5 there.

## Limits

* Closed-shell RHF with real orbitals, Boys localization, all-electron basis sets. ECP, X2C, KS, QM/MM,
  periodic systems and fragments raise an error.
* The derivative holds the discrete choices fixed. The energy can jump where they change.
* Solvent models: C-PCM and SMD are in the tests. For COSMO, IEF-PCM and SS(V)PE, one numerical derivative
  of water at $\epsilon=4$ agreed within 1.2e-9 Eh/bohr for `pte` and `ptes`, outside the test suite.
* SMD was tested for water on the CPU. The GPU path of SMD was not tested.
* The largest system was the water dimer in 6-31G (26 basis functions). Cost and accuracy for larger
  molecules, several GPUs and geometry optimizations were not tested. The dense potential of the singles and
  the cavity terms were not studied as a function of size.
* No non-equilibrium solvation and no excited states.

## Sources

* Local adjoint: P. Pinski, F. Neese, J. Chem. Phys. 150, 164102 (2019),
  [10.1063/1.5086544](https://doi.org/10.1063/1.5086544), and the sources of
  [DLPNO_ANALYTIC_GRADIENT](DLPNO_ANALYTIC_GRADIENT.md).
* PTE, PTE(S) and PTES Lagrangians: M. Caricato, J. Chem. Phys. 135, 074113 (2011),
  [10.1063/1.3624373](https://doi.org/10.1063/1.3624373), as used in [M3_CC_PCM](M3_CC_PCM.md).
* ORCA 7 manual, [implicit solvation](https://www.faccts.de/docs/orca/7.0/manual/contents/essentials/solvationmodels.html).
* Not available to us: M. Garcia-Ratés, U. Becker, F. Neese, J. Comput. Chem. 42, 1959 (2021),
  [10.1002/jcc.26726](https://doi.org/10.1002/jcc.26726), for the PNO projection of the multipliers in
  the unrelaxed density.
