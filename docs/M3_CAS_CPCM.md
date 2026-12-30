# CASCI, CASSCF and NEVPT2 in a polarizable continuum

`electrolites.cas_pcm` couples CASCI and CASSCF variationally to C-PCM and
IEF-PCM (roadmap items C06 and H03). It also gives SC-NEVPT2 and MP2 in the
frozen reaction field, and state-specific vertical excitations with
equilibrium or nonequilibrium solvation. The cavity, surface charges and PCM
matrices are those of PySCF, or of GPU4PySCF for the GPU drivers.

## Usage

```python
from pyscf import gto, scf, mcscf
from electrolites import cas_pcm

mol = gto.M(atom='C 0 0 0; O 0 0 1.205; H 0 .943 -.587; H 0 -.943 -.587',
            basis='def2-svp', verbose=0)
mf = scf.RHF(mol).PCM()
mf.with_solvent.set(method='C-PCM', eps=78.3553, surface_discretization_method='ISWIG')
mf.run()

mc = mcscf.CASSCF(mf, 3, 4)
mc.fix_spin_(ss=0)
mc.state_average_([.5, .5])
sa = cas_pcm.SolvatedCAS(mc).run()
print(sa.e_tot, sa.e_pol, sa.e_states)
print(sa.nevpt2(root=1))

ci = mcscf.CASCI(mf, 3, 4)
ci.fix_spin_(ss=0)
ground = cas_pcm.SolvatedCAS(ci).run(sa.mo_coeff)
r = ground.vertical(1, eps_optical=1.78, nevpt2=True)
print(r['frozen'], r['corrected'], r['excitation'], r['excitation_nevpt2'])
print(cas_pcm.mp2_pte(mf))
```

The averaged energy is −113.736592 Hartree. The S₁ excitation at CASCI level is
0.154622 (frozen), 0.153514 (corrected) and 0.153509 Hartree (self-consistent).

* The solvent settings come from the second argument (`SolvatedCAS(mc, pcm)`),
  or from the CAS object or its mean field. Otherwise it is C-PCM water.
* `mc` may come from `electrolites.casscf_gpu`, exact or density fitted.
  Pass `gpu_mf.with_solvent` explicitly in that case.
* After `run()`, `e_tot` is the variational energy, `e_pol` the polarization
  energy inside it and `e_states` the state energies. Check `converged`, and
  `gradient()` for the orbital and CI gradient of the full functional.
* `sol.mc` is a CAS object with the reaction field in its core Hamiltonian,
  for further use at fixed field. Its raw energies count the interaction twice.

## Energy functional

Let $\phi$ be the potential of nuclei and electrons on the cavity surface,
linear in the density $D$. The free energy is

$$
E[C,c]=E_{\rm vac}[C,c]+G[D],\qquad G[D]=\tfrac12\,\phi^T Q\,\phi=\tfrac12\,V\cdot q,
\qquad q=Q\phi .
$$

For C-PCM $Q=-\frac{\epsilon-1}{\epsilon}S^{-1}$. For IEF-PCM, SS(V)PE and COSMO $Q$ is the
symmetrized matrix of PySCF, so $\partial G/\partial\phi=q$ holds exactly. The
operator in both the orbital and the CI equations is $\hat V=\partial G/\partial D$.

**Reaction-field density.** For one state, $D=D_I$. For a state average,
$D=\sum_I w_I D_I$ with the CASSCF weights, and the functional is
$\sum_I w_I E_{{\rm vac},I}+G[D]$. State energies in the common field are

$$
E_I=E_{{\rm vac},I}+G[D]+q\cdot(\phi_I-\phi),\qquad \sum_I w_I E_I=E .
$$

Energy gaps are then eigenvalue differences of one Hamiltonian. This is not a
state-specific solvation of each root. A field of one root combined with
averaged orbitals is refused for CASSCF, since it has no variational energy.
A CASCI has fixed orbitals and accepts `state=k` or `weights`.

**Iteration.** At fixed charges, the CASSCF (or CI) problem is solved in the
external potential. The charges are then updated until
$\sum|q_{\rm out}-q_{\rm in}|<10^{-5}$ (`conv_tol_charge`), usually 5 to 8 cycles.
The fixed point is a stationary point of $E$. The energy error is quadratic in
the remaining error, the density error linear.

## Vertical excitations

Split the charges into a slow part, fixed by the reference state 1, and a fast
part with the optical dielectric constant:

$$
G_{\rm neq}[\phi_2]=\tfrac12\phi_2^TQ_f\phi_2+q_s\cdot\phi_2-\tfrac12 q_s\cdot\phi_1,
\qquad q_s=(Q_\epsilon-Q_f)\phi_1 .
$$

This is the free energy of two independent harmonic baths, and it equals
$G$ for $\phi_2=\phi_1$. `vertical(root)` returns three excitation energies on fixed
orbitals:

| Key | Field of the excited state |
|---|---|
| `frozen` | all charges of the reference |
| `corrected` | frozen-field CI vector, plus $\frac12(\phi_2-\phi_1)^TQ_f(\phi_2-\phi_1)$ |
| `excitation` | fast charges and CI vector self-consistent |

With `equilibrium=True`, $Q_f=Q_\epsilon$. The orbitals are those of the reference
calculation, so choose them for a balanced description (state-averaged orbitals in
the example). `SolvatedCAS(mc, slow_dm=ground.dm, eps_optical=1.78)` also
relaxes the orbitals of an excited state. Self-consistent states
belong to different Hamiltonians and are not exactly orthogonal.
`overlap_reference` reports this.

### Comparison with the original articles

* **Equilibrium.** The energy is the electrostatic part of Eq. (21) of Cossi,
  Barone and Robb (1999), and the reaction-field operator $q\cdot\hat\phi$ is
  that of their Eqs. (19), (20) and (24)–(26) for symmetric $Q$. The article
  treats one state at a time. The state-averaged field is not in it. The
  cavitation, dispersion and repulsion terms are not included here.
* **Nonequilibrium charges.** Cossi and Barone (2000) let the slow charges
  polarize the fast ones, Eq. (25). Their slow charges, from Eqs. (20) and (22), are
  $\epsilon_{\rm opt}$ times $q_s$ above and their fast charges differ accordingly.
  The total charges, and so the wave function, are the same for C-PCM. The article
  derives this split for C-PCM only. For IEF-PCM the formula above is an extension.
* **Nonequilibrium energy.** The formula here differs from their Eq. (27) in one
  factor. The article counts the interaction of the slow charges with the fast
  charges of state 2 fully. The energy above corresponds to a factor 1/2. Two identities
  support 1/2: for state 2 = state 1 the energy must equal the equilibrium energy,
  their Eq. (23), and its derivative with respect to $\phi_2$ must be the total
  charge of Eq. (25). The printed equation fulfils neither. For the example at the
  top, it misses the ground-state energy by 0.065 mEh and gives an S₁
  excitation energy lower by 1.05 mEh. `test_fast_and_slow_charges_of_cossi_and_barone`
  checks the charges and both factors.

## Perturbation theory

`nevpt2(root)` and `mp2_pte(mf)` use the *perturbation to energy* (PTE) scheme:
the correlation energy is computed with orbitals, CI vectors and one-electron
operators in the converged CAS or SCF field, and is added to the reference
free energy. The solvent does not respond to the correlated density. The NEVPT2 is
strongly contracted. With a state average, all roots use the averaged
field. `vertical(..., nevpt2=True)` uses the field of each state.

The code canonicalizes core and virtual orbitals only. PySCF's default also
forms natural active orbitals and mixes those with occupation 2 or 0 into the
core or virtual space. For T₁ of formaldehyde in the test this changed the
SC-NEVPT2 energy by 1.4 mEh.

## Validation

The tests use formaldehyde/6-31G and LiH. The reference functional in the test is
separate code: full MO integrals, FCI density matrices and the PCM energy
of PySCF.

| Check | Agreement |
|---|---|
| Energy and reference functional, one state and average | 1e-10 Eh |
| Orbital and CI gradient at a displaced point, two steps, extrapolated | 1e-7 |
| $\epsilon=1$ against vacuum CASSCF | 1e-9 Eh |
| One determinant against RHF: C-PCM, IEF-PCM, SS(V)PE, COSMO | 1e-10 Eh |
| One determinant against ROHF (OH) | 1e-9 Eh |
| Full CI (LiH) against direct minimization over determinants | 1e-9 Eh |
| Dipole from finite fields, full CI, two steps | 1e-7 a.u. |
| Dipole from finite fields, CASSCF, state and average | 1e-5 a.u. |
| Rotation of active orbitals, CASCI and NEVPT2 | 1e-10, 1e-7 Eh |
| PySCF CASCI with C-PCM and IEF-PCM | 1e-9 Eh |
| NEVPT2 and MP2 in explicit Gaussian charges (PySCF QM/MM integrals) | 1e-6, 1e-8 Eh |
| Nonequilibrium energy from PySCF energies at two dielectrics | 1e-9 Eh |
| Charges and energy in the partition of Cossi and Barone, factor 1/2 | 1e-10 |

These are the test tolerances. The CASSCF dipole is limited by the residual
orbital gradient (2e-7) along soft rotations. For one state,
minimizing the same functional to a smaller gradient reduced the deviation
from 3e-6 to 6e-7 a.u.

**PySCF CASSCF with PCM.** One `kernel()` call of PySCF 2.13 is not a reference for
CASSCF. `CASSCFWithSolvent.casci` builds the reaction field from `self.mo_coeff`,
which holds the input orbitals until the end. The object
reports convergence, but its energy differs by 7.0 mEh for LiH and 1.8 mEh
for formaldehyde from the functional at a self-consistent field. Restarting from its own
orbitals reduces the difference by a factor of about eight per call, down to
2e-7 Eh after six calls. The limit is the energy of this module.

### ORCA 7.0.0

`python -m benchmarks.cas_pcm` compares solvation shifts for
formaldehyde/def2-SVP: HF, MP2, CASSCF(2,2) with π and π*, and S₀ and S₁ averaged in
CASSCF(4,3). Radii (C 2.040, O 1.824, H 1.320 Å) and the factor
$(\epsilon-1)/\epsilon$ are identical. The surface grids are not: ORCA
keeps 496 points and PySCF 282 to 1332. Vacuum CASSCF energies agree to 2e-9 Eh
and SC-NEVPT2 energies to 2e-7 Eh. Shifts in mEh:

| Surface (Lebedev order) | Points | HF | MP2 corr. | CAS S₀ | PT2 S₀ | SA S₀ | SA S₁ | PT2 S₀ | PT2 S₁ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ORCA | 496 | −8.769 | 3.742 | −6.332 | 0.336 | −5.002 | −2.749 | −0.295 | −0.756 |
| ISWIG 17 | 292 | −8.757 | 3.728 | −6.331 | 0.336 | −5.012 | −2.756 | −0.296 | −0.755 |
| SWIG 29 | 678 | −8.792 | 3.749 | −6.350 | 0.335 | −5.017 | −2.760 | −0.297 | −0.760 |
| ISWIG 29 | 734 | −8.784 | 3.748 | −6.345 | 0.336 | −5.013 | −2.760 | −0.296 | −0.759 |
| ISWIG 41 | 1332 | −8.795 | 3.755 | −6.351 | 0.337 | −5.016 | −2.762 | −0.297 | −0.761 |

The largest difference from ORCA is 0.026 mEh (HF, finest grid). The
plain HF shift differs as much as the CAS shifts, and it varies by 0.04 mEh
between the grids here, so the differences are consistent with the surface
discretization. The agreement of S₀ and S₁ shows that ORCA uses the same averaged
density and state energies in this case. ORCA excited-state solvation beyond
the average (nonequilibrium or state-specific) was not compared.

The ground-state CASSCF(4,3) of this molecule is unsuitable for the comparison.
Its n orbital has occupation 1.999, and several solutions lie within
2 mEh. Small changes of the surface grid select different ones.

## Limits

* Electrostatics only: no cavitation, dispersion or SMD terms.
* No nuclear gradients. No analytic response of the solvent in NEVPT2 or MP2
  (PTD, PTED). `mp2_pte` takes RHF and UHF references on the CPU.
* [Equilibrium C-PCM with point-group symmetry](M3_CAS_CPCM_SYMMETRY.md)
  supports D2h and its finite subgroups with symmetry-adapted CI and orbital
  solvers. For vertical response, state-specific orbital following and other
  solvent models use a molecule built without symmetry.
* The driver does not track excited roots in CASSCF `state_specific_`. CASCI
  roots and `vertical` follow the largest overlap.
* State averages over different spins (`state_average_mix_`) give energies only.
* The default inner thresholds are 1e-9 Eh and 1e-5 for the orbital gradient.
  PySCF's CASSCF gradient stalled near 1e-7 in the tests. Tighter
  requests waste cycles.
* Not tested: ECPs, large active spaces, degenerate
  states and GPU timings.

## Sources

* Continuum models: Tomasi, Mennucci and Cammi, [doi:10.1021/cr9904009](https://doi.org/10.1021/cr9904009).
* C-PCM: Barone and Cossi, [doi:10.1021/jp9716997](https://doi.org/10.1021/jp9716997).
* PCM for MCSCF: Cossi, Barone and Robb, [doi:10.1063/1.479788](https://doi.org/10.1063/1.479788).
* Nonequilibrium vertical transitions: Cossi and Barone, [doi:10.1063/1.480808](https://doi.org/10.1063/1.480808).
* Surface discretization: Lange and Herbert, [doi:10.1063/1.3511297](https://doi.org/10.1063/1.3511297).
* NEVPT2: Angeli et al., [doi:10.1063/1.1361246](https://doi.org/10.1063/1.1361246).

The equations above were derived from the quadratic functional and compared
with the two articles of Cossi and co-workers, see
[Comparison with the original articles](#comparison-with-the-original-articles).
The other articles are background.

```sh
python -m pytest -q tests/test_cas_pcm.py
python -m benchmarks.cas_pcm
```
