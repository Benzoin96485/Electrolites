# Long-range CASSCF with short-range DFT, and complex-translated MC-PDFT

`electrolites.cas_srdft` optimizes orbitals and CI coefficients of a long-range
CASSCF (or CASCI) wave function together with a short-range density functional
(roadmap item H11). `electrolites.ct_mcpdft` evaluates MC-PDFT energies with
complex-translated functionals. In the ORCA manual "ct" means *complex
translated*. It does not mean cumulant or converged.

## Usage

```python
from pyscf import gto, scf, mcscf
from electrolites import cas_srdft, ct_mcpdft

mol = gto.M(atom='O 0 0 0; O 0 0 1.21', spin=2, basis='def2-svp', verbose=0)
mf = scf.RHF(mol).run()

sr = cas_srdft.CASsrDFT(mcscf.CASSCF(mf, 6, 8), mu=0.4, xc='srPBE').run()
print(sr.converged, sr.e_tot, sr.e_lr, sr.e_srh, sr.e_srxc)

mc = mcscf.CASSCF(mf, 6, 8).run()
print(ct_mcpdft.energy(mc, 'ctPBE')['e_tot'])
```

* `mc` may be a PySCF object or one from `electrolites.casscf_gpu`, with exact
  or density-fitted integrals, and with `state_average_(weights)` or
  `state_specific_(k)`.
* `xc` is `srLDA`, `srPBE` or `srPBE0`. The default $\mu$ is 0.4 bohr⁻¹.
* `sr.mc` is the long-range CAS object in the final potentials. Its raw `e_tot`
  counts the potentials linearly and is not the energy.
* `sr.gradient()` returns the orbital and CI gradient of the full functional,
  `sr.energy(mo, ci)` its value at any point, `sr.dip_moment()` the dipole.

## Energy

The interaction is split as $1/r=\mathrm{erf}(\mu r)/r+\mathrm{erfc}(\mu r)/r$. For
states $I$ with weights $w_I$,

$$
E=\sum_I w_I\langle I|\hat T+\hat V_{ne}+\hat W^{lr}|I\rangle
+E_H^{sr}[\rho]+E_{xc}^{sr}[\rho,m]+V_{nn},\qquad
\rho=\sum_I w_I\rho_I,\quad m=\sum_I w_I m_I .
$$

* The active and inactive electrons use the same long-range operator. The
  short-range Hartree energy is the difference of the full and long-range
  Coulomb energies of $\rho$.
* **srLDA**: exchange of the uniform gas with the erfc interaction and the
  correlation functional of Paziani et al. **srPBE**: the functional of Goll,
  Werner and Stoll (GWS). Both are evaluated by libxc with the published
  parameters.
* **srPBE0** replaces 25 % of the short-range exchange by
  $-\tfrac12\sum_\sigma\mathrm{Tr}\,D_\sigma K^{sr}[D_\sigma]$ of the one-particle
  density matrix.

Two points of the libraries matter. PySCF's `omega` argument does not reach
`LDA_C_PW_ERF`, which then silently keeps $\mu=0.5$, and GPU4PySCF ignores the
argument for all functionals. The module sets the parameter itself and
evaluates the functional on the host. The spin-polarized GWS exchange of libxc
returns NaN at low density or large $\mu$. The module uses exact spin scaling,
$E_x[\rho_\alpha,\rho_\beta]=\tfrac12(E_x[2\rho_\alpha]+E_x[2\rho_\beta])$, which
agrees with the polarized routine to 1e-15 where the latter is finite. For
$\mu\ge1000$ the correlation is NaN at low density or near full polarization. There
it is set to zero if $\rho/\mu^2<10^{-7}$ Hartree per electron, otherwise an error is raised. The exchange is NaN at
isolated densities for $\mu\ge100$; these points are evaluated at a density larger by
a relative $10^{-10}$.

## Spin density

`spin_density` is on by default when the numbers of active alpha and beta
electrons differ. The states must have $S=M_S$. A potential $v_s$ coupled to $m$
mixes spins in a determinant CI. For $S=M_S$ the active spin density is a
function of spin-free density matrices,

$$
m_{pq}=\frac{1}{S+1}\Big[(2-\tfrac N2)\gamma_{pq}-\sum_r\Gamma_{prrq}\Big],\qquad
\Gamma_{pqrs}=\sum_{\sigma\tau}\langle p^\dagger_\sigma r^\dagger_\tau s_\tau q_\sigma\rangle ,
$$

so the potential becomes a spin-free operator that commutes with $\hat S^2$. The
states are optimized within their spin, as in a CSF expansion. After each step
the module compares $m$ with the spin density of the CI vector and raises an
error for a wrong spin. It does the same for a state that PySCF's `fix_spin_`
penalty did not bring to the requested spin.

With `spin_density=False` the functional depends on $\rho$ only. This is always
the case for singlets.

## Optimization

At fixed potentials $v_c=\partial E^{sr}/\partial\rho$ and $v_s=\partial E^{sr}/\partial m$
the problem is a CASSCF with long-range integrals and an extra one-body field.
PySCF's one-step solver, or the GPU version, solves it. The potentials are then
updated with DIIS until their norm changes by less than `conv_tol_v` (1e-5).
The fixed point is stationary for $E$. The energy error is quadratic in the
remaining change. Typical runs need 6 to 12 updates.

## State average

The functional is nonlinear in the density, so the energy of one state in an
average needs a definition. The optimized quantity is $E$ above, with the
*averaged* density in $E^{sr}$. It is not the average of state-specific energies.

* `e_states`: eigenvalues of the common linearized Hamiltonian,
  $E_I=\langle I|\hat H^{lr}|I\rangle+E^{sr}[\rho]+\int v_c(\rho_I-\rho)+\int v_s(m_I-m)$.
  Their weighted average is $E$. ORCA calls this CI-DFT.
* `e_states_ss`: $\langle I|\hat H^{lr}|I\rangle+E^{sr}[\rho_I,m_I]$, the default
  state energies of ORCA. They are not variational, and their average is not $E$.

For one state both are equal to `e_tot`. For ethylene the two differ by up to
5.6 mEh, so report which one is used. States of different spin cannot be
averaged.

## Complex-translated MC-PDFT

With the on-top pair density $\Pi=\tfrac12\sum\Gamma_{pqrs}\phi_p\phi_q\phi_r\phi_s$ and
$R=4\Pi/\rho^2$,

$$
\rho_{\alpha,\beta}=\tfrac12\rho(1\pm\zeta),\qquad \nabla\rho_{\alpha,\beta}=\tfrac12\nabla\rho(1\pm\zeta),
\qquad \zeta=\sqrt{1-R}.
$$

Translated functionals (`tLDA`, `tPBE`, `tPBE0`) set $\zeta=0$ where $R>1$. The
complex-translated ones (`ctLDA`, `ctPBE`, `ctPBE0`) keep the imaginary $\zeta$.
LDA and PBE are analytic and even in $\zeta$, so the energy is real and
smooth at $R=1$. LDA correlation is VWN5. The energy is not variational.

`PBE0` is by default $0.75\,E_{\rm PBE}+0.25\,E_{\rm CASSCF}$, as in PySCF.
`hybrid='exchange'` replaces only 25 % of the exchange by that of the
one-particle density matrix, as ORCA does.

## Validation

`tests/test_cas_srdft.py`, 6-31G, $\mu=0.4$ unless noted:

| Check | Result |
|---|---|
| srLDA exchange against the closed form | < 1e-9 |
| functional derivatives, finite differences | < 1e-6 |
| $\mu\to0$: srPBE and srLDA against PBE and PW92 | < 2e-6, < 2e-7 per electron |
| spin-free operator against the projected spin-density operator | < 1e-12 |
| closed-shell determinant against range-separated RKS of PySCF | < 1e-8 Hartree |
| high-spin determinant (O₂) against ROKS | < 1e-8 Hartree |
| CAS(4,4) with $\mu=10^{-5}$ against RKS, natural occupations 2 and 0 | < 1e-8 Hartree |
| CH₂, $\mu=1000$ and 2000: deviation from CASSCF | falls as $1/\mu^2$, limit < 1e-7 Hartree |
| orbital and CI gradient against finite differences, two steps | < 1e-6 (singlet, triplet, averages, srPBE0) |
| H₂ at 12 Å against two atoms, $\rho$-only functional | < 1e-6 Hartree |
| translation and rotation, grid level 5 | < 2e-6 Hartree |
| `t` energies against PySCF MC-PDFT, both states | < 1e-6 Hartree |
| `ct` energy density against polynomial continuation from real $\zeta$ | < 1e-5 |
| GPU against CPU, water and O₂, srLDA and srPBE0: DF CASSCF, exact CASCI | < 1e-7 Hartree |
| GPU exact CASSCF, water, srLDA (single run, not in the tests) | < 1e-10 Hartree |

## Comparison with ORCA 7.0.0

`python -m benchmarks.cas_srdft`, def2-SVP: N₂ CAS(6,6) at 1.6 Å, triplet O₂
CAS(8,6), ethylene CAS(2,2) averaged over three singlets. Differences
(Electrolites − ORCA) in mEh:

| Method | N₂ | O₂ | C₂H₄ | largest C₂H₄ state |
|---|---:|---:|---:|---:|
| srPBE, $\mu=0.4$ | −0.020 | −0.025 | −0.017 | 0.017 |
| srPBE, $\mu=1$ | −0.014 | −0.018 | −0.011 | 0.011 |
| srPBE0, $\mu=0.4$ | −0.015 | −36.96 | −0.013 | 0.013 |
| srLDA, $\mu=0.4$ | 3.759 | 5.068 | 3.618 | 3.624 |
| ctLDA | 0.001 | 0.000 | | |
| ctPBE | −0.021 | −0.026 | | |
| ctPBE0, `hybrid='exchange'` | −0.015 | −77.14 | | |

* **srLDA.** ORCA uses VWN5 as the uniform-gas correlation inside the functional
  of Paziani et al., libxc uses PW92. The energy enters the short-range part with
  the factor $(1+4x)/(1+x)^4$, $x=(0.784949\,r_s\mu)^2$. The difference predicted from
  VWN5 − PW92 with this factor agrees with the observed one within 0.001 mEh for the
  three molecules, and within 0.0003 mEh for Ne at six values of $\mu$ from 0 to 20.
* **srPBE.** For Ne the difference is largest at $\mu=0$ (−0.020 mEh) and vanishes at large
  $\mu$. ORCA's srPBE at $\mu=0$ differs from ORCA's own PBE by 0.036 mEh. The
  offsets are therefore of the size of differences between PBE codes. Which
  constants cause them was not established.
* **Hybrids for open shells.** ORCA uses the exchange of the spin-averaged density
  matrix, $-\tfrac14\mathrm{Tr}\,D\,K[D]$. With this expression the difference of ctPBE0 for
  O₂ becomes −0.019 mEh, and that of srPBE0 −0.019 mEh. Electrolites keeps the spin
  densities, consistent with the semilocal part and with ROKS.
* The state energies of both kinds agree for ethylene.
* ORCA stopped with an error for srDFT when there was no inactive orbital (H₂, Be).
  Water ended in different CASSCF minima in the two programs and was not used.

## Limits

* Energies and one-particle properties only. No nuclear gradients, linear
  response, NEVPT2 or solvent. `sr.mc.nuc_grad_method()` is not the
  gradient of this functional.
* No short-range functional of the on-top density, so ORCA's sr-ctLDA and
  sr-ctPBE are missing.
* No point-group symmetry, no averages over different spins, no second-order
  CASSCF object (`mc.newton()`).
* The orbital–CI coupling through the functional's second derivative is not in
  the solver, only in the outer iteration. Difficult cases may need more cycles.
* With `spin_density` the extra CI operator runs on the host, also for a GPU
  CASSCF. The xc functional is evaluated on the host as well.
* CASSCF with exact integrals on the GPU is slow for small molecules: about 4 min
  for water, against 2 s on the CPU. Plain `casscf_gpu` behaves the same way.
  Use DF there. No speedup was measured.
* DF uses the fitting metric of the long-range operator, as PySCF does for
  range-separated hybrids. The metric is ill conditioned for small $\mu$ and its
  null space is removed. For water CAS(4,4) the DF error stays below 0.06 mEh from
  $\mu=0.001$ to 100.
* Active spaces above CAS(8,6), heavy elements and basis sets above def2-SVP
  were not tested.

## Sources

* A. Savin, in *Recent Developments and Applications of Modern Density Functional
  Theory*, Elsevier 1996, p. 327 (range separation).
* E. Fromager, J. Toulouse, H. J. Aa. Jensen, *J. Chem. Phys.* **126**, 074111 (2007),
  [10.1063/1.2566459](https://doi.org/10.1063/1.2566459).
* E. D. Hedegård, J. Toulouse, H. J. Aa. Jensen, *J. Chem. Phys.* **148**, 214103 (2018),
  [10.1063/1.5013306](https://doi.org/10.1063/1.5013306) (open shells).
* B. Helmich-Paris, E. R. Kjellgren, H. J. Aa. Jensen, *Phys. Chem. Chem. Phys.* **27**,
  15331 (2025), [10.1039/D5CP00881F](https://doi.org/10.1039/D5CP00881F) (state averages).
* S. Paziani, S. Moroni, P. Gori-Giorgi, G. B. Bachelet, *Phys. Rev. B* **73**, 155111 (2006),
  [10.1103/PhysRevB.73.155111](https://doi.org/10.1103/PhysRevB.73.155111).
* E. Goll, H.-J. Werner, H. Stoll, *Phys. Chem. Chem. Phys.* **7**, 3917 (2005),
  [10.1039/B509242F](https://doi.org/10.1039/B509242F), and *Chem. Phys.* **329**, 276 (2006),
  [10.1016/j.chemphys.2006.05.020](https://doi.org/10.1016/j.chemphys.2006.05.020).
* G. Li Manni et al., *J. Chem. Theory Comput.* **10**, 3669 (2014),
  [10.1021/ct500483t](https://doi.org/10.1021/ct500483t).
* G. L. S. Rodrigues, M. Scott, M. G. Delcey, *J. Phys. Chem. A* **127**, 9381 (2023),
  [10.1021/acs.jpca.3c05663](https://doi.org/10.1021/acs.jpca.3c05663) (complex translation).
* ORCA 7.0 manual, section 3.21.

The articles themselves were not consulted. The definitions follow the ORCA
manual, the functionals are those of libxc.
