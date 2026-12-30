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
print(sr.translated()['e_states_ss'])            # sr-ctPBE

mc = mcscf.CASSCF(mf, 6, 8).run()
print(ct_mcpdft.energy(mc, 'ctPBE')['e_tot'])
print(ct_mcpdft.ci_energies(mc, 'ctPBE')[0])     # CI-ctPBE
```

* `mc` may be a PySCF object or one from `electrolites.casscf_gpu`, with exact
  or density-fitted integrals, and with `state_average_(weights)` or
  `state_specific_(k)`.
* `xc` is `srLDA`, `srPBE` or `srPBE0`. The default $\mu$ is 0.4 bohr⁻¹.
* `sr.mc` is the long-range CAS object in the final potentials. Its raw `e_tot`
  counts the potentials linearly and is not the energy.
* `sr.gradient()` returns the orbital and CI gradient of the full functional,
  `sr.energy(mo, ci)` its value at any point, `sr.dip_moment()` the dipole.
* `sr.nuc_grad_method().kernel()` returns the [analytical nuclear
  gradient](M4_CAS_SRDFT_GRAD.md) of the stationary CASSCF functional
  `sr.e_tot`, including the motion of the short-range quadrature.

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
  correlation functional of Paziani et al. The article builds it on the
  Perdew–Wang energy $\varepsilon_c$, the default `correlation='PW92'`. ORCA uses
  `'VWN5'`. The energy enters the short-range part with $(1+4u)/(1+u)^4$,
  $u=(0.784949\,r_s\mu)^2$, which follows from Eq. (26) of the article.
  **srPBE**: the functional of Goll,
  Werner and Stoll (GWS) in its open-shell form of 2006. Both are evaluated by
  libxc. The constants of srPBE are listed below.
* **srPBE0** replaces 25 % of the short-range exchange by
  $-\tfrac12\sum_\sigma\mathrm{Tr}\,D_\sigma K^{sr}[D_\sigma]$ of the one-particle
  density matrix (`exchange='spin'`, consistent with the semilocal part and with
  ROKS). `exchange='spinfree'` uses $-\tfrac14\mathrm{Tr}\,D\,K^{sr}[D]$, Eq. (11) of
  Helmich-Paris et al. and the form in ORCA. It is the same for a singlet and
  37 mEh higher for triplet O₂.

**Constants of srPBE.** The gradient coefficient of exchange is that of PBE times
$b^T(\tilde\mu)/b^T(0)\cdot e^{-19\tilde\mu^2}$ with $\tilde\mu=\mu/2k_F$. That of
correlation is $\beta(\mu)=\beta\,(\varepsilon_c^{sr}/\varepsilon_c)^{2.78}$, with the
spin-polarized uniform-gas energies of Paziani et al. in the ratio and in $A$. A test
writes out the published equations independently. Two points of the articles need care:

* The article of 2005 has the exponent 2.83, fitted for the closed-shell VWN-based
  srLDA. The article of 2006 refits it to 2.78 for the correlation energy of Paziani
  et al. The value 2.78 is therefore the right one here, also for closed shells. With 2.83 the
  srPBE energies of Ne, N₂ and O₂ would be 1.0 to 2.2 mEh lower ($\mu$ = 0.4 and 1).
* Both articles print $\kappa=0.840$ and call it the original PBE value. That value is
  0.804, so the digits are most likely interchanged. libxc, this module and, judging
  by the comparison below, ORCA use 0.804. The printed number would lower the energies
  by 4.6 to 8.6 mEh.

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
electrons differ. The states must have $S=M_S$, as Hedegård et al. require for the
spin density in an approximate functional. A potential $v_s$ coupled to $m$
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
penalty did not bring to the requested spin. PySCF only raises the energy of such a
state (by 0.4 Hartree for a triplet), so it can converge as an excited "singlet".
A larger `shift` in `fix_spin_` helps. `ct_mcpdft` makes the same check.

With `spin_density=False` the functional depends on $\rho$ only. This is always
the case for singlets.

## Optimization

At fixed potentials $v_c=\partial E^{sr}/\partial\rho$ and $v_s=\partial E^{sr}/\partial m$
the problem is a CASSCF with long-range integrals and an extra one-body field.
PySCF's one-step solver, or the GPU version, solves it. The potentials are then
updated with DIIS until their norm changes by less than `conv_tol_v` (1e-5).
If the DIIS eigensolver raises a linear algebra error on a finite matrix,
the potential update uses a singular value decomposition of the same
augmented system with the same absolute cutoff of 1e−14. Both orbital
and potential convergence checks still apply.
The fixed point is stationary for $E$. The energy error is quadratic in the
remaining change. Typical runs need 6 to 12 updates.

The [eight-residual example](../benchmarks/data/cas_srdft_diis.json) comes
from the fitted water srPBE0 case on an A100. The 9 × 9 augmented
matrix is finite and symmetric. Its two smallest absolute eigenvalues
are about 8e−21 and 4.4e−16, followed by 1.07e−13. On the validation
system SciPy's default `evr` driver raises `LinAlgError: Internal Error.`
on the saved matrix alone. The `ev`, `evd` and `evx` drivers each give
a maximum eigenvector residual below 1.4e−15. SVD gives a maximum
residual below 5e−16 for the constrained system. This isolates a
factorization failure on this installation. The tests also force that
failure at every potential update and compare the converged energy
and nuclear gradient.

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

The two definitions are the CI-srDFT and SA-CAS-srDFT energies of Helmich-Paris et
al. (Sec. 2.4), who also optimize the functional of the averaged density.

## On-top functionals: sr-ct and CI-ct

`sr.translated()` replaces $E_{xc}^{sr}[\rho,m]$ by the translated functional
$E_{xc}^{sr}[\rho,\Pi]$ (next section) for the converged orbitals and states: sr-ctLDA,
sr-ctPBE, sr-ctPBE0, or sr-tLDA etc. with `complex_translation=False`. As in the
article, the optimization itself uses $\rho$ and $m$. The energies are not variational.

* `e_states_ss`: from $\rho_I$ and $\Pi_I$ of every state.
* `e_states`, `ci`: CI-sr-ct. The functional is linearized about the averaged densities,

$$
\hat H=\hat H^{lr}+E^{sr}[\bar\rho,\bar\Pi]+\int\frac{\partial E^{sr}}{\partial\rho}(\hat\rho-\bar\rho)
+\int\frac{\partial E^{sr}}{\partial\Pi}(\hat\Pi-\bar\Pi),
$$

and diagonalized in the whole active space. The states are orthogonal.
$\hat\Pi$ adds the two-body term $\int(\partial E/\partial\Pi)\phi_t\phi_u\phi_v\phi_w$.
`ct_mcpdft.ci_energies` does the same for MC-PDFT (CI-ctLDA, CI-ctPBE, CI-ctPBE0).

The exact exchange of these energies is the spin-free one. The linearized hybrid
takes `hybrid='mcscf'` or `'spinfree'`.

libxc has no complex arguments, so the short-range functionals are written out in
`ct_mcpdft`, from Paziani et al. for the correlation and from the definitions in
libxc for GWS. For real $\zeta$ they agree with libxc to 5e-9 per electron. The
derivatives are Cauchy integrals on small circles. The GWS correlation
contains $(\varepsilon_c^{sr}/\varepsilon_c)^{2.78}$. The ratio turns negative only for
$R>5$ at densities below 1e-6, where its power is set to zero.

## Complex-translated MC-PDFT

With the on-top pair density $\Pi=\tfrac12\sum\Gamma_{pqrs}\phi_p\phi_q\phi_r\phi_s$ and
$R=4\Pi/\rho^2$,

$$
\rho_{\alpha,\beta}=\tfrac12\rho(1\pm\zeta),\qquad \nabla\rho_{\alpha,\beta}=\tfrac12\nabla\rho(1\pm\zeta),
\qquad \zeta=\sqrt{1-R}.
$$

Translated functionals (`tLDA`, `tPBE`, `tPBE0`; Li Manni et al., Eq. 11) set
$\zeta=0$ where $R>1$. The
complex-translated ones (`ctLDA`, `ctPBE`, `ctPBE0`) keep the imaginary $\zeta$.
LDA and PBE are analytic and even in $\zeta$, so the energy is real and
smooth at $R=1$ (Rodrigues et al.). The gradient of $\Pi$ is neglected, as in both articles.
LDA correlation is VWN5. The energy is not variational.

`PBE0` is by default $0.75\,E_{\rm PBE}+0.25\,E_{\rm CASSCF}$, as in PySCF.
`hybrid='exchange'` replaces only 25 % of the exchange by that of the alpha and beta
density matrices, `hybrid='spinfree'` by $-\tfrac14\mathrm{Tr}\,D\,K[D]$, as in the
article and in ORCA.

## Validation

`tests/test_cas_srdft.py`, 6-31G, $\mu=0.4$ unless noted:

| Check | Result |
|---|---|
| srLDA exchange against the closed form | < 1e-9 |
| srPBE against the equations of Goll et al., spin polarized, $\mu$ = 0.1 to 3 | < 1e-12 per electron |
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
| VWN5 and spin-free exchange: limits, derivatives, orbital gradient | < 1e-6, gradient < 1e-4 |
| short-range functionals for real $\zeta$ against libxc, $\mu$ = 0.05 to 20 | < 5e-9 per electron |
| their continuation to imaginary $\zeta$ | < 1e-5 |
| sr-ct = parent functional for a closed-shell determinant; sr-ctLDA also for high spin | < 1e-7 Hartree |
| CI-ct Hamiltonian against finite differences of the energy along a CI rotation | < 1e-6 |
| CI-sr-ct in a complete singlet space: mean energy = functional of the average | < 1e-9 Hartree |
| sr-ct, CI-sr-ct and CI-ct on the GPU against the CPU | < 1e-6 Hartree |
| GPU against CPU, water and O₂, srLDA and srPBE0: DF CASSCF, exact CASCI | < 1e-7 Hartree |
| GPU exact CASSCF, water, srLDA (single run, not in the tests) | < 1e-10 Hartree |

### Published MC-PDFT values

Singlet-triplet splittings of Rodrigues et al., cc-pVDZ, CAS(2,2), as errors against the
reference of the article (kcal/mol, here / published). Atoms need no geometry. For the
molecules experimental distances were assumed (O₂ 1.208, OH⁺ 1.029, NH 1.036, NF 1.317 Å).

| System | CASSCF | tPBE | ctPBE |
|---|---:|---:|---:|
| O | 6.05 / 6.1 | −14.8 to −15.4 / −15.1 | −1.68 / −1.7 |
| C | 7.29 / 7.3 | −6.2 to −6.4 / −6.3 | 3.55 / 3.6 |
| Si | 7.72 / 7.7 | −3.7 / −3.7 | 2.04 / 2.0 |
| O₂ | 7.18 / 7.1 | −6.4 / −6.7 | 0.68 / 0.6 |
| OH⁺ | 4.11 / 4.1 | −17.7 / −17.5 | −2.93 / −2.9 |
| NH | 7.00 / 7.0 | −10.2 / −10.3 | 1.03 / 1.0 |
| NF | 7.40 / 7.5 | −13.2 / −13.6 | −2.90 / −2.8 |

ctPBE agrees within 0.1. tPBE has a kink at $R=1$. Its energy for the open-shell singlets depends on
the grid and on the orientation of the orbitals by up to 0.6 kcal/mol, with PySCF as
well (both codes give the same energy for the same state and grid). ctPBE does
not change to 0.001.

The LDA values of the article are 0.5 to 1.7 kcal/mol lower than ours. For O, C and Si tLDA
with the RPA form of VWN (libxc `VWN_RPA`, in PySCF) gives −17.0, −8.1 and −5.5 against
−16.8, −8.2 and −5.5. The article only writes LSDA, so it most likely uses that form.
The LDA energies here use VWN5, as ORCA does, and are not comparable digit by digit.

tPBE excitation energies of Li Manni et al., cc-pVTZ, valence active space, in eV. The
values for N, O and O⁺ are those of the correction of 2015. The original values are
0.0 to 0.3 eV lower for nonsinglet states because of a program error.

| | Be ¹S→³P | C ³P→¹D | N⁺ ³P→¹D | O ³P→¹D | N ⁴S→²D | O⁺ ⁴S→²D |
|---|---:|---:|---:|---:|---:|---:|
| here | 2.57 | 1.06 | 1.51 | 1.31 | 2.06 | 2.79 |
| published | 2.6 | 1.1 | 1.5 | 1.3 | 2.1 | 2.8 |

## Comparison with ORCA 7.0.0

`python -m benchmarks.cas_srdft`, def2-SVP: N₂ CAS(6,6) at 1.6 Å, triplet O₂
CAS(8,6), ethylene CAS(2,2) averaged over three singlets. Differences
(Electrolites − ORCA) in mEh, with `correlation='VWN5'`, `exchange='spinfree'` and
`hybrid='spinfree'`:

| Method | N₂ | O₂ | C₂H₄, three states |
|---|---:|---:|---:|
| srLDA, $\mu=0.4$ (total) | 0.001 | 0.000 | 0.001 |
| srPBE, $\mu=0.4$ (total) | −0.020 | −0.025 | −0.017 |
| srPBE, $\mu=1$ (total) | −0.014 | −0.018 | −0.011 |
| srPBE0, $\mu=0.4$ (total) | −0.015 | −0.019 | −0.013 |
| ctLDA | 0.001 | 0.000 | 0.000 |
| ctPBE | −0.021 | −0.026 | −0.019 |
| ctPBE0 | −0.015 | −0.019 | −0.014 |
| CI-ctLDA | 0.001 | 0.000 | 0.000 to 0.001 |
| CI-ctPBE | −5.99 | −1.25 | 2.85, −3.53, 0.62 |
| CI-ctPBE0 | −13.25 | −1.80 | 2.52, −3.52, 0.95 |
| sr-ctLDA, $\mu=0.4$ | −0.068 | −0.060 | −0.094 to −0.096 |
| sr-ctPBE, $\mu=0.4$ | −0.091 | −0.089 | −0.117 to −0.119 |
| sr-ctPBE, $\mu=1$ | −0.71 | −0.72 | −0.91 to −0.94 |
| sr-ctPBE0, $\mu=0.4$ | −0.069 | −0.065 | −0.088 to −0.090 |

CI-sr-ct differs like sr-ct, within 0.007 mEh. The linearized srLDA and srPBE energies
of ethylene agree like the state energies.

* **srLDA.** With the default PW92 the differences are 3.8, 5.1 and 3.6 mEh. VWN5
  removes them, for Ne to 0.0002 mEh at six values of $\mu$ from 0 to 20.
* **srPBE.** The offset comes from the gradient coefficient of exchange,
  $b=\beta\pi^2/3=0.2195149727$ here and in libxc. With the rounded $b=0.21951$ the
  difference for Ne falls from −0.020 to −0.001 mEh ($\mu=0$), and from −0.018 to
  −0.001 ($\mu=0.4$). Goll et al. print the rounded value.
* **CI-ctPBE and CI-ctPBE0.** A [potential-by-potential control](M4_CI_CT_MCPDFT.md#which-potential-changes-the-comparison)
  isolates the contribution of the correlation derivative with respect to $R$,
  including its chain rule in the density potential. Omitting that contribution
  and using the printed PBE and PW92 coefficients reproduces all ten energies
  above within 0.78 µEh. The published equation and an independent reconstruction
  from nonlinear ensemble energies support keeping the full derivative.
* **sr-ct.** For one determinant $\Pi=2\rho_\alpha\rho_\beta$, so sr-ctPBE must be srPBE for a
  closed shell. ORCA deviates for Ne by 0.03 mEh ($\mu=0.4$), 0.25 (1) and −3.9 (20).
  sr-ctLDA must also be srLDA for a high-spin determinant. ORCA deviates by 0.04 to
  0.70 mEh for N and O₂. Electrolites fulfils both within 1e-7 Hartree. The origin in
  ORCA was not found.
* **Hybrids for open shells.** With the spin-resolved exchange, srPBE0 differs by
  −36.96 and ctPBE0 by −77.14 mEh for O₂.
* ORCA stopped with an error for srDFT when there was no inactive orbital (H₂, Be).
  Water ended in different CASSCF minima in the two programs and was not used.

## Limits

* [ct-MC-PDFT response](M4_CT_MCPDFT_GRADIENTS.md) covers isolated roots
  of a CASSCF reference, including individual roots of fixed-weight
  averages. [CI-ct response](M4_CI_CT_MCPDFT.md) covers isolated eigenstates
  of the full-space linearization. Real translated gradients remain open.
* Short-range gradients require variational CAS-srDFT with optimized orbitals.
  Use `sr.nuc_grad_method()` for the fixed-weight functional and
  [state response](M4_CAS_SRDFT_ROOTS.md) for isolated roots of either energy
  definition. The raw `sr.mc` holds a linearized Hamiltonian. Frequency-dependent
  response, NEVPT2 and solvent remain outside scope.
* No variational optimization with the on-top density. Linearized energies need a
  ground state or a state average, not `state_specific_`.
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
  [10.1021/ct500483t](https://doi.org/10.1021/ct500483t), corrected in **12**, 458 (2016),
  [10.1021/acs.jctc.5b01182](https://doi.org/10.1021/acs.jctc.5b01182).
* G. L. S. Rodrigues, M. Scott, M. G. Delcey, *J. Phys. Chem. A* **127**, 9381 (2023),
  [10.1021/acs.jpca.3c05663](https://doi.org/10.1021/acs.jpca.3c05663) (complex translation).
* ORCA 7.0 manual, section 3.21.

The definitions of the state energies, the on-top functionals and the spin-free
exchange follow Helmich-Paris et al. The preprints of Paziani et al.
([cond-mat/0601343](https://arxiv.org/abs/cond-mat/0601343)) and Hedegård et al.
([1711.03882](https://arxiv.org/abs/1711.03882)) were used for the correlation energy
and the spin density. The functional was compared with both articles of Goll et al.
The on-top density, the ratio $R$ and both translations were compared with Li Manni et
al. and Rodrigues et al. We checked the continuation to complex $\zeta$ against
[Eqs. (S3)–(S15) of the supporting information](https://doi.org/10.1021/acs.jpca.3c05663.s001).
The [partial derivative checks](M4_CT_MCPDFT_GRADIENTS.md#independent-scalar-and-real-spin-limits)
include a high-precision reference for both sides of $R=1$.
