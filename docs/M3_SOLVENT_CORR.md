# Correlation methods in a polarizable continuum

`electrolites.solvent_corr` adds C-PCM, COSMO, IEF-PCM and SS(V)PE solvation to MP2,
double hybrids, orbital-optimized MP2, RPA, CCSD, CCSD(T) and the methods of
`cc_family` (roadmap item C06). `eda_nocv` accepts PCM references. CASSCF and
NEVPT2 are described in `M3_CAS_CPCM.md`. The cavity, the surface charges and
their derivatives are those of PySCF, or of GPU4PySCF for a GPU reference.
SMD is available with GPU4PySCF references only.

## Usage

```python
from pyscf import dft, gto, scf
from pyscf.solvent.pcm import PCM
from electrolites import solvent_corr as sc

mol = gto.M(atom='O 0 0 0; H .1 .75 .52; H 0 -.78 .6', basis='def2-svp', verbose=0)
pcm = PCM(mol)
pcm.set(method='IEF-PCM', eps=78.3553, surface_discretization_method='ISWIG')
mf = scf.RHF(mol).PCM(pcm).run(conv_tol=1e-11)

mp2 = sc.MP2(mf, frozen=1, kappa=1.1).run()        # also c_os, c_ss, sigma, sigma2
print(mp2.e_tot, mp2.gradient(), mp2.make_rdm1())
dh = sc.double_hybrid(mol, 'B2PLYP', pcm).run()
print(dh.e_tot, dh.gradient(grid_response=True))
oo = sc.OOMP2(mf, kappa=1.45).run()
rpa = sc.RPA(dft.RKS(mol, xc='pbe').PCM(pcm).run()).run()
print(oo.gradient(), rpa.gradient())

cc = sc.CCSD(mf, scheme='ptes', frozen=1).run()    # 'pte', 'pte(s)', 'ptes', 'pted'
print(cc.e_tot, cc.e_solvent, cc.ccsd_t(), cc.e_tot)
print(sc.cc_family(mf, 'qcisd(t)', frozen=1).e_tot)
```

`in_field(mf)` returns a vacuum mean field with the converged reaction field in
its core Hamiltonian. It has the total energy and the orbitals of `mf`. Other
modules that take a mean-field object can use it, and then give PTE energies.
`cc_triples` was tested in this way.

## Equations

For the total AO density $D$, the polarization energy of a linear continuum is

$$G[D]=\tfrac12\,\varphi[D]^T Q\,\varphi[D],\qquad
V[D]=\frac{\partial G}{\partial D},\qquad V[D+d]=V[D]+B[d],$$

where $\varphi$ is the potential of nuclei and electrons on the cavity surface, and
$Q$ is the symmetrized response matrix. The reference is stationary for
$E_\mathrm{SCF}[D_0]+G[D_0]$. Let $\gamma$ be the correlation density, that is, the
difference from $D_0$. The solvated CC Lagrangian (ORCA manual, eqs 2.91–2.108) is

$$L=E_0+G[D_0]+\langle(1+\Lambda)e^{-T}H_N(V[D_0])\,e^{T}\rangle
+\tfrac12\mathrm{Tr}\,\gamma B[\gamma].$$

The first three terms are PTE: the vacuum method with the reference orbitals and
a Fock matrix that contains $V[D_0]$. The schemes differ in the last term. The singles
density $\gamma_S$ has the elements $\gamma_{ia}=\gamma_{ai}=\tfrac12 t_i^a$ per spin,
so its interaction with an operator $V$ is $\sum_{ia}V_{ia}t_i^a$.

| Scheme | Amplitude equations | Energy beyond PTE | ORCA 7 |
|---|---|---|---|
| `pte` | field $V[D_0]$ | none | `CPCMccm 0` |
| `pte(s)` | field $V[D_0]$ | $\tfrac12\mathrm{Tr}\,\gamma_S B[\gamma_S]$ | `CPCMccm 1` |
| `ptes` (default) | $V[D_0]+\tfrac12B[\gamma_S]$ | $\tfrac12\mathrm{Tr}\,\gamma_S B[\gamma_S]$ | `CPCMccm 2` |
| `pted` | $V[D_0]+B[\gamma]$, for $T$ and $\Lambda$ | $\tfrac12\mathrm{Tr}\,\gamma B[\gamma]$ | not available |

`pted` makes $L$ stationary for $T$ and $\Lambda$ at fixed orbitals. The factor ½ in
`ptes` follows from the approximation of the manual, which keeps only one of
the two densities in the Lagrange multiplier equation. (T) uses the amplitudes
of the scheme and the orbital energies of the reference field.

The manual defines these schemes for CCSD only. ORCA replaces them by PTE for
QCISD and CEPA, and prints a warning. `cc_family` therefore uses PTE.

**MP2, double hybrids and RPA** use the field of the reference (PTE).
The energies are $E_\mathrm{SCF}+G[D_0]+E_2$, and
$E_\mathrm{HF}[D_0]+G[D_0]+E_c^\mathrm{RPA}$. The response of the solvent to the relaxed
density $P$ is part of the Z-vector equation, through $B$ in the orbital Hessian.
**OO-MP2** minimizes $E_\mathrm{HF}[C]+G[D_\mathrm{ref}]+E_2[C]$, where
$D_\mathrm{ref}$ is the density of the optimized determinant. The gradient contains

$$\frac{\partial}{\partial x}\left(G[D_0]+\mathrm{Tr}\,P\,V[D_0]\right)
=g(D_0)+\tfrac12\left[g(D_0+P)-g(D_0-P)\right],\qquad g(D)=\frac{\partial G[D]}{\partial x},$$

at fixed AO density matrices. This is exact because $G$ is quadratic, and it uses only
the existing PCM gradient, with all derivatives of the cavity.

**EDA-NOCV** uses SCF densities in solution. Electrostatic, Pauli and orbital
terms are evaluated with the vacuum functional. The additional term is

$$\Delta E_\mathrm{solv}=G_{AB}-\sum_X G_X .$$

With counterpoise correction, ghost atoms keep their cavity spheres. This is the
definition of ORCA (`Delta CPCM Dielectric`). `solvent_components` splits the
term into the promolecule, Pauli and orbital steps.

## Supported range

| Method | References | Results in solution |
|---|---|---|
| MP2, SCS, κ/σ/σ² regularized | RHF, UHF | energy, relaxed density, gradient |
| Double hybrids (`dhdft` list or own) | RKS, UKS | energy, relaxed density, gradient |
| OO-MP2, also regularized | RHF, UHF | energy, relaxed density, gradient |
| RPA, σ-functionals as in `rpa` | RHF, UHF, RKS, UKS | energy, relaxed density, gradient |
| CCSD, (T) | RHF, UHF | energy; unrelaxed density for `pte`, `pted` |
| `cc_family` methods | RHF, UHF | PTE energy |
| EDA-NOCV | as in `M3_EDA_NOCV.md` | energy terms |

CPU references use PySCF for CC, with exact integrals or a fitting basis
(`auxbasis`). GPU references use `dfccsd` and `dfuccsd`, always with fitted integrals.
SMD adds its nonelectrostatic energy and gradient once, to the reference.

## Validation

`tests/test_solvent_corr.py` uses these references:

| Check | Largest deviation allowed |
|---|---|
| PTE of CCSD(T), MP4, QCISD(T), CEPA(0), CISD, RPA, κ-MP2 against vacuum runs in the explicit Gaussian surface charges (PySCF QM/MM), RHF and UHF | 1e-8 Eh |
| `pte`, `pte(s)`, `ptes` of H₄ against CCSD built from Fock-space matrices | 3e-9 Eh |
| `pted` of HeH⁺ against full CI with a self-consistent field (`cas_pcm`), C-PCM and IEF-PCM | 1e-8 Eh |
| `pted` density against energy derivatives (two steps, extrapolated), RHF and UHF | 2e-7 |
| Gradients of six method and reference pairs against finite differences, steps 0.004 and 0.002 Bohr, extrapolated | 1e-8 Eh/Bohr |
| Relaxed dipoles of B2PLYP, RPA and OO-MP2 against finite fields (two steps, extrapolated) | 1e-6 a.u. |
| ε = 1 against vacuum; RHF against UHF | 1e-8 Eh |
| H₂⁺ in solution: zero MP2 energy, SCF gradient | 1e-12 Eh, 1e-7 Eh/Bohr |
| Two distant LiH molecules, correlation energy | 1e-7 Eh |
| EDA sum rule; solvent term from separate SCF runs | 1e-9, 1e-7 Eh |

The KS gradients in these tests include the grid response (`grid_response=True`,
CPU only). Without it, the usual grid error of the KS gradient remains.

The GPU tests compare all methods with the CPU results (1e-7 Eh and 1e-6 Eh/Bohr),
and the SMD MP2 gradient with finite differences (1e-6 Eh/Bohr).

### ORCA 7.0.0

`python -m benchmarks.solvent_corr` compares with stored ORCA values for H₂O and
NH₂ (def2-SVP, all electrons, ε = 78.3553), and for the water dimer. The default surfaces differ.
ORCA uses 110 points on H, 194 points on N and O, and the potential of point charges.
PySCF uses one number of points for all atoms, and the potential of
Gaussian charges. The benchmark rebuilds the ORCA surface for PySCF, so the numbers
below are for the same cavity. Differences are this work minus ORCA, in Hartree.

| Quantity | H₂O | NH₂ |
|---|---:|---:|
| CCSD, `pte` / `pte(s)` / `ptes` | −9e-10 / −9e-10 / 1e-10 | 7e-10 / 3e-10 / 1e-10 |
| CCSD(T), same schemes | −4e-10 / −4e-10 / 2e-10 | 7e-10 / 7e-10 / 2e-10 |
| QCISD(T), PTE | −4e-10 | 7e-10 |
| MP2 | −3e-10 | −2e-9 |
| RPA@PBE | 2e-9 | 2e-9 |
| κ-MP2, κ = 1.1 | −3e-10 | 3.2e-4 (vacuum 3.2e-4) |
| OO-RI-MP2 | −5e-8 (vacuum −6e-8) | −4e-8 (vacuum −5e-8) |
| B2PLYP | −6e-7 (vacuum −6e-7) | 2e-7 (vacuum 2e-7) |

The explicit solvent terms of H₂O are −3.138e-6 (`pte(s)`), −3.284e-6 (`ptes`) and
−2.165e-5 Hartree (`pted`). The first two agree with ORCA to 3e-10.

* The κ-MP2 difference for NH₂ and the OO-MP2 differences are also present in vacuum.
  `M3_OOMP2.md` explains them.
* The B2PLYP differences are the same in vacuum, where the KS energies of H₂O
  differ by 5.6e-7. Larger grids change the energy here by less than 1e-8.
  The remaining grid error of ORCA was not determined.
* Finite-difference slopes on the ORCA surface along one random direction agree with the analytic
  gradients of ORCA within 2e-6 Eh/Bohr for MP2 and RPA, and within 6e-6 for B2PLYP.
* EDA of the water dimer: every HF term agrees within 1.2e-8, and every PBE term
  within 7e-7 Hartree. The solvent terms are 0.0023347 (HF) and 0.0015928 Hartree (PBE).

## Limits

* No CC gradients in solution. No densities for `pte(s)` and `ptes`. No
  density-coupled scheme for methods other than CCSD.
* No ROHF reference, no DLPNO method, and no nonequilibrium solvation.
* The one-electron SCF class of PySCF ignores the solvent and is refused. Use
  `scf.uhf.UHF(mol).PCM()`.
* SMD is refused for CPU references and in EDA-NOCV.
* The total energy of distant fragments in C-PCM is not exactly additive, because
  the charge of the cavity surface is not exactly zero. This is a property of the reference.
* Molecules with more than six atoms, heavy elements and strongly correlated
  cases were not tested. σ-functionals were not tested in solution.

## Sources

* ORCA 7.0 manual, sections "Implicit Solvation in Coupled-Cluster Methods" (eqs
  2.91–2.108) and "Energy Decomposition Analysis". The equations here come from the manual
  and from the derivative of $G$.
* The manual cites these articles. They were not read:
  R. Cammi, *J. Chem. Phys.* **2009**, 131, 164104, [10.1063/1.3245400](https://doi.org/10.1063/1.3245400);
  M. Caricato, *J. Chem. Phys.* **2011**, 135, 074113, [10.1063/1.3624373](https://doi.org/10.1063/1.3624373);
  M. Garcia-Ratés, U. Becker, F. Neese, *J. Comput. Chem.* **2021**, 42, 1959,
  [10.1002/jcc.26726](https://doi.org/10.1002/jcc.26726).
