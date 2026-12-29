# M6: DKH2, ZORA, finite nuclei and picture change (B01, B02)

`electrolites.scalar_rel` replaces the one-electron Hamiltonian of a molecular HF or KS
calculation by a scalar-relativistic one. It works with PySCF and GPU4PySCF
RHF, UHF, ROHF, GHF and the matching KS classes. Two-electron integrals stay
nonrelativistic, as in the usual one-electron DKH and X2C methods.

```python
from electrolites.scalar_rel import scalar_relativistic, contact_density
from electrolites import efg_hfc

mol = gto.M(atom='Br 0 0 0; H 0 0 1.42', basis='cc-pvdz-dk',
            nucmod=gto.mole.dyall_nuc_mod)          # finite nuclei, optional
mf = scalar_relativistic(scf.RHF(mol), 'dkh2').run()
mf.dip_moment()                   # picture-change corrected
mf.Gradients().kernel()           # analytic nuclear gradient
contact_density(mf, atoms=[0])    # electrons per bohr^3
efg_hfc.efg(mf, atoms=[0])        # EFG, C_Q and 57Fe splitting
```

| option | meaning |
|---|---|
| `method` | `'dkh2'` (default), `'dkh1'`, `'zora'`, `'x2c'` (sfX2C1e), `'nr'` |
| `potential` | ZORA only: `'model'` (default), `'sap'` or `'nuclear'` |
| `one_centre` | relativistic correction from atomic blocks only |
| `light_speed` | default is PySCF's 137.03599967994 |
| `grid` | ZORA only: radial and angular points per atom, default (300, 302) |

`'nr'` is the nonrelativistic Hamiltonian. It adds finite nuclei to GPU4PySCF, which
stops at them otherwise.

## Equations

Atomic units are used. Let $T$ be the kinetic matrix over the uncontracted basis,
$V$ the nuclear potential and $W_{ij}=\langle\nabla_i|\cdot V|\nabla_j\rangle$ its
$pVp$ form. DKH and X2C work in the orthonormal eigenbasis of $T$, where $p^2=2T$
is diagonal. This basis also supplies the resolution of the identity. The result is
contracted afterwards.

**DKH.** With

```math
E=c\sqrt{p^2+c^2},\qquad A=\sqrt{\frac{E+c^2}{2E}},\qquad B=\frac{cA}{E+c^2},
```

the first-order Hamiltonian and the odd term are

```math
h_1=E-c^2+AVA+BWB,\qquad O=BWp^{-1}A-AVpB .
```

The second-order rotation $y$ solves $Ey+yE=O$ and gives

```math
h_2=h_1+\tfrac12\left(yO^T+Oy^T\right).
```

**sfX2C1e.** The positive-energy solutions $(C_L,C_S)$ of the spin-free modified Dirac
matrix $D$ in the same basis give $X=C_SC_L^{-1}$ and $R=(1+X^TX)^{-1/2}$. Then
$h=U^TDU$ with $U=(R,XR)$.

**ZORA.** The kinetic energy is replaced by

```math
T^{\mathrm{ZORA}}_{ij}=\int \nabla\chi_i\cdot\nabla\chi_j\,
\frac{c^2}{2c^2-\tilde V}\,d\mathbf r .
```

The difference from the nonrelativistic $T$ is integrated numerically. The steep functions
of the basis test the radial grid, and a grid that is too small raises an error.
A matrix formula, $T(T-\tilde W/4c^2)^{-1}T$, was tried first and rejected: its resolution
of the identity is off by 0.10 Eh for uncontracted HBr.

The denominator potential $\tilde V$ has to be chosen:

- `'model'`: the model potential of van Wüllen (1998), see below.
- `'sap'`: nuclei plus the superposition of atomic potentials that PySCF ships as
  `sapgrasplarge` (four-component atomic calculations, fitted to Gaussians). It contains the
  exchange potential of each atom, which reaches into the neighbouring atoms. In HBr `'sap'` misses X2C by
  0.02 bohr in the bond length and by 0.2 eV in the proton affinity of Br⁻ (table below).
  It was the default before `'model'` was added.
- `'nuclear'`: nuclei only. The core is too relativistic. Use it for comparisons.

Absolute ZORA energies depend on the choice. Compare only energies of one choice.

**Model potential.** Each atom has a fixed spherical density that integrates to its nuclear charge,

```math
\tilde\rho(\mathbf r)=\sum_A\sum_i c_{iA}\left(\frac{\alpha_{iA}}{\pi}\right)^{3/2}
e^{-\alpha_{iA}|\mathbf r-\mathbf R_A|^2},\qquad \sum_i c_{iA}=Z_A ,
```

```math
\tilde V(\mathbf r)=\sum_A\left[-\frac{Z_A}{r_A}
+\sum_i c_{iA}\frac{\mathrm{erf}(\sqrt{\alpha_{iA}}\,r_A)}{r_A}\right]
+V_{xc}^{\mathrm{LDA}}[\tilde\rho](\mathbf r),
```

with Slater exchange and VWN5 correlation, not spin-polarized. The exchange-correlation potential is
that of the summed density, so distant atoms do not contribute. $\tilde V$ does not
depend on the charge, the spin state or the functional of the calculation.

*The densities are ours.* The article gives the recipe but no coefficients. The module
`electrolites._zora_density` follows the recipe for H to Lr:

1. Spherical, neutral, spin-restricted atom in its ground configuration, BP86, uncontracted
   Gaussians on a radial grid. The ZORA kinetic energy uses the Coulomb and LDA potential of
   the actual density in every iteration.
2. Fit to s Gaussians with exponents of at least 0.1 and the correct charge, with minimal
   error in the Coulomb norm. The article optimizes the exponents. Here they are
   $0.1\cdot1.6^k$, with 14 to 50 functions.

The result is stored in `electrolites/data/zora_model_density.json`, and
`python -m electrolites._zora_density` writes it again in about one minute. The fit error is below
1e-4 Eh, the value of the article, except for K, Rb, Cs, Ba, Fr and Ra (1e-4 to 4e-4 Eh). There the
lower limit of the exponents cuts the diffuse s shell.

**One centre.** With `one_centre=True` the relativistic correction is computed in each atomic
block, with the potential of that atom only, and added to $T+V$. It does not depend on the
geometry, so its matrices add nothing to the nonrelativistic gradient expression. Do not mix these energies with full ones.

**Finite nuclei** follow `mol.nucmod`: a Gaussian charge distribution with exponent $\zeta$ and
$\langle r^2\rangle=3/(2\zeta)$. $V$, $W$, the field-gradient operator, the contact density and
the gradient all use the same $\zeta$. The nuclear repulsion is that of point charges.

## Properties and gradients

A property is the energy derivative for $V\to V+\lambda v$. In DKH and X2C, $W$ then changes by
$\lambda\langle\nabla_i|\cdot v|\nabla_j\rangle$, and the response of $y$, $X$ and $R$ is
included. All formulas are evaluated with first-order dual matrices, so energies and
derivatives use the same code.

| property | operator $v$ | DKH1, DKH2, X2C | ZORA |
|---|---|---|---|
| dipole | $\mathbf r$ | yes | yes, bare operator |
| EFG | $\partial_a\partial_b\,r_A^{-1}$ without its trace | yes | raises |
| contact density | $-\nabla^2 r_A^{-1}/4\pi$ | yes | raises |

In ZORA $\tilde V$ is a fixed model potential, so the bare dipole operator is the exact
derivative. The same argument would allow the bare EFG and density, but these miss
the small component near the nucleus. The code therefore raises for them.
`contact_density(..., picture_change=False)` gives the bare value for any method.

For a Gaussian nucleus the contact density is averaged over the nuclear charge. It is the
quantity in the Mössbauer isomer shift, $dE/d\langle r^2\rangle=\frac{2\pi}{3}Z\bar\rho$.
With a point nucleus the relativistic density diverges as steep functions are added,
so use finite nuclei. [57Fe Mössbauer spectroscopy](M3_MOSSBAUER.md)
shows how to fit and validate a calibration for the selected Hamiltonian and
nuclear model. The packaged Römelt fits require nonrelativistic point nuclei.

Nuclear gradients differentiate $S$, $T$, $V$ and $W$, including the rotation of the $p^2$
basis. They are available for all methods. The ZORA gradient differentiates the quadrature: weights,
basis functions and $\tilde V$ at points that move with their atoms (van Wüllen, Eqs. 15–20).

## Validation

Numbers from `tests/test_scalar_rel.py` and `benchmarks/dkh_zora.py`.

**Exact Dirac energies.** 1s state of hydrogen-like ions, 23 even-tempered s functions,
point nucleus. Differences from the Dirac energy in Eh:

| Z | nonrel. | DKH1 | DKH2 | X2C | ZORA minus exact ZORA |
|---:|---:|---:|---:|---:|---:|
| 10 | 0.0667 | −0.0107 | 0.0000750 | 0.0000008 | 0.0000009 |
| 20 | 1.0765 | −0.2649 | 0.003985 | 0.0000096 | 0.000012 |
| 40 | 17.81 | −6.086 | 0.1917 | 0.00022 | 0.00031 |
| 80 | 332.2 | −154.1 | 8.876 | 0.0264 | 0.048 |

The X2C column is the basis error and agrees with PySCF's sfX2C1e. The DKH2 error grows as
$Z^{5.7}$ and $Z^{5.6}$ between the first rows, near the $Z^6/c^4$ expected from the first
neglected order. The exact nuclear-only ZORA energy follows from the Dirac energy,
$E_Z=2c^2E_D/(2c^2+E_D)$. For $c\to\infty$ the shifts fall as $1/c^2$, and DKH2 and
X2C approach each other.

**Other internal checks**

- X2C core matrices agree with PySCF to 1e-8 Eh, with point and Gaussian nuclei.
- Dipole, EFG and contact density of HCl agree with finite differences of SCF energies for
  DKH2 and X2C, full and one-centre: relative deviation below 1e-6 for dipole and EFG at two
  steps. The contact density uses a change of $\zeta$ and converges quadratically.
- Gradients agree with five-point energy differences at two steps to 1e-7 Eh/bohr, and
  the X2C gradient with PySCF. The ZORA gradient of HCl agrees to 2e-10 Eh/bohr at the smaller step
  for all three potentials.
- The radial atom agrees with PySCF's spherical atom in the nonrelativistic limit (Cl, BP86, 2e-6 Eh).
- The model potential changes the self-consistent ZORA energy of the atoms Ar to Rn by at most 1e-5 Eh.
  The article reports less than 1e-3 Eh.
- Two Ne atoms at 60 bohr have twice the energy of one with `'model'`, but not with `'nuclear'`.
- One-centre energies are invariant to rotation and equal the full ones for an atom.
- The finite-nucleus shift goes to zero as the nucleus shrinks.

**Results of the article.** `python benchmarks/zora_model.py --gold`, BP86, uncontracted ANO-RCC s to f
functions for Au:

| | this code | article | unmodified ZORA (article) | nonrel. (article) | experiment (article) |
|---|---:|---:|---:|---:|---:|
| ionization energy of Au / eV | 9.75 | 9.72 | 5.21 | 7.59 | 9.22 |
| bond length of AuH / pm | 152.1 | 152 | | | 152 |
| dissociation energy of AuH / eV | 3.44 | 3.39 | | | 3.36 |
| frequency of AuH / cm⁻¹ | 2287 | 2277 | | | 2305 |

The basis sets differ, and the atoms here are not forced to be spherical.

**ORCA 7.0.0.** RHF, same primitives, $c=137.0359895$, uncontracted HBr and HI, and HBr with
the contracted basis. Our value minus ORCA's:

| case | energy / Eh | dipole / a.u. | EFG / a.u. | $\rho(0)$ / a.u. |
|---|---:|---:|---:|---:|
| HBr nonrelativistic | −2.5e-9 | −8e-7 | 4e-5 | 3e-5 |
| HBr DKH1 | −2e-10 | −3e-7 | 3e-5 | 3e-5 |
| HBr DKH2 | −2e-10 | −6e-7 | 3e-5 | 3e-5 |
| HBr DKH2, Gaussian nuclei | −2e-10 | −6e-7 | 3e-5 | 3e-5 |
| HBr DKH2, one centre | −2.6e-9 | −6e-7 | 3e-5 | 5e-5 |
| HBr X2C, point / Gaussian | −3.6e-9 | −6e-7 | 3e-5 | 3e-5 |
| HBr X2C, one centre | −1.7e-9 | −6e-7 | 3e-5 | 4e-5 |
| HBr ZORA, nuclear only | 1.9e-9 | −8e-7 | 0.082 | 3e-5 |
| HBr contracted, DKH2 / X2C | −4e-9 | −4e-7 | 5e-6 | −2e-6 |
| HI DKH2 / X2C | −1.1e-8 | −1.8e-6 | 4e-5 | 7e-5 |

The EFG is about 8 a.u. for HBr and the density 4e4, so the relative deviations are below 1e-5
and 1e-8. The property differences are as large without relativity. ORCA has no picture change
for the one-centre form (it prints a warning) or for ZORA densities; those rows
compare bare operators.

Points to know when comparing with ORCA:

- *ZORA grid.* The default ORCA grid gives −2626.656331 Eh for contracted HBr with the
  nuclear potential. With `IntAcc 8` or `12` it gives −2626.659639 Eh, which agrees with
  this code to 2e-9 Eh. The benchmark uses `IntAcc 12`.
- *ZORA EFG.* ORCA's value for nuclear-only ZORA is 8.0317 a.u. The bare operator gives 8.1139 and
  the operator weighted with $2c^2/(2c^2-\tilde V)$ gives 7.8582. The operator that ORCA uses was
  not identified.
- *ZORA model potential.* See the next section.

### ZORA model potential of ORCA

`python benchmarks/zora_model.py`, HF, uncontracted cc-pVDZ-DK, `IntAcc 12`. Our value minus ORCA's
default in the first row, and values for HBr in the others:

| | ORCA default | `'model'` | `'sap'` | `'nuclear'` | X2C |
|---|---:|---:|---:|---:|---:|
| Ne / Ar / Kr, difference in Eh | | 0.0034 / 0.025 / 0.20 | | | |
| ionization energy, R = 2.7 bohr / eV | 10.66139 | 10.66138 | 10.66136 | 10.66846 | 10.66140 |
| proton affinity of Br⁻ / eV | 14.4593 | 14.4662 | 14.6700 | 15.1591 | 14.4467 |
| Br⁻ to Br⁵⁺ / eV | 172.0810 | 172.0774 | 172.0769 | 172.3346 | 172.0770 |
| bond length / bohr | 2.6543 | 2.6531 | 2.6376 | 2.6215 | 2.6579 |
| dE/dR at 2.7 bohr / Eh bohr⁻¹ | 0.01277 | 0.01311 | 0.01761 | 0.02236 | 0.01179 |
| dipole at 2.7 bohr / a.u. | 0.41917 | 0.41921 | 0.41919 | 0.41916 | 0.41945 |

Total energies differ by 0.2 Eh, chemical differences by at most 0.007 eV and 0.0012 bohr. Nothing was adjusted
to ORCA. The parts of its potential can be switched off with `ModelPot`, and its densities selected
with `ModelDens`. This gives three causes:

1. **Exchange potential.** A one-electron ion with a single s Gaussian measures $\tilde V$ at the
   distance set by the exponent. For He, Ne, Ar and Kr with a large speed of light, the exchange part of
   ORCA is 1.31 to 1.36 times the Slater potential, mostly 1.319 to 1.330. The factor $1.05\cdot2^{1/3}=1.323$
   fits. It would follow from Xα with α = 0.7 if the total density is used in the formula for one
   spin density. This explanation is an inference from numbers, it was not confirmed in the program.
   ORCA's manual writes the plain LDA potential. The code here keeps the LDA potential of the
   article. With the factor, the differences for Ne and Ar fall to −7e-5 and −4e-4 Eh with ORCA's
   default density, but −0.059 Eh remain for Kr.
2. **Heavy-atom density.** ORCA uses atomic HF densities (manual) and offers three sets. The default
   energies are those of `rhoZORA`, although the manual names `rhoDKH` as the default. The rest in the
   table is with the factor of point 1:

   | density of ORCA | Ne | Ar | Kr | our density |
   |---|---:|---:|---:|---|
   | `rhoZORA` | −7e-5 | −4.0e-4 | −0.059 | ZORA |
   | `rhoDKH` | −7e-5 | −5e-6 | −0.0041 | ZORA |
   | `rhoHF` | −7e-5 | 8e-5 | 2.9e-4 | the same atoms without relativity |

   So `rhoHF` is nonrelativistic. Near the Kr nucleus the Coulomb potential of `rhoZORA` is up to 2 %
   larger than ours. Ours is 188.11 a.u. at the nucleus, and a four-component HF atom gives
   187.27 a.u. A density from ZORA with bare nuclei explains only a small part of the 2 %. The origin of the rest is not known.
3. **Hydrogen density.** Our BP86 density of H differs from the HF density. It acts on Br through its
   tail. With the exact 1s density of H the proton affinity becomes 14.4594 eV, the bond length 2.6543 bohr
   and dE/dR 0.01276 Eh/bohr, close to ORCA. This term is therefore the main cause of the
   differences in the geometry.

What remains is the inferred factor in point 1 and the contraction of `rhoZORA` in point 2. Both act in the
core and cancel in the differences tested here. Elements beyond Kr were not compared with ORCA for this potential.

GPU4PySCF results agree with PySCF for energies, gradients, dipole moments, EFG and contact density
(`test_gpu`).

## Finite nuclei in other paths

- GPU4PySCF nonrelativistic SCF stops at `mol.nucmod`. Use `method='nr'`.
- GPU4PySCF's own `sfx2c1e` accepted finite nuclei but combined a point-nucleus $V$ with a
  finite-nucleus $W$. This lowers the 1s level of one-electron Br and I ions by 0.0085 and
  0.089 Eh. `electrolites.fixes` now makes it raise. Use `method='x2c'`.
- `x2c_grad` for GPU4PySCF's own `sfx2c1e` raises for finite nuclei for the same reason.

## Limits

- Molecules without ECP only. No periodic systems, no two-electron or spin-orbit terms.
- No analytic Hessian. GPU excited-state gradients raise.
- No picture change for magnetic operators; `efg_hfc.hfc` raises for these objects.
- No scaled ZORA orbital energies.
- The model densities of ORCA are not available here. Total ZORA energies of the two programs cannot
  be mixed.
- Modules that read `with_x2c` treat these objects as relativistic and refuse
  nonrelativistic property operators. Modules without that test were not audited.
- Apply `scalar_relativistic` before solvent or QM/MM wrappers. Those combinations were not
  tested. Elements beyond iodine were tested only as one-electron ions.

## Sources

- M. Douglas, N. M. Kroll, *Ann. Phys.* **82**, 89 (1974). doi:10.1016/0003-4916(74)90333-9
- B. A. Hess, *Phys. Rev. A* **33**, 3742 (1986). doi:10.1103/PhysRevA.33.3742
- E. van Lenthe, E. J. Baerends, J. G. Snijders, *J. Chem. Phys.* **99**, 4597 (1993).
  doi:10.1063/1.466059
- C. van Wüllen, *J. Chem. Phys.* **109**, 392 (1998). doi:10.1063/1.476576. Model potential, densities and gradient.
- L. Visscher, K. G. Dyall, *At. Data Nucl. Data Tables* **67**, 207 (1997).
  doi:10.1006/adnd.1997.0751
- S. Lehtola, L. Visscher, E. Engel, *J. Chem. Phys.* **152**, 144105 (2020).
  doi:10.1063/5.0004046
