# M3 X-ray spectra from ground-state orbitals (SGS-DFT, A09)

`electrolites.sgsdft` computes core-level emission (XES), absorption (XAS)
and direct RIXS from the orbitals of one converged RHF/RKS or UHF/UKS
calculation. All states are single determinants and all transition energies
are orbital energy differences. No response equation is solved. The model
follows section 5.41 of the ORCA 7.0 manual ("Static Ground State DFT").

## Use

```python
import numpy as np
from pyscf import dft, gto
from electrolites import sgsdft

mol = gto.M(atom='S .1 .2 .3; H .9 -.5 1.1; H -.9 -.4 .9', charge=1, spin=1,
            basis='def2-svp', verbose=0)
mf = dft.UKS(mol, xc='pbe').run(conv_tol=1e-11, conv_tol_grad=1e-7)

r = sgsdft.analyze(mf, ([0], [0]), multipoles=True)        # S 1s, alpha and beta
grid = np.linspace(2370., 2400., 600)
vtc = sgsdft.spectrum(r['xes'], grid, fwhm_ev=2.)          # valence to core
xas = sgsdft.spectrum(r['xas'], grid, fwhm_ev=1., gauge='velocity')

x = sgsdft.spin_orbit(mf, [0, 1], donors=range(4, 10))     # 2p spinors -> 1s
kalpha = x['xes']['energy_ev'], x['xes']['f_length']
e0 = x['xas']['energy_ev'][0]
maps = sgsdft.rixs(x, np.linspace(e0-2, e0+8, 60), np.linspace(140., 175., 80),
                   gamma_ev=.6, fwhm_ev=.9)
```

- `core`, `donors` and `acceptors` are lists of zero-based MO indices.
  UHF/UKS needs a pair of alpha and beta lists. An empty list skips a spin.
  Donors default to all occupied and acceptors to all empty orbitals. Pairs
  without a positive energy are left out.
- `spin_orbit` counts spinors instead, in the order of the energy, two per
  spatial orbital. Check `vectors` for their composition.
- Every line is one pair of spin orbitals. A closed shell lists equal alpha
  and beta lines. ORCA prints their sum for restricted references.
- `multipoles`, `semiclassical`, `origin` and all strength keys are those of
  [`ops.analyze`](M3_OPS.md). `rate` is the spontaneous emission rate of one
  core hole in atomic units.
- The energies carry no shift. Kohn–Sham core levels are far from
  experiment. Pass `shift_ev` to `spectrum` for a plot.

## Equations

For a core orbital $i$, an occupied orbital $j$ and an empty orbital $a$ of
the same spin

$$\omega_{ij}=\epsilon_j-\epsilon_i,\qquad \omega_{ia}=\epsilon_a-\epsilon_i,
\qquad f=\tfrac23\,\omega\sum_\rho|\langle i|r_\rho|p\rangle|^2 .$$

The multipole and plane-wave strengths use the same operators as the
[one-photon module](M3_OPS.md) with these one-electron matrix elements.
`cross_section` gives the Lorentzian electric dipole cross section

$$\sigma(\omega)=\frac{4\pi\omega}{3c}\sum_{ip}|\mathbf D_{ip}|^2
\frac{\Gamma/2}{(\omega_{ip}-\omega)^2+\Gamma^2/4}.$$

The manual prints this without the factor $\Gamma/2$. With it the area is
$2\pi^2 f/c$ for a narrow line.

**Spin–orbit coupling.** The spatial SOMF matrices $z_k$ of
[`somf`](../electrolites/somf.py) enter in the basis of all spin orbitals,

$$H=\begin{pmatrix}\epsilon^\alpha&0\\0&\epsilon^\beta\end{pmatrix}
+\frac i2\begin{pmatrix}z_z&z_x-iz_y\\z_x+iz_y&-z_z\end{pmatrix}.$$

One diagonalization gives spinor energies and vectors. There is no new SCF.
Moments between spinors add the alpha and beta components before squaring.
This is a one-electron (jj) picture. It has no multiplets and no coupling
between a core hole and open shells. The operators do not contain the spin
magnetic moment. A spinor is occupied if more than half of it lies in the
occupied orbital space. This keeps the occupation of open shells whose
empty beta levels lie below occupied alpha levels.

**RIXS.** Every pair $(j,a)$ is a final state at the loss
$\epsilon_a-\epsilon_j$:

$$\sigma=\frac{8\pi}{9c^4}\,\omega_{ex}\omega_{sc}^3\sum_{ja}\sum_{\rho\lambda}
S^{\rho\lambda}_{ja}
\frac{\Gamma_F}{(\epsilon_a-\epsilon_j-\Delta\omega)^2+\Gamma_F^2/4}.$$

`direct` sums the core orbitals independently, as in the manual,
$S=\sum_i|D^\rho_{ai}D^\lambda_{ij}|^2/((\omega_{ia}-\omega_{ex})^2+\Gamma^2/4)$.
`total` adds the amplitudes over $i$ before squaring (the resonant
Kramers–Heisenberg term). The manual prints $\omega_{ex}^3\omega_{sc}$. The
code keeps $\omega_{ex}\omega_{sc}^3$ as in the
[ROCIS maps](M3_ROCIS_RIXS.md), which it reuses. The non-resonant term and
elastic scattering are not included.

## Independent checks

[The tests](../tests/test_sgsdft.py) run in about 10 s on 4 threads.

| Check | Largest error |
|---|---:|
| Hydrogenic 1s → 2p strength, 2¹³/3⁹ per electron, both gauges | < 2e-4 |
| Hydrogenic 2p splitting α²Z⁴/32, weak coupling, Z = 10 | 2e-5 relative |
| 2p₃/₂ : 2p₁/₂ intensity 2 : 1, weak coupling | 3e-5 relative |
| Spinor energies against σ·p V σ·p in the two-component AO basis | < 1e-6 Eh |
| Σ over all orbitals of \|D\|² against ⟨i\|r S⁻¹ r\|i⟩, with and without SOC | < 1e-9 |
| Dipole, adjusted and second-order velocity strengths, origin shift | < 1e-10 |
| `soc_scale=0` against spin-free sums, all strengths | < 1e-10 |
| Rigid rotation with SOC, sums over Kramers pairs, all strengths | < 1e-7 |
| RIXS maps against an explicit sum over states | < 1e-10 relative |

The combined length strength is not origin independent, as expected.

On an A100, independent CPU and GPU calculations of H₂S⁺ (BP86), HCl (RHF)
and CO (PBE0) differ by at most 9e-8 Eh in the energies, 1.2e-8 in the
strengths and 1e-7 (relative) in the RIXS maps, with and without SOC. AO
integrals and Fourier integrals are made on the host.

## Comparison with ORCA 7.0.0

[The benchmark](../benchmarks/sgsdft.py) holds 14 `%xes` calculations with
def2-SVP, no RI and no frozen core: 973 spin-free and 2284 spin–orbit lines.
They cover H₂O, HCl, CO, NO, O₂, CH₂, PH₂, H₂S⁺ and TiF₃ with HF, PBE, BP86,
PBE0 and X2C. Nothing was fitted or shifted. Strengths are summed over
degenerate orbitals first. ORCA's eV factor (27.2113834) is used.

| Quantity, largest difference | HCl RHF | H₂S⁺ BP86 | CO PBE0 | TiF₃ UHF |
|---|---:|---:|---:|---:|
| Energy, spin free (eV) | 1.4e-6 | 8.3e-6 | 8.6e-5 | 1.3e-4 |
| Energy, SOC (eV) | 1.5e-6 | 7.1e-6 | 8.5e-5 | 1.3e-4 |
| Length strength, spin free | 1.2e-9 | 3.3e-9 | 1.4e-7 | 2.7e-7 |
| Length strength, SOC | 1.5e-9 | 6.5e-7 | 9.3e-8 | 9.3e-7 |
| Plane-wave strength, spin free / SOC | 1.5e-9 / 1.4e-9 | 3.1e-9 / 6.4e-7 | 1.4e-7 / 8.1e-8 | — |

The products $|D_{ia}|^2|D_{ij}|^2$ in ORCA's SOC RIXS file for H₂S⁺ agree
within 8e-6 of the largest one.

### Differences

1. **SOC combined velocity table.** In one ORCA output the velocity dipole
   strength differs between the velocity table and the combined
   D²+M²+Q² velocity table. It is lower by more than 1e-6 in 641 of 1500 SOC
   lines and never higher. The velocity table agrees with this module. The
   spin-free tables are consistent. In a separate SH run the ratio 0.0546 matches
   the squared real part, 0.054, computed from the printed vectors, which
   suggests that the imaginary part is lost. The velocity quadrupole and the
   second-order velocity sum are affected in the same way.
2. **Origin-adjusted table.** For H₂S⁺ one ORCA adjusted strength changes
   from 0.0821 to 0.1323 when the origin moves to (0.7, −0.9, 0.6) Å. The
   adjusted strengths here change by less than 1e-10. The spin-free ORCA
   values follow, within 4e-6 over all cases, if the velocity dipole
   enters the origin search with the opposite sign to the velocity quadrupole.
   That does not minimize M²+Q².
3. **Second-order velocity table.** It differs by up to 1.2e-4 and changes
   with the origin in ORCA (1.3e-5 for H₂S⁺), as [seen for TDDFT](M3_OPS.md).
   The length form agrees within 8e-6 in the same cases.
4. **X2C with SOC (HCl).** Spin-free energies agree within 3e-4 eV. SOC
   energies differ by up to 0.012 eV. ORCA transforms the SOC integrals (it
   prints "X2C"). This module adds the untransformed Breit–Pauli SOMF
   operator. Length strengths differ by up to 7e-6 but velocity strengths by
   3e-8 without SOC. This is consistent with a picture-change correction of
   the dipole in ORCA, which is not applied here.
5. **TiF₃ PBE, diffuse virtuals.** Two weak lines (f < 4e-6) differ by 0.039
   eV. With a finer ORCA grid ORCA's own values move by 0.021 eV and the
   difference falls to 0.017 eV. PySCF grids 3 to 8 agree within 5e-5 eV, and
   UHF agrees within 1.3e-4 eV. The rest is open.
6. For CH₂ single SOC lines differ by 6e-5 between two acceptor spinors 2 meV
   apart. Their sum agrees. For the Π radical NO the SOC lines differ by 1e-4
   to 7e-4 between repeated runs here, because the open orbital can rotate
   about the bond (see Limits). The spin-free lines agree within 1e-7.

With `DecomposeFosc` the ORCA run for O₂ stopped with a diagonalization
error. The stored O₂ case has no multipole tables. ORCA also leaves out emission between spinors of the core list. This module
keeps such lines if they are among the donors.

## Limits

- Real orbitals, integer occupations, all electrons, spherical functions, no
  periodic systems. ROHF/ROKS and GHF are rejected. Density fitting and
  scalar-relativistic references are accepted.
- The result for an open shell with SOC depends on the direction of the spin
  axis (z). For a linear Π radical such as SH the open orbital can point in
  any direction. SOC lines of two converged solutions differed by 0.015 eV.
- The Breit–Pauli operator is singular. In a set of very tight p functions
  the full diagonalization is not bounded: for a bare nucleus with Z = 26 and
  24 p functions up to exponent 5e6, a spurious level appears below 1s. For
  Z = 17 the 2p splitting is 0.6% above first order. Use ordinary
  contracted sets and check the core spinors.
- Relaxation of the core hole, multiplets and charge transfer are missing.
  The manual advises against L-edges, main lines and RIXS of open-shell
  metals. Use [ROCIS](M3_ROCIS_SOC.md) or [RASCI](M4_CAS_XRAY.md) there.
- Not tested: atoms beyond Ti, more than 5 atoms, range-separated
  functionals, meta-GGA, solvent, spectra against experiment.

## Sources

- ORCA 7.0 manual, section 5.41.
- N. Lee, T. Petrenko, U. Bergmann, F. Neese, S. DeBeer, J. Am. Chem. Soc.
  132, 9715 (2010), [doi:10.1021/ja101281e](https://doi.org/10.1021/ja101281e).
  Cited by ORCA for this method. Not consulted.
- F. Neese, J. Chem. Phys. 122, 034107 (2005),
  [doi:10.1063/1.1829047](https://doi.org/10.1063/1.1829047). SOMF operator.
- Z. Mathe, D. Maganas, F. Neese, S. DeBeer, Nat. Rev. Chem. (2025),
  [doi:10.1038/s41570-025-00718-2](https://doi.org/10.1038/s41570-025-00718-2).
  Review cited in the manual. Not consulted.
