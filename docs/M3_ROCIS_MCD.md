# MCD and X-ray MCD from spin-orbit ROCIS states

`mcd.from_rocis` turns the states of [`rocis_soc`](M3_ROCIS_SOC.md) (high-spin reference) or
[`gs_rocis_soc`](M3_ROCIS_GENERAL_SOC.md) (reference CSF with any spin coupling) into a model for the
[finite-field MCD driver](M3_MCD.md). That driver, also used for CAS, TD-DFT and ADC states, gives the absorption of left and
right circularly polarized light in a magnetic field, for one orientation or a powder.

## Usage

```python
import numpy as np
from pyscf import gto, scf
from electrolites import mcd, rocis_soc

mol = gto.M(atom='Cu 0 0 0; F 0 0 1.74; F 0 0 -1.74', basis='def2-svp', spin=1, verbose=0)
mf = scf.ROHF(mol).run(conv_tol=1e-12, conv_tol_grad=1e-9, max_cycle=150)
r = rocis_soc.l_edge(mf, (2, 4), 8, higher=9, magnetic=True)    # Cu 2p donors
model = mcd.from_rocis(r)                                        # reuse for all B and T
lines = mcd.analyze(model, 3., temperature=4.)                   # tesla, kelvin, powder
s = mcd.spectrum(lines, np.linspace(930., 965., 1751), fwhm_ev=.6)
print(s['mcd'].max(), s['mcd'].min())                            # L3 positive, L2 negative
```

- For a general reference use `gs_rocis_soc.analyze` or `l_edge` with `magnetic=True`. Valence spectra use `analyze`
  of either module.
- `analyze(..., direction=n)` is one orientation with field and light along `n`. Otherwise it averages over a Lebedev grid of
  `angular_points` directions (26 by default).
- `spectrum` returns `absorption`, `left`, `right`, `cd`, `mcd` and the molar `epsilon` and `delta_epsilon`.
  `gauge` is `'length'`, `'velocity'` or `'semiclassical'` (full plane wave, needs `semiclassical=True` in `analyze`).
- `from_rocis(r, origin=...)` sets the gauge origin of the orbital Zeeman operator: `'charge'` (default), `'mass'` or a point in bohr.
- Use `fwhm_ev` and root counts as for the absorption spectrum. All sublevels of a retained root are always present.

## Equations

With the mixed states at zero field as basis [1, eqs. 11–15]

$$
H(\mathbf B)=\mathrm{diag}(E_P)+\mu_B\mathbf B\cdot(\mathbf L+g_e\mathbf S),\qquad \mathbf B=B\mathbf n ,
$$

is diagonalized for each direction $\mathbf n$ in the space of **all** retained levels. No perturbation theory in $B$ is
used, so A, B and C terms and saturation are included together. Each state $P$ has the Boltzmann weight $N_P$ over all retained
levels. For $\mathbf v=\langle P|\boldsymbol\mu|Q\rangle$ and light along $\mathbf n$

$$
f=\sum_{PQ}N_P\,\Delta E_{PQ}\,|\mathbf n\times\mathbf v|^2,\qquad
\Delta f=\sum_{PQ}N_P\,\Delta E_{PQ}\,\mathbf n\cdot\mathrm{Im}(\mathbf v^{*}\times\mathbf v),
$$

$$
f_\mathrm{left}=f+\Delta f,\qquad f_\mathrm{right}=f-\Delta f,\qquad f=\tfrac12(f_\mathrm{left}+f_\mathrm{right}).
$$

- **Sign.** `cd` and `mcd` are left minus right, the convention of ORCA and of MCD in the literature. Left circular light has
  positive helicity and gives $\Delta M=+1$ along $\mathbf n$. The field points along the direction of propagation.
  Eq. 13 of [1] and its XMCD figures use right minus left, so they have the opposite sign.
- **Size.** $f$ is the strength for unpolarized light. $f_\mathrm{left}-f_\mathrm{right}=2\Delta f$. Like the ORCA tables, `mcd` and
  `delta_epsilon` contain $\Delta f$, **half** of $\varepsilon_L-\varepsilon_R$. The ratio `mcd/absorption` is
  $(f_L-f_R)/(f_L+f_R)$.
- $\mathbf L$ and $\mathbf S$ act on all electrons. $\mathbf L$ connects different roots of equal spin. Spin enters the
  light-matter operator only through the states, also for plane waves.
- The average over directions uses the Lebedev grid, not the grid of Euler angles of [1, eq. 15].

## Checks

`tests/test_rocis_mcd.py`:

| Check | Agreement |
|---|---|
| spectra for left and right light from SOC and field as one-body operators on **all** determinants, with explicit spin lowering and polarization vectors. H₂O, CH₂ `+-`, CH `++-`, CH₂ `++` with $S\pm1$ (also the core window of `rocis_soc.l_edge`), 40 T | 1e-9 per eV |
| `mcd.from_cas` with the CI vectors of the same states: three gauges, field on and off, shifted origin | 1e-8 per eV |
| `rocis_soc` against `gs_rocis_soc` for `++` with $S\pm1$ | 1e-8 per eV |
| 2p→3s of Na, both modules: $(L-R)/(L+R)=-P/2$ at L₃ and $+P$ at L₂, $P=\tanh(g_e\mu_BB/2kT)$, from 300 K to saturation | 3e-5 |
| the same case: L₃ and L₂ cancel in $\Delta f/\Delta E$, since the ground state has no orbital moment | 1e-8 |
| A term, ¹S→¹P of Be: lines at $\pm\mu_BB$ with opposite sign, equal at 2 and 300 K, derivative shape | 1e-4 |
| B term, H₂O: linear in $B$, equal at 3 and 300 K | 1e-4, 1e-8 |
| C term, CH: $a+b/T$ at 20, 40, 80 K, linear in $B$, saturated at 0.5 T and 0.05 K | 1e-3, 1e-2, 1e-3 |
| reversed field changes the sign, zero at zero field | 1e-12 |
| zero SOC: no dependence on temperature. Without $\mathbf L$ as well: no MCD | 1e-6, 1e-12 |
| rotated molecule, one orientation and powder | 1e-5 |
| zero field: absorption of the thermal driver | 1e-10 |
| GPU against CPU states (`tests/test_rocis_mcd_gpu.py`) | 1e-5 of the peak |

The field step and the spectrum run on the CPU. Only the SCF and ROCIS steps have a GPU path.

**Orientation grid.** NH₂, def2-SVP, 242 levels, largest error of the powder MCD relative to 590 points:

| $B$, $T$ | 6 | 14 | 26 |
|---|---:|---:|---:|
| 1 T, 300 K | 9e-9 | 1e-10 | 6e-11 |
| 5 T, 5 K | 2e-4 | 1e-8 | 5e-12 |
| 7 T, 0.1 K | 8e-4 | 2e-7 | 5e-10 |

This molecule is nearly isotropic. Use more points for large zero-field splitting or anisotropic g values.

**Gauge origin.** The result depends on the origin of $\mathbf L$, because ROCIS states do not satisfy
$\mathbf p=i[H,\mathbf r]$. This is not removed by more roots. For NH₂ at 5 T, change of the MCD relative to its peak:

| Levels | $T$ | origin moved by (1, 1, 1) bohr | by (10, 10, 10) bohr |
|---|---:|---:|---:|
| 34 | 5 K | 0.4 % | 4 % |
| 242 | 5 K | 1.0 % | 10 % |
| 34 | 300 K | 9 % | 92 % |
| 242 | 300 K | 13 % | 130 % |

C terms, which dominate at low temperature, suffer least. B terms of valence spectra are only meaningful with an origin near the
chromophore. Length and velocity MCD also differ: 1.6e-3 and 2.9e-3 per eV at the peak for the same case at 5 K.

**Sum rules, for information only.** With the 2p, 3d and hole states of one open 3d orbital. For the Cu²⁺ ion at 5 T and 0.5 K
the orbital rule $\langle L\rangle=-2n_h\,[\Delta_{L_3}+\Delta_{L_2}]/\mathrm{total}$ and the spin rule (with $\langle T\rangle=4\langle S\rangle/7$
of $d_{5/2}$) hold within 1e-5 and 1e-3. For CuF₂, with the Mulliken 3d weight 0.917 of the open orbital as $n_h$, the orbital
rule gives −0.382 for $\langle L\rangle=-0.340$ along x, and −0.011 for −0.024 along the axis. The spin rule was not evaluated there. `l_edge`
itself has no valence excited states, so its ground state has almost no orbital moment.

## Comparison with ORCA 7.0.0

`python -m benchmarks.rocis_mcd` repeats 16 stored runs (`DoMCD true`, 26 directions) with the ORCA orbitals, with 5 T at 10 and 300 K, 20 T at 10 K
and zero field. The numbers below are the largest difference of the MCD built from the tabulated averages with a width of 0.2 eV, divided by its peak.
ORCA uses the centre of mass as origin, and so does the comparison. All spin–orbit levels agree within 5e-8 Eh.

1. **General-spin driver (`DoGenROCIS true`) agrees.** In all cases below, the plane-wave MCD agrees within 4e-6 and the absorption within 1e-8.

   | Case | Length | Velocity | Plane wave |
   |---|---:|---:|---:|
   | Na, CuF₂, L edge | 1e-6 | 1e-6 | 1e-6 |
   | VF⁺ `++-`, L edge | 1e-3 | 2e-6 | 2e-6 |
   | GeH `++-`, valence | 2e-3 | 2e-6 | 1e-6 |
   | SiH₃, L edge, one-electron SOC | 1e-2 | 2e-4 | 3e-6 |
   | NH₂, H₂O⁺, valence, one-electron SOC | 4e-2 | 3e-5 | 4e-6 |
   | GeH₂ `+-` without the `ia` class, one-electron SOC | 0.8 | 4e-3 | 5e-7 |

   The differences in length and velocity exist also in the absorption at zero field
   ([known](M3_ROCIS_GENERAL.md#comparison-with-orca-700)) and are not an effect of the field. Our three
   gauges use one set of transition densities, which the determinant test checks.
2. **High-spin driver (`DoGenROCIS false`) omits the orbital Zeeman term.** With $\mathbf L+g_e\mathbf S$ the MCD differs by 0.3 % to 40 %
   at 10 K and by 8 % to 600 % at 300 K. With $g_e\mathbf S$ alone (`--spin-only`) Na and CuF₂ agree within 2e-6, and NH₂, CH₂ and
   SiH₃ within 3e-4 in velocity and plane waves. Evidence that does not use our code: the two L₃ lines of the Na atom at 20 T are 24.90 cm⁻¹ apart in
   the general-spin driver and 12.40 cm⁻¹ in the high-spin driver. This is $2g\mu_BB$ with $g=1.333$ and $0.664$. The Landé factor of
   ²P₃/₂ is 4/3, and 2/3 without $\mathbf L$. The two ORCA drivers give the same zero-field states here. We keep $\mathbf L$.
3. **Offset of the $S+1$ roots.** For low-spin-coupled references the general-spin driver shifts them
   ([explained](M3_ROCIS_GENERAL_SOC.md#comparison-with-orca-700)). The comparison applies the same shift with `shifts`. The effect at 5 T and 10 K,
   as the integral of the absolute change divided by that of the curve (width 0.4 eV):

   | Case | Absorption | MCD |
   |---|---:|---:|
   | VF⁺ `++-`, L edge | 104 % | 169 % |
   | GeH₂ `+-`, valence | 44 % | 40 % |
   | GeH `++-`, valence | 0.5 % | 11 % |

4. **Open.** With the two-electron SOMF and `ia` states (NH₂) 2e-3 remains, and 1e-6 with the one-electron operator. This is
   the [known difference](M3_ROCIS_GENERAL_SOC.md#comparison-with-orca-700) of the SOMF. GeH₂ `+-` with the `ia` class leaves 9e-3 also with plane waves,
   without it 5e-7. Length strengths of SiH₃ differ by 1 % in the high-spin driver too, when $S+1$ roots are included in a core window. A constant added to
   the dipoles of one spin block does not explain this.

## Not included or not tested

- RIXS-MCD, spin–spin coupling, diamagnetic terms, field-dependent orbitals, gauge-including orbitals.
- DFT/ROCIS states and core PNOs are accepted by `from_rocis` but their MCD was not tested.
- No spectrum of [1] was repeated and nothing was compared with experiment. The published sign for Cu²⁺ (L₃ absorbs more left light) agrees with the
  CuF₂ example.
- The field step stores dense matrices for all directions. Several thousand mixed levels need much memory.

## Sources

1. Leyser da Costa Gouveia, Lang, Maganas, Neese, J. Phys. Chem. A 129, 9486 (2025),
   [10.1021/acs.jpca.5c05086](https://doi.org/10.1021/acs.jpca.5c05086), open access,
   [PMC12516740](https://pmc.ncbi.nlm.nih.gov/articles/PMC12516740/), equations 11–15. The supporting information was not read
2. ORCA 7.0 manual, sections 5.8 and 5.32
3. Sum rules: Thole, Carra, Sette, van der Laan, Phys. Rev. Lett. 68, 1943 (1992),
   [10.1103/PhysRevLett.68.1943](https://doi.org/10.1103/PhysRevLett.68.1943); Carra, Thole, Altarelli, Wang, Phys. Rev. Lett. 70, 694 (1993),
   [10.1103/PhysRevLett.70.694](https://doi.org/10.1103/PhysRevLett.70.694). Textbook form used, the papers were not read
