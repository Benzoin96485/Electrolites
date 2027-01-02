# RIXS with ROCIS on a reference with any spin coupling

`electrolites.gs_rocis_rixs` computes resonant inelastic X-ray scattering maps from the states of
[ROCIS on a reference CSF](M3_ROCIS_GENERAL.md), for example a singlet-coupled diradical (`+-`) or a doublet of three
open shells (`++-`), without or [with spin–orbit coupling](M3_ROCIS_GENERAL_SOC.md). K and L₂,₃ edges are supported.
The scattering code, core-hole widths, results and spectrum options are those of [high-spin ROCIS RIXS](M3_ROCIS_RIXS.md).

**Read [which final states are included](#final-states-that-the-published-space-omits) first.** The published
space lacks the transfers between open orbitals. At the first resonances these can be the strongest inelastic lines.

## Usage

```python
import numpy as np
from pyscf import gto, scf
from electrolites import csf_rohf, gs_rocis, gs_rocis_rixs

mol = gto.M(atom='Si 0 0 0; H 0 1.1 1.05; H 0 -1.1 1.05', basis='def2-svp', spin=2, verbose=0)
mf = scf.ROHF(mol).run(conv_tol=1e-11)           # supplies integrals and start
ref = csf_rohf.scf(mf, '+-')                     # singlet-coupled diradical

# Core 2..4 (Si 2p), second donors 5..8 (two closed, two open), acceptors from the first open orbital
win = (2, 4, 5, 8, 7, 14)
higher = gs_rocis.matrices(mf, ref, orbwin=win, spin_change=1)['dimension']     # all S+1 states
r = gs_rocis_rixs.analyze(mf, ref, win, higher=higher, soc_scale=1.)
s = gs_rocis_rixs.spectrum(r, np.linspace(98., 120., 221), np.linspace(-1., 30., 311), fwhm_ev=.3)
i, j = np.unravel_index(s['total'].argmax(), s['total'].shape)
print(r['core_level']['levels'], s['incident_ev'][i], s['loss_ev'][j])
```

- `reference` is a result of `csf_rohf.scf` or a pair `(csf, mo_coeff)`. An empty CSF is a closed shell.
- `orbwin=(a, b, c, d, start, stop)` is inclusive and zero-based in the order closed, CSF, virtual: core donors `a..b`
  (closed), second donors `c..d` (closed or open), common acceptors.
- `nroots` counts excited roots of spin $S$ and must reach the core band. The default is all.
  `higher` and `lower` add $S+1$ and $S-1$ roots, which matter only with SOC. The **default is none**.
- `space`, `classes`, `initial`, `temperature`, `shifts`, `method`, `complete_multiplets` and the rest follow
  [`gs_rocis_soc.analyze`](M3_ROCIS_GENERAL_SOC.md#usage).
- The result has the fields of `rocis_rixs.analyze` without `mo_energy`. `spectrum` and `core_widths` are the same
  functions: numeric, `'natural'` or per-level widths, `mix_widths`, loss or emission axis, `elastic`, `polarization`,
  CPU or GPU. First-row K edges have no tabulated width and need a number.
- [`rocis_convergence.rixs`](M3_ROCIS_ROOTS.md#rixs-maps) (root scan) accepts the result. Window scans
  (`rixs_windows`) raise an error.

## Equations

With the mixed levels $|P\rangle$ of the [SOC step](M3_ROCIS_GENERAL_SOC.md#equations) the map is [1, 2]

$$
\sigma(x,\ell)\propto xy^3\sum_i p_i\sum_f L_{fi}(\ell)\sum_{\rho\lambda}
\left|\sum_V\frac{\langle f|D_\rho|V\rangle\langle V|D_\lambda|i\rangle}{E_V-E_i-x-i\Gamma_V/2}\right|^2,
\qquad y=x-\ell ,
$$

with the prefactor, line shape and orientation average of the [high-spin page](M3_ROCIS_RIXS.md#intensity-convention).
Intermediate levels $V$ have more than half a hole in `a..b`, final levels less. Only resonant electric dipole terms are present.

- **Initial levels.** `initial` is the number of lowest mixed levels that are populated, with Boltzmann weights at
  `temperature`. The default is the multiplicity of the lowest spin-free root of **any** requested spin. If states of different spin are
  close, include both by setting `initial`. Equal levels must not be split.
- **Spin.** $D$ conserves spin. Without SOC only states of the initial spin appear, for any `higher` and `lower`. With SOC the $S\pm1$ states enter
  as intermediate and final states. Spin-forbidden final states then gain strength quadratically in the coupling when it is weak.
- **Elastic line.** As in the high-spin code, it is omitted by default. `elastic=True` adds all pairs inside the initial set. The
  nonresonant (Thomson) term is missing, so its intensity is not reliable.

## One joint space

Both windows enter **one** diagonalization. The CSFs are the union of those of the windows `(a, b, start, stop)` and
`(c, d, start, stop)`, which share the reference. Within each group the matrix elements are the same as in a separate calculation.
The joint matrix also has the elements between core-hole and valence CSFs. All dipoles use the same eigenvectors.

These couplings are small in weight but not in intensity. An admixture of $10^{-4}$ in weight is $10^{-2}$ in amplitude,
and valence dipoles are more than ten times larger than core dipoles. We set the couplings to zero to see their effect
(def2-SVP, all roots, 0.3 eV final width, core width 0.05 eV for Si 2p and 0.2 eV for C 1s; $L^1$ is the integrated absolute difference divided
by the integral of the full map on a grid from 2 eV below to 20 eV above the first core level):

| | Window | Shift of first core level (meV) | $L^1$ change of map | Area |
|---|---|---:|---:|---:|
| SiH₂ `+-`, L₂,₃, SOC | (2,4,5,8,7,14) | −5 | 0.12 | 0.94 |
| SiH₂⁺ `++-`, L₂,₃, SOC | (2,4,5,8,6,12) | −1 | 0.07 | 0.95 |
| CH₂ `+-`, K | (0,0,1,4,3,12) | −21 | 0.15 | 0.85 |
| CH `++-`, K | (0,0,1,4,2,10) | −14 | 0.17 | 0.84 |

There is no core relaxation beyond single excitations in either case. The code has no switch for the couplings.

## Final states that the published space omits

The space depends on the window. For a K edge with donors `1s` and the valence orbitals, and acceptors $t$ (open) and $a$:

| State | `'published'` | `'couplings'` | `'complete'` |
|---|---|---|---|
| intermediate $1s\to t$, $1s\to a$, double $1s\to t,u\to a$ | yes, couplings reached from the reference | all couplings | all |
| final $i\to t$, $t\to a$, $i\to a$, double $i\to t,u\to a$ | yes, same rule | all couplings | all |
| final $u\to t$ between open orbitals, e.g. $t^2u^0$, spin $S$ | **no** | **no** | yes |
| final: other coupling of the reference configuration, spin $S$ | no | yes | yes |
| the same with spin $S+1$ (singlet–triplet flip) | no | no | yes |
| the same with spin $S-1$, and $u\to t$ | yes | yes | yes |

$1s\to t$ followed by $u\to1s$ leads to $t^2u^0$. For parallel spins the Pauli principle forbids this, so the high-spin
code lacks nothing here. For antiparallel spins it is an allowed two-photon path. Take the lowest core level with at least half of the largest
absorption and compare its emission strength $\sum_\rho|\langle f|D_\rho|V\rangle|^2$
into the omitted CSFs of spin $S$ with that into all inelastic states of the published space (STO-3G):

| | CH₂ `+-` K | CH `++-` K | SiH₂ `+-` L, no SOC |
|---|---:|---:|---:|
| omitted / kept | 4.3 | 22 | 24 |

So `'published'` is not suited for the low-loss part of a pre-edge map. `'complete'` contains these states and does not depend on
rotations among the open orbitals. It needs all open orbitals as donors and acceptors. But its lowest
root can be another state than the reference CSF, and the map then starts from that state. Here `reference_weight` is 0.00 with `'complete'` for all four
def2-SVP systems above, against 0.97 to 1.00 with `'published'`. Check it. The initial levels are always the lowest ones. For
multiconfigurational low states use [CAS RIXS](M4_CAS_XRAY_RIXS.md).

**$S\pm1$ states.** At L edges include them. Without the $S+1$ states the maps of SiH₂ and SiH₂⁺ above change by $L^1=1.1$.
For `+-` and `++-` there are no $S-1$ states.

**Degenerate open orbitals.** For linear CH `++-` the published space is not symmetric about the axis, since it
depends on the choice of the two π orbitals. The orientation average is not affected by turning the molecule.
In an STO-3G test a map for fixed `polarization` changed by 11 % of its peak with this arbitrary choice. With `'complete'` it does not change.

## Validation

`tests/test_gs_rocis_rixs.py`. The reference calculation builds second-quantized operators in the space of **all**
determinants of $N$ electrons in the window orbitals, for all $M$: $H$ from integrals, $H_\mathrm{SOMF}$, dipoles, $\mathbf S$
and hole numbers. It uses no ROCIS matrix element, reduced element or spectrum code.

| Check | Agreement |
|---|---|
| levels of $H+H_\mathrm{SOMF}$ in the same space. CH₂ `+-`, CH `++-` and `+-+`, CH₂ `++` with $S\pm1$, closed-shell CH₂, SiH₂ `+-` 2p; SOC scaled by 0, 1 or 20 | 1e-9 Eh |
| their maps from an explicit sum over paths at 300 K: averaged, elastic, and fixed circular polarization | 1e-7 of the peak |
| the same with `'complete'`, where the space is built from occupation rules and $\hat S^2$ only | 1e-7 |
| L₂ and L₃ hole widths of SiH₂ from core spinors, and the map with them | 1e-6 eV, 1e-6 |
| `++` against `rocis_rixs` with $S\pm1$, K and L edge, with and without SOC, mixed widths | 1e-5 |
| rotation of the molecule: average, and fixed polarization turned with it | 1e-5 |
| sum over nine Cartesian pairs against the average | 1e-12 |
| orbital signs, random unitary in degenerate levels: total, direct, interference | 1e-8 |
| zero SOC: $S+1$ states dark. Spin-forbidden strength from SOC × 1 to × 2 | factor 4 within 2 % |
| thermal singlet and triplet set against the weighted sum of single initial levels | 1e-12 |
| root scan against separate calculations | 1e-8 |
| GPU against CPU, and the same states on both (`tests/test_gs_rocis_rixs_gpu.py`) | 1e-5, 1e-11 |

## Comparison with ORCA 7.0.0

The GS-ROCIS driver runs RIXS for these references (`DoGenROCIS true`, `User_CSF`, six-index `OrbWin`, `DoRIXS`, `DoRIXSSOC`).
`python -m benchmarks.gs_rocis_rixs` repeats eleven stored runs on the ORCA orbitals. Two use the original driver (`DoGenROCIS false`) as control.
The ORCA maps are built here from its printed one-photon dipoles and from the products in its SOC scattering file.
All numbers of intermediate levels agree. Map errors are the largest difference divided by the peak.

| Run | Driver | Spin-free roots (Eh) | SOC levels (Eh) | Spin-free map | SOC, direct map |
|---|---|---:|---:|---:|---:|
| CH₂ `+-` K, `is ia`, STO-3G | GS | 5e-9 | 5e-9 | 0.014 | 0.014 |
| CH₂ `+-` K, `is ia ista`, def2-SVP | GS | 5e-9 | 5e-9 | 0.009 | 0.009 |
| CH₂ `+-` K, $S+1$, offset added | GS | 5e-9 | 1e-8 | 0.015 | 0.015 |
| SiH₂ `+-` L, `is ia`, def2-SVP | GS | 5e-9 | 5e-9 | 0.015 | 0.014 |
| SiH₂ `+-` L, $S+1$, offset added | GS | 5e-9 | 2e-5 | 0.015 | 0.022 |
| the same, offset not added | GS | | 0.045 | | 1.4 |
| CH `++-` K, `is ia`, 6-31G | GS | 5e-9 | 3e-8 | 0.38 | 0.38 |
| CH₂ `+-` K, all classes | GS | 0.084 | 0.084 | 2.0 | 2.0 |
| CH₂ `++` K | GS | 5e-9 | 6e-9 | 0.055 | 0.050 |
| SiH₂ `++` L | GS | 5e-9 | 7e-7 | 0.034 | 0.046 |
| CH₂ `++` K | original | 5e-9 | 5e-9 | 3e-5 | 8e-7 |
| SiH₂ `++` L | original | 5e-9 | 7e-9 | 2e-4 | 8e-7 |

1. **Offset of the $S+1$ block.** It is the [known offset](M3_ROCIS_GENERAL_SOC.md#comparison-with-orca-700) $E(\Phi_0)-E_\mathrm{HS}$. With it
   (`shifts=(s, 0.)`) the levels agree. Without it the SiH₂ L-edge maps have nothing in common.
2. **Dipoles of the GS driver.** With equal roots, its one-photon dipoles differ from ours and, for `++`, from those of the original driver.
   This gives the 1 to 5 % in the maps, and 38 % for CH. The original driver agrees with us. See also [absorption](M3_ROCIS_GENERAL.md#comparison-with-orca-700). The cause
   is open.
3. **The `sa` class** has the [known diagonal error](M3_ROCIS_GENERAL.md#comparison-with-orca-700), so the run with all classes cannot be compared.
4. **Spin-free scattering file.** All products are zero, as [for high spin](ORCA7_DISCREPANCIES.md#rocis-rixs).
5. **SOC scattering file**, both drivers. Each product has the magnitude of ours times $\sqrt{p_i}$
   (original driver: 3e-6 of the largest, SiH₂). Three things are not as expected:
   - The imaginary part of the $xx$ product is a copy of the real part. We leave $xx$ out on both sides.
   - The last column is the sum of $\mathrm{Re}^2-\mathrm{Im}^2$, not of $\mathrm{Re}^2+\mathrm{Im}^2$, up to the unknown $\mathrm{Im}\,xx$. It can be negative.
   - For one pair $i,f$ the phase between ORCA and us changes with the intermediate level $V$. It is the same for all pairs $i,f$, up to a constant per pair (2e-6). A phase of $V$ must
     cancel in $\langle f|D|V\rangle\langle V|D|i\rangle$. This is what a missing complex conjugation of one factor would give.

   The sum over $V$ therefore has wrong interference when the eigenvectors are complex. The total map built from the file differs from ours by 3 % for both
   controls, while the direct map, which has no such phases, agrees within 8e-7. Whether `orca_mapspc` corrects for this was not tested.
6. **2e-5 Eh in the SiH₂ levels with $S+1$.** This looks like the [open SOMF difference with `ia` states](M3_ROCIS_GENERAL_SOC.md#comparison-with-orca-700).
   It was not analyzed again here.

Runs with $S-1$ were not compared.

## Limits

- The restrictions of [`gs_rocis`](M3_ROCIS_GENERAL.md#what-is-not-included): Hartree–Fock references, no ECP, solvent or scalar relativity. No DFT/ROCIS, no core PNOs, no RIXS-MCD.
- Electric dipole transitions only, no nonresonant term, no vibrations.
- Dense matrices. SiH₂⁺ `++-` with 970 levels took 0.7 s for the states and 0.1 s for a 221 by 296 map on eight threads.
- Only small molecules were tested. Nothing was compared with experiment or with a published GS-ROCIS map.

## Sources

1. Ament, van Veenendaal, Devereaux, Hill, van den Brink, Rev. Mod. Phys. 83, 705 (2011), [10.1103/RevModPhys.83.705](https://doi.org/10.1103/RevModPhys.83.705), [arXiv:1009.3630](https://arxiv.org/abs/1009.3630). Resonant amplitude
2. ORCA 7.0 manual, section 5.8.4. Line shape and orientation factor
3. Leyser da Costa Gouveia, Maganas, Neese, J. Phys. Chem. A 129, 330 (2025), [10.1021/acs.jpca.4c05228](https://doi.org/10.1021/acs.jpca.4c05228). Space for the spin $S$
4. Leyser da Costa Gouveia, Lang, Maganas, Neese, J. Phys. Chem. A 129, 9486 (2025), [10.1021/acs.jpca.5c05086](https://doi.org/10.1021/acs.jpca.5c05086). SOC and the $S\pm1$ spaces
5. Campbell, Papp, At. Data Nucl. Data Tables 77, 1 (2001), [10.1006/adnd.2000.0848](https://doi.org/10.1006/adnd.2000.0848). Natural widths
