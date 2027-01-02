# Resonant inelastic X-ray scattering with high-spin ROCIS

`rocis_rixs` uses two donor ranges in a common [ROCIS space](M3_ROCIS.md).
The same eigenvectors enter absorption and emission. This preserves the
relative phases required for interference. Both legs are electric dipole
transitions in the length representation. [SOC](M3_ROCIS_SOC.md) is optional.
For references with other spin couplings see [general CSF references](M3_ROCIS_GENERAL_RIXS.md).

## NH₂ example

```python
import numpy as np
from pyscf import gto, scf
from electrolites import rocis_rixs

mol = gto.M(atom='N 0 0 0; H 0 .802 .614; H 0 -.803 .617',
            spin=1, basis='def2-svp', verbose=0)
mf = scf.ROHF(mol).run(conv_tol=1.e-13, conv_tol_grad=1.e-10, max_cycle=150)
r = rocis_rixs.analyze(mf, (0, 0, 1, 3, 0, 6), nroots=17, soc_scale=1.)
incident = np.linspace(402., 421., 128)
loss = np.linspace(-1., 35., 128)
s = rocis_rixs.spectrum(r, incident, loss, gamma_ev=.4, fwhm_ev=.4)
i, j = np.unravel_index(s['total'].argmax(), s['total'].shape)
print(incident[i], loss[j], s['total'][i, j])

# Fixed molecular frame, circular incident light and a linear analyzer
pol = (np.array([1., 1j, 0.])/np.sqrt(2), [0., 0., 1.])
cut = rocis_rixs.spectrum(r, [404.05], emission_ev=np.linspace(370., 405., 701),
                         gamma_ev=.4, fwhm_ev=.4, elastic=True, polarization=pol)
```

The first calculation gives four intermediate and 30 inelastic final
levels. The maximum on this grid is near (404.0945, 2.4016) eV with
intensity 0.02482346 in the convention below. It uses restricted
windows and only the first two core roots. Converge the windows,
number of roots and grid for a target spectrum. No empirical energy
shift, core relaxation correction or experimental calibration is applied.

## State selection

- Use a stationary, high-spin, all-electron ROHF determinant under the
  [ROCIS restrictions](M3_ROCIS.md#example), or high-spin ROKS with
  [explicit DFT/ROCIS parameters](M3_ROCIS_DFT.md). For the lower spin
  on ROKS choose [`lower_space='contracted'`](M3_ROCIS_LOWER.md),
  two closed donor ranges and all singly occupied acceptors. ROHF also
  accepts [open-shell second donors](M3_ROCIS_LOWER.md#open-shell-donors)
  there, for d→d spin flips.
  For the GPU path in the ROHF example change
  the SCF import to `from gpu4pyscf import scf`. Use
  `electrolites.enable('rocis_rixs')` for the feature interface.
- `orbwin=(a,b,c,d,start,stop)` uses inclusive zero-based indices.
  Inspect the orbitals first. Select a closed core band `a..b`, a
  second occupied band `c..d` with `c > b`, then common acceptors.
  The second band may include singly occupied orbitals. Set `stop=-1`
  for the last MO. Singly occupied spectators remain in the spin basis.
  No holes from intervening closed shells are introduced. The same
  six bounds work in `rocis.matrices`, `rocis.analyze` and
  `rocis_soc.analyze`. Their original four-index windows still work.
  Passing [a core PNO selection](M3_ROCIS_PNO.md) compresses the shared
  virtual space. Check the convergence of both core and final states.
- `nroots` counts reference-spin **excitations**. The default takes
  the complete reference-spin space. The corresponding ORCA controls
  count the CI ground state as well. Small cutoffs can miss the core band.
  Check both the lowest and highest retained intermediate energies.
  The optional `higher`, `lower`, `lower_space`, `initial`, `temperature`
  in kelvin, `method`, `somf_device`, origin and SCF validation options
  follow [ROCIS SOC](M3_ROCIS_SOC.md#state-selection-and-outputs).
  Pass `complete_multiplets=True` to retain a full degenerate group
  at a spin-free cutoff. [`rocis_convergence.rixs`](M3_ROCIS_ROOTS.md#rixs-maps)
  recomputes the map at smaller spin-free cutoffs from one parent and
  reports excluded points and integrated differences. A larger parent
  remains necessary to check its own cutoff.
  In the lower-spin `core` construction a hole may come from either
  closed donor range. The default `soc_scale=0` keeps every magnetic
  sublevel and avoids computing SOC integrals. Set `soc_scale=1` for SOC.
- A configuration has zero or one hole in `a..b`. Project this diagonal
  CSF operator into the spin-free roots, replicate across spin projections
  and transform with the SOC eigenvectors. `core_hole` is its expectation
  per level. `intermediate` contains levels with more than half a core
  hole. `inelastic` contains the remaining levels outside the initial
  set. This threshold is a model choice. Inspect the weights for mixed
  bands. If a degenerate subspace can straddle the threshold under a
  change of basis, the calculation stops. Degeneracy uses adjacent
  gaps up to $10^{-10}$ Hartree. The initial set must be core-free by
  the same criterion and both excited sets must be nonempty.
- The result retains the SOC module's absorption arrays including
  `initial` and `final`. For scattering use `intermediate` and
  `inelastic`. With `elastic=True` the map also includes **all** pairs
  within the initially populated manifold, including transitions between
  split sublevels. Its `final` indices give the actual ordering.
  Nonresonant and antiresonant contributions are omitted. Treat the
  elastic intensity near zero loss with particular caution.

## Intensity convention

Use [Ament et al., Eqs. 8 and 9](https://arxiv.org/pdf/1009.3630#page=18)
for the energy conservation condition and resonant amplitude, and
[ORCA 7 §5.8.4](https://www.faccts.de/docs/orca/7.0/manual/contents/spectroscopyproperties/rocis.html)
for the line shape and orientation factor. Internally $x$ and $y$ are
incident and emitted photon energies in Hartree and $\ell=x-y$. For
an initial level $i$, final level $f$ and intermediate $v$, define

$$
 A^{fi}_{v,\rho\lambda}(x)=
 \frac{\langle f|D_\rho|v\rangle\langle v|D_\lambda|i\rangle}
 {E_v-E_i-x-i\Gamma_v/2},
 \qquad
 L_{fi}(\ell)=\frac{\Gamma_f}{(E_f-E_i-\ell)^2+(\Gamma_f/2)^2}.
$$

The overall amplitude sign has no effect on the intensity. The
Lorentzian integrates to $2\pi$ over loss in Hartree. The ORCA manual
prints $E_{FV}$ in the final factor outside the sum over $V$. Energy
conservation fixes the loss at $E_f-E_i$ independently of the virtual
path. This is also the center used by the [single-pole check](ORCA7_DISCREPANCIES.md#rocis-rixs).

For the molecular orientation average integrated over outgoing
polarizations and directions, the returned total is

$$
 \frac{8\pi}{9c^4}xy^3\sum_i p_i\sum_f L_{fi}
 \left\|\sum_v A^{fi}_v\right\|_F^2.
$$

Here $p_i$ are normalized Boltzmann weights on the initial manifold.
With `polarization=(incoming,outgoing)` supply unit Cartesian vectors in
the molecular frame. Use the contraction
$\epsilon_{\rm out}^\dagger A\epsilon_{\rm in}$ and omit $8\pi/9$.
The user sets the geometry and transverse polarizations. These are
atomic-unit intensities with the stated width convention. A unit-area
profile per eV would also require division by $2\pi$ and the Hartree
to eV conversion factor.

- `direct='level'` coherently sums amplitudes within each degenerate
  intermediate group, then adds the squared norms of different groups.
  This is invariant to rotations within a degenerate eigenspace.
  Use `direct='state'` for a sum of individual squared norms, which
  can depend on that choice of basis. The total includes interference
  between all paths. `interference = total - direct` is signed.
- Supply positive finite incident energies in eV and one of a loss
  grid (negative loss allowed) or a positive emission grid. Nonpositive
  emitted energy on a loss grid gives zero intensity. `gamma_ev` and
  `fwhm_ev` are positive **full** widths in eV for the intermediate and
  final states respectively. Supply a scalar or a vector in the returned
  level order. Equal-energy partners require equal widths. `gamma_ev`
  defaults to [`'natural'` core-hole widths](#core-hole-widths).
- The host arrays have incident energies on rows. Reuse `analyze`
  for changes to broadening, polarization or energy range.
  `device='auto'` follows the SCF backend. Choose `cpu` or `gpu` to
  change only the map calculation. The dense state-interaction memory
  estimate excludes this grid stage. The latter streams initial states
  and blocks of final states with default `block_size=32`. In addition
  to the maps, the main arrays scale with intermediate count times
  incident count, and with nine times the number of intermediate states
  times the block size. An emission grid uses a profile for blocks on
  both the final and incident axes, times the emitted grid size.

## Core-hole widths

By default each intermediate level $V$ takes the width

$$
\Gamma_V=\sum_j\Gamma_j\langle V|\hat n_j|V\rangle ,
$$

where $\hat n_j$ counts holes in core level $j$ and $\Gamma_j$ is the
level width. The widths belong to the levels and do not depend on the
plotting grid. Maps stay continuous and a [root scan](M3_ROCIS_ROOTS.md#rixs-maps)
recomputes them for every reduced space.

```python
mol = gto.M(atom='P 0 0 0; H 0 1.041 .965; H .07 -1.05 .962',
            spin=1, basis='def2-svp', verbose=0)
mf = scf.ROHF(mol).run(conv_tol=1.e-11, conv_tol_grad=1.e-9, max_cycle=150)
r = rocis_rixs.analyze(mf, (2, 4, 5, 7, 0, 14), higher=36, soc_scale=1.)
incident, loss = np.linspace(130., 155., 256), np.linspace(-1., 40., 257)
s = rocis_rixs.spectrum(r, incident, loss, fwhm_ev=.3)
w = rocis_rixs.core_widths(r, {'L2': .9, 'L3': .3})
print(r['core_level']['levels'], s['core_widths']['level_widths_ev'], w['gamma_ev'][:6])
```

This PH₂ L₂,₃ map uses the natural widths, 0.07 eV for both P levels.
With 0.9 and 0.3 eV instead, the two lowest 2p₃/₂ pairs get 0.3034 and
0.3003 eV and the lowest 2p₁/₂ pair 0.8959 eV.

- `analyze` names the core window in `core_level`. Every MO needs at
  least 90% Mulliken weight on one element and one $l$, with one
  complete s or p shell per carrying atom. $n$ counts the lower closed
  shells of the same $l$ on those atoms plus the ECP core shells.
  Otherwise `core_level` gives the reason and only numeric widths work.
- For a p shell, $\hat n_{1/2}$ projects the hole onto the $j=1/2$
  spinors of the core block of the SOMF operator, as in the
  [L-edge analysis](M3_ROCIS_SOC.md). $\hat n_{3/2}$ is the remainder.
  With `soc_scale=0` each hole is shared one third and two thirds,
  without SOC integrals. An s shell has one level. `level_holes`
  stores $\langle V|\hat n_j|V\rangle$ for every mixed level. They
  sum to `core_hole`.
- `'natural'` uses the recommended widths of J. L. Campbell and
  T. Papp, *At. Data Nucl. Data Tables* **77**, 1 (2001),
  [doi:10.1006/adnd.2000.0848](https://doi.org/10.1006/adnd.2000.0848),
  Table IIA: K to M5 for Z = 10–92. The values are copied as printed
  and were checked against an independent transcription. Z = 82 L2 is
  printed as 5.04 eV between 5.87 and 6.22. First-row K edges are not
  tabulated and need explicit widths. A mapping such as
  `{'L2': .9, 'L3': .3}` applies the same rule with other widths.
- Exactly degenerate levels share the mean width, which does not depend
  on their basis. `core_widths` also returns `spread_ev`, the largest
  eigenvalue range of the width operator inside one such level, and
  `coupling`, the largest off-diagonal half width divided by the level
  spacing. The rule keeps the diagonal of the width operator. A large
  `coupling` means that levels can also mix through their widths. Check
  with [`mix_widths=True`](#mixing-through-the-widths).
- `spectrum` returns the per-level widths in `gamma_ev` and the rule in
  `core_widths`, or `None` for numeric widths. `fwhm_ev` is unchanged.

ORCA 7.0.0 `orca_mapspc` instead assigns widths to energy ranges of
the plotting grid. See the [discrepancy note](ORCA7_DISCREPANCIES.md#width-ranges-in-orca_mapspc).

The [benchmark](../benchmarks/rocis_rixs_widths.py) uses exact SOC,
10 K, def2-SVP ROHF and 0.3 eV final widths. TiO⁺ (doublet,
Ti–O 1.62 Å, window `(3,5,11,13,0,24)`) keeps all 126 doublet and
60 quartet roots, 494 levels and 246 intermediate levels on a
281 by 105 grid over 460–495 eV. PH₂ uses the window above with
302 levels and 150 intermediate levels on a 256 by 257 grid. The
relative L¹ difference integrates the absolute difference of total
maps and divides by the area for natural widths.

| Quantity | TiO⁺ Ti L₂,₃ | PH₂ P L₂,₃ |
|---|---:|---:|
| Natural L₂ / L₃ width, eV | 0.52 / 0.25 | 0.07 / 0.07 |
| Majority-L₂ levels, mean width eV | 82, 0.504 | 48, 0.070 |
| Majority-L₃ levels, mean width eV | 164, 0.258 | 102, 0.070 |
| Best single energy boundary: wrong levels, absorption share | 68, 0.331 | 40, 0.245 |
| Constant width (Γ_L₂+Γ_L₃)/2 against the rule, relative L¹ | 0.271 | $5.8\times10^{-6}$ |
| Full width operator against its diagonal, relative L¹ | 0.033 | $6.2\times10^{-7}$ |
| `coupling` | 0.92 | $2.0\times10^{-6}$ |

L₃ excitations to higher acceptors overlap the L₂ band, so a boundary
in energy misassigns levels even in PH₂.
Constant widths change the TiO⁺ map by 27% and its maximum by a
factor 0.55. The full operator was solved as
$(\mathrm{diag}(E_V)-\tfrac{i}{2}G-E_I-\omega)^{-1}$ on each incident
point; with the diagonal widths it reproduces `spectrum` within
$1.3\times10^{-12}$ of the peak. The diagonal rule leaves 3.3% in
TiO⁺, where several bright levels mix L₂ and L₃ holes. `core_widths`
took 0.016 s for TiO⁺, whose two hole operators need 7.8 MB. On one
EPYC 7763 thread `rocis_rixs.analyze` with SOC took 1.27 s, against
1.20 s for `rocis_soc.analyze` on the same space, for TiO⁺ and
0.187 s against 0.168 s for PH₂. Without SOC TiO⁺ took 0.355 s
against 0.32 s.
[Tests](../tests/test_rocis_rixs_widths.py) cover the table, shell
identification with equivalent atoms and an ECP, the rule for equal
and distinct widths, degenerate rotations, the spin-free limit, a
two-atom 2p shell, scans and errors.

### Mixing through the widths

The rule above keeps the diagonal of the width operator
$G_{VW}=\sum_j\Gamma_j\langle V|\hat n_j|W\rangle$. With
`mix_widths=True` the map uses all of it:

$$
\frac{1}{K-E_I-\omega}=\sum_k\frac{|R_k\rangle\langle L_k|}{z_k-E_I-\omega},
\qquad K=\mathrm{diag}(E_V)-\tfrac{i}{2}G,\quad L^\dagger R=1 .
$$

```python
m = rocis_rixs.spectrum(r, incident, loss, gamma_ev={'L2': .9, 'L3': .3},
                        fwhm_ev=.3, mix_widths=True)
print(m['poles']['energy_ev'][:6], m['poles']['fwhm_ev'][:6], m['poles']['condition'])
```

- Complex poles $z_k$ replace the levels. `poles` returns their
  positions and widths in eV, and `gamma_ev` keeps the diagonal widths.
- `direct` sums the squared residue of each pole, with equal poles
  taken together. Its meaning therefore changes with the option.
  `total` does not depend on this split. `direct='state'` is rejected.
- The option needs `'natural'` or a mapping. The operator assumes that
  holes in different $j$ levels decay into separate channels and acts
  among the intermediate levels only. The default stays `False`.
- `condition` is the largest product of right and left pole vector
  norms, one without mixing. Where two poles coalesce it diverges.
  Above $10^5$ the call raises an error instead of losing digits.
- `rocis_convergence.rixs` and `rixs_windows` accept `mix_widths` and
  solve each point with its own operator.

| Def2-SVP, all roots, 0.4 eV final width | PH₂ | TiO⁺ | TiF₃ |
|---|---:|---:|---:|
| Intermediate levels | 462 | 726 | 1158 |
| Total map change, relative L¹ | $5.0\times10^{-6}$ | 0.0099 | 0.0032 |
| Largest change / peak | $2.1\times10^{-5}$ | 0.040 | 0.0046 |
| Area ratio | 1.000 | 1.002 | 1.002 |
| `coupling` | $2.1\times10^{-5}$ | 1.2 | 12.5 |
| `condition` | 1.000 | 1.70 | 1.37 |
| GPU map, diagonal and mixed, s | 0.06, 0.26 | 0.33, 0.95 | 1.9, 3.6 |

These maps use the full windows of the [window scans](M3_ROCIS_WINDOWS.md).
For natural widths the diagonal rule is accurate to 1% there and to 3.3%
in the smaller TiO⁺ window above. `coupling` alone does not predict
the change, because close levels may both be dark. The effect grows
with the difference of the level widths. With 2.0 and 0.2 eV the PH₂
map in the window above changes by 0.59. The window convergence of the
[scan table](M3_ROCIS_WINDOWS.md#convergence) moves by less than 0.007.

[Tests](../tests/test_rocis_rixs_mixing.py) and the
[benchmark](../benchmarks/rocis_rixs_mixing.py) compare `total` with one
linear system per initial level and incident energy, without poles. The
largest difference is $5.2\times10^{-13}$ of the peak for the three
systems. Tests also cover elastic, polarized and emission maps, `direct`
from independent spectral projectors, scans against separate solves and
a two-level model through its coalescence. ORCA 7.0.0 has no
corresponding option.

## Validation and costs

[Tests](../tests/test_rocis_rixs.py) compare explicit complex path sums
for thermal initial mixtures, both grid conventions, distinct widths,
elastic pairs and circular polarization. They include destructive
interference, phase and degenerate rotations, the origin, disjoint
windows, extra spin sectors and PySCF full CI string contractions.
[GPU checks](../tests/test_rocis_rixs_gpu.py) cover conventional and
density-fitted ROHF with and without SOC, with a separate CPU replay of
the GPU states. [ORCA controls](ORCA7_DISCREPANCIES.md#rocis-rixs)
separate the two one-photon drivers from the scattering file diagnostics.

The table reports seconds for the second conventional def2-SVP run
with exact SOC and no extra spin sectors on four EPYC 7763 threads
or one A100 40 GB. The map time is the median of five additional
synchronized passes on a 256 by 257 loss grid with 0.4 eV widths,
including transfers. PH₂ uses `(2,4,5,7,0,14)` over 130–155 eV and
CH₂ uses `(0,0,1,2,0,8)` over 280–330 eV. Both span −1 to 40 eV loss.

| System | Device | Initial / intermediate / final | SCF | ROCIS + SOC | Map |
|---|---|---|---:|---:|---:|
| PH₂ | CPU | 2 / 78 / 78 | 0.096 | 0.103 | 0.0083 |
| PH₂ | GPU | 2 / 78 / 78 | 10.491 | 2.088 | 0.0066 |
| CH₂ | CPU | 3 / 66 / 132 | 0.096 | 0.053 | 0.0195 |
| CH₂ | GPU | 3 / 66 / 132 | 12.484 | 2.021 | 0.0165 |

CPU was faster overall for these small systems. Reusing the same GPU
states, the largest absolute difference across the three CPU and GPU
maps divided by the peak total was below $8.5\times10^{-16}$.
With separate SCFs the maximum was $4.0\times10^{-9}$. The timings
cover these two sizes and the selected windows only.
