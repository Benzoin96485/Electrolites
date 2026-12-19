# Resonant inelastic X-ray scattering with high-spin ROCIS

`rocis_rixs` uses two donor ranges in a common [ROCIS space](M3_ROCIS.md).
The same eigenvectors enter absorption and emission. This preserves the
relative phases required for interference. Both legs are electric dipole
transitions in the length representation. [SOC](M3_ROCIS_SOC.md) is optional.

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
  two closed donor ranges and all singly occupied acceptors.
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
  level order. Equal-energy partners require equal widths.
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
