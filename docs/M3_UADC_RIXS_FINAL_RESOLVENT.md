# Open-shell RIXS through full CVS and valence UADC(2) spaces

[`uadc_rixs_final_resolvent`](../electrolites/uadc_rixs_final_resolvent.py)
uses two damped propagators for spin-conserving resonant scattering
from a canonical UHF reference. Both the intermediate core-excited
space and the valence final space are complete within their respective
projections. A 36 by 36 complex matrix retains the interference
between every pair of dipole spins and Cartesian components.
All energy arguments are in eV.

## Amidogen at the nitrogen K edge

```python
import numpy as np
from pyscf import gto, scf
from electrolites import uadc_rixs_final_resolvent as rixs

mol = gto.M(atom='N 0 0 0; H 0 .76 -.5; H .1 -.8 -.45',
            basis='cc-pvdz', spin=1, verbose=0)
mf = scf.UHF(mol).run(conv_tol=1.e-12)
x = [397.7327509, 406.6592674]
r = rixs.run(mf, x, [1.6, 8.5, 9.4], ncvs=1, auxbasis='cc-pvdz-ri',
             gamma_ev=.4, fwhm_ev=.25)
print(r.metadata['core_dimension'], r.metadata['final_dimension'])
print(r.spin_density.shape)
print(r.xas(), r.spin_xas().sum(axis=(1, 2)))
out = r.spin_spectrum()
print(out['total'], out['units'])
print(out['diagonal'] + out['interference'])
print(np.trace(r.zeroth_moment, axis1=1, axis2=2).real)
```

There are 3,953 intermediate and 6,292 final configurations.
`spin_density.shape` is `(2, 3, 36, 36)`. The two XAS values per eV
are 0.07080095 and 0.00323918. The traces of the inelastic zeroth
moment are 0.65617809 and 0.03548803.

Use `ncvs` for the same occupied prefix of each spin, or use
`core_orbitals=(alpha, beta)` for two nonempty index lists in the
original zero-based MO order. Their sizes may differ. `frozen`
defines spectator orbitals and can exclude virtuals. The selected
holes are frozen in the ground correlation problem. The projection
and basis restrictions are those of the [UHF core propagator](M3_UADC_CVS_RESOLVENT.md#inputs-and-observables).
`auxbasis` applies to ADC correlation. The default uses conventional
ADC integrals. `include_double_core=True` admits two selected holes
in intermediate doubles.

The spin-conserving model fixes $M_S$ while allowing mixing between
the two spin sectors of the response. A UHF reference may be
spin contaminated. See [Stahl and Sokolov, Sec. II](https://arxiv.org/pdf/2403.06241#page=3).
The dipole spin labels identify the spin of the electron acted on at
each vertex. A single electric dipole preserves that spin. The labels
cannot be interpreted as observed total-spin multiplicities. The
model omits spin flips, spin-orbit coupling, nuclear motion and the
antiresonant time ordering.

## Reading the spin matrix

The input `gamma_ev` is the intermediate Lorentzian FWHM. `fwhm_ev` is
the final FWHM. Both must be finite positive scalars. Give exactly one
of `loss_ev` and `emission_ev`. The [two-propagator conventions](M3_ADC_RIXS_FINAL_RESOLVENT.md)
apply to `spectrum()`, `xas()`, `elastic_tensor`, `density` and the two
unbroadened moments. A polarization pair, the orientational average
or a detector angle can be chosen after the solve. By default, the
map integrates over emission directions and polarizations and
excludes the elastic line. Set `elastic=True` to include the elastic
tensor at zero loss with the same final linewidth.

* `spin_elastic_tensor[i,p,q,r,l]` has incident row $i$, outgoing
  spin $p$, incoming spin $q$, outgoing Cartesian component $r$ and
  incoming component $l$. Spin indices 0 and 1 denote α and β.
  `spin_xas()` follows the [signed core oscillator contributions](M3_UADC_CVS_RESOLVENT.md#dipole-and-ground-state-contractions).
* `spin_density[i,j,a,b]` uses loss or emission column $j$ and the
  two flattened channel indices $a,b$, each ordered as
  $9(2p+q)+3r+l$. The first channel is conjugated.
  `spin_zeroth_moment` and `spin_first_moment_ev` use the same order
  without the loss or emission axis. The coherent result sums both
  ordered spin-pair axes. The moments exclude the elastic channel and
  photon factors. The energy-weighted moment uses discrete energies,
  before any Lorentzian broadening.
* `spin_spectrum()` additionally returns `spin[i,j]`, a Hermitian
  four by four matrix in the order αα, αβ, βα, ββ (`spin_pairs`).
  This uses the same photon factors as `spectrum()`. The trace
  `diagonal` adds four intensities separately. The real sum of
  off-diagonal entries `interference` can have either sign.
  Their sum equals the physical `total`. In the closed-shell limit
  the full result recovers [restricted singlet RIXS](M3_ADC_RIXS_FINAL_RESOLVENT.md).
  In this limit some spin-resolved components couple to triplet
  poles that cancel in the coherent sum.

## Operator and metric

For each spin $p$ let $o_p,v_p$ count valence holes and active
virtuals. Use all singles $o_p v_p$, like-spin doubles
$\binom{o_p}{2}\binom{v_p}{2}$, and mixed doubles
$o_\alpha o_\beta v_\alpha v_\beta$. The packed spin-orbital
basis is orthonormal. Both like-spin pairs use strict lower triangles.
The mixed block has α first. The final projector retains zero selected
holes even if the two projected spectra overlap. Both projected
energy origins are the same core-frozen MP ground state.

For each core solution, write $Y^p_{ia}$ for the single and
$Z^{pu}_{ijab}$ for the double after restoring the selected hole
$i$ to first position. An exchange of both particle and hole pairs
has positive sign. Like-spin virtual exchange alone has negative sign.
Recover $Z$ by dividing the ground doubles source minus the coupling
to $Y$ by $D-z$, with the [core shift and spin conventions](M3_UADC_CVS_RESOLVENT.md#spin-resolved-projection).
Only configurations with one selected hole enter emission directly.

For a fixed outgoing spin $p$ and component $r$ suppress the incoming
labels. Write $R^p$ for the outgoing position matrix, $s^u$ for the
second-order singles and $T^{pu}$ for first-order doubles in the
core-frozen ground state. With $k,j$ valence holes define

$$
 w^u_{ka}=-\delta_{up}\sum_i R^p_{ik}Y^p_{ia},\qquad
 b_{ac}=-\sum_i Y^p_{ia} R^p_{ic},\qquad
 K_{pk a,u j b}=T^{pu}_{kjab}.
$$

Let $O$ be the block-diagonal occupied MP difference density.
Taking the adjoint in the **valence** coefficients of the
[selected-hole matrix elements](M3_ADC_RIXS.md#selected-hole-contraction)
gives the singles source

$$
 F^u_{ja} =
 \left[w+\tfrac12(O^\mathsf{T} w + (K^\mathsf{T})^2 w)\right]^u_{ja}
 +\delta_{up}[s^p b^\mathsf{T}]_{ja}
 +\sum_{ic} R^p_{ic} Z^{pu}_{ijca}.
$$

The matrix $K$ acts on a flattened spin, hole and virtual index.
Its two applications can connect different spins. For the doubles
source define the ordered blocks

$$
 B^{pu}_{kjab}=\sum_c b_{ac} T^{pu}_{kjcb},\qquad
 C^{pu}_{kjab}=-\sum_i R^p_{ik} Z^{pu}_{ijab}.
$$

For $p\ne u$ use $B+C$ and restore α-first order by simultaneous
pair exchange when $p=\beta$. For $p=u$ take the distinct-pair
entries of $(I-P_{ab})B+(I-P_{kj})C$. The occupied pair of $B$
and the virtual pair of $C$ are already antisymmetric. Counting each
like-spin pair once absorbs the factors of $1/2$ in the one-body
operator. The subtracted operator follows [Schirmer and Trofimov,
Eqs. 24–27 and Appendix A](https://files.isu.ru/ru/about/others/lab_kvant_himii/docs/ISR.pdf).

Collect the resulting 36 columns as $F$ and let
$w_f=(\Delta+i\gamma/2)/H$, with $H$ the number of eV per hartree.
The shared [valence elimination](M3_ADC_RIXS_FINAL_RESOLVENT.md#spectral-density-and-closure)
uses the identity metric here. With $V=(M_v-w_f I)^{-1}F$ the
spectral density is

$$
 S=\frac{F^\dagger V-V^\dagger F}{2i\pi H}
  =\frac{\gamma}{2\pi H^2}V^\dagger V .
$$

The second equality gives an independent norm check. This follows
the two-vector structure of [Lee, Zhai and Chan, Eqs. 12–15](https://arxiv.org/pdf/2305.08184#page=5).
The resonant sign uses [Faber and Coriani, Eq. 1](https://backend.orbit.dtu.dk/ws/portalfiles/portal/163229397/rixs_Faber_Coriani.pdf#page=4).
The photon prefactor follows [Dick, Eqs. 82–83](https://arxiv.org/pdf/2204.05309#page=12).

## Batching and validation

The core calculation uses six right-hand sides. Each incident
energy contributes 36 to the valence solve. `incident_block_size`
defaults to two for a loss grid. Emission grids use one incident
energy per batch. `frequency_block_size` controls the number of
simultaneous final shifts and `block_size` bounds the first
virtual tile. `metadata['workspace_mb']` estimates response memory
including the retained complex matrices, which require
$(36^2+9^2)N_x(N_y+2)$ complex numbers for $N_x$ incident and $N_y$
final points. Budget additional memory for transformed integrals and
allocator caches. `gpu=True` uses CUDA for both shifted systems,
the outgoing operator and the default analyzers. Returned arrays
are on the host. Use `device='cpu'` on the map methods to contract
the spectra there.

Run the [independent benchmark](../benchmarks/uadc_rixs_final_resolvent.py)
with `--gpu` appended for CUDA. Only the second command needs adcc.
The [CPU suite](../tests/test_uadc_rixs_final_resolvent.py) covers
complete eigenstate sums, independent orbital phases, spin inversion,
the closed-shell limit, a narrow triplet line, empty sectors, emission
grids and closure at large final width. [CUDA tests](../tests/test_uadc_rixs_final_resolvent_gpu.py)
also check the dimensions and actual device of each solve.

```bash
python -m benchmarks.uadc_rixs_final_resolvent
python -m benchmarks.uadc_rixs_final_resolvent --adcc
python -m benchmarks.uadc_rixs_final_resolvent --window
python -m pytest -q tests/test_uadc_rixs_final_resolvent*.py
```

The first comparison builds the two projected matrices on explicit
NH₂/STO-3G spin occupations and evaluates dipoles between **all**
pairs of their eigenstates. It uses conventional and cc-pVDZ-RI
integrals, single and double core-hole sectors and three choices of
holes and spectators. The latter two have overlapping spectra and
unequal spin partitions. Final dimensions are 104, 25 and 8.
Each map includes the full complex polarization matrix, elastic
tensor, both moments, an integrated spectrum and a complex analyzer
with all ordered spin-pair interferences.

The external calculation uses adcc 0.17.0. The 150-dimensional
CVS matrix acts on native transition moments split by the selected
hole spin. In the 245-dimensional valence matrix the native spin
orbital labels select all 104 configurations with $\Delta M_S=0$.
The benchmark checks their decoupling from the other configurations
and the two lowest poles against the native eigenvectors. Native
state-to-state densities convert the six complex core columns into
36 ordered source columns on the full valence basis. A second dense
solve gives the norm form of $S$ at six losses for each integral
choice. This path uses no Electrolites ADC amplitudes or densities.

## Nitrogen edge and sensitivity to the final window

Use the same cc-pVDZ/cc-pVDZ-RI amidogen calculation as the
[intermediate window study](M3_UADC_CVS_RESOLVENT.md#nitrogen-k-edge-window-study),
with the complete CVS projection held fixed. The reference has
$\langle S^2\rangle=0.755990$. The full intermediate and final
singles solves have dimensions 39 and 136. The valence sector
contains 76 and 60 singles and 1,026, 4,560 and 570 doubles in
αα, αβ and ββ order. Inertia counts bracket the four lowest roots
at offsets of $10^{-6}$ hartree. Both CPU and A100 return ranks
$(0,1)$ through $(3,4)$.

The table gives the fraction of the full trace of the inelastic
zeroth moment recovered by the lowest $k$ final states. The mean
loss divides the trace of the first stick moment by the trace of
the zeroth. The last column measures the relative error in the
full zeroth moment if the four spin-pair intensities are added
incoherently.

| Incident (eV) | $k=1$ | $k=2$ | $k=4$ | Mean loss (eV) | Incoherent error |
|---:|---:|---:|---:|---:|---:|
| 397.7327509 | 48.52% | 48.52% | 90.92% | 8.4205 | +12.46% |
| 402.1960092 | 26.78% | 27.63% | 52.92% | 14.6458 | +19.12% |
| 406.6592674 | 0.52% | 33.33% | 42.48% | 13.9845 | +186.45% |
| 408.2729033 | 0.09% | 0.26% | 3.83% | 15.2363 | +122.23% |

For the actual photon map with 0.4 and 0.25 eV FWHMs the incoherent
error changes sign across the grid. It is −24.34% at 397.7327509 eV
and 25 eV loss, and +335.49% at 402.1960092 eV and 15 eV loss.
The latter point is a weak signal of $2.99\times10^{-9}\,a_0^2$/eV.
These figures apply to this particular model and grid.

## Numerical errors

The bounds below use each observable's maximum absolute difference
divided by its reference peak. The spin matrix and both moments include
all 36 by 36 complex entries. Each determinant comparison includes a
polarized map with elastic scattering and all 16 interference entries.

| Reference | Device | Cases | Spin elastic amplitude | Spin density | Zeroth moment | First moment | Polarized spin map |
|---|---|---:|---:|---:|---:|---:|---:|
| Determinants | CPU | 12 | 3.22e−12 | 8.57e−13 | 8.57e−13 | 8.57e−13 | 9.01e−13 |
| Determinants | A100 | 12 | 2.01e−11 | 1.51e−11 | 1.50e−11 | 1.48e−11 | 1.51e−11 |
| adcc | CPU | 2 | 1.37e−14 | 7.29e−15 | 9.84e−15 | 8.78e−15 | — |
| adcc | A100 | 2 | 8.66e−13 | 6.44e−13 | 6.46e−13 | 6.12e−13 | — |

For the cc-pVDZ study the CPU and A100 photon maps agreed within
$9.22\times10^{-15}\,a_0^2$/eV over all 44 points in the full
spectrum and the three partial sums. The mean losses agreed within
$2.62\times10^{-11}$ eV. The largest absolute reduced equation
residual was below $5.41\times10^{-15}$ in this study and
$7.41\times10^{-14}$ in the determinant controls.
