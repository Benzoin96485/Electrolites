# Spin-conserving UHF XAS and resonant RIXS in the full CVS space

[`uadc_cvs_resolvent`](../electrolites/uadc_cvs_resolvent.py)
computes the neutral EE-UADC(2) response for an open-shell molecule.
It includes every intermediate state of the selected core-valence
separation (CVS) projection. Six right hand sides distinguish the
three incident polarizations of each dipole spin. The two spins
can couple through the electronic Hamiltonian even though the
calculation conserves $M_S$.
For a common valence linewidth the [second propagator](M3_UADC_RIXS_FINAL_RESOLVENT.md)
includes the complete final excitation space and retains interference
between every pair of spin-resolved paths.

## Nitrogen K edge of the amidogen radical

```python
from pyscf import gto, scf
from electrolites import uadc_cvs_resolvent as cvs

mol = gto.M(atom='N 0 0 0; H 0 .76 -.5; H .1 -.8 -.45',
            basis='cc-pvdz', spin=1, verbose=0)
mf = scf.UHF(mol).run(conv_tol=1.e-12)
r = cvs.run(mf, [397.732751, 406.659267], gamma_ev=.4, ncvs=1,
            nvalence=4, auxbasis='cc-pvdz-ri')
print(r.metadata['dimension'], r.metadata['singles'])
print(r.spin_tensor.shape, r.xas(), r.spin_xas()[1])
profile = r.spectrum(loss_ev=[1.6, 8.5, 9.4], fwhm_ev=.25)
print(profile['total'].shape, profile['units'])
```

The complete projection has 3,953 physical configurations. Each
incident energy requires a 39-dimensional singles solve. The
`spin_tensor` shape is `(2, 5, 2, 2, 3, 3)`. At the second incident
energy, `spin_xas()[1]` gives the following contributions per eV.

| Outgoing dipole spin | Incoming α | Incoming β |
|---|---:|---:|
| α | 0.00169678 | −0.00297005 |
| β | −0.00297005 | 0.00748250 |

The full oscillator strength density is 0.00323918 per eV. Adding
the two diagonal entries alone gives 2.83 times that value. The
off-diagonal entries encode interference. Individual contributions
can have either sign. The spin labels specify which electron spin
the dipole acts on at each vertex. Each vertex preserves that spin.
They do not denote spin flips, detected electron spins or total-spin
multiplets.

## Inputs and observables

* Use a real canonical molecular UHF reference with occupied and
  virtual orbitals of both spins. The implementation assumes a
  nonrelativistic, all-electron system in vacuum in a spherical
  basis. The reference and correlated states can have spin
  contamination. See [Stahl and Sokolov, Sec. II](https://arxiv.org/pdf/2403.06241#page=3).
  This example starts from the $M_S=1/2$ determinant with
  $\langle S^2\rangle=0.755990$. The calculation makes no assignment
  of a definite total spin to the intermediate or final states.
* Set `ncvs` to a common prefix count or `core_orbitals` to
  a pair of nonempty occupied MO index lists, alpha then beta.
  `frozen` accepts a common core count or two exclusions, which
  may include occupied and virtual orbitals. All indices refer to
  the original zero-based MO order of the corresponding spin. Keep
  each degenerate orbital group intact within $10^{-7}$ hartree.
  `auxbasis` specifies the ADC fit independently of the SCF fit.
* The core orbitals are excluded from MP correlation. Each
  intermediate configuration has one selected hole by default.
  `include_double_core=True` adds two-hole configurations with both
  holes selected. See [Herbst and Fransson, Sec. II and Fig. 1](https://arxiv.org/pdf/2005.05848#page=2)
  and [the UADC core orbital conventions](M1_UADC_XAS.md). The
  five entries of `metadata['block_sizes']` are the numbers of
  α and β singles followed by αα, αβ and ββ doubles.
* With `nvalence=0` the response requires no ADC eigenvectors.
  A positive count requests low spin-conserving valence roots and
  completes the last degenerate group. To reuse a valence solve `v`,
  call `cvs.analyze(v, ((0,), (0,)), x, gamma_ev=.4)`. Freeze the
  chosen cores in `v`. The remaining exclusions apply to both
  calculations. Select complete groups with `valence_indices`.
  Both solvers use the same valence MP amplitudes and correlation
  fit. An independent inertia check requires every intermediate
  energy to exceed the highest selected loss by more than
  $10^{-8}$ hartree.
* `spin_tensor[i,f,p,q,rho,lam]` is the complex amplitude for
  incident index $i$, final row $f$, outgoing and incoming dipole
  spins $p,q$ (0 for α, 1 for β) and Cartesian indices
  $\rho,\lambda$. The first row of `final` is −1 for the elastic
  channel. The remaining entries are the selected valence indices.
  The observable `tensor` sums over both spin axes before any
  polarization projection or squaring.
* `xas(polarization=None)` and `spin_xas(polarization=None)` use
  the same pole-energy oscillator weights per eV. A finite Cartesian
  unit vector, real or complex, selects one incident polarization.
  The four real entries of `spin_xas` add to the physical XAS.
  `spectrum` returns a coherent photon map with the
  [same angular choices and units as the finite pole sum](M3_ADC_RIXS.md).
  Energy grids and the positive Lorentzian FWHMs are in eV.
  `gamma_ev` is common to all intermediate states. `fwhm_ev` can
  be set per included final state, constant within a degenerate
  group. Elastic scattering is optional.
* `gpu=True` uses CUDA for the ADC contractions, reduced linear
  systems and photon map. `block_size` tiles the first virtual
  index. `max_memory` checks the estimated response workspace in
  decimal MB. Integral transforms and the valence eigensolver
  have additional requirements. The response retains a dense
  reduced system per incident energy. For long scans, split the
  frequencies into smaller calls.

## Spin-resolved projection

Let $P$ select the spin-conserving CVS configurations,
$z=(x+i\Gamma/2)/H$ with $H$ the number of eV per hartree, and
$M$ the real symmetric ADC excitation matrix in this projection.
The resonant electric-dipole term is

$$
 A^{pq}_{f,\rho\lambda}(z) =
 \langle f|r_\rho^p P (M-zI)^{-1}P r_\lambda^q|0\rangle .
$$

Both transition operators use $+r$. See
[Faber and Coriani, Eq. 1](https://backend.orbit.dtu.dk/ws/portalfiles/portal/163229397/rixs_Faber_Coriani.pdf#page=4)
for the order of the legs and the denominator and
[Scheurer et al., Eqs. 1–3](https://itempdf74155353254prod.s3.amazonaws.com/12179289/Complex_Excited_State_Polarizabilities_in_the_ADC_ISR_Framework_v1.pdf#page=4)
for ADC/ISR transition operators and damped response. Only the
resonant time ordering contributes here. The projection omits
spin-orbit coupling, nuclear dynamics and contributions outside
the specified active space and final window.

The [complex Schur elimination](M3_ADC_CVS_RESOLVENT.md#complex-schur-solve)
uses an orthonormal determinant metric $G=I$ for UHF. Occupied and
virtual pairs of like spin each use one strict lower triangle. The
αβ block retains all pairs once. The streamed rows of the coupling
and the diagonal doubles energies are shared with
[the spin-resolved inertia count](../electrolites/uadc_count.py).
The resulting six-column solve retains the off-diagonal spin
blocks of the singles matrix as well as every allowed doubles
contribution to its frequency dependence.

### Dipole and ground-state contractions

The [selected-hole ISR equations](M3_ADC_RIXS.md#selected-hole-contraction)
give the singles vertex by collecting the terms linear in the CVS
single. For a double excitation choose a single selected hole $i$
of spin $p$ as the first hole. Denote the partner spin by $t$, the
partner hole by $j$ and the virtuals by $a,b$. If the selected hole
was originally second, simultaneously exchange the holes and
particles. The two fermionic signs cancel. In this order the
outgoing vertex for a ground or valence bra $L$ reads

$$
 d_{L,ijab}^{p,\rho} =
 -\sum_k r^p_{\rho,ik} T^{pt,L}_{kjab}
 +r^p_{\rho,ia} X^{t,L}_{jb}
 -\delta_{pt} r^p_{\rho,ib} X^{t,L}_{ja}.
$$

For the ground bra, $X^{t,0}=0$ and $T^{pt,0}$ is the pair of
first-order MP amplitudes with spins $p,t$. For an excited bra,
use the unpacked valence singles and doubles. Like-spin doubles
are antisymmetric, so combining the two virtual orientations
cancels the factor $1/2$ in the doubles density. Both direct
vertices vanish on a double core hole but that block still changes
the effective Hamiltonian. The ground singles of spin $p$ use

$$
 s^p_{ia} =
 \frac{\sum_{t,j,c,d}(jd|ac)\,T^{pt,0}_{ijcd}
      -\sum_{t,k,l,c}(lc|ki)\,T^{pt,0}_{klac}}
      {\epsilon_i^p-\epsilon_a^p}.
$$

In chemists' notation each pair of the first integral has spin
$t,p$ respectively, as does each pair of the second integral.
The amplitudes vanish for occupied indices selected as cores.
This leaves no four-virtual ladder in the intermediate response.
The [original ISR derivation](https://files.isu.ru/ru/about/others/lab_kvant_himii/docs/ISR.pdf)
gives the subtracted one-body operator in Eqs. 24–27 and Appendix A.

For the elastic tensor write $B^{pq}=\operatorname{Im}(z A^{pq}_0)$
with the imaginary part taken entrywise in the real Cartesian
basis. The contribution to isotropic XAS is
$2\,\mathrm{tr}(B^{pq})/(3\pi H)$. For a complex unit polarization
$e$ use $2\operatorname{Re}(e^\dagger B^{pq}e)/(\pi H)$.
Reciprocity gives $B^{qp}=(B^{pq})^T$. Summing both spin indices
recovers the [full pole-energy weighting](M3_ADC_CVS_RESOLVENT.md#xas-normalization).

## Independent checks

Run the [benchmarks](../benchmarks/uadc_cvs_resolvent.py) on the
host or append `--gpu`.

```bash
python -m benchmarks.uadc_cvs_resolvent
python -m benchmarks.uadc_cvs_resolvent --adcc
python -m benchmarks.uadc_cvs_resolvent --window
```

* The first command uses [independent Slater–Condon matrices](../benchmarks/uadc_xas.py)
  and both ordered transition densities for NH₂/STO-3G. It sums
  every spin-conserving pole, including the uppermost resonance.
  The twelve cases include unequal spin spaces, interleaved core
  indices, asymmetric virtual exclusions, optional double core
  holes and conventional or independently fitted integrals.
  The physical dimensions are 9, 11, 29, 34, 60 and 66.
* `--adcc` constructs the full 150-dimensional spin-orbital CVS
  matrix with adcc 0.17.0. The core prefix contains one α and one
  β orbital. The unique selected hole in each configuration
  identifies the spin of the [modified transition moment](https://github.com/adc-connect/adcc/blob/v0.17.0/adcc/adc_pp/modified_transition_moments.py#L64-L77).
  The six real sources are solved directly at complex frequency.
  The spin-conserving response spans 60 physical configurations.
  Real and imaginary parts are separately embedded in the full
  adcc space. Its `state2state_transition_dm` returns two AO blocks
  for the outgoing operator. Both conventional and independently
  reconstructed RI interactions are tested.
* For each inelastic final state a single real sign aligns all
  frequencies, spin pairs and Cartesian entries. The elastic
  amplitude allows no sign adjustment. The benchmark divides
  the maximum absolute error by the peak of the corresponding
  final state, with a floor of $10^{-7}$ atomic units.

| Reference | Device | Cases | Elastic tensor | Inelastic tensor | Loss (eV) |
|---|---|---:|---:|---:|---:|
| Determinants | CPU | 12 | 3.22e−12 | 3.22e−12 | 7.64e−14 |
| Determinants | A100 | 12 | 2.01e−11 | 2.01e−11 | 4.94e−13 |
| adcc | CPU | 2 | 1.26e−14 | 1.25e−14 | 5.13e−14 |
| adcc | A100 | 2 | 8.66e−13 | 8.68e−13 | 3.85e−13 |

Across the determinant controls each spin contribution to both
isotropic and polarized XAS agreed within $3.89\times10^{-13}$
per eV. The elastic identity
$\operatorname{Im} A_0=(\operatorname{Im}z)Y^\dagger Y$
for the six-column determinant solution $Y$ held to within
$5.93\times10^{-11}$ atomic units.

[CPU tests](../tests/test_uadc_cvs_resolvent.py) also invert the
doublet spin projection, compare complete sums over explicitly
computed core eigenvectors and test water in the closed-shell limit.
The individual amplitudes of the lowest triplet-like valence state
are finite but their coherent sum vanishes. The bright singlet
amplitudes agree with the independent restricted calculation.
[CUDA tests](../tests/test_uadc_cvs_resolvent_gpu.py) verify that
all six columns are solved together on device and compare the full
spin tensors, loss and emission maps and closed-shell XAS.

## Nitrogen K-edge window study

`--window` uses the example geometry and basis, the same four
valence roots and a 0.4 eV core width. A separate finite core solve
defines the incident energies. The [inertia count](M1_UADC_COUNT.md)
verified both ranks of all six selected levels on both devices.
The complete propagator only takes the incident grid, orbital
selection and valence calculation. The table integrates inelastic
scattering over 0–20 eV loss at a 0.005 eV step, with 0.25 eV
final FWHM. The last three columns give signed area errors of the
finite pole sums relative to the full CVS calculation.

| Incident (eV) | Full area ($a_0^2$) | 2 poles | 4 poles | 6 poles |
|---:|---:|---:|---:|---:|
| 397.732751 | 2.039855e−4 | −0.00083% | +0.00178% | +0.00184% |
| 402.196009 | 4.759146e−7 | −8.202% | −4.551% | −4.497% |
| 406.659267 | 5.535506e−6 | −10.515% | −0.124% | −0.028% |
| 408.272903 | 2.148979e−6 | −92.739% | −2.081% | −1.881% |

At the midpoint of the two lowest resonances the six-pole sum
still underestimates the area by 4.50%, despite the successful
rank audit. This probes the sensitivity to the intermediate
window at fixed final states. The unshifted energies and chosen
widths serve as numerical controls. The CPU and A100 areas agreed
within $2.73\times10^{-15}\,a_0^2$ across all windows and the
individual XAS spin contributions agreed within
$4.28\times10^{-14}$ per eV.
