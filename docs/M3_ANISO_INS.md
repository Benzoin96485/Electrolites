# Magnetic inelastic neutron scattering from a finite cluster

`electrolites.aniso_ins` predicts the magnetic dipole contribution to
single-crystal and powder spectra. The spin Hamiltonian and local
operators come from the [one- and many-center models](M3_ANISO.md).
The scattering calculation is an independent extension beyond the
interfaces described in ORCA 7
[`SINGLE_ANISO`](https://www.faccts.de/docs/orca/7.0/manual/contents/spectroscopyproperties/single_aniso.html)
and [`POLY_ANISO`](https://www.faccts.de/docs/orca/7.0/manual/contents/spectroscopyproperties/poly_aniso.html).
The native comparison below tests energies and product-state vectors.
For ordered periodic crystals see [spin waves and polarized
neutron scattering](M3_ANISO_SPIN_WAVE.md).

## Use

```python
import numpy as np
from benchmarks.aniso_ins import copper_sites, radial
from electrolites import aniso_ins as ins

s = ins.Scattering.from_centers(copper_sites(), [(0, 1, -298.)])
r = s.powder([0.5, 1., 2., 4.], 77., factors=radial)
print(r.levels_cm, r.sizes, r.populations)
print(r.transfer_mev, r.intensity_mu_b2, r.cross_section(80.))
edges = np.linspace(-50., 50., 1001)
bins = r.bins(edges, fwhm_mev=.5, incident_mev=80.)
cr = s.crystal([[1., 0., 0.], [0., 0., 1.]], 77.,
               polarization=[0., 0., 1.], elastic=True)
print(cr.nonflip_mu_b2, cr.plus_minus_mu_b2, cr.minus_plus_mu_b2)
```

* `from_centers` uses the [site operators](M3_POLY_ANISO_LOCAL.md)
  in a retained product space with $H_{\rm ex}=-\sum_{i<j} \mathbf S_i
  \cdot J_{ij}\mathbf S_j$. Exchange is in cm⁻¹ and fields are in T.
  Each center needs a Cartesian position in bohr. Dipolar coupling is
  optional. The dimension limit defaults to 512. Only retained states
  enter the partition function and the final states.
* `from_model` represents one SOC manifold as a point moment.
  Collapsing a coupled cluster this way loses site interference at finite
  wave number. `from_effective` takes a [downfolded cluster](M3_POLY_ANISO_VIRTUAL.md)
  with the effective local moments and a separate list of positions in
  matching site order. Check the validity of the reduction for every
  populated and observed level.
* `Scattering(energies_cm, moment_mu_b, positions_bohr, field=...)` accepts
  sorted eigenvalues and Hermitian magnetic moments with axes
  (site, Cartesian, final state, initial state) already in the energy
  basis. The field describes this diagonalization. For the constructors
  that start from an electronic model, the physical moment is
  $-(\mathbf L+g_e\mathbf S)$ in units of $\mu_B$.
* `factors` takes a real scalar, one value per site, a matrix with
  one row per wave number and one or all site columns, or a function of
  the vector of wave numbers returning such data. Values multiply
  amplitudes. The default is one. `form_factor` evaluates rows
  $(A,a,B,b,C,c,D)$ as $A e^{-a s^2}+B e^{-b s^2}+C e^{-c s^2}+D$
  for $s=Q/(4\pi)$. Use tabulations within their fitted range.

## Conventions and derivation

Let $\mathbf Q=\mathbf k_i-\mathbf k_f$ in Å⁻¹. Positive energy transfer
$\Delta=E_f-E_i$ in meV means the neutron loses energy. In a crystal set
$\mathbf u=\mathbf Q/Q$ for a nonzero vector. With site positions
converted to Å, form the amplitude

$$
\mathbf M_{fi}(\mathbf Q)=
 (\mathbf 1-\mathbf u\mathbf u^T)
 \sum_s F_s(Q)e^{i\mathbf Q\cdot\mathbf r_s}
 \langle f|\boldsymbol\mu_s|i\rangle.
$$

The unpolarized stick carries $p_i|\mathbf M_{fi}|^2$ in $\mu_B^2$.
The initial per-state weight is $p_i=e^{-E_i/k_BT}/Z$ at positive
temperature, or the uniform ground-manifold weight at zero K. The
default degeneracy width is $10^{-8}$ cm⁻¹ with a roundoff floor.
Group a multiplet by its full spread, use its mean energy and sum over
all initial and final sublevels. This removes the choice of vectors
inside degenerate spaces. Set the tolerance below any resolved splitting.
`populations` includes the multiplicity. Each column has one pair of
multiplet indices `initial` and `final`. Equal gaps from distinct pairs
remain separate. `elastic=True` includes every intramultiplet matrix
element. Otherwise a one-level system returns zero columns.

For ideal longitudinal polarization analysis, choose a right-handed
orthonormal frame $(\mathbf x,\mathbf y,\mathbf p)$ with spin axis
$\mathbf p$. The neutron operator $\boldsymbol\sigma\cdot\mathbf M$
gives nonflip weights $|\mathbf p\cdot\mathbf M|^2$ and spin-flip
weights $|(\mathbf x\pm i\mathbf y)\cdot\mathbf M|^2$, each multiplied
by $p_i$. `plus_minus` takes the plus sign and names the incident spin
first. Half the sum of the spin-flip weights plus the nonflip weight
recovers the unpolarized result. Reversing initial and final levels and
$\mathbf Q$ exchanges these two spin-flip channels, with a ratio
$e^{-\Delta/k_BT}$ for reverse to forward intensity. The phase and
magnetic length follow [Xu and Dai, Eqs. (2)–(3)](https://arxiv.org/pdf/2611.04050#page=4).
The channel formulas here follow directly by taking spinor matrix elements.

For a randomly oriented zero-field sample use the exact angular integral

$$
\left\langle(\mathbf 1-\mathbf u\mathbf u^T)e^{iQ\mathbf u\cdot\mathbf r}
\right\rangle_{\mathbf u}
=\tfrac23 j_0(Qr)\mathbf 1+
j_2(Qr)(\hat{\mathbf r}\hat{\mathbf r}^T-\tfrac13\mathbf 1).
$$

The trace fixes the scalar coefficient. Contracting twice along the
separation vector gives $2(j_0+j_2)/3$ from the second Legendre
polynomial. This is the Cartesian form of the powder interference
factors of [Waldmann and Güdel, Eqs. (25)–(26) and Appendix C](https://arxiv.org/pdf/cond-mat/0508225#page=8).
At coincident sites the $j_2$ term vanishes. The code computes the
coherent square first and adds the pair corrections in $j_0-1$ and
$j_2$. A small-argument series preserves a weak dipole-forbidden
transition even at $10^{-9}$ Å⁻¹. `powder(0., T)` gives the angular
limit. For nonzero field rotate both the field and the scattering vector
into each molecular frame and diagonalize anew. The analytic powder
routine rejects such a field.

`cross_section` multiplies by $(2.695\ \mathrm{fm})^2 k_f/k_i$,
giving 0.07263025 barn/sr per $\mu_B^2$ before the wave number ratio.
For each sharp line the outgoing energy must be positive and
$|k_i-k_f|\le Q\le k_i+k_f$, with $\hbar^2/2m_n$ about
2.07212 meV Å². A crystal also requires the correct incident direction
for a given instrument. `bins` integrates the selected lines over the
given edges, optionally after unit-area Gaussian smearing in energy.
The result is a weight per bin. Divide by bin widths for a density.
The left endpoint belongs to each bin and the last right endpoint is
included. A finite window discards tails. This model omits multiple
scattering, nuclear amplitudes, interference with them, absorption,
dispersion between clusters and instrumental angular acceptance.

## Copper acetate from independent magnetic data

Use the [susceptibility estimate of −298 cm⁻¹](https://www.sciencedirect.com/science/article/pii/S0020169309007348)
and the [reported diffraction separation of 2.614(2) Å](https://www.sciencedirect.com/science/article/abs/pii/S2210271X15001024)
for hydrated copper acetate. Two spins 1/2 with the illustrative
isotropic $g=2$ give a singlet ground state and a triplet at
36.94729 meV. [Güdel, Stebler and Furrer](https://iopscience.iop.org/article/10.1088/0022-3719/13/20/005)
report a 37 meV line in a deuterated single crystal with a dependence
on the relative direction of the Cu–Cu bond and $\mathbf Q$.
This comparison uses the reported energy and angular behavior in the
abstract. It ignores isotope shifts. The triplet fractions from the model
are 1.1322% at 77 K and 41.8101% at 300 K, close to the susceptibility
paper's estimates of 1.2% and 41.8%.

At zero temperature with unit form factors the singlet identity
$\mathbf S_1|s\rangle=-\mathbf S_2|s\rangle$ gives the exact loss weights
$g^2[1-\cos(\mathbf Q\cdot\mathbf d)]$ in a crystal and
$g^2[1-\sin(Qd)/(Qd)]$ in powder. At $Qd=\pi$ the unscaled crystal
weights parallel and perpendicular to the bond are 8 and 0 $\mu_B^2$.
For an incident 80 meV neutron the following are **model predictions**
with the [tabulated Cu²⁺ radial form factor](https://mcphase.github.io/webpage/manual/node164.html).
Both 0.5 and 1 Å⁻¹ are outside the loss window.

| Temperature (K) | 2 Å⁻¹ (barn/sr) | 4 Å⁻¹ (barn/sr) |
|---:|---:|---:|
| 77 | 0.16917616 | 0.05933158 |
| 300 | 0.09957073 | 0.03492034 |

## Pressure dependence in the (Mn₄)₂ dimer

[Sieber et al., Figs. 2–3 and Eqs. (1)–(3)](https://arxiv.org/pdf/cond-mat/0606279#page=2)
fit two axial $S=9/2$ subunits to INS measurements. With pressure $p$ in
kbar the fitted coefficients in μeV are $D=-62.2-0.037p$,
$B_4^0=-0.0071+0.000022p$ and $J=7.3+0.20p$. Their exchange is
$+J\mathbf S_A\cdot\mathbf S_B$, so pass $-J$ to `from_centers` after
unit conversion. The [high-spin model](M3_ANISO_GIANT_SPIN.md) uses
$B_2^0=D/3$. A different constant term in $O_4^0$ cancels from gaps.
This is a reconstruction with fitted inputs. The independent energy
check uses fixed-total-$M$ tridiagonal matrices in μeV and the analytic
$M=9\to8$ pair. In the latter the symmetric and antisymmetric final
states shift the axial transition by 0 and $-9J$ respectively.

| Pressure (kbar) | Cold line (meV) | Thermal symmetric (meV) | Thermal antisymmetric (meV) |
|---:|---:|---:|---:|
| 0 | 0.553250 | 0.521456 | 0.455756 |
| 17 | 0.571188 | 0.525231 | 0.428931 |

The cold line lies near the reported ambient 0.55 meV feature and
moves upward under pressure. The thermal pair is visible in the model
at 3.5 K. The benchmark also lists transitions at 19 K. It sums the two
site self terms at unit form factor to identify allowed transitions,
omitting intersite interference and the spatial spin distribution inside
each Mn₄ group. These weights serve only to select lines.

## Reproduction and native scope

```bash
python -m benchmarks.aniso_ins
pytest -q tests/test_aniso_ins.py
# Optional ORCA 7 replay in a fresh scratch directory
export ORCA_PATH=/absolute/path/to/orca
ulimit -s unlimited
python -m benchmarks.aniso_ins --native "$RUN"
diff benchmarks/data/aniso_ins_orca7.json "$RUN"/aniso_ins_orca7.json
```

The [benchmark](../benchmarks/aniso_ins.py) writes each deck and launches
`"$ORCA_PATH"/otool_poly_aniso < poly.in > poly.out 2> poly.err` from
its case directory. A regular input file is significant on this build.
Sending the identical `af` deck through a pipe gave exit 2 and an illegal
seek on unit 5 at `otool_aniso/poly/all_data_poly.f90` line 3050.
With a seekable file, all five runs exited 0 and printed
`POLY_ANISO ENDED  OK`. The tool supplied with ORCA 7.0.0 printed
v1.0.0, compiled 04-12-26. Its SHA-256 was
`dad896bd4b5ef19049f1e2c0ceac807b5c4da040d608ee925f0959f64f18097a`.
Two fresh extractions gave byte-identical [records](../benchmarks/data/aniso_ins_orca7.json).

Use two type B doublets with $g=2$, `PRLV 3` and `PAIR` values
−298, −149, +298 or 0 cm⁻¹, or `LIN3` values (−312, −278, −298) cm⁻¹.
The four energies agree exactly at printed precision in each case.
Read the real and imaginary parts of the printed vectors by product
labels, mapping $(i,k)$ to the zero-based row $2(i-1)+k-1$.
Unitary checks precede the transformation of explicit Pauli operators
on each site. Using these vectors and energies in the **same** powder
routine at 77 K with elastic terms and $Q=0,0.6,1.8,3.5$ Å⁻¹ gave
a maximum weight difference of $3.25\times10^{-9}\,\mu_B^2$ from the
direct diagonalization. The comparison probes native eigenspaces.
Independent scattering checks in the [tests](../tests/test_aniso_ins.py)
include the singlet formula, a 27 by 64 direction quadrature for a
complex three-site system and a pair of CoCl₄²⁻ centers, explicit neutron
spinors, detailed balance, rotational and degenerate-basis covariance,
kinematic rejection and conservation of weak lines during binning.
