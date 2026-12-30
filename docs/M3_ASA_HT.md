# Fitting linear transition dipoles in absorption and Raman spectra

[Roadmap G14](Electrolites_Next_Development_Plan.md) extends
[ASA fitting](M3_ASA.md) to real Herzberg–Teller (HT) transition dipoles.
The same function of the **ground** normal coordinates enters absorption
and both light–matter interactions in resonance Raman scattering. This
allows intensity borrowing even at zero equilibrium dipole.

## A signed derivative fit

The following synthetic scan fixes the perpendicular derivative and
fits the parallel derivative and displacement. The Raman detector
has one unknown gain common to the two lines.

```python
import numpy as np
from electrolites import asa

options = dict(frequency=[840.], e00=18100., dipole=.71, gamma=220.,
               grid=np.linspace(16600., 21500., 33),
               laser=np.linspace(17000., 20200., 19), order=2,
               dipole_origin='excited')
data = asa.profiles(**options, displacement=[-.69],
                    dipole_derivative=[[.137, -.082, 0.]])
fit = asa.fit_profiles(**options, displacement=[-.6],
                       dipole_derivative=[[0., -.082, 0.]],
                       absorption=data['absorption'], raman=1.8*data['raman'],
                       vary=dict(displacement=True,
                                 dipole_derivative=[[True, False, False]]),
                       bounds=dict(dipole_derivative=(-.2, .2),
                                   displacement=(-1., .3)))
print(fit['rank'], fit['dipole_derivative'], fit['displacement'], fit['raman_scale'])
```

The expected rank is two. The fitted values are 0.137, −0.69 and a
Raman gain of 1.8. A fit to experimental data needs independently
calibrated absorption or a fixed nonzero dipole or derivative to set
the scale. Peak intensities alone can leave signs or directions ambiguous.

## Coordinates and units

For electronic surface $s$, use a real vector function in atomic units,

$$
 \boldsymbol\mu_s(x)=m_s\mathbf u_s + D_s^T(x-x_{\rm ref,s}).
$$

* `dipole` is the nonnegative magnitude $m_s$. `direction` gives the
  Cartesian direction $\mathbf u_s$ after normalization
  by the driver. The default is the positive x axis. A zero magnitude
  requires at least one nonzero derivative on that surface.
* `dipole_derivative` has shape `(modes, 3)` or `(states, modes, 3)`.
  Each row is in atomic units per dimensionless ground coordinate.
  The shorter form initializes all states alike. Each state then has
  independent fit variables. Omit this parameter for the Condon model.
* `dipole_origin='ground'` uses $x_{\rm ref}=0$. With `'excited'` the
  reference is the signed displacement $k_s$. The ground intercept is
  recalculated at every trial, including changes to $k_s$ and $D_s$.
  These are the [vibronic absorption conventions](M3_VIBRONIC.md).
  If the derivative is supplied in a different basis, transform it
  **before** fitting. Changing the origin alone does not rotate it.
* Preserve the electronic phase of the dipole and its derivative.
  Reversing both for one surface leaves all observables unchanged.
  Reversing a ground mode requires changing its displacement and
  derivative signs on every surface and its row in each Duschinsky matrix.

The [weight and bound conventions](M3_ASA.md#controlling-the-fit)
apply to both scans. Derivatives and displacements have signed bounds
when derivatives are supplied. An explicit `vary` mask can free entries
starting at zero. Without a mask, nonzero derivatives vary. In a
Raman-only fit magnitudes stay fixed by default. If every magnitude
is zero, keep at least one nonzero derivative fixed. This removes the
common scaling freedom. Check the reported Jacobian rank for other
degeneracies, including rotations of the entire Cartesian frame.

## Ordered scattering amplitudes

For one initial level $i$, final level $f$ and electronic state $s$,
write $G_s$ for the resonant resolvent with poles at
$E_{00,s}+\nu_s\cdot v-\nu_g\cdot i-\nu_{\rm in}-\mathrm i\gamma_s$.
The outgoing polarization is the row and the incident polarization
is the column,

$$
 A^{fi}_{s,ab}=\langle f|\mu_{s,a}(x)G_s\mu_{s,b}(x)|i\rangle .
$$

This is the resonant term of the
[Kramers–Heisenberg sum in the ORCA 7 ESD manual, Eq. 5.66](https://www.faccts.de/docs/orca/7.0/manual/contents/spectroscopyproperties/esd.html).
The sign of the imaginary part can be reversed consistently for real
moments without changing the activities. Use
$x_j|n\rangle=(\sqrt{n_j}|n-e_j\rangle+
\sqrt{n_j+1}|n+e_j\rangle)/\sqrt 2$ at each end.
The [implementation](../electrolites/_asa_modes.py) reuses symmetric
oscillator matrix elements and contracts their weights into nine
ordered components. It retains the constant term, both single
derivative terms and the double derivative. The Boltzmann weight and
time phase always belong to the original initial level $i$.

Add amplitudes over electronic states before evaluating the activity.
For the sum $A$, put $S=(A+A^T)/2$ and $K=(A-A^T)/2$. These are
ordinary transposes, even for complex amplitudes.

| `tensor` | Activity |
|---|---|
| `'norm'` (default) | $12\|A\|_F^2$ |
| `'isotropic'` | $\tfrac32(\lvert\mathrm{tr}\,A\rvert^2+7\|S\|_F^2+5\|K\|_F^2)$ |
| `'symmetric'` | $\tfrac32(\lvert\mathrm{tr}\,A\rvert^2+7\|S\|_F^2)$ |

The full angular average uses 90° scattering, incident polarization
perpendicular to the scattering plane and both outgoing polarizations.
It follows from the [three invariants in Eqs. 1–2](https://pmc.ncbi.nlm.nih.gov/articles/PMC4632188/).
The symmetric option removes the antisymmetric amplitude, as supported
by the [ORCA controls](ORCA7_DISCREPANCIES.md#linear-dipoles-in-esd-raman-spectra).
The two angular conventions coincide for Condon transitions.

Apply the [static gap average](M3_ASA_SURFACES.md#static-gap-fluctuations)
to each intensity. Then add thermally weighted lines with the same
occupation change. `activity` excludes the photon factor and fitted
gain. `raman` includes both. [Thermal populations, reverse lines and
difference bands](M3_ASA_MODES.md) use the same truncation settings
as for constant dipoles. Absorption uses an analytic thermal trace.

## Checks and limits

The [independent calculation](../benchmarks/asa_thermal.py) integrates
oscillator wavefunctions times the actual linear field in Cartesian
components by Gauss–Hermite quadrature. It sums intermediate poles and
averages polarizations using the six unoriented axes of an icosahedron.
Those directions integrate the required fourth moments exactly.
Increasing the intermediate basis from 16 to 22 levels per mode and
lowering the initial probability floor from $10^{-16}$ to $10^{-19}$
changes the test spectra by less than $2\times10^{-13}$ of peak.

Four [noiseless inversions](../benchmarks/asa_ht.py) at 146 K cover two
electronic states, two mixed modes, independent and shared disorder and
the norm and full angular observables. Each recovers four derivatives,
two displacements and two angles at rank eight. Each withholds 16
absorption samples and 14 lasers on 12 signed Raman lines. The maximum
held-out error is below $3\times10^{-11}$ of peak for absorption and
$1.2\times10^{-10}$ of each line's peak for Raman. These are numerical
tests of the specified model. Experimental identifiability depends
on the data. The [ESD comparison](ORCA7_DISCREPANCIES.md#linear-dipoles-in-esd-raman-spectra)
reports the discrepancies separately.

```bash
python -m benchmarks.asa_ht
python -m benchmarks.asa_ht_orca
python -m pytest -q tests/test_asa_ht.py
```

Both the CPU and [GPU](M3_ASA_GPU.md) implementations assume harmonic
surfaces, fixed temperature, real input moments and the resonant term
only. They accept supplied derivatives. The [electronic driver](M3_VIBRONIC.md)
can provide tracked derivatives for an isolated state. Dense derivative arrays
increase the number of neighbouring oscillator pairs quadratically in
the active mode count. Paths and initial states are processed in blocks.
Very soft modes can still require many levels. Check convergence of
weak lines as well as `omitted_population`.
