# Directional charge displacement (J01, J03)

Measure how many electrons move across a plane when a molecular density
changes. The input may be any real symmetric molecular AO density or
an [EDA result](M3_EDA_NOCV.md). The plane orientation is independent
of the molecular coordinate axes. The calculation integrates the
Gaussian expansion analytically. There is no finite box or density grid.

```python
import numpy as np
from pyscf import gto, scf
from electrolites import eda_nocv, eda_displacement as cd

mol = gto.M(atom="Au 0 0 0; C 0 0 1.95; O 0 0 3.09", charge=1,
            basis="def2-svp", ecp={"Au": "def2-svp"})
mf = scf.RHF(mol).run(conv_tol=1.e-11)
r = eda_nocv.eda(mf, [[0], [1, 2]], charges=[1, 0], counterpoise=False)
start, end = mol.atom_coords()[[0, 1]]
cuts = cd.boundaries(r, [0, 1])
print(cuts)
z = np.linspace(-4., 10., 701)
curves = cd.analyze(r, z, origin=start, axis=end-start, max_groups=3,
                    degeneracy_tol=1.e-5)
print(curves.total.charge, curves.total.first_moment)
for subspace, profile in curves.groups:
    print(subspace.indices, profile.charge)
if cuts:
    at = cd.analyze(r, [x for x, _ in cuts], origin=start, axis=end-start,
                    max_groups=3, degeneracy_tol=1.e-5)
    print(at.total.charge)
```

## Definition and sign

All coordinates, including `origin` and `distances`, are in bohr.
The unit normal $\hat n$ points from the origin toward increasing $z$.
With $s=\hat n\cdot(\mathbf r-\mathbf o)$ define

$$
Q(z) = \int_{s\le z}\Delta\rho(\mathbf r)\,d^3r,\qquad
Q'(z)=\int \delta(z-s)\Delta\rho(\mathbf r)\,d^3 r.
$$

`charge` contains $Q$ in electrons and `density` contains $Q'$ in
electrons/bohr. Positive $Q$ means an electron gain on the low-$z$
side, in the convention of [Fusè et al., Eq. 2](https://doi.org/10.1039/C7CP00982H).
For an axis from metal to carbon this means net flow toward the metal.
A first moment of electron density has the opposite sign to its electric
dipole contribution. For a neutral deformation $\int Q\,dz=-\int s\Delta\rho\,d^3r$.
Reversing the normal at a fixed origin gives
$Q_{-\hat n}(-z)=N-Q_{\hat n}(z)$ where $N$ is the whole-space integral.

* `project(mol, dm, distances)` treats any leading axes of the AO
  density matrix as a batch. A stack of two spins stays a stack.
  `electrons` and `first_moment` are whole-space integrals even when
  the requested planes cover only a small slab.
* `analyze` adds Pauli, orbital and optional MP2 density differences.
  It accepts `channel="total"` or an available spin channel. The
  [subspaces](M3_EDA_CHANNELS.md) in `groups` resolve the orbital term.
  `max_groups` applies per spin. The unresolved orbital remainder includes
  all omitted pairs. Set the limit to zero for the stages alone.
* `boundaries` finds sign-changing intersections of the two fragment
  SCF densities evaluated **on the line** between the given atoms.
  It returns every resolved interior root and its common point density
  in electrons/bohr³. This is a convention for choosing a plane.
  These roots need not be extrema of $Q$. With CP each fragment uses its
  ghost basis. Other fragments and MP2 corrections do not enter this
  line search. Increase `samples` to resolve close roots. Tangencies,
  endpoints and densities at or below `density_min` are excluded.

## Gaussian integrals

For a primitive product with exponent $p$, center $\mathbf P$ and
$\sigma=(2p)^{-1/2}$, expand Cartesian factors on each axis in
probabilists' Hermite polynomials of $(x-P_x)/\sigma$.
Multiplication by $x-A_x$ uses
$uH_k(u)=H_{k+1}(u)+kH_{k-1}(u)$.
Under projection onto $\hat n$ a product of orders $i,j,k$ integrates
conditionally to
$n_x^i n_y^j n_z^k H_{i+j+k}(u)$, where
$u=(z-\hat n\cdot(\mathbf P-\mathbf o))/\sigma$.
This follows by conditioning the generating function of three
independent normal variates on their linear combination.

With the scalar overlap and contracted density included in coefficients
$c_k$, a product contributes
$\sum_k c_k H_k(u)\phi(u)/\sigma$ to the plane integral and
$c_0\Phi(u)-\phi(u)\sum_{k>0}c_k H_{k-1}(u)$ to the cumulative integral.
Here $\phi,\Phi$ are the unit normal density and distribution.
Its moments are $c_0$ and
$c_0\hat n\cdot(\mathbf P-\mathbf o)+\sigma c_1$.
The implementation blocks primitive pairs and planes. Host code
constructs angular weights and locates crossings. With a CuPy density,
AO contractions and the normal integrals run on the GPU. The returned
profiles are NumPy arrays. The operator uses real Gaussian molecular AOs
in Cartesian or spherical form. ECP calculations include explicit
electrons only. Use [four-component plane integrals](M6_SPINOR_DISPLACEMENT.md) for
electronic densities in a spinor basis.

## Native density check

[The benchmark](../benchmarks/eda_displacement_orca.py) exports signed
`calc.NOCV{spin}_{pair}.tmp` files with ORCA 7.0.0 `orca_plot`. It
checks the input, channel, pair, atom coordinates, origin, spacing and
signs, then contracts each plane by composite Simpson integration.
The [archive](../benchmarks/data/eda_displacement_orca7.json) holds
60 profiles, covering 30 pairs at two resolutions. A second integral
over the plane values is compared to the exact difference of $Q$ at
the slab boundaries. No normalization or scale factor is applied.

| System | Points per side | Max plane error, e/bohr | Max slab error, e |
|---|---:|---:|---:|
| H₂···H₂ HF | 97 → 193 | 8.52e−7 → 1.13e−9 | 2.78e−6 → 3.65e−9 |
| NH₂···H₂ UHF, CP | 65 → 129 | 4.35e−9 → 4.40e−9 | 3.68e−9 → 3.62e−9 |
| Cu⁺, Ag⁺, Au⁺ with CO, HF and PBE0 | 49 → 97 | 9.33e−5 → 1.48e−6 | 1.64e−5 → 1.31e−6 |

These are CPU maxima. The NH₂ and metal comparisons cover the slabs
[2, 4] and [1.20, 2.352] bohr respectively. They do not validate a
grid integral through the heavy nucleus. A100 repeats all eight SCFs.
Relative to CPU the largest changes in the slab residual and in $Q$
at the line crossings are 8.63e−9 and 1.74e−8 electrons. Independent
tests integrate tilted planes through g functions by Gauss–Legendre
quadrature and use AO overlap and position integrals for the moments.

## Why the crossing must be specified

The scalar ECP on Au gives a second crossing close to the core.
The root chosen can even change the sign at HF. The following
def2-SVP values use the fragment axis in the example.

| Au⁺–CO | Distance, bohr | Pauli, e | Orbital, e | Total, e |
|---|---:|---:|---:|---:|
| HF | 0.202897 | +0.052241 | −0.054674 | −0.002433 |
| HF | 2.000596 | +0.014887 | +0.092634 | +0.107521 |
| PBE0 | 0.201810 | +0.056318 | −0.041771 | +0.014547 |
| PBE0 | 2.009378 | +0.021228 | +0.125934 | +0.147162 |

At the PBE0 bond-region crossing the first three subspaces contribute
+0.296845, −0.152498 and −0.018072 e. The second contains a degenerate
pair. The residual is −0.000341 e. The near-degeneracy and its sensitivity
to relativity can be compared qualitatively with
[De Santis et al., Table S1 and Fig. S4](https://doi.org/10.1021/acs.jctc.7b01077.s001).
Their high-speed-of-light control has equal second and third occupations
(0.27950), while their relativistic result gives 0.36518 and 0.32377.
Our scalar ECP covers neither their four-component Hamiltonian nor their
basis set. The quantitative reference above is the direct native grid.

```sh
python -m benchmarks.eda_displacement_orca
python -m benchmarks.eda_displacement_orca --gpu
python -m benchmarks.eda_displacement_orca --case au-HF au-PBE0
# Use a fresh scratch directory for the full cube files.
python -m benchmarks.eda_displacement_orca --orca "$ORCA" --folder "$OUT" \
    --archive "$OUT/profiles.json" --workers 4
```
