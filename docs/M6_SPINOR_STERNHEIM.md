# The Sternheim approximation for nuclear couplings

For the [static four-component response](M6_SPINOR_SSC.md), the usual
`state.spin_spin()` includes electron–positron rotations in a fixed RKB
basis. The optional `spinor_ssc.sternheim` keeps electronic rotations and
adds the expectation of a local diamagnetic operator. They agree to
leading order in a complete small space. In a finite basis they answer
different questions.

```python
from pyscf import gto
from electrolites import x2c_spinor, spinor_ssc

m = gto.M(atom="H 0 0 0; H .13 -.07 .72", basis="6-31g**", verbose=0)
s = x2c_spinor.solve(m, conv_tol=1.e-13, conv_tol_grad=1.e-10)
a = spinor_ssc.sternheim(s, [(0, 1)], magnetization="point")
print(a.J_iso, a.J_diamagnetic)
print(a.with_isotopes({1: 2}).J_iso)
d = spinor_ssc.diamagnetic(s)
print(d.pairs, d.large, d.small)
```

The isotope, orientation, Hz and reduced-tensor conventions are those
of `spinor_ssc.kernel`. `magnetic` contains the positive-energy response
alone, including any requested first-order densities.
`diamagnetic.large` and `diamagnetic.small` are in atomic units of the
energy derivative. `J_diamagnetic` converts their sum to Hz using the
current isotopes. The direct nuclear dipole interaction is excluded.
The standalone `diamagnetic` needs only the ground-state spinors.
Choosing `negative=False` in the original kernel gives the electronic
part alone. Adding the local term to an explicit negative-space response
would double count that contribution.

## Ordered nuclear derivatives

Write $F_A=-\nabla G_A$ with $G_A=1/r_A$ or
$\mathrm{erf}(\sqrt{\zeta_A}r_A)/r_A$. For row $a$ on A and column $b$
on B the local term is

$$
D_{Aa,Bb}^{\rm OD} =
c^{-4} \int (\rho_L+\rho_S)
\left[\delta_{ab} F_A\cdot F_B-F_{B,a} F_{A,b}\right]\,d^3r.
$$

This follows by differentiating the quadratic vector potential
$\frac12 c^{-4}|\sum_A\boldsymbol\mu_A\times F_A|^2$ once at A and
once at B. Both orders occur in the square, as in
[ORCA 7, Eq. 5.119](https://www.faccts.de/docs/orca/7.0/manual/contents/spectroscopyproperties/nmr.html).
One can also replace the negative-energy denominator by $2c^2$,
use closure and take both orders of the Dirac vertices. The
anticommutator of two Dirac alpha matrices is twice the scalar product
times the four-component identity. This explains the diagonal LL and
SS structure discussed in [Yuan et al., Eqs. 33–34](https://research.vu.nl/ws/portalfiles/portal/363601181/yuan-et-al-2024-formulation-and-implementation-of-frequency-dependent-linear-response-properties-with-relativistic.pdf#page=12).
Keep the factor of two from the two ordered terms when converting
a quadratic energy coefficient to a mixed derivative. Interchanging
A and B transposes the tensor. Its antisymmetric part can be nonzero.

The LL density uses the spin trace in the original basis. The SS trace
uses $\sigma\cdot p$ applied to each small-basis function via an exact
Cartesian Gaussian expansion. The raw coefficients already carry the
kinetic scale. A second factor of $1/(2c)$ would be incorrect.
We use the [split Coulomb integrals](M3_NMR.md) on each basis.
If either Gaussian fits below $12/R_{AB}$ in the radial integral,
we integrate its entire interval and keep the other field analytic.
Otherwise the omitted product of two short-range tails is bounded
by the corresponding point-field bound. The default order is 48.
Check convergence in `nquad` for unusual basis sets or geometries.
For orders above 64 the synthetic shell is split to respect libcint's
primitive limit. Integrals are evaluated on the host. Density
transformations and contractions follow the SCF backend.

## Checking the factor in the printed isotropic formula

[Enevoldsen et al., Eq. 5](https://research.vu.nl/ws/files/1691674/131583.pdf#page=3)
print a coefficient of $1/3$ multiplying the scalar field product.
The trace of the tensor above is $3F_A\cdot F_B-F_A\cdot F_B$.
Its isotropic average therefore uses $2/3$ in the conventions of a
spin-summed density. We reconstructed the uncontracted bases directly
from Table I, including the distinct ratios for the three tightest H and
C/Si s shells and the d sequence. The tetrahedra use 1.09 and 1.48 Å.
The g factors are those of Sec. III. RHF is sufficient to check the
nonrelativistic orbital diamagnetic column of
[Table IV](https://research.vu.nl/ws/files/1691674/131583.pdf#page=5).

| Pair | Table IV (Hz) | Mixed derivative (Hz) | Half (Hz) | ORCA 7.0.0 grid 7 (Hz) |
| --- | ---: | ---: | ---: | ---: |
| ¹³C–H in methane | 0.24 | 0.238450 | 0.119225 | 0.238449 |
| H–H in methane | −3.50 | −3.503167 | −1.751584 | −3.503168 |
| ²⁹Si–H in silane | −0.02 | −0.019603 | −0.009801 | −0.019602 |
| H–H in silane | −2.37 | −2.370552 | −1.185276 | −2.370553 |

The mixed derivative reproduces all four entries at the printed
precision. These nonrelativistic data support the normalization and
leave the historical relativistic implementation undetermined.
The ORCA column uses the first pair of each kind and native nuclear
constants. All ten pairs in each of ten `ssdso` runs are
[archived](../benchmarks/data/spinor_sternheim_orca7.json), with and
without the three tightest s functions. Total RHF energies agree within
$3\times 10^{-10}$ hartree. The full silane basis gives a maximum
H–H difference of $3.83\times10^{-5}$ Hz with the default 49,388 points.
At `IntAcc 12`, angular grids 4 and 7 give 172,332 and 581,528 points
and differences of $3.83\times10^{-5}$ and $1.68\times10^{-6}$ Hz.
The angular refinement resolves most of this small numerical difference.

## Independent checks

At $c=12$, a real-space integral of the two occupied spinor components
uses explicit Pauli derivatives and Cartesian cross products on unpruned
level-9 grids with equal-radius partitions. Over HeH⁺, H₂, LiH and water,
point moments and Gaussian exponents 2.3 and 200, maximum absolute errors
in $c^4 D$ are below $7.5\times10^{-8}$ for LL and $1.4\times10^{-8}$
for SS. Grid partitioning matters close to the singularities.
For example, on HeH⁺ the default pruned level-9 grid with radii adjustment
gave a point LL error of $2.30\times10^{-4}$. Removing both choices
reduced it to $1.39\times10^{-9}$.

At physical $c$, the PySCF properties DHF Sternheim driver contracts
only LL. Compare like components, retaining SS separately. With 48
points in its radial transformation the LL components agree to
$2.4\times10^{-8}$ Hz. On water, the SS contribution reaches 0.00565 Hz.
The positive-space CPHF difference is $1.08\times10^{-5}$ Hz unscaled
and $1.53\times10^{-7}$ Hz after multiplying the external right-hand
sides by 100 and undoing that scaling in the solution.

For $c=60,120,240,480$, rescale both vertices back to fixed electromagnetic
units. Across the four test systems the maximum tensor errors relative to
the nonrelativistic total and DSO both decrease to less than 28% at each
doubling. On H₂ the isotropic reference is 359.878818 Hz. The fixed RKB
derivative approaches 335.361816 Hz, as predicted by the independent
[finite projector](M6_SPINOR_SSC.md). The Sternheim construction
approaches the conventional Ramsey total on CPU and A100.

```bash
python -m benchmarks.spinor_sternheim --mode hydride
python -m benchmarks.spinor_sternheim --mode grid --label water --level 9
python -m benchmarks.spinor_sternheim --mode limit --label H2 --gpu
python -m benchmarks.spinor_sternheim --mode pyscf --label water
python -m benchmarks.spinor_sternheim --prepare "$RUN"
for f in "$RUN"/hydride*/m.inp; do
    (cd "$(dirname "$f")" && "$ORCA_PATH/orca" m.inp >m.out)
done
python -m benchmarks.spinor_sternheim --collect "$RUN"
```
