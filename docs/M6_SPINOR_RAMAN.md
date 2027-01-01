# Four-component IR and frequency-dependent Raman derivatives

```python
from pyscf import gto
from electrolites import x2c_spinor

mol = gto.M(atom="Li 0 0 0; H 0 0 1.5949", basis="sto-3g", verbose=0)
state = x2c_spinor.solve(mol, conv_tol_grad=1.e-10)
r = state.raman(.074, damping=.006)
apt = r.dipole                    # atom, Cartesian displacement, dipole
da = r.polarizability             # atom, Cartesian displacement, output, input
```

All Cartesian derivatives use bohr and atomic units. The dipole gradient
is static even for a nonzero optical frequency. The polarizability
gradient is evaluated at \(z=\omega+i\gamma\). A fixed laboratory origin
and an optional electric bias are taken from [the SCF state](M6_X2C_SPINOR.md).
The response includes all positive and negative complement rotations.
`atoms` selects distinct zero-based centers, in input order. With a
complete list, `translation=True` recovers one explicit two-electron term
from its zero sum. Disable that option to compute all terms separately.
The component tables and final derivatives are returned on the host.

## Quasienergy and moving basis

Apply [Gao et al., Eqs. 14, 15, 22 and 23](https://munin.uit.no/bitstream/handle/10037/7207/article.pdf%3Bsequence%3D1#page=9)
to a complex Dirac–Coulomb determinant. Use the HF interaction \(G=J-K\).
Write \(P\) for the orthonormal-frame density and \(D\) for its AO form.
With \(i\dot P=[F,P]\) and \(P^2=P\), the energy-weighted density in
the orthonormal frame for a static nuclear displacement satisfies

\[
 W=PFP+\tfrac{i}{2}(\dot P P-P\dot P)=\tfrac12(FP+PF).
\]

The time-dependent terms matter even though the final pair of
frequencies sums to zero. In the formulas below all densities and
their derivatives are mapped back to the AO frame. Superscript \(R\)
denotes the explicit nuclear derivative of an integral. For the
[linear](M6_SPINOR_RESPONSE.md) and
[quadratic](M6_SPINOR_QUADRATIC.md) electric derivatives use
\((-z,z)\) for \((a,b)\), including the sign of the imaginary part.
The first leg solves the transposed optical problem. Setting both
widths positive would describe a different output frequency.

\[
 -\partial_R\alpha_{ab}(z)=\mathrm{Tr}\big[
  r_a^R D_b + r_b^R D_a + (h^R+G^R(D))D_{ab}
             +G^R(D_a)D_b-S^R W_{ab}\big].
\]

For the dipole derivative, use a single dc input with the corresponding
first-order densities and include the nuclear charge term. The explicit
Coulomb potential derivative includes four slots, applying both electron
interchanges and both adjoints to shell tiles, and preserves all Pauli
and exchange terms. Complex densities use the complex-linear extension
of the Hermitian kernel. Derivatives of all large and small electric
operators use the exact Cartesian derivative basis.

The zero-frequency mixed equation can have a driven zero mode, for
example for a degenerate spin reference. In this case the algorithm
raises an error even with nonzero optical damping. The calculation
assumes a well-defined derivative of a stationary state in a finite
basis. It does not include resonant vibronic structure.

For a direct derivative of the induced density along a given displacement,
see [spatial Raman response](M6_SPINOR_SPATIAL_RAMAN.md). It solves with
one static nuclear leg and one optical leg. Its treatment of a smoothly
transported Kramers pair is checked against a one-electron spectral sum.

## Normal modes

Given a compatible harmonic Hessian `h`, use
`vibrations.ir_modes(mol, h, r.dipole)` and
`spinor_raman.activities(mol, h, r.polarizability)`.
Masses are in amu, wavenumbers in cm⁻¹, IR intensities in km/mol
and Raman activities in Å⁴/amu. An arbitrary complex mode tensor
\(T=t I+S+A\) has symmetric traceless part \(S\) and antisymmetric
part \(A\). For a uniform incident direction \(u\), average
\(|u^T T u|^2\) and \((\|T u\|^2-|u^T T u|^2)/2\).
The fourth moment of \(u\) gives the following parallel and crossed
intensities in the conventional activity normalization.

\[
 I_\parallel=45|t|^2+6\|S\|^2,\qquad
 I_\perp=4.5\|S\|^2+7.5\|A\|^2 .
\]

Activities sum these two contributions. A purely crossed line has
infinite depolarization ratio. An inactive line has ratio zero.
Laser and temperature prefactors are excluded.

## Independent controls

[The benchmark](../benchmarks/spinor_raman.py) compares analytic
gradients at \(c=12\) with four reoptimized nuclear displacements.
Across HeH⁺ in two bases, LiH and water the maximum errors are
2.9e−9 for the dipole, 8.8e−9 for static polarizability and 6.3e−9
for complex polarizability at \(z=.074+.006i\). Differentiating
the nuclear gradients in a static electric field gives 4.9e−9 and
5.8e−5 for the contracted first and second derivatives. The second
difference of forces is more sensitive to SCF accuracy. With every
center differentiated, the dipole translation sum equals the net
charge times the identity within 1.2e−14. The polarizability sum
vanishes within 7.1e−14. The tests also exercise non-spherical AOs,
finite nuclear charge, signed frequencies, shell-pair tiling, the
real symmetric activity limit and a direct Lebedev angular average.

```sh
python -m pytest tests/test_spinor_raman*.py
python -m benchmarks.spinor_raman
python -m benchmarks.spinor_raman --gpu --physical
```
