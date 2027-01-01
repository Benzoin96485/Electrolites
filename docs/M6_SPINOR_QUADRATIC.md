# First hyperpolarizabilities of a spinor Dirac–Coulomb reference

```python
from pyscf import gto
from electrolites import x2c_spinor

mol = gto.M(atom="Li 0 0 0; H 0 0 1.5949", basis="sto-3g", verbose=0)
state = x2c_spinor.solve(mol, conv_tol_grad=1.e-10)
static = state.quadratic()
shg = state.quadratic((.04, .04))
mixed = state.quadratic((.04, 0.), damping=(.005, 0.), density=True)
```

The input energies are \(z_b=\omega_b+i\gamma_b\) and
\(z_c=\omega_c+i\gamma_c\) in atomic units. The outgoing channel
has energy \(z_b+z_c\). Use a negative real input for difference
frequency generation. One damping value applies to *both* inputs, so
the width adds in the output. For a dc perturbation specify zero damping
in its own slot. The output is
\(\beta_{abc}=\partial^2\mu_a/\partial F_b\partial F_c\).
A Taylor series for identical perturbations carries \(1/2\) separately.
The optional `rkb_density[b,c]` is the mixed density derivative in
the original unscaled large/small basis. Both arrays remain on device
for a GPU state.

## Derivative

The [second order TDHF expansion](https://joshuagoings.com/assets/qr-tdhf.pdf)
can be implemented with the [real orbital response matrix](M6_SPINOR_RESPONSE.md).
Use orthonormal coordinates and write \(P\) for the stationary projector.
Let \(D_b,D_c\) denote the two linear response densities and
\(F_i=r_i+G(D_i)\), with \(G=J-K\) extended complex-linearly.
First differentiate \(P^2=P\). The part of \(D_{bc}\) diagonal in
occupied/virtual blocks is

\[
 D^\mathrm{diag}_{bc}=T-PT-TP,\qquad T=D_bD_c+D_cD_b .
\]

For the remaining two blocks solve

\[
 (z_b+z_c)D_{bc}=[F,D_{bc}]+[G(D_{bc}),P]
                         +[F_b,D_c]+[F_c,D_b] .
\]

The commutators enter with opposite signs in the excitation and
de-excitation source vectors. Both include the potential due to the
diagonal blocks. Hermitian and anti-Hermitian pieces are sent separately
through the Coulomb and exchange kernels. Conjugating an incoming
amplitude in the reverse channel at the same complex energy changes
this equation. The observable is \(-\mathrm{Tr}(r_a D_{bc})\).

`negative=False` restricts **all** responses to the same fixed electronic
space. The full calculation includes negative-branch rotations at every
order. Neither model describes pair creation or contains a correlated
kernel. The stationary-reference, length-gauge and pole restrictions of
the linear solver apply to both inputs and the sum frequency.

## Independent checks

[The explicit reference](../benchmarks/spinor_quadratic.py) inverts
the full density-matrix Liouvillian on independent complex spherical
spinor integrals at two nonzero complex energies. It includes diagonal
blocks among the unknowns and does not use the orbital Hessian or
idempotency. With \(c=12\), H, HeH⁺, LiH and water at a background
field give a maximum difference below 4.0e−10 in the first
hyperpolarizability and 8.5e−9 in the density for both projector
choices on CPU. Static and optical responses differentiated along an
oblique static field on three closed shells agree within 1.2e−7 a.u.
for the contracted tensor and 1.9e−6 for the density.
The tests also cover input interchange, frequency reversal, the
lossless permutation symmetry and the full AO idempotency derivative.

```sh
python -m pytest tests/test_spinor_quadratic*.py
python -m benchmarks.spinor_quadratic --gpu
python -m benchmarks.spinor_quadratic_water --gpu --speed 1200 --freeze-negative
python -m benchmarks.spinor_quadratic_water --gpu
```

The water test uses the geometry, diffuse shells and tensor contraction
of the [coupled-cluster check](M6_CCSD_QUADRATIC.md). Compare the
nonrelativistic limit with the HF columns in [Beaujean and Champagne,
JCP 145, 044311, Tables I and II](https://pure.unamur.be/ws/files/13849459/Coupled_cluster_evaluation_of_the_frequency_dispersion_of_the_first_and_second_hyperpolarizabilities_of_water_methanol_and_dimethyl_ether.pdf#page=5).
For d-aug-cc-pVDZ they give −9.04 a.u. at zero frequency and −9.67
for second harmonic generation with 9400 cm⁻¹ incident light. The
finite light speed result measures a different Hamiltonian.
