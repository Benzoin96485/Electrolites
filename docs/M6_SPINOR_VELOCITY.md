# Dirac current and electric response in a four-component orbital basis

```python
from pyscf import gto
from electrolites import x2c_spinor

m = gto.M(atom="O 0 0 0; H .1 .8 .54; H -.2 -.72 .58",
          basis="sto-3g", verbose=0)
s = x2c_spinor.solve(m, conv_tol_grad=1.e-10)
v = s.velocity([0., .04, -.04])
print(v.velocity_static, v.modified_velocity, v.length_velocity)
w = s.velocity(.06, damping=.002, current="commutator")
print(w.modified_velocity - w.dipole_dipole)
```

The API uses atomic units, real frequencies, a common nonnegative
damping and time dependence $\exp(-izt)$. Choose `gpu=True` in
`x2c_spinor.solve` for CUDA. Each response matrix has the observable
index first and the source second. `density=True` returns the raw
RKB orbital density response to a **positive** current operator.
Use `regularize=False` to compute only the direct length and current
blocks, for example when a static current drives a zero mode.

For one electron, [the direct spectrum](M6_SPINOR_SPECTRUM.md) also gives
signed line strengths and independent angular-momentum benchmarks.

## Two currents

The default current is velocity $c\boldsymbol\alpha$ without the
electron charge. Both signs of the Dirac spectrum can contribute, as
in [Topcu and Derevianko, Eqs. (18)–(20)](https://arxiv.org/pdf/1308.0573#page=4).
In our unscaled small-component basis the upper-right block for axis
$a$ is $ic\sum_b \sigma_a\sigma_b\langle\partial_b\chi|\chi\rangle$.
The lower-left block is its adjoint. The same metric transformation
used in the SCF moves these operators to the orthogonal basis.
`negative=False` freezes the negative-energy sector of the stationary
Fock operator. In neither calculation are negative-energy states occupied.

`current="commutator"` constructs a finite-space control current using
the projected TDHF generator. Its regular response agrees identically
with length response. The difference between the two choices probes
the projection error of the physical operator. No forced agreement or
electron-count substitution enters the Dirac calculation.

## Subtractions, including a magnetic reference

With the [real orbital coordinates](M6_SPINOR_RESPONSE.md), write $R,V$
for the three position and current columns, $L=H-izJ$, $J(x,y)=(y,-x)$.
The susceptibility between columns $A,B$ is $2 A^T L^{-1}B$.
The problem has real sources but complex independent orbital channels.
The two mixed contractions below generally differ.

Solve $HT=V$ and put $B=JT$. Write $K=2V^TL^{-1}V$ and
$C=2R^TL^{-1}V$. From $L^{-1}V=T+izL^{-1}B$ and
$V^TL^{-1}=T^T-izB^TL^{-1}$ one obtains

$$
K=K_0+iz\,K_1+z^2(2B^TL^{-1}B),\qquad
C=C_0+iz(2R^TL^{-1}B).
$$

| Attribute | Expression |
|---|---|
| `dipole_dipole` | $2R^TL^{-1}R$ |
| `velocity`, `velocity_static` | $K$ and $K_0=2V^TT$ |
| `velocity_slope` | $K_1=2T^TJT$ |
| `dipole_current`, `mixed_static` | $C$ and $C_0=2R^TT$ |
| `current_dipole` | $C_0^T-iz(2B^TL^{-1}R)$ |
| `modified_velocity` | $2B^TL^{-1}B$ |
| `length_velocity`, `velocity_length` | $2R^TL^{-1}B$ and $2B^TL^{-1}R$ |

The implementation contracts these regular terms directly, including
at zero. For a paired reference $C_0$ and $K_1$ vanish. An individual
member of a Kramers doublet can have a nonzero skew coefficient $K_1$.
For H/6-31G** at $c=12$ its magnitude reaches 2.40e−4 with both
branches, reversing sign for the partner. Subtracting $K_0$ alone in
this case leaves a simple pole in $(K-K_0)/z^2$. The returned regular
part removes that term explicitly. No part of the raw tensor is lost.

For the commutator control take $T=-JR$ and $V=HT$. Then $B=R$.
A dark nullspace can make the static solution nonunique. The
commutator uses this specified generator, while the Dirac solve uses
the minimum-norm representative with the usual driven-pole checks.

## Optional fixed spin direction

An unrestricted determinant may have almost free collective spin
rotations. In NH₂/STO-3G the free-axis frozen-branch regular tensor
can reach $10^{16}$ at zero frequency. In some large-speed cases
the residual check also rejects the static solve. Inspect
`static_min_abs_eigenvalue`, `static_residual` and `residual`.
A small residual does not bound the response of a nearly free mode.
Each simultaneous source is checked at its own scale.

`fixed_axis=True` constrains the *direction* of the integrated Pauli
spin $\mathrm{diag}(\boldsymbol\sigma,\boldsymbol\sigma)/2$.
The internal Cartesian axis is calculated from the reference. A state
with unresolved mean spin is rejected. The two orthonormal transverse
tangent columns $D$ constrain just the two directional derivatives,
leaving the longitudinal component and other modes free. The static and
dynamic equations both use the bordered system

$$
\begin{pmatrix}H-izJ&D\\D^T&0\end{pmatrix}
\begin{pmatrix}X\\\lambda\end{pmatrix}
=\begin{pmatrix}A\\0\end{pmatrix}.
$$

Only the orbital block carries a frequency shift. The identities above
still hold in the tangent space, where two sources differing by $D\lambda$
are equivalent. For the commutator, project $T=-JR$ along $JD$ to satisfy
$D^TT=0$. A singular projected symplectic form raises an error. The
reported static eigenvalue is for the bordered system when constrained.
`response`, `multipole` and `spinor_multipole.atomic` support the same
constraint. These clamped directional derivatives exclude reorientation
of the integrated spin. Free response remains the default.

## Validation

```bash
python -m benchmarks.spinor_velocity
python -m benchmarks.spinor_velocity --physical
python -m benchmarks.spinor_velocity --fixed-axis --physical
for label in water-sto-3g water-def2-SVP amid-sto-3g amid-def2-SVP
do
  python -m benchmarks.spinor_velocity_orca --name "$label"
done
```

The first independent test shifts the origin of the spherical-spinor
Zeeman integrals to recover each current component. It assembles the
complex RPA matrices and compares all 36 raw response elements and
the current-driven density for H, HeH⁺, LiH and H₂O. At physical
speed on CPU the largest discrepancies in the operator, response
and density were 6.4e−14, 3.84e−9 and 2.44e−9. The constrained NH₂
test builds the spin operator independently from second derivatives
on a single center, then eliminates the spin fields from the
unconstrained complex susceptibility. The A100 raw tensors agree
within 1.45e−9 at $z=0.13+0.007i$.

For H the signed sum of one-electron transitions reproduces the
physical-speed raw, modified and mixed tensors within 4.8e−13 on CPU.
Freezing the negative branch requires care. The one-electron Coulomb
and exchange variations cancel in the full response, but the Fock
operator and the bare Hamiltonian define different virtual projectors.
Project the bare Hamiltonian *into the same Fock virtual space* before
diagonalization. Simply discarding the negative-energy bare eigenstates
gives errors of 2.27e−4 at $c=12$ and 1.80e−6 at physical speed.
This is an internal projection test.

### Comparison with complete nonrelativistic spectra

The [archived ORCA 7.0.0 data](M3_VELOCITY_RESPONSE.md) contain all
10 and 95 singlet roots for water and all 22 and 175 spin-conserving
roots for NH₂ in STO-3G and def2-SVP. The benchmark uses 0, 0.04
and 0.13i Eh. Use `--gpu` for CUDA and `--speed 320` to double the
three extrapolation speeds from the standard 160, 320 and 640.
The comparison projects onto time-even observables by averaging the
forward and transposed reverse contractions. For the mixed block the
reverse contraction must exchange the two *operators* as well. The API
retains both original blocks. The NH₂ controls fix the spin direction
to compare with a collinear UHF calculation.

At large $c$, the negative modes have energy $-2c^2+O(1)$ and
current proportional to $c$. Their leading static contribution survives.
For a real spatial density $P$ summed over spins, let
$G_i=\langle\partial_i\chi|\chi\rangle$ and $T$ be the kinetic integral.
Contracting the negative-space projector between the two Dirac currents
gives $-sI$ in the nonrelativistic time-even limit with

$$s=\sum_i \mathrm{Tr}\left[P G_i(2T)^{-1} G_i^T\right].$$

This follows by taking the scalar part of the Pauli products and
using the symmetry in the two momentum indices. For water in STO-3G
$s=3.41587332$ even though there are ten electrons. The extrapolated
full static diagonal is (−3.319454, −0.959080, −1.950788), while the
frozen-sector diagonal is (0.096419, 2.456793, 1.465086). This offset
enters only the comparison of $K$ and $K_0$ against a nonrelativistic
reference, with no offset for length, modified or mixed response.

With the standard speeds, an independent spatial calculation and
the ORCA sum give the following maximum deviations across both
projectors and all three frequencies. Values are bounds in a.u.

| Basis sets and systems | Control | Length | Raw current after projection | Modified velocity | Mixed |
|---|---|---:|---:|---:|---:|
| H₂O, both bases | Spatial HF | 2.1e−9 | 1.5e−9 | 8.0e−9 | 3.3e−9 |
| H₂O, both bases | ORCA RPA | 2.4e−8 | 7.4e−9 | 2.6e−8 | 2.0e−8 |
| NH₂, both bases | Spatial HF | 1.1e−8 | 1.1e−7 | 6.4e−7 | 8.4e−8 |
| NH₂, both bases | ORCA RPA | 1.2e−6 | 1.1e−7 | 5.3e−7 | 2.6e−6 |

The near spin-rotation modes amplify differences between the
self-consistent references. Doubling the extrapolation speeds
reduces the odd part in NH₂/STO-3G from 5.73e−5 to below 5e−8.
It does not uniformly improve the even quantities. The ORCA
comparison uses the archived nonrelativistic RPA transitions,
without assuming that an ORCA dynamic current calculation is available.
