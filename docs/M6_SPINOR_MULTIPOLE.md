# Four-component multipole response and quadratic external fields

```python
from pyscf import gto
from electrolites import x2c_spinor, spinor_multipole

mol = gto.M(atom="O 0 0 0; H .1 .8 .54; H -.2 -.72 .58",
            basis="sto-3g", verbose=0)
s = x2c_spinor.solve(mol, field=(0., 0., 1.e-4),
                     qfield=(2.e-4, 0., 0., 1.e-4, 0., 0.),
                     origin=(.1, .2, .3), conv_tol_grad=1.e-10)
print(spinor_multipole.moments(s))
r = s.multipole([0., .08, -.08], damping=.003, density=True)
print(r.dipole_quadrupole.shape, r.residual)
print(s.gradient(), s.hessian())
a = spinor_multipole.atomic(s, 0., damping=.08, level=5)
print(a["response"].shape, a["response_error"])
```

All coordinates and electric fields in the API use atomic units. The
[ORCA decks](../benchmarks/data/multipole_orca7.json) specify origins
in ångström. The [spinor reference](M6_X2C_SPINOR.md) is an all-electron
finite-basis Dirac–Coulomb stationary point. A background field changes
the determinant. Passing `origin` to `multipole` changes the measured
multipoles and their probe fields at that fixed determinant.

## Operators, translation and geometry

For $x=r-O$ define $p=(x,y,z,x^2,y^2,z^2,xy,xz,yz)$. The laboratory
potential on one electron is $F\cdot x+x^T U x/2$. The last six entries
of the field vector are `qfield`, with twice the first three coefficients
on the diagonal of $U$ and each mixed coefficient on both symmetric
entries. A nucleus contributes $-Z$ times the potential. The negative
field derivative therefore includes nuclear point charges. The small
component uses the matrix of $(\sigma\cdot p_{\rm op})\,p_i(x)\,
(\sigma\cdot p_{\rm op})$ obtained by differentiating the Gaussian
basis on both sides. Both blocks undergo the same metric orthogonalization
as the SCF. Calculations with a field contract its six coefficients
before transforming the momentum factors.

The first matrix index is the measured multipole and the second the
perturbation. The full nine perturbations share one [coupled orbital
Hessian](M6_SPINOR_RESPONSE.md). A scalar or vector of real frequencies
and a common nonnegative imaginary part specify $z$. The result retains
both channels, complex phases and the unsymmetrized mixed blocks.
`negative=False` freezes negative-energy variations. For the traceless
ORCA convention let $P$ remove a third of the trace on each diagonal.
The reported quadrupole, dipole–quadrupole and quadrupole–quadrupole
tensors are $1.5\,P Q$, $1.5\,\chi_{DQ}P$ and
$0.75\,P\chi_{QQ}P$ as in the [nonrelativistic driver](M3_MULTIPOLE_RESPONSE.md).

Replacing $O$ by $O+d$ maps the ten polynomials $(1,p)$ by a triangular
matrix $T$. The moments transform with the molecular charge in slot
zero. Dropping that row and column gives $S$ with
$\chi'=S\chi S^T$. This test probes *both* mixed blocks at real and
complex frequencies. For the same laboratory force under this shift,
change the homogeneous field to $F+Ud$. The total energy changes by
$Q_{\rm mol}(F\cdot d+d^TUd/2)$.

For geometry derivatives, the first center derivative acts on a
Gaussian before kinetic balance. The off-center second derivative
uses two first derivatives. The missing diagonal is fixed by
differentiating a common translation, which also differentiates the
potential by $F+Ux$. The nuclear gradient is $-Z(F+Ux_A)$ and the
nuclear Hessian has diagonal blocks $-ZU$. The total gradient sum is
$-Q_{\rm mol}F-U\mu$. Its derivative tests the Hessian against the
independent dipole derivative. Zero-field London and restricted
magnetic-balance corrections exclude applied electric fields.

## Atomic properties

`atomic` uses the [fixed Hirshfeld profiles](M3_ATOMIC_RESPONSE.md).
The quadrature contracts both large components and both Pauli
derivatives of the small-component basis with each raw RKB matrix.
No complex transition density is forced Hermitian. The response axes
are optional frequency, atom, nine moments, nine fields. The separate
charge response includes all nine fields. The molecular analytic
reference and integration errors are returned on the host alongside
the grid moments. There is no redistribution. `block_size` bounds
pointwise intermediates. The orbital equations still use dense matrices.

[Four-component plane integrals](M6_SPINOR_DISPLACEMENT.md) also accept these
nine induced density matrices, including their complex phases.

## Independent checks

```bash
python -m benchmarks.spinor_multipole --physical
python -m benchmarks.spinor_multipole --grid 6
python -m benchmarks.spinor_multipole_orca
for c in 160 320 640
do
  python -m benchmarks.spinor_multipole_orca --speed "$c" --output "$c.npz"
done
python -m benchmarks.spinor_multipole_orca --extrapolate 160.npz 320.npz 640.npz
for axis in static r i
do
  python -m benchmarks.spinor_atomic --names water lif nh2 --axis "$axis"
done
```

Use `--gpu` for A100 calculations. Five displaced cases include HeH⁺,
LiH, water, a Cartesian Gaussian case and H₂⁺. Four-point derivatives
of the fully reconverged energy, moments and force test the electric,
geometric and mixed derivatives. In the physical-speed CPU run the
maximum errors in the field derivative of the energy, susceptibility,
geometry gradient, Hessian and mixed derivative were 2.21e−10, 6.43e−7,
2.02e−11, 1.05e−10 and 1.06e−8. A one-electron determinant may rotate
within its Kramers pair. The benchmark records both the raw density
difference and the time-reversal-even difference relevant to electric
observables. At level 6, direct spherical-spinor amplitudes at the same
points reproduce the summed atomic moments within 3.72e−15 and their
derivatives within 1.43e−14. The separate error against analytic AO
integrals measures the quality of the grid.

The ORCA 7.0.0 water/RHF controls span zero, real and imaginary
frequency, pure quadratic and combined fields. Physical-speed
four-component results differ by up to 0.054 Eh in energy and 0.053
a.u. in the quadrupole–quadrupole block. Eliminating $c^{-2}$ and
$c^{-4}$ terms by the three-speed extrapolation reduces the respective
differences to 9.1e−10 and 5.8e−7. The largest extrapolated dipole,
quadrupole, dipole–dipole and dipole–quadrupole differences are
4.9e−9, 9.4e−9, 1.5e−7 and 1.8e−7 a.u. These controls test the
nonrelativistic limit. They do not supply a relativistic benchmark.

### Partition and SCF convergence

At level 5 the independent spatial RHF/UHF calculation now reconverges
the orbitals to a gradient target of 1e−10. The usual 3e−7 target
changed the real-frequency atomic NH₂ result by about 2e−5. The
following are maximum absolute differences of the extrapolated spinor
result, with 160, 320 and 640 a.u. as the light speeds, from that
tighter spatial calculation. The middle column includes all unsymmetrized
dipole derivatives and atomic charge transfer. The last column compares
the atomic quadrupoles differentiated with respect to all three
components of the dipole field.

| Molecule and frequency (Eh) | Charges, moments and dipole response | Mixed response |
|---|---:|---:|
| H₂O, 0, 0.08 and 0.08i | 1.6e−9 | 1.2e−9 |
| LiF, 0, 0.08 and 0.08i | 4.4e−9 | 5.4e−9 |
| NH₂, 0 and 0.08i | 2.6e−9 | 2.7e−9 |
| NH₂, 0.08 | 2.1e−6 | 3.2e−6 |
| NH₂, 0.08, doubled speeds | 3.2e−8 | 5.0e−8 |

Reproduce the last row with `python -m benchmarks.spinor_atomic
--names nh2 --axis r --speed 320`. The real-frequency NH₂ response
is especially sensitive to the extrapolation. The near 64-fold
reduction on doubling all three speeds is consistent with the first
omitted $c^{-6}$ term. At $c=640$ a spectral solution gave a residual
of 2.82e−8 before correction. One update against the original orbital
equations gave 3.13e−15 with the same undamped-pole guard. This residual
measures the linear solve, independently of SCF and extrapolation error.

LiF shows a different pattern. Against the original ORCA atomic table
the static, real and imaginary deviations are 0.00730, 0.00699 and
0.00754 a.u. The molecular dynamic response agrees within 6.4e−8.
Increasing the spinor grid from level 5 to 7 leaves the static atomic
discrepancy unchanged to three significant digits. The [16 ORCA-only
integration controls](M3_ATOMIC_RESPONSE.md) show that the sums of the
printed atomic components converge slowly to the corresponding
molecular tensor within ORCA. The raw atomic values and errors remain
available for inspection.
