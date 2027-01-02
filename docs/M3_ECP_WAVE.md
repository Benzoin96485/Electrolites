# Finite-wavelength absorption with scalar ECPs

Use `semiclassical=True` with `ecp_path='center'` or `'straight'` for
the full plane-wave strength. This option applies to `ops.analyze`,
`ops.transient` and `xas.analyze`, including the optional TDA pairs
in a core window. The `'canonical'` control evaluates the Fourier
transform of the kinetic current alone. The same scalar-ECP and
reference restrictions as for [optical moments](M3_ECP_CURRENT.md)
apply. There is no reconstruction of removed shells.

```python
from pyscf import gto, scf
from electrolites import xas

mol = gto.M(atom='I 0 0 0; O .13 0 1.91; H .85 .31 2.32',
            basis='def2-svp', ecp={'I': 'def2-svp'}, verbose=0)
mf = scf.RHF(mol).run(conv_tol=1.e-12, conv_tol_grad=1.e-8)
td = mf.TDA().set(nstates=2)
r = xas.analyze(td, (0, 0, -1, -1), multipoles=True, semiclassical=True,
                ecp_path='straight', ecp_grid=(64, 302), angular_points=110)
print(r['f_semiclassical'], r['f_second_velocity'])
```

## Integrating the path

For photon vector $\mathbf q=k\mathbf n$ and ECP center $C$, let
$x=r u$ and $y=r v$ denote bra and ket points relative to $C$. The
semilocal projector requires a common radius. Its angular kernel for
channel $\ell$ is $(2\ell+1)P_\ell(u\cdot v)/(4\pi)$. The line
factor multiplying this kernel is

$$
e^{-i\mathbf q\cdot C}\int_{y}^{x} e^{-i\mathbf q\cdot z}\,d z .
$$

The path is either the direct segment or two radial legs via zero.
A local potential has no line contribution. Contract the resulting
current with the antisymmetric part of the transition density, keeping
the two directions of traversal. The quantity added to the kinetic
Fourier amplitude is $i\mathbf q\times J$. The currents interfere
before forming the squared transverse amplitude.

At order $p$ the straight path integral has the coefficient

$$
(x-y)\frac{(-ik)^p}{(p+1)!}
\sum_{j=0}^p(\mathbf n\cdot u)^{p-j}(\mathbf n\cdot v)^j r^p.
$$

For a radial leg one endpoint is zero. The implementation uses exact
[AO matrix elements](M3_ECP_CURRENT.md#the-operator) for orders zero,
one and two about each site, even with `multipoles=False`. For higher
orders it first contracts the radial coordinate and then the angular
polynomials. The exponential series continues until the remainder
bound on the radial grid is below 10⁻¹⁴ for the scalar phase. This
is a bound on the series alone. Radial cutoff, angular quadrature
and electronic structure errors are separate.

## Resolution and validation

- `angular_points` sets the photon-direction Lebedev grid.
  `ecp_grid=(64, 302)` sets the Gauss–Legendre radial order and
  per-endpoint Lebedev size. Vary them independently, particularly
  for diffuse potentials or a tight neighboring shell.
- The radial limit is $\sqrt{54/\alpha_{\min}}$ for the smallest
  positive projector exponent. A product of photon wavenumber and
  outer quadrature radius above eight is rejected. The projector
  workspace grows quadratically in endpoint angular size. The
  estimate is checked against `mol.max_memory`. The Gaussian AO
  grid is evaluated on the host. Density, angular and polarization
  contractions use the SCF device.
- [Endpoint tests](../tests/test_ecp_wave.py) use the exact midpoint
  phase times a sinc for each segment, a mapped semi-infinite radial
  integral, two angular grids and a nonsymmetric AO density. Both
  paths agree within 2×10⁻¹⁰ at $k=0.43$ bohr⁻¹. Translation gives
  the common Fourier phase. Reversing the wave vector conjugates
  the amplitude of a real density.
- For the first two O 1s roots in HIO, IO, TeO and IOOH, changing the
  ECP grid to (96, 590) changes either path's oscillator strengths by
  less than 2×10⁻¹³. In the ten-root IOOH calculation the full and
  second-order strengths differ by up to 1.85×10⁻⁷.

The [core reference set](../benchmarks/data/ecp_wave_orca7.json)
has 31 initial lines and 30 excited pairs in five ORCA 7.0.0 jobs.
The [valence archive](../benchmarks/data/ecp_current_orca7.json) adds
40 lines in eight jobs. The table gives maximum absolute differences in
dimensionless finite-wavelength strengths. The agreement of the canonical
control with the native values also occurs in the [low-order
comparison](M3_ECP_CURRENT.md). Neither current path is inferred from a
fit to the native data.

| Transitions | Canonical | Via center | Straight |
|---|---:|---:|---:|
| Valence | 5.46×10⁻⁶ | 0.023493 | 0.023493 |
| Oxygen 1s | 1.94×10⁻⁶ | 1.71×10⁻⁶ | 1.70×10⁻⁶ |
| Excited pairs | 1.26×10⁻⁵ | 0.016450 | 0.016450 |

```sh
python -m benchmarks.ecp_current
python -m benchmarks.ecp_wave
python -m benchmarks.ecp_wave --grid 96 590 --points 194 io_tda6
python -m benchmarks.ecp_wave --gpu hio_tda io_tda6 teo_tda iooh_loc0
python -m benchmarks.ecp_wave --orca /path/to/orca --root /fresh/dir --write /tmp/wave.json
pytest -q tests/test_ecp_wave.py tests/test_ecp_current.py tests/test_ecp_transient.py
```
