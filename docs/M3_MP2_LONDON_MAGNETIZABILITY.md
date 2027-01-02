# London orbitals for MP2 magnetic curvature

[`mp2_magnetizability.kernel`](M3_MP2_MAGNETIZABILITY.md) accepts
`gauge='london'`. In this gauge the total magnetizability is independent
of the origin. The origin sets the partition into diamagnetic and
paramagnetic parts. These use the same relaxed density and convention
as the common gauge. The method keeps the same frozen-core, spin
scaling, SCF fit and correlation fit options. For
[scalar ECPs](M3_MP2_ECP_MAGNETIZABILITY.md) also select the path of
the nonlocal magnetic coupling.

```python
from benchmarks.mp2_ri_vcd import system, ri
from electrolites import mp2_magnetizability as mag

mf = ri.solve(system('peroxide'), method='jk')
opts = dict(frozen=2, auxbasis='def2-svp-ri', gauge='london')
a = mag.kernel(mf, **opts)
b = mag.kernel(mf, origin=[1., 2., -1.], **opts)
print(a['total'], b['total'])
print(a['diamagnetic'], b['diamagnetic'])
```

The `explicit` and `response` arrays give a second partition of the
total. The first includes the bare second derivative of the overlap
and of the Hamiltonian. The second includes the orbital and amplitude
changes. Both are signed contributions to $-\partial^2 E/\partial B^2$.
The calculation uses dense four-index tensors and host AO integrals,
including nine components for a bare second derivative when a
four-center channel is present. It is intended for small molecules.

## Moving basis and fitted interactions

The [first magnetic integral derivatives](M3_MP2_RI_VCD.md) use the
phase of each orbital pair. For an orbital derivative $i C U_x$ and
an overlap derivative $i S_x$ in the zero-field MO frame we impose
$U_x-U_x^T=-S_x$. After removing half of the overlap derivative,
the remaining unknown is the symmetric rotation from the imaginary
orbital Hessian. For both occupied and virtual spaces the symmetric
part of the second coefficient derivative follows from orthonormality.
With the bare second overlap derivative $S_{xy}$ this part is

$$
-\tfrac12\big(S_{xy}+U_x^T S_y-S_y U_x+U_y^T S_x-S_x U_y
                 +U_x^T U_y+U_y^T U_x\big).
$$

The remaining second-order rotations cancel by stationarity. Retaining
the overlap terms is important for both HF and the MP2 correction.

For three-center integrals $B$ and a Cholesky factorization $M=LL^T$
of the real Coulomb metric, define $X=M^{-1}B$ and
$Y_x=L^{-1}(\partial_x B)/i$. At fixed coefficients the contribution
of a fitted interaction to the energy curvature is

$$
2\langle\partial_{xy}B, X\Gamma\rangle
 -2\langle Y_x,Y_y\Gamma\rangle,
$$

where $\Gamma$ is its relaxed two-particle density. The first term
differentiates one orbital pair twice. The second term differentiates
both pairs. The auxiliary charge and Coulomb metric are field-independent.
The [implementation](../electrolites/_mp2_london.py) evaluates the
three-index second phase derivative by supplying a constant unit
function on the last index of `int2e_gg1`. This adds a single column,
so RI-JK retains its three-center integral count. RI-J keeps exact
exchange derivatives.

## Independent field calculation

The [finite-field check](../benchmarks/mp2_london_magnetizability.py)
expands each London phase in ordinary Cartesian Gaussians. Multiplication
by each coordinate relative to the center raises the angular momentum
by one. The linear and quadratic terms therefore use shells of angular
momentum $l+1$ and $l+2$. This calculation uses only ordinary kinetic,
potential, overlap, angular momentum, coordinate and Coulomb integrals.
It rebuilds the complex matrices and reoptimizes the orbitals at each
field, independently of the analytic London integrals.

Six field directions and increments of 0.006 and 0.003 a.u. test the
symmetric tensor in 28 cases spanning conventional, fitted and scaled
MP2 on water, peroxide and Cartesian HeH⁺. The maximum absolute
errors are 5.00×10⁻⁸ a.u. for the total and 8.95×10⁻¹⁰ a.u. for
the correlation part. Other checks include reflection, translation,
a changed magnetic origin and recovery of the [independent HF
calculation](M3_MAGNETIZABILITY.md) at zero correlation weights.

## ORCA 7.0.0 diagnostic

The [water controls](M3_MP2_MAGNETIZABILITY.md#native-orca-700-requests)
establish that the printed London tensor is labeled `SCF` even on
RI-MP2 inputs. Here we compare only the RHF contribution. Six
[additional native calculations](../benchmarks/data/mp2_london_magnetizability_orca7.json)
use asymmetric ammonia and an oblique CO bond. All runs use def2-SVP,
`Ori GIAO` and either `NoRI`, `RIJONX def2/J` or `RIJK def2/JK`.
The nine SCF energies agree within 1.64×10⁻¹⁰ Eh. For exact integrals
all tensor components agree within 1.86×10⁻¹⁰ a.u.

For the fitted references the [diagnostic](../benchmarks/mp2_london_magnetizability_orca.py)
retains the fitted SCF orbitals, bare first derivatives and coupled
orbital equations throughout. The first change replaces only the bare
second derivatives of the two-electron integrals by exact four-center
values. The second change additionally rebuilds the induced exchange
from the fitted first-order density with four-center integrals solely
in the overlap-weighted energy derivative. For RI-J that exchange
already uses exact integrals.

| Molecule | SCF | Consistent fit | Exact second derivatives | Both changes |
|---|---|---:|---:|---:|
| H₂O | RI-J | 4.73×10⁻⁵ | 1.70×10⁻¹⁰ | 1.70×10⁻¹⁰ |
| H₂O | RI-JK | 1.59×10⁻⁴ | 4.86×10⁻⁶ | 1.11×10⁻¹⁰ |
| NH₃ | RI-J | 2.35×10⁻⁴ | 1.37×10⁻¹⁰ | 1.37×10⁻¹⁰ |
| NH₃ | RI-JK | 1.16×10⁻⁴ | 3.59×10⁻⁶ | 1.36×10⁻¹⁰ |
| CO | RI-J | 4.96×10⁻⁶ | 1.97×10⁻¹⁰ | 1.97×10⁻¹⁰ |
| CO | RI-JK | 1.94×10⁻⁴ | 1.34×10⁻⁶ | 2.22×10⁻¹⁰ |

Entries are maximum absolute deviations from the native tensor in
atomic units, including off-diagonal elements. For all six fitted cases
the independent polynomial phase expansion at 0.006 and 0.003 a.u.
verifies the SCF energy curvature within 5.55×10⁻⁸ a.u. and the
RI-MP2 correction within 6.49×10⁻⁹ a.u. At 0.003 and 0.0015 a.u.
the corresponding errors are 1.68×10⁻⁷ and 5.02×10⁻⁹ a.u.
These observations support
a mixture of exact and fitted derivatives in the tested ORCA 7.0.0
property. The source-level cause is unverified. The library consistently
differentiates the energy defined by each fit.

```sh
python -m benchmarks.mp2_london_magnetizability --model scs
python -m benchmarks.mp2_london_magnetizability_orca
python -m benchmarks.mp2_london_magnetizability_orca --fields
python -m benchmarks.mp2_london_magnetizability_orca --run /path/to/orca --folder /fresh/scratch --save /tmp/london.json
pytest -q tests/test_mp2_london_magnetizability.py tests/test_mp2_magnetizability_gpu.py
```
