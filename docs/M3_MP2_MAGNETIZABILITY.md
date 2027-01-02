# Closed-shell MP2 orbital magnetizability

[`mp2_magnetizability.kernel`](../electrolites/mp2_magnetizability.py)
evaluates the static tensor $-\partial^2 E/\partial B_i\partial B_j$
of conventional or fitted MP2. The origin is in bohr, at the center
of mass by default. With the default common gauge finite orbital bases
leave a dependence on this point. Keep the same origin when comparing
methods. For an origin-independent total, use [London orbitals](M3_MP2_LONDON_MAGNETIZABILITY.md).

```python
from pyscf import gto, scf
from electrolites import mp2_magnetizability as mag

mol = gto.M(atom='O 0 0 0; H .1 .8 .54; H -.2 -.72 .58', basis='def2-svp')
mf = scf.RHF(mol).density_fit('def2-universal-jkfit')
mf.run(conv_tol=1.e-13, conv_tol_grad=1.e-10)
result = mag.kernel(mf, frozen=1, auxbasis='def2-svp-ri',
                    origin=[0., 0., 0.], c_os=1.2, c_ss=1/3)
print(result['total'], result['corr'], result['isotropic_si'])
```

Use a real canonical RHF reference without symmetry adaptation, solvent
or applied fields. [Scalar ECPs](M3_MP2_ECP_MAGNETIZABILITY.md) require
`gauge='london'` and an explicit `ecp_path`. The common gauge requires
all electrons. Occupied, frozen and virtual spaces must be
separated by gaps. The MP2 fit is independent of the exact, RI-J or
RI-JK SCF. A fitted SCF requires `auxbasis`. To choose a default MP2
fit pass `'auto'`. The opposite-spin and same-spin weights both default
to one. The calculation uses dense four-index arrays, host AO integrals,
and response solves and contractions on the CPU or GPU of the reference.

- `total`, `scf` and `corr` are the complete tensor, its RHF contribution
  and the weighted MP2 correction in atomic units.
- `diamagnetic` is the Langevin term $-\langle r^2 I-rr^T\rangle/4$
  with the relaxed density about the specified origin. `paramagnetic`
  is its complement.
- `principal` gives ascending eigenvalues and `isotropic` their mean.
  `isotropic_si` uses units of 10⁻³⁰ J/T².
- `asymmetry` is the maximum reciprocity error of the raw total and
  reference curvatures. `canonical_residual` and `response_residual`
  report Fock and first-order stationarity errors.

[MP2 rotor tensors](M3_MP2_ROTATION.md) reuse the paramagnetic response
for the rotational g tensor and extend the magnetic response to nuclear
spin-rotation.

## Stationary response

The odd derivative of the coefficient matrix divided by $i$ is $C U_x$
with real symmetric $U_x$ in a field-independent basis. The [MP2 orbital
and doubles equations](M3_MP2_VCD.md) include coupling between frozen
and active occupied orbitals. The [weighted energy](M3_MP2_SCALED_MOTION.md)
determines the left amplitudes, pair density and relaxed one-particle
density. The two-particle density retains symmetry under simultaneous
conjugation of both transition densities. Symmetrizing each pair separately
would remove contributions from products of imaginary derivatives.

Write $W$ for the matrix multiplying a real MO coefficient change in the
stationary Lagrangian. With the density multipliers fixed it is linear in
the one- and two-electron integrals. Let $W_x$ use the full first-order
integrals divided by $i$ and $W_x^0$ use only their bare perturbation.
The non-diamagnetic part of the common-gauge energy curvature is

$$
\langle U_x,W_y^0\rangle+\langle W_x,U_y\rangle
+2\langle \bar t_x,\Delta t_y\rangle .
$$

Here $t_y$ is the odd amplitude derivative divided by $i$, $\bar t_x$
its weighted counterpart and $\Delta$ the signed MP2 denominator.
The repeated derivative on one MO coefficient index cancels its
orthonormality contribution since $U_x=U_x^T$. The output tensor is the
negative curvature. The RHF contribution also follows separately from
the first-order density.

## Verification

The [complex field benchmark](../benchmarks/mp2_magnetizability.py)
reoptimizes the RHF orbitals using dense complex AO matrices, assigns
arbitrary orbital phases and recomputes opposite-spin and same-spin
energies. Six directions span the symmetric tensor. Time reversal and
two field increments of 0.006 and 0.003 a.u. give fourth-order estimates.
Across 28 combinations of conventional, fitted and spin-scaled methods
on water, peroxide and Cartesian HeH⁺, the largest projected errors were
6.41×10⁻⁸ for RHF and 3.31×10⁻¹⁰ for the MP2 correction. Tests include
a displaced gauge origin, orthogonal frame changes and a comparison
with the [independent relaxed density](M3_MP2_MAGNETIC.md).

### Native ORCA 7.0.0 requests

[Twenty water/def2-SVP inputs and result records](../benchmarks/data/mp2_magnetizability_orca7.json)
use `Magnetizability true` with either `Ori CenterOfNucCharge` or
`Ori GIAO`. Matched total energies agree within 9.40×10⁻¹¹ Eh for the
six completed common-origin MP2 runs. The actual property coverage
requires inspecting both the log and the property file.

| Requests | Observation |
|---|---|
| Conventional frozen-core MP2, both origins | Explicit failure in MP2 RESPONSE. The diagnostic states that frozen-core second derivatives are unsupported. |
| Conventional all-electron MP2 with GIAOs | Explicit failure in MP2 RESPONSE. The diagnostic states that GIAO response is unavailable. |
| Other common-origin requests | Nine normal terminations report completion of the property calculation. There is no printed tensor or `&mag_matrix` block. |
| Other GIAO requests | Eight normal terminations give a tensor labeled `SCF`. For each of the five RI-MP2 runs its components match the HF request with the same SCF fit exactly at the reported precision. |

On this installation all three explicit failures returned process status
zero. The parser checks the termination and method labels separately.
These runs establish the scope of the printed property. They supply no
correlated tensor for testing the MP2 correction.

```sh
python -m benchmarks.mp2_magnetizability --model scs
python -m benchmarks.mp2_magnetizability_orca
python -m benchmarks.mp2_magnetizability_orca --run /path/to/orca --folder /fresh/scratch --save /tmp/mp2mag.json
pytest -q tests/test_mp2_magnetizability.py tests/test_mp2_magnetizability_gpu.py
```
