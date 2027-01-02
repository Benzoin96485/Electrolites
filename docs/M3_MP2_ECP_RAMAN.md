# Scalar ECPs in MP2 infrared, Raman and hyper-Raman response

The [MP2 force constants](M3_MP2_RI_HESSIAN.md), [infrared](M3_MP2_IR.md),
[Raman](M3_MP2_RAMAN.md) and [hyper-Raman](M3_MP2_HYPER_RAMAN.md)
interfaces accept molecular scalar effective core potentials. The same
calculation supports conventional, [RI and spin-scaled](M3_MP2_RI_RAMAN.md)
correlation. These static electric responses require no magnetic path.
The ionic charges are the effective charges and only explicit electrons
respond. Removed-core polarization and spin–orbit ECPs are excluded.

```python
from pyscf import gto, scf
from electrolites import mp2_hessian, mp2_hyper_raman, mp2_ir, mp2_raman

m = gto.M(atom="I 0 0 0; H .21 -.17 3.04", unit="bohr",
          basis="def2-svp", ecp={"I": "def2-svp"}, verbose=0)
mf = scf.RHF(m).run(conv_tol=1.e-12, conv_tol_grad=1.e-9)
h = mp2_hessian.kernel(mf)["hessian"]
ir = mp2_ir.kernel(mf, h)
raman = mp2_raman.kernel(mf, h, laser_nm=532.)
hyper = mp2_hyper_raman.kernel(mf, h, laser_nm=532.)
print(ir["frequency"], ir["ir_intensity"], raman["activity"], hyper["activity"])
```

This example uses fixed coordinates. Use an equilibrium geometry for
spectral assignments and give full isotope masses in amu. Omitting the
Hessian in any of the three spectral functions computes the matching
analytic force constants. Pass the same options to each calculation
when sharing them. The integer `frozen` counts only explicit occupied
orbitals. The `c_os` and `c_ss` weights apply to correlation. Supply
`auxbasis` for RI-MP2, including when the reference uses RI-J or RI-JK.
Use complete, canonical, real closed-shell RHF orbitals in vacuum without
symmetry adaptation. The calculation stores dense four-index arrays.
Pass `mf.to_gpu()` for device contractions and solves. AO integrals
and scalar ECP derivatives run on the host.

## Electric response and motion

There is no explicit static electric-field derivative of the scalar ECP
in the length gauge. Its zero-field matrix enters the canonical Fock
matrix and the orbital relaxation. Motion of an AO on atom $A$ changes
its matrix elements. Moving the potential site $C$ contributes the
negative of both AO derivatives of the potential at that site, by
translation invariance. The [contracted derivatives](../electrolites/_scalar_ecp.py)
keep the original exponents and use the same scalar potential at both
orders. This also avoids the [contracted-shell screening issue](M6_MINIX_ECP.md)
seen with a PySCF ECP derivative integral.

For a static field $F$ and geometry $R$ the total energy gradient is
$g=\partial E/\partial R$. Its first, second and third field derivatives
are the negatives of the atomic polar tensor (APT), $\partial\alpha/\partial R$
and $\partial\beta/\partial R$. They contract the corresponding relaxed
electric density derivatives against the nuclear derivative of the
Hamiltonian. The harmonic Hessian additionally needs the bare second
ECP derivative. A rigid translation transports the total molecular charge.
Isotope changes affect the modes and leave Cartesian tensors fixed.

## Independent energy differences

[Four controls](../tests/test_mp2_ecp_raman.py) use a synthetic Li ECP
in LiH₃. Each recomputes 45 separate PySCF MP2 or SCSDFRMP2 energies on
five nuclear and nine uniform-field nodes. The increments along normalized
directions are 0.005 bohr and 0.006 au. The controls cover conventional
MP2, RI-MP2 with a frozen pair, SCS with RI-J, and an opposite-spin
model with RI-JK and a frozen pair. No analytic derivatives enter the
energy checks.

| Directional derivative | Largest absolute difference in au |
|---|---:|
| Gradient | 2.31e−12 |
| Hessian | 2.65e−10 |
| APT | 2.04e−10 |
| Raman tensor | 6.41e−8 |
| Hyper-Raman tensor | 1.46e−5 |
| Static α | 5.88e−10 |
| Static β | 1.14e−6 |
| Static γ | 1.04e−4 |

Additional controls check molecular charge, isotope substitution,
derivative sum rules, common force constants, the
[MP2 VCD electric tensor](M3_MP2_ECP_VCD.md) and
[device spectra](../tests/test_mp2_ecp_raman_gpu.py).

## Native ORCA 7.0.0 finite fields

The [39 archived inputs and results](../benchmarks/data/mp2_ecp_raman_orca7.json)
apply fields along $(1,-2,2)/3$. All use exact RHF, def2-SVP orbitals,
a 28-electron def2-ECP at each heavy atom, `NoFrozenCore`, `EnGrad`
and relaxed MP2 dipoles. RbH and TeH₂ use def2-SVP/C for correlation.
The TeH₂ calculation uses `PS 1.2` and `PT 1/3`. At zero field the
maximum discrepancies are $6.62\times10^{-11}$ Eh in energy,
$4.81\times10^{-10}$ Eh/bohr in gradient and $1.13\times10^{-10}$ au
in dipole. The table shows maximum absolute differences in au after
contracting the electric slots with the field direction. The same
bounds hold for CPU and A100 contractions to the precision shown.
Each row uses a nine-point central stencil on the native gradients
and dipoles.

| System | Field step | APT | Raman | Hyper-Raman | α | β | γ |
|---|---:|---:|---:|---:|---:|---:|---:|
| HI, MP2 | .003 | 3.92e−9 | 1.37e−6 | .000647 | 6.45e−9 | 2.45e−6 | .000951 |
| TeH₂, SCS-RI-MP2 | .003 | 1.56e−9 | 2.81e−6 | .000301 | 8.00e−9 | 5.97e−6 | .001884 |
| RbH, RI-MP2 | .003 | 9.50e−6 | 2.40e−4 | 9.088 | 3.60e−4 | .255 | 419.1 |
| RbH, RI-MP2 | .0015 | 4.39e−8 | 3.84e−6 | .167 | 1.02e−5 | 2.50e−4 | 38.72 |
| RbH, RI-MP2 | .00075 | 5.93e−10 | 2.01e−6 | .00433 | 3.22e−8 | 2.18e−5 | .521 |
| RbH, RI-MP2 | .000375 | 4.96e−10 | 8.85e−6 | .01564 | 1.53e−8 | 3.26e−5 | .116 |

RbH has large responses along this direction. The largest projected
components are 373993.79 au for γ and 1204.35 au for the hyper-Raman
tensor. The .003 step is too wide to resolve these third derivatives
of dipoles and gradients. At .00075 the maximum discrepancies relative
to those scales are $1.40\times10^{-6}$ and $3.60\times10^{-6}$.
Halving the step again increases the hyper-Raman discrepancy. Third
derivatives amplify noise in the sampled gradient by the inverse cube
of the step. The observed convergence and eventual rise in error are
consistent with competing truncation and noise. They provide no evidence
for an ORCA implementation fault.

## Reproduction

The [benchmark](../benchmarks/mp2_ecp_raman.py) uses the
[full Psi4 correlation fit](M3_MP2_ECP_MAGNETIZABILITY.md#reproduction)
for the two fitted cases. Add `--gpu` to use an A100 or another supported
device. The conventional HI case can be run with `--cases canonical`
without an auxiliary file.

```sh
python -m pytest -q tests/test_mp2_ecp_raman*.py
python -m benchmarks.mp2_ecp_raman --aux "$CONDA_PREFIX/share/psi4/basis/def2-svp-ri.gbs"
```

To regenerate the fields use a fresh directory. Use `--collect DIR`
instead of `--run DIR --orca "$ORCA" --jobs 2` to read existing outputs.

```sh
python -m benchmarks.mp2_ecp_raman --run "$SCRATCH/mp2-ecp-raman" --orca "$ORCA" --jobs 2 --data "$SCRATCH/mp2-ecp-raman.json"
```
