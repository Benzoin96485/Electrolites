# Valence MP2 magnetizability with scalar ECPs

For a molecular scalar effective core potential, use
[London orbitals](M3_MP2_LONDON_MAGNETIZABILITY.md) and specify the
coupling of the nonlocal potential to the uniform magnetic field.
The result is the orbital magnetizability of the explicit electrons.
It omits the response of the removed core, spin–orbit terms and
all-electron reconstruction.

```python
from pyscf import gto, scf
from electrolites import mp2_magnetizability as mag

m = gto.M(atom="Rb 0 0 0; H 0 0 4.47", unit="bohr",
          basis="def2-svp", ecp={"Rb": "def2-svp"}, verbose=0)
mf = scf.RHF(m).run(conv_tol=1.e-12, conv_tol_grad=1.e-9)
for path in ("center", "straight"):
    x = mag.kernel(mf, gauge="london", ecp_path=path)
    print(path, x["isotropic"], x["corr"], x["response_residual"])
```

This example uses conventional MP2. For RI-MP2, pass an explicit
`auxbasis` or `'auto'`. Check its elemental coverage and identity before
comparing with another program. The [MP2 restrictions](M3_MP2_MAGNETIZABILITY.md)
apply, including a real canonical closed-shell RHF reference. The
correlation fit remains distinct from any RI-J or RI-JK SCF fit.
`frozen` counts occupied orbitals among the explicit electrons. The
removed core requires no additional freezing. Both paths support
spin-component scaling. The common gauge remains restricted to
all-electron systems. Use `mf.to_gpu()` for device contractions and
response solves. The AO integral derivatives are evaluated on the host.

## Field derivatives

The [path-dependent scalar potential](M3_MAGNETIC_ECP.md#phase-and-derivatives)
uses the same phase $P$ as the SCF response. The center path runs via
the ECP site ([Pickard and Mauri, Eqs. 12–15](https://arxiv.org/pdf/cond-mat/0304115#page=3)).
The straight path connects the two electron coordinates directly
([Ismail-Beigi, Chang and Louie, Eq. 18](https://arxiv.org/pdf/cond-mat/0101383#page=4)).
Local terms agree. Orbital shells through g and semilocal ECP channels
through h are supported.

The first derivative $V'_a/i$ inserts $P_a/2$ into the one-electron
integrals in the London basis. It enters the bare field perturbation,
the coupled orbital response and the derivatives of the doubles and
orbital multipliers. The explicit energy curvature uses
$V''_{ab}$ with the factor $-P_aP_b/4$. One traversal contracts this
derivative against two AO densities. The total uses the relaxed
MP2 energy density. The RHF contribution uses the SCF density.
Their difference isolates the correlation contribution. Both signs
are reversed for magnetizability. The diamagnetic part retains the
ordinary Langevin definition about `origin`. The paramagnetic remainder
therefore contains nonlocal effects. Only the sum is independent of
this origin.

## Independent derivatives of complex energies

[Finite-field tests](../tests/test_mp2_ecp_magnetizability.py) use a
synthetic Li ECP in a low-symmetry LiH₃ cluster with two explicit pairs.
The field-dependent nonlocal potential is integrated directly with
72 radial and 170 angular points, independent bra and ket directions,
and the line integral on each segment. The remaining
[London integrals](../benchmarks/mp2_london_magnetizability.py) use
polynomial phases with ordinary real integral operators. The control
reoptimizes complex RHF orbitals at each field and forms canonical
same-spin and opposite-spin correlation energies.

Six directions span the symmetric tensor. Time reversal and steps
0.003 and 0.0015 au give an extrapolated second derivative. Eight
checks cover both paths for conventional MP2, frozen-pair RI-MP2 with
exact SCF, spin-scaled RI-MP2 with RI-J, and frozen-pair opposite-spin
RI-MP2 with RI-JK. The largest absolute component projections of the
errors are $7.52\times10^{-9}$ au for RHF, $1.20\times10^{-9}$ for
correlation and $7.30\times10^{-9}$ for the total. Additional tests
check the HF limit, local and nonlocal channels, rotation, reflection,
translation, changes of origin, Cartesian and spherical density traces
and the [device response](../tests/test_mp2_ecp_magnetizability_gpu.py).

## ORCA 7.0.0 reports the SCF property in the tested RI-MP2 jobs

The [archived inputs and property values](../benchmarks/data/mp2_ecp_magnetizability_orca7.json)
use `RI-MP2 NoRI def2-SVP/C NoFrozenCore`, def2-SVP orbitals,
def2-ECP with 28 electrons removed, `Ori GIAO` and
`Magnetizability true`. All three jobs terminate normally. The
`MAGNETIZABILITY TENSOR` block identifies its method as `SCF`.
Each tensor agrees with a separate [conventional RHF job](../benchmarks/data/magnetizability_ecp_orca7.json)
within $6.93\times10^{-8}$ au. Independently, the final RI-MP2 energies
agree with the matched Electrolites calculations within
$7.39\times10^{-11}$ Eh. This extends the
[all-electron observation](M3_MP2_MAGNETIZABILITY.md#native-orca-700-requests)
to these ECP cases.

All entries are in atomic units. The SCF columns show the largest
absolute component differences from the printed ORCA tensor. The
last three columns give isotropic Electrolites predictions. The ORCA
tensor provides no direct check of the correlated terms.

| System | Center SCF error | Straight SCF error | Center correction | Center total | Straight total |
|---|---:|---:|---:|---:|---:|
| RbH | 4.37e−8 | 0.04754 | −0.413726 | −6.705593 | −6.735235 |
| HI | 3.83e−9 | 0.11295 | −0.078512 | −10.508772 | −10.403270 |
| TeH₂ | 1.91e−8 | 0.09368 | −0.204168 | −10.747556 | −10.659130 |

The center path is consistent with the printed SCF terms. This
comparison does not rank the physical accuracy of the two paths or
establish an ORCA error in the value labeled SCF.

## Reproduction

The [comparison script](../benchmarks/mp2_ecp_magnetizability.py) reads
the full `def2-svp-ri.gbs` from a local Psi4 data installation. The
PySCF 2.13 `def2-svp-ri.dat` in the test environment ends at Kr. The
Psi4 1.11 file used here has SHA-256
`54ea4b43e27a660b666ddc9861f9ab5b5ed550c1a166e9c2b1d39eca3fc34efd`.
The file is needed only for the matched heavy-element benchmark.

```sh
python -m pytest -q tests/test_mp2_ecp_magnetizability*.py
python -m benchmarks.mp2_ecp_magnetizability --aux "$CONDA_PREFIX/share/psi4/basis/def2-svp-ri.gbs"
```

Add `--gpu` for the device response. To regenerate the ORCA controls
in a new directory use the following command. Use `--collect DIR`
to read an existing calculation directory.

```sh
python -m benchmarks.mp2_ecp_magnetizability --run "$SCRATCH/mp2-ecp-mag" --orca "$ORCA" --jobs 2 --data "$SCRATCH/mp2-ecp-mag.json"
```
