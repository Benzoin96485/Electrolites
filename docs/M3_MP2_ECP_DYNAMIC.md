# Electric dipole polarizability of RI-MP2 with scalar ECPs

The [static](M3_MP2_POLARIZABILITY.md) and
[frequency-dependent](M3_MP2_DYNAMIC.md) solvers accept canonical RHF
and UHF references with molecular scalar ECPs. All frequencies and
properties below are in atomic units. The example uses a locally
installed auxiliary basis with Rb coverage.

```python
from pathlib import Path
import sys
from pyscf import gto, scf
from pyscf.gto.basis import parse_gaussian
from electrolites import mp2_polar

m = gto.M(atom="Rb 0 0 0; H 0 0 4.47", unit="bohr", basis="def2-svp",
          ecp={"Rb": "def2-svp"}, verbose=0)
mf = scf.RHF(m).run(conv_tol=1.e-12, conv_tol_grad=1.e-9)
path = Path(sys.prefix)/"share/psi4/basis/def2-svp-ri.gbs"
aux = {s: parse_gaussian.load(path, s) for s in ("Rb", "H")}
p = mp2_polar.polarizability(mf, auxbasis=aux)
d = mp2_polar.polarizability(mf, freq=[0., .08, .08j], auxbasis=aux)
print(p["dipole"], p["polarizability"], d["isotropic"])
```

## Conventions

At fixed nuclei the length-gauge Hamiltonian is
$H(F)=H(0)+\sum_i F\cdot r_i-\sum_A Z_A^\mathrm{eff} F\cdot R_A$.
The ECP, including its nonlocal projectors, is part of $H(0)$. It is
independent of the electric field. Its effect on orbital energies and
coupled orbital and doubles responses is retained. The ionic contribution
to the permanent dipole uses the effective charges, with
$Z_A^\mathrm{eff}=Z_A-N_A^\mathrm{core}$. It contributes no curvature.
On translating a system by $a$, its dipole changes by $Q a$, and its
polarizability is invariant.

The response describes the explicit electrons. Polarization of the
removed core, spin–orbit terms and reconstructed all-electron observables
are outside this model. The implementation requires an isolated
molecule with a real restricted or unrestricted HF reference. The
`frozen` option acts on explicit occupied orbitals only. The correlation
fit, the optional SCF fit and spin-component weights are independent.
Use off-resonance frequencies under the [usual pole
restrictions](M3_MP2_DYNAMIC.md). This extension concerns electric
dipole–dipole response. Other operators, including those coupling to
a vector potential, have separate requirements.

## Independent field checks

The [tests](../tests/test_mp2_ecp_dynamic.py) use low-symmetry LiH₃
and LiH₂ with a synthetic local plus nonlocal two-electron core on Li.
These are numerical controls with four explicit electrons in RHF
and three in UHF. For $v=(0.6,-0.48,0.64)$ and spin weights $(1.2,1/3)$
the controls check HF and correlation components individually.

* At zero frequency, seven independent PySCF SCS-RI-MP2 energies
  at field spacing 0.001 give $v^T\mu$ and $v^T\alpha v$ within
  $5.18\times10^{-11}$ and $2.80\times10^{-9}$ respectively.
* At nonzero frequency the [periodic solver](../benchmarks/_mp2_floquet.py)
  diagonalizes a nonlinear Fourier-space Fock matrix and evaluates
  the MP2 quasienergy. It uses harmonics through ±3, one additional
  frozen occupied orbital for RHF and no freezing for UHF. The table
  gives the larger absolute error of the HF and correlation projections.
  The last column removes the leading quadratic step error.

| Reference | Frequency | 0.001 | 0.0005 | Richardson |
|---|---:|---:|---:|---:|
| RHF | 0.028 | 3.39e−5 | 8.48e−6 | 1.09e−8 |
| RHF | 0.088i | 2.75e−5 | 6.85e−6 | 3.16e−8 |
| UHF | 0.028 | 5.25e−6 | 1.32e−6 | 1.36e−8 |
| UHF | 0.088i | 2.52e−6 | 6.15e−7 | 1.89e−8 |

## ORCA 7.0.0 controls

The [archived decks and results](../benchmarks/data/mp2_ecp_dynamic_orca7.json)
use def2-SVP, def2-ECP with 28 electrons removed, conventional HF and
def2-SVP/C for RI-MP2 without further freezing. The dipole origin is
zero. The CPU table gives maximum absolute component differences
against ORCA. The static RI-MP2 control selects the last tensor
explicitly labeled MP2 with relaxed density. Each HF frequency has a
separate reference calculation.

| System | HF at 0 | HF at 0.08 | HF at 0.08i | RI-MP2 at 0 | RI-MP2 dipole |
|---|---:|---:|---:|---:|---:|
| HI, RHF | 1.58e−9 | 1.79e−9 | 1.11e−9 | 1.56e−9 | 7.36e−11 |
| RbH, RHF | 1.09e−8 | 1.47e−8 | 8.17e−9 | 1.19e−8 | 6.82e−11 |
| RbH⁺, UHF | 2.72e−10 | 5.74e−10 | 9.65e−10 | 4.03e−10 | 3.73e−11 |

All six RI-MP2 requests with `Freq_r` or `Freq_i` ended with the
[unavailable analytical property diagnostic](M3_MP2_DYNAMIC.md).
The nonzero-frequency RI-MP2 values below are Electrolites results.
The independent periodic check above tests the equations on small
models. No native MP2 tensor was returned at these frequencies.

| System | Isotropic RI-MP2 at 0 | At 0.08 | At 0.08i |
|---|---:|---:|---:|
| HI | 19.96657900 | 20.36287568 | 19.59169411 |
| RbH | 57.96791296 | 88.73914215 | 45.05326037 |
| RbH⁺ | 10.53774993 | 10.64816949 | 10.43075644 |

The static and zero-frequency tensors agree within $7.11\times10^{-14}$
on CPU and $8.13\times10^{-12}$ on an A100. Total RI-MP2 energies
agree with the native values within $4.81\times10^{-11}$ hartree.
With identical SCF orbitals, the largest CPU–A100 difference across
the nine isotropic values is $3.15\times10^{-11}$. The synthetic tests
also compare native GPU4PySCF RHF/UHF and DF-MP2 objects to independent
CPU references with both conventional and RI-JK SCF.

## Reproduction

The [benchmark](../benchmarks/mp2_ecp_dynamic.py) requires the
[full auxiliary basis file](M3_MP2_ECP_MAGNETIZABILITY.md#reproduction)
for these three systems. The PySCF 2.13 file in the validation environment
ends at Kr. To use the included reference outputs, run

```sh
python -m pytest -q tests/test_mp2_ecp_dynamic.py
python -m benchmarks.mp2_ecp_dynamic --aux "$CONDA_PREFIX/share/psi4/basis/def2-svp-ri.gbs"
```

Add `--gpu` for device response on the same SCF orbitals. To generate
new reference records in scratch, run

```sh
python -m benchmarks.mp2_ecp_dynamic --run "$SCRATCH/mp2-ecp-dyn" --orca "$ORCA" --jobs 2 --data "$SCRATCH/mp2-ecp-dyn.json"
```
