# Valence MP2 vibrational circular dichroism with scalar ECPs

Use [`mp2_vcd`](M3_MP2_VCD.md) with conventional or fitted MP2 and a
molecular scalar effective core potential. Choose a path for magnetic
coupling with `ecp_path` and a basis convention with `gauge`. These
are independent choices. For example, the following fixed-geometry
calculation uses London orbitals with the center path.

```python
from pyscf import gto, scf
from electrolites import mp2_vcd

mol = gto.M(atom="O 0 0 0; Te 0 0 1.92; H .96 0 -.25; H -.55 1.43 2.26",
            basis="def2-svp", ecp={"Te": "def2-svp"}, verbose=0)
mf = scf.RHF(mol).run(conv_tol=1.e-12, conv_tol_grad=1.e-9)
vcd = mp2_vcd.kernel(mf, ecp_path="center", gauge="london")
lines = vcd["expectation"]
print(lines["frequency"], lines["rotatory_strength"])
```

For equilibrium assignments use a stationary geometry with real modes.
Use `tensors` for Cartesian properties or supply `hessian` to `kernel`
to reuse compatible force constants. Pass full isotopic masses in amu.
The calculation uses effective ionic charges and explicit valence
electrons. Core reconstruction, core magnetic response, spin–orbit ECPs
and X2C are excluded. `frozen` counts explicit occupied orbitals.
Both gauges use unscaled MP2 amplitudes and the same force constants.

Use a canonical closed-shell RHF reference in vacuum. Orbital shells
through g and ECP channels through h are supported. The
[RI-MP2 restrictions](M3_MP2_RI_VCD.md) apply when specifying
`auxbasis`. Exact, RI-J and RI-JK references are supported with a
separate correlation fit. Calling `mf.to_gpu()` selects the GPU response
and contraction backend. The AO derivatives run on the host. The
quartic work arrays limit these calculations to small systems.

## Operators and origins

The [two paths](M3_MAGNETIC_ECP.md#phase-and-derivatives) couple the
potential through the site (`center`,
[Pickard and Mauri, Eqs. 12–15](https://arxiv.org/pdf/cond-mat/0304115#page=3))
or directly between coordinates (`straight`,
[Ismail-Beigi, Chang and Louie, Eq. 18](https://arxiv.org/pdf/cond-mat/0101383#page=4)).
Only the magnetic derivative depends on that choice. The
[nonlocal current](M3_ECP_CURRENT.md) enters both gauges. For a constant
vector potential the velocity derivative divided by $i$ is
$-\nabla+[V,r]$. The basis overlap derivative retains the original
gradient. A local potential has zero commutator.

* In the common gauge, let $J_{ab}$ denote the first spatial moment of
  the nonlocal current about the magnetic origin, integrated from ket
  to bra. For cyclic $(a,b,c)$, add $-(J_{bc}-J_{cb})/2$ to the
  magnetic Hamiltonian derivative divided by $i$. Pair the magnetic
  derivative with `apt_velocity` for origin-independent strengths.
* In the London gauge the [field derivative](M3_MP2_ECP_MAGNETIZABILITY.md)
  includes both orbital phases. The matching polar tensor is
  `apt_expectation`, the dipole derivative of the same normalized
  reference-plus-doubles wavefunction as the axial tensor.

In either case, moving the magnetic origin by $d$ changes each AAT row
by $-d\times\mathrm{APT}/4$ with the corresponding polar tensor. The
[energy derivative](M3_MP2_VCD_LONDON.md) `apt` gives the length
IR spectrum and need not equal either matching tensor. Nuclear
derivatives include orbital and potential-center motion using
[contracted ECP integrals](../electrolites/_scalar_ecp.py). The same
terms feed the analytic gradient, electric derivative and Hessian.

## Independent checks

[Complex determinant loops](../tests/test_mp2_ecp_vcd.py) use a
low-symmetry synthetic LiH₃ system and explicit two-angle projection of
the ECP at finite uniform magnetic field or constant vector potential.
The calculation solves the displaced and complex-field SCFs, applies
independent random orbital phases and constructs normalized determinants
including their cross-geometry overlaps. The two gauges, both paths,
conventional and fitted MP2, RI-J and RI-JK and a frozen pair are
represented. With steps 0.002 and 0.001 au and Richardson extrapolation,
the maximum directional errors are $5.25\times10^{-9}$ au for the AAT,
$5.76\times10^{-9}$ for the expectation APT and $8.49\times10^{-9}$ for
the velocity APT.

Independent PySCF MP2 and DFRMP2 energies at two displacement and
electric-field increments (0.003 and 0.0015 au) check the gradient,
force constants and relaxed APT. The largest directional deviations
are $2.90\times10^{-12}$ Eh/bohr, $2.64\times10^{-9}$ Eh/bohr² and
$4.07\times10^{-9}$ au. Tests also check mirror inversion, both origin
laws, two ECP sites, purely local channels and
[CPU–GPU agreement](../tests/test_mp2_ecp_vcd_gpu.py).

## Native controls and scope

[Four ORCA 7.0.0 inputs](../benchmarks/data/mp2_ecp_vcd_orca7.json)
use the H–O–Te–H geometry above, RI-MP2 with conventional RHF,
`NoFrozenCore`, def2-SVP orbitals, def2-SVP/C and the 28-electron
Te def2-ECP. The `doVCD true` request with `AnFreq` fails because
analytic MP2 Hessians are unavailable. With `NumFreq` the request
fails because VCD requires `AnFreq`. Both return status 25. These
are explicit method limits in the tested version.

The remaining two jobs omit VCD, compute numerical frequencies and
return status zero. On the same coordinates and masses, the
[matched RI-MP2 calculation](../benchmarks/mp2_ecp_vcd.py) agrees
in energy within $2.30\times10^{-10}$ Eh. The table gives maximum
absolute errors against the analytic CPU results. The last row
extrapolates the native Cartesian quantities before comparing them.

| ORCA increment in bohr | Hessian in Eh/bohr² | Energy APT in au | Frequency in cm⁻¹ | IR in km/mol |
|---|---:|---:|---:|---:|
| 0.002 | 3.06e−6 | 2.47e−7 | 0.01165 | 0.00200 |
| 0.001 | 7.65e−7 | 5.18e−8 | 0.00277 | 0.00050 |
| Extrapolated | 2.27e−8 | 1.84e−8 | — | — |

This convergence checks the nuclear and electric derivatives. The
magnetic comparison uses the independent determinant loops above.
For reproducibility, the computed RI-MP2 London center-path
`expectation` strengths are −73.25006, 88.17925, 12.43263, −7.20206,
13.07875 and −49.92913 in $10^{-44}$ esu² cm², in order of increasing
frequency. These are predictions at a fixed geometry. Using an A100
for the same converged reference changes a strength by at most
$3.15\times10^{-10}$ in the same units, and a frequency by at most
$2.16\times10^{-9}$ cm⁻¹.

## Reproduction

The matched heavy-element benchmark reads the
[same Psi4 auxiliary data](M3_MP2_ECP_MAGNETIZABILITY.md#reproduction)
as the MP2 magnetizability check.

```sh
python -m pytest -q tests/test_mp2_ecp_vcd*.py
python -m benchmarks.mp2_ecp_vcd --aux "$CONDA_PREFIX/share/psi4/basis/def2-svp-ri.gbs"
```

Add `--gpu` for device response. To rebuild the native archive use
a new directory. Replace `--run DIR --orca "$ORCA" --jobs 2` with
`--collect DIR` to reread existing outputs.

```sh
python -m benchmarks.mp2_ecp_vcd --run "$SCRATCH/mp2-ecp-vcd" --orca "$ORCA" --jobs 2 --data "$SCRATCH/mp2-ecp-vcd.json"
```
