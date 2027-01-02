# Vibrational circular dichroism with scalar effective core potentials

Pass `ecp_path` to [`vibrations.vcd`](M3_VCD.md) or `vcd_tensors` for
a molecule with a scalar ECP. These observables describe the explicit
electrons and the effective ionic charges. They omit core reconstruction,
core magnetic response and spin–orbit terms. The choice affects the
axial tensor and the signed VCD strengths. It leaves the zero-field
Hessian and electric dipole derivatives unchanged.

```python
from pyscf import gto, scf
from electrolites import vibrations

mol = gto.M(atom="O 0 0 0; Te 0 0 1.92; H .96 0 -.25; H -.55 1.43 2.26",
            basis="def2-svp", ecp={"Te": "def2-svp"}, verbose=0)
mf = scf.RHF(mol).run(conv_tol=1.e-12, conv_tol_grad=2.e-8, max_cycle=150)
result = vibrations.vcd(mf, ecp_path="center")
print(result["frequency"], result["rotatory_strength"])
other = vibrations.vcd_tensors(mf, ecp_path="straight")
print(abs(result["aat"]-other["aat"]).max())
```

This is a fixed test geometry. Check stationarity and imaginary frequencies
before assigning bands. Supply a compatible Hessian and masses for a
comparison at fixed modes. Use the full isotopic masses even when an ECP
removes electrons. Call `.to_gpu()` on the reference before `run` for a
device calculation. Coupled orbital response runs on the chosen backend.
The ECP integral derivatives use host scalar integrals. The results are
host arrays with the path recorded under `ecp_path`.

The [SCF and solvent restrictions](M3_VCD_RESPONSE.md) apply. Conventional
RHF/RKS and UHF/UKS support orbital shells through g and ECP channels
through h. The surface model tested here uses equilibrium C-PCM with
Gaussian potentials. The point-potential surface requires all electrons.
Density fitting, periodic pseudopotentials, X2C and spin–orbit ECPs are
excluded. Omit `ecp_path` for all-electron systems.

## Coupling and nuclear motion

The [magnetic phase](M3_MAGNETIC_ECP.md#phase-and-derivatives) includes
the London factors and the line integral of the vector potential.
The path `center` goes through the potential center
([Pickard and Mauri, Eqs. 12–15](https://arxiv.org/pdf/cond-mat/0304115#page=3)).
The path `straight` joins the two electronic coordinates directly
([Ismail-Beigi, Chang and Louie, Eq. 18](https://arxiv.org/pdf/cond-mat/0101383#page=4)).
For a local potential the paths coincide. For a nonlocal channel they
enclose a triangle whose magnetic flux can change the response.

The electronic atomic axial tensor (AAT) uses the imaginary part of
the overlap of two first derivatives of the determinant, one for nuclear
motion and one for a uniform field. Consequently the extra magnetic
integral is the first derivative of the ECP matrix element, including its
London factors. This requires at most one extra angular momentum on each
orbital. The mixed derivative of the basis overlap is retained. No second
field derivative of the ECP enters the AAT.

The nuclear perturbation includes both orbital motion and motion of the
potential center using [contracted scalar ECP derivatives](../electrolites/_scalar_ecp.py).
With a supplied Hessian or with `vcd_tensors` the adjoint solve avoids
forming the full nuclear response. Without a Hessian the direct nuclear
response also gives the force constants. For displacement along $e_j$
at atom $A$ the ionic contributions to the atomic polar tensor (APT)
and AAT are $Z_A^\mathrm{eff}e_j$ and
$R_A\times Z_A^\mathrm{eff}e_j/4$, respectively. A translation $t$
adds $t\times\mathrm{APT}/4$ to each row of the total AAT. This term
drops out of the mode dot product. Reflection reverses VCD signs.

## Independent finite-field checks

[The tests](../tests/test_vcd_ecp.py) use small synthetic Li ECPs with
explicit angular projection (96 radial by 302 angular points). They solve
the complex finite-field SCF and both displaced zero-field SCFs without
using the analytic ECP derivative. The test forms determinants of occupied
overlaps between the displaced and magnetic solutions, following the
[finite-difference determinant approach](https://arxiv.org/pdf/2406.05196#page=8).
With $z_\pm$ the determinants (products over spins) at displacements
$\pm h$ against the same $+h$ field ket, the electronic directional AAT
is the phase of $(z_+/z_-)/(z_+/z_-)^*$ divided by $4h^2$. Time reversal
supplies the conjugate overlaps. Zero-field bra orbitals are real.
The electric check uses total dipoles of the displaced SCFs.

The Richardson combination of steps 0.008 and 0.004 (bohr and atomic
units of field) differs from the analytic directional AAT by at most
$1.73\times10^{-8}$ and the APT by $5.21\times10^{-8}$ au. Eight checks
cover both paths, RHF and unrestricted PBE0 in vacuum and Gaussian
equilibrium C-PCM, including moving DFT quadrature. Separate checks cover
reflection with translation, local and nonlocal channels, spherical and
Cartesian first derivatives, the direct and adjoint solves, and the
[device backend](../tests/test_vcd_ecp_gpu.py).

## Native ORCA 7.0.0 controls

[Five archived inputs and results](../benchmarks/data/vcd_ecp_orca7.json)
use def2-SVP with a 28-electron core at each Te or I site, conventional
RHF (UHF for the doublet cation), `NoRI NoCOSX VeryTightSCF AnFreq` and
`doVCD true`. The archive includes masses, Hessians, APTs and spectra.
All structures are fixed. The H–Te–Te–H imaginary mode is excluded from
the strength comparison.

The following are maximum absolute CPU differences in $10^{-44}$ esu² cm²
on the archived modes. Both paths give the same signs as ORCA for all
29 included lines. The diagnostic columns multiply Electrolites strengths
by the [previous all-electron ratio](M3_VCD.md) 0.9938223, fixed before
these tests. The library always returns the physical conversion and
applies no fitted factor.

| System | Lines | Center, raw | Straight, raw | Center, diagnostic | Straight, diagnostic |
|---|---:|---:|---:|---:|---:|
| H–O–Te–H | 6 | 0.5820 | 0.3802 | 0.00342 | 0.44903 |
| H–O–Te–H mirror | 6 | 0.5820 | 0.3802 | 0.00342 | 0.44903 |
| H–O–Te–H⁺ | 6 | 1.1693 | 1.3223 | 0.00571 | 0.37776 |
| H–O–O–I | 6 | 0.2327 | 0.1927 | 0.00462 | 0.10168 |
| H–Te–Te–H | 5 | 0.1100 | 0.0738 | 0.00341 | 0.14546 |

Some raw maxima favor the straight segment. After accounting separately
for the common scale difference, the center path gives substantially
smaller discrepancies in every case. These results are consistent with
a center-path treatment in these ORCA calculations. They do not establish
the source of the scale difference, the internal implementation in ORCA
or the accuracy of either valence model for an all-electron observable.

With archived masses and Hessians, CPU center-path discrepancies reach
$3.24\times10^{-9}$ Eh in SCF energy, 0.000211 cm⁻¹ in frequency,
$1.26\times10^{-7}$ au in APT and $2.05\times10^{-5}$ km/mol in IR.
With the independently computed CPU Hessians the largest deviations
are $2.43\times10^{-7}$ Eh/bohr² in force constants, 0.000214 cm⁻¹ in
frequency, 0.000362 km/mol in IR and 1.16935 in raw strength. Direct
and adjoint Cartesian tensors agree to $8.91\times10^{-11}$ au.

## Reproduction

```sh
python -m pytest -q tests/test_vcd_ecp.py tests/test_vcd_ecp_gpu.py
python -m benchmarks.vcd_ecp --native
python -m benchmarks.vcd_ecp --gpu
```

The [benchmark](../benchmarks/vcd_ecp.py) uses archived Hessians for both
paths. `--native` also computes an independent center-path Hessian. Use
`--cases teoh ion` to select a subset. To regenerate the complete archive
with an installed ORCA executable, run the first command below. The second
can reread an existing directory without rerunning ORCA.

```sh
python -m benchmarks.vcd_ecp --run "$SCRATCH/vcd-ecp" --orca "$ORCA" --jobs 2 --data "$SCRATCH/vcd-ecp.json"
python -m benchmarks.vcd_ecp --collect "$SCRATCH/vcd-ecp" --data "$SCRATCH/vcd-ecp.json"
```
