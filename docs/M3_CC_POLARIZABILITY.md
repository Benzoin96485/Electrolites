# CCSD dipole polarizabilities

This is the electric part of [roadmap](Electrolites_Next_Development_Plan.md)
entry E05. The module is `electrolites/cc_polarizability.py`. There is no
magnetic response.

## Two different quantities

| Function | Definition | Frequencies |
|---|---|---|
| `polarizability` | **Orbital-unrelaxed** CCSD linear response. The field acts on the CCSD equations, the Hartree-Fock orbitals stay fixed. | static, real, imaginary |
| `polarizability(..., eom=True)`, key `alpha_eom` | EOM-CCSD (CI-like) sum over states with the same amplitudes | static, real, imaginary |
| `relaxed_polarizability` | **Orbital-relaxed** second derivative of the CCSD energy. The field is part of the SCF. | static |

The three agree for two electrons, where CCSD is exact. In general they
differ: for H₂O the isotropic values below are 9.220 (unrelaxed), 8.971
(relaxed) and 9.309 (EOM) a.u.

## Usage

```python
from pyscf import gto, scf, cc
from electrolites import cc_polarizability as cp

mol = gto.M(atom="O 0 0 0; H 0 .757 .586; H 0 -.757 .586", basis="aug-cc-pvdz")
mycc = cc.CCSD(scf.RHF(mol).run(), frozen=1)
mycc.conv_tol_normt = 1e-8
mycc.run()
r = cp.polarizability(mycc, [0, .0656, .1j], eom=True)   # frequencies in a.u.
r["alpha"], r["alpha_eom"], r["isotropic"]
cp.relaxed_polarizability(mycc)["alpha"]
cp.c6(mycc)["c6"]                                        # or cp.c6(cc_a, cc_b)
```

On the GPU use `electrolites.dfccsd.DFCCSD`, `electrolites.dfuccsd.DFUCCSD` or
the GPU4PySCF CCSD. Λ is solved when it is missing.

## Equations

With $\bar O = e^{-T} O e^{T}$, $\Lambda$ the ground-state multipliers and
$\mu$ the electronic dipole operator,

$$A_{\mu\nu}=\langle\mu|[\bar H,\tau_\nu]|0\rangle,\quad
\xi^Y_\mu=\langle\mu|\bar Y|0\rangle,\quad
\eta^X_\nu=\langle 0|(1+\Lambda)[\bar X,\tau_\nu]|0\rangle,$$

$$F_{\mu\nu}=\langle 0|(1+\Lambda)[[\bar H,\tau_\mu],\tau_\nu]|0\rangle,\qquad
(A-\omega)\,t^Y(\omega)=-\xi^Y .$$

The linear-response function is

$$\langle\langle X;Y\rangle\rangle_\omega=\tfrac12 \hat C^{\pm\omega}
\left[\eta^X t^Y(\omega)+\eta^Y t^X(-\omega)+t^X(-\omega) F t^Y(\omega)\right],
\qquad \alpha_{XY}(\omega)=-\langle\langle \mu_X;\mu_Y\rangle\rangle_\omega ,$$

where $\hat C^{\pm\omega}f(\omega)=f(\omega)+f(-\omega)^*$. The bracket is the result of
Koch and Jørgensen. They do not symmetrize it. The factor $\frac12\hat C^{\pm\omega}$ is from
Christiansen et al. (Eqs. 3.35 and 5.32) and restores the symmetry of the exact
response function under complex conjugation with $\omega\to-\omega$. The EOM form replaces
the bracket by $E^{XY}(\omega)+E^{YX}(-\omega)$. The sum over the EOM states can be
done in closed form with the same first-order amplitudes,

$$E^{XY}(\omega)=\eta^X t^Y+\langle 0|\Lambda\, t^Y_1\,\xi^X_1|0\rangle
-(\Lambda\xi^X)(\Lambda t^Y).$$

The last two terms are products of separate contractions. They replace $F$
and are the reason why the EOM form is not size-extensive. This is the EOM
polarizability of Stanton and Bartlett (J. Chem. Phys. 99, Eq. 19) and of Kobayashi et al. (Eq. 27),
$\langle 0|(1+\Lambda)\bar X t^Y|0\rangle-\langle X\rangle\langle 0|\Lambda t^Y|0\rangle$, with
$\langle X\rangle=\langle 0|(1+\Lambda)\bar X|0\rangle$, written with connected terms.

The code forms the CCSD residual from the $T_1$-transformed Hamiltonian. It is
linear in the Hamiltonian and quadratic in $T_2$. Derivatives along a singles
amplitude are one-index transformations $[\hat H, X_1]$, so $A$, $\xi$, $\eta$
and $F$ use one residual routine. RHF uses closed-shell spatial amplitudes.
UHF and ROHF use antisymmetrized spin orbitals. All directions and frequencies
share one real Krylov subspace. Imaginary frequencies need only
$t(-i\omega)=t(i\omega)^*$.

The relaxed tensor uses fields $h$ and $2h$ inside the SCF with Richardson
extrapolation. `route="dipole"` differentiates the analytic relaxed dipole of
DFCCSD or DFUCCSD (12 CCSD runs), `route="energy"` takes second energy
differences (25 runs). `field_error` is the size of the extrapolation
correction. It bounds the remaining field error in the cases tested and is
usually far larger.

$C_6=\frac{3}{\pi}\int_0^\infty \bar\alpha_A(i\omega)\bar\alpha_B(i\omega)d\omega$
uses Gauss-Legendre points mapped with $\omega=s(1+x)/(1-x)$ (16 points,
$s=0.4$).

## Range and limits

- Molecular RHF, UHF and high-spin ROHF CCSD with exact or density-fitted
  integrals. Hartree-Fock references only. Solvent models are rejected.
- `frozen` removes orbitals from both the amplitudes and the response. The
  polarization of a frozen core is therefore missing from the unrelaxed
  tensors. It is present in the relaxed tensor.
- `relaxed_polarizability` takes its field from `multipole.with_field`, so ECP
  and X2C references are rejected. PySCF's UCCSD keeps an ROHF reference as a
  UHF object, which cannot be put into a field again. The relaxed ROHF-CCSD
  tensor therefore needs DFUCCSD. The unrelaxed response with ECP or X2C was
  not tested. The dipole operator is not picture-change corrected.
- All active integrals, including $v^4$, are held in memory: about $24n^4$ bytes
  for RHF and $40n^4$ for UHF, with $n$ the active spatial and spin orbitals.
  Larger cases are refused, see `max_memory`. The spin-orbital route does
  not use spin blocks and is for small molecules.
- Real frequencies need a distance from the poles. There is no damping. A
  spatially degenerate open-shell state (for example linear OH) has
  zero-energy excitations and an ill-conditioned static response.
- The response checks the amplitude equations and the identity
  $h\,t=\Lambda\xi-\omega\Lambda t$ for the Λ equations. It stops when they
  disagree with the supplied amplitudes.
- No CCSD(T) or CC3 response, velocity gauge or quadrupoles.

## Validation

`tests/test_cc_polarizability.py` (CPU) and `tests/test_cc_polarizability_gpu.py`.

| Check | Result |
|---|---|
| Operators $e^{\pm T}$, $\tau_\mu$, H as determinant matrices, amplitudes and Λ solved again by Newton steps: H₂O (RHF), NH₂ (UHF and ROHF), STO-3G, one frozen core, ω = 0, 0.1, 0.15i | LR and EOM within 1e-6 |
| HeH⁺ 6-31G** against the FCI sum over states, ω = 0, 0.3, 0.4i | within 1e-7 |
| C₆ of HeH⁺ against the FCI London sum | relative 1e-6 |
| Field added to the CCSD Fock matrix after the SCF, H₂O 6-31G, exact and DF, steps 0.004 and 0.008 | within 3e-6 after extrapolation |
| Relaxed tensor of HeH⁺ against FCI, two steps | within 3e-6 |
| Poles: residue at the lowest PySCF EOM-CCSD singlet root from two distances | consistent to 0.2 % |
| Translation and rotation, H₂O, ω = 0.1 | within 1e-6 |
| Two LiH at 5000 Å, ω = 0.05 | LR additive to 1e-5, EOM not (above 1e-3) |
| Spin-orbital route on a closed shell | equals the RHF route to 1e-6 |
| GPU against CPU, 6-31G, one frozen core: DFCCSD and GPU4PySCF CCSD (H₂O), DFUCCSD on UHF and ROHF (NH₂), ω = 0, 0.1, 0.2i | LR and EOM within 1e-6 |
| GPU relaxed-dipole route against CPU energy differences, same systems | within 1e-5 |

### Published values

NH₃ in the Sadlej POL basis, all electrons, against Kobayashi et al. The article does not
print the geometry. The calculation uses the experimental structure,
1.0124 Å and 106.67°.

| Quantity (a.u.) | xx, zz here | xx, zz published |
|---|---:|---:|
| LR, static | 13.79, 15.68 | 13.80, 15.65 |
| LR, ω = 0.1 | 14.29, 17.06 | 14.30, 17.06 |
| EOM, static | 13.93, 15.82 | 13.94, 15.83 |
| EOM, ω = 0.1 | 14.43, 17.21 | 14.44, 17.22 |
| relaxed, static | 13.53, 15.24 | 13.55, 15.25 |

Changes of 0.004 Å and 0.5° move the values by up to 0.13, so the remaining
differences are within the uncertainty of the geometry. The values for LiH
chains (same article) and for HF, N₂ and CH₄ (Stanton and Bartlett) were not reproduced,
because their basis sets are not given completely. The EOM-to-LR ratio for 2 to 5 separate
LiH molecules falls from 0.95 to 0.79 in the article and from 0.95 to 0.78 here
in a double-zeta basis without p functions on Li.

He C₆ is 1.468 (aug-cc-pVTZ) and 1.463 (aug-cc-pVQZ) a.u.

### ORCA 7

ORCA 7.0.0 AUTOCI gives static analytic CCSD polarizabilities with
`density unrelaxed` or `density relaxed`, all electrons only. These are the
same two definitions as above. Its input check rejects a frozen core. Run
`python -m benchmarks.cc_polarizability`. The tensors are stored in
`benchmarks/data/cc_polarizability_orca7.json`.

| Case | Component (a.u.) | Unrelaxed | Relaxed | EOM |
|---|---|---:|---:|---:|
| HeH⁺, aug-cc-pVDZ | zz | 2.00053 | 2.00053 | 2.00053 |
| H₂O, aug-cc-pVDZ | xx, yy, zz | 8.70581, 9.89392, 9.06156 | 8.43182, 9.65972, 8.82036 | 8.76844, 10.00478, 9.15348 |
| NH₂ (UHF), cc-pVDZ | xx, yy, zz | 5.10698, 9.42050, 7.36529 | 5.08115, 9.38189, 7.31163 | 5.11970, 9.45794, 7.40014 |

The largest difference from ORCA is 2.8e-7 a.u. for the unrelaxed and 1.3e-6
for the relaxed (finite-field) tensors. CCSD energies agree to 2e-9 Eh. No
ORCA reference was available for frozen core, nonzero frequency, ROHF or the
EOM form. Those rest on the internal checks.

Two frequencies for H₂O with one frozen core took 3 s in aug-cc-pVDZ (41
functions) and 35 s in aug-cc-pVTZ (92) on 16 threads, after CCSD and Λ. The
GPU was tested for correctness on small molecules only. Its speed on larger
ones was not measured. The dipole route needs 12 complete DF-CCSD, Λ and
Z-vector runs, about two minutes for H₂O in 6-31G.

## Sources

- H. Koch, P. Jørgensen, J. Chem. Phys. 93, 3333 (1990),
  [10.1063/1.458814](https://doi.org/10.1063/1.458814).
- O. Christiansen, P. Jørgensen, C. Hättig, Int. J. Quantum Chem. 68, 1 (1998),
  [10.1002/(SICI)1097-461X(1998)68:1<1::AID-QUA1>3.0.CO;2-Z](https://doi.org/10.1002/%28SICI%291097-461X%281998%2968%3A1%3C1%3A%3AAID-QUA1%3E3.0.CO%3B2-Z).
- R. Kobayashi, H. Koch, P. Jørgensen, Chem. Phys. Lett. 219, 30 (1994),
  [10.1016/0009-2614(94)00051-4](https://doi.org/10.1016/0009-2614%2894%2900051-4).
- J. F. Stanton, R. J. Bartlett, J. Chem. Phys. 98, 7029 (1993),
  [10.1063/1.464746](https://doi.org/10.1063/1.464746).
- J. F. Stanton, R. J. Bartlett, J. Chem. Phys. 99, 5178 (1993),
  [10.1063/1.466019](https://doi.org/10.1063/1.466019).
- A. J. Sadlej, Collect. Czech. Chem. Commun. 53, 1995 (1988),
  [10.1135/cccc19881995](https://doi.org/10.1135/cccc19881995) (basis set, taken from
  the Basis Set Exchange).

The equations were compared with the first five articles. The article of 1993 in volume 98
defines the EOM-CC states and transition moments, that in volume 99 the polarizability.
