# Analytic full TDHF and TDDFT second derivatives

For one isolated real singlet or triplet on a conventional RHF or RKS
reference, `td_hessian` evaluates the **total excited-state** nuclear
Hessian. `td_response` also gives the relaxed dipole, quadrupole, static
polarizabilities, dipole derivatives and harmonic IR. Both run with
NumPy or CuPy. [ORCA 7, section 5.7.18](https://www.faccts.de/docs/orca/7.0/manual/contents/spectroscopyproperties/tddft.html#excited-state-hessian)
describes numerical Hessians for RPA. The analytic calculation here follows
by differentiating the [restricted X/Y stationary equations](M3_TRIPLET_GRAD.md)
and retaining the negative-frequency part of the spectrum.

See also [Raman tensors and first hyperpolarizability](M3_TD_RAMAN.md) of the selected state.

## Use

```python
from pyscf import gto, scf
from electrolites import td_hessian, td_response

mol = gto.M(atom="Li 0 0 0; H 0 0 3.599408150406679",
            unit="Bohr", basis="def2-svp", verbose=0)
mf = scf.RHF(mol)
# For GPU execution, set mf = mf.to_gpu() before the SCF.
mf.run(conv_tol=1.e-12, conv_tol_grad=1.e-9)
td = mf.TDHF().set(nstates=4, singlet=True, conv_tol=1.e-9).run()
ir = td_response.vibrational(td, state=1)
print(ir["gradient"], ir["all_frequencies"], ir["ir_intensity"])
print(ir["input_root_residual"], ir["root_residual"], ir["separation"])
electric = td_response.analyze(td, 1, origin=[0., 0., 0.])
print(electric["dipole"], electric["dipole_dipole"])
```

The example uses the default atomic masses, giving 798.23 cm⁻¹ and
414.91 km/mol. Pass `mass=` in u to set different nuclear masses. Check
the gradient and the complete set of vibrational frequencies before
interpreting an IR spectrum. Normal-mode projection assumes a stationary
geometry. The asymmetric water calculations below test derivatives away
from a stationary point.

| Call | Returned quantities |
|---|---|
| `td_hessian.gradient(td, state)` | Total gradient in Eh/bohr. Uses the matrix-free orbital adjoint without a full stability or isolation check. |
| `td_hessian.analyze(td, state)` | Total energy, excitation, gradient, Hessian and diagnostics. `kernel` returns just the Hessian in (atom, atom, xyz, xyz) order, Eh/bohr². |
| `td_response.operators(td, fields, state)` | Derivatives of total energy for $h+\sum_i t_i V_i$. Supply real symmetric matrices of shape (npert, nao, nao). The `ground_` and `excitation_` entries resolve both orders. |
| `td_response.analyze(td, state, origin=...)` | Total moments and 9×9 response in [electric multipole conventions](M3_MULTIPOLE_RESPONSE.md). The moment and response blocks are the negatives of the energy derivatives. |
| `td_response.polarizability(td, state)` | Static dipole polarizability alone in atomic units. It can have negative eigenvalues in an excited state. |
| `td_response.vibrational(td, state)` | Joint nuclear and electric response, `dipole_derivative[atom, displacement, component]`, dipole polarizability and [vibrational observables](M3_TDA_IR.md). |

Field components follow x, y, z, xx, yy, zz, xy, xz, yz about a fixed
origin in bohr. Abstract operators are electronic. The multipole and IR
interfaces include the nuclear term. For [LR-C-PCM](M3_TD_CPCM.md) the
field acts on the solute and induces a change in the reaction field through
the perturbed densities. Both [Gaussian](M3_TDA_CPCM.md) and
[point](M3_TDA_POINT_HESSIAN.md) solute potentials are supported with
consistent static and transition dielectrics. A scalar zero in place of
the Y array denotes a Tamm–Dancoff state. Use [tda_hessian](M3_TDA_HESSIAN.md)
and [tda_response](M3_TDA_RESPONSE.md) for those states.

## Signed response

Use $x=\sqrt 2 X^T$, $y=\sqrt 2 Y^T$ in virtual-by-occupied order with
$\|x\|^2-\|y\|^2=1$. Let $O,V$ be the two MO blocks. The unrelaxed
occupation changes are $xx^T+yy^T$ and $-x^Tx-y^Ty$. Write the transition
matrix as

$$
P=VxO^T+Oy^TV^T .
$$

This choice gives both A and B interactions in the quadratic energy.
The symmetric part depends only on $x+y$ and enters Coulomb, semilocal
XC and the singlet reaction field. The full nonsymmetric matrix enters
exact exchange, including range separation. With $T(P)$ the corresponding
AO potential, the two residual blocks use $V^T T(P) O$ and
$V^T T(P)^T O$. Differentiating at fixed $x,y$ gives the two sources
$r_i=(H_i u)$ including CP-SCF, the AO overlap metric and explicit
changes of the operators. In the notation below,

$$
H=\begin{pmatrix}A&B\\B&A\end{pmatrix},\quad
\eta=\operatorname{diag}(I,-I),\quad
Hu_s=\omega_s\eta u_s,\quad u_s=(x_s,y_s).
$$

The code builds A and B from the nonsymmetric AO response in bounded
batches. This works with an input pure KS driver that solves for squared
frequencies. The Cholesky factor $A-B=LL^T$ reduces the problem to the
symmetric matrix $L^T(A+B)L$. Both $A-B$ and $A+B$ must be positive
definite in the selected spin sector. The source for a nuclear or static
field component has solution

$$
u_{s,i} =
\sum_{k\ne s} u_k \frac{u_k^T r_i}{\omega_s-\omega_k}
-\sum_{k}\bar u_k \frac{\bar u_k^T r_i}{\omega_s+\omega_k},
\qquad \bar u_k=(y_k,x_k).
$$

The partner $\bar u_s$ appears even for a one-pair system. The signed
response contributes $2 r_i^T u_{s,j}$ to the total curvature, in
addition to the stationary terms from the orbital and adjoint solutions.
The checks cover the full residual
$(H-\omega_s\eta)u_{s,i}+r_i-\eta u_s(u_s^Tr_i)$ and the tangent
condition $u_s^T\eta u_{s,i}=0$. The code also checks raw symmetry before
averaging the two triangles.

### Limits and diagnostics

- The supplied one-based `state` may come from a truncated *list of
  roots*. `root_number` is its position in the complete same-spin
  spectrum. The underlying orbital space must be complete. Phase and
  order among the supplied roots do not enter the derivatives.
- `input_root_residual` tests the supplied X/Y vector in both sum and
  difference channels. The default `root_tol` is 10⁻⁷ Eh. After checking
  the energy and both projections, derivatives use the phase-aligned
  dense eigenpair without modifying the supplied object. `root_residual`
  checks it through the independent first derivative path. Inspect
  `cpscf_residual`, `cptd_residual`, `orbital_residual` and `asymmetry`.
- `separation` includes all other positive frequencies and every
  negative partner. It must reach `min_gap` (default 10⁻⁶ Eh). A large
  gap alone does not establish stability of a different spin sector.
- Storage scales quadratically in the number of occupied–virtual pairs
  and the dense diagonalization is cubic. `workspace_mb` is an estimate
  of extra workspace, checked against `max_memory` in decimal MB before
  allocating the dense operators. This is a small-system implementation.
- The [TDA grid](M3_TDA_HESSIAN_XC.md) and [GPU](M3_TDA_HESSIAN_GPU.md)
  restrictions apply. General XC requires fourth derivatives and
  compatible spin-polarized LibXC support. Verify grid convergence for
  the actual functional. CuPy keeps the signed spectrum and both source
  blocks on device. `host_terms` lists integral, grid or surface staging
  and normal-mode work. Final arrays are on the host.
- Use a real conventional all-electron spherical molecular reference.
  No frozen orbitals, pair masks, DF, state-specific solvent, degenerate
  subspace Hessians or unrestricted spinors are included. The IR
  interface expects an unperturbed core Hamiltonian.

## Independent controls

`tests/test_td_hessian.py` solves bordered linear equations for the
unreduced indefinite generalized eigensystem. Cases have 1, 3, 7 and 12
pairs and include an interior and the highest root. Other tests cover
unstable or hidden degenerate partners, a rotated single returned root,
native Casida iteration, the AO metric as a constant perturbation and
origin changes.

`benchmarks.td_single_channel` computes the Gaussian integrals and the
stationary RHF orbital angle to 45 decimal digits without AO or response
routines. For two electrons in two primitives,
$A=E_{\rm CIS}-E_{\rm RHF}$ and
$B=\pm (E_{\rm CIS,S}-E_{\rm CIS,T})/2$. The total energy is
$E_{\rm RHF}+\sqrt{A^2-B^2}$. Its curvature includes
$-(AB'-BA')^2/\omega^3$ from the negative partner. For the 1.8-bohr
HeH⁺ triplet with exponents 1.6 and 0.8 this is −0.66540483 Eh/bohr²,
while the final radial curvature is +0.35813801 Eh/bohr². The 19 stable
states give maximum CPU errors of 1.83 × 10⁻¹¹ Eh/bohr² for the Hessian,
8.10 × 10⁻¹¹ a.u. for the dipole derivative and 2.01 × 10⁻¹⁰ a.u. for
the polarizability. Three unstable triplets are excluded and checked
for rejection.

For each water state, solve SCF and TD again at both signs of two step
sizes for all nine nuclear coordinates and nine field components. This
is 72 perturbed calculations per state, 1,368 in all. Track X and Y
with the restricted signed metric and the exact intergeometry
single-excitation determinant overlaps. The smallest selected overlap
was 0.99993. The values below are maximum absolute differences after
fourth-order extrapolation, in atomic units.

| Independent derivative | 15 STO-3G cases | 4 def2-SVP cases |
|---|---:|---:|
| Nuclear gradient vs geometry | 1.09e−9 | 8.7e−11 |
| Relaxed dipole vs geometry | 2.61e−9 | 1.28e−9 |
| Negative nuclear gradient vs field | 2.23e−9 | 5.9e−9 |
| Multipoles vs nine fields | 1.08e−7 | 3.31e−6 |
| Diagonal nuclear curvature from energies | 1.47e−6 | 2.4e−6 |
| Diagonal electric curvature from energies | 2.06e−5 | 4.9e−5 |

The total-energy check divides SCF differences by the step squared.
The less noisy derivative checks also cover off-diagonal elements. These
are internal checks on the specified grids, including their movement.
They do not measure convergence to a continuum grid.

```bash
python -m benchmarks.td_single_channel
python -m benchmarks.td_hessian hf-s1-vac hf-t1-vac hf-s2-vac --fd all
python -m benchmarks.td_hessian hf-s1-opt hf-t1-eq hf-s2-eq --fd all
python -m benchmarks.td_hessian hf-s1-opt hf-t1-eq hf-s2-eq --point --fd all
python -m benchmarks.td_hessian lda-s1-vac pbe-t1-eq pbe0-s1-opt cam-t1-opt --fd all
python -m benchmarks.td_hessian tpss-s1-eq tpssh-t1-opt --point --fd all
python -m benchmarks.td_hessian hf-s1-vac pbe0-s1-opt --basis def2-svp --fd all
python -m benchmarks.td_hessian hf-t1-opt hf-s2-eq --basis def2-svp --point --fd all
```

For device checks use `--gpu` in place of `--fd all`. The default water
controls use level 0 and order 11. See the [XC Hessian guide](M3_TDA_HESSIAN_XC.md)
for LibXC setup.

## ORCA 7.0.0 controls

`benchmarks.td_hessian_orca.inputs()` generates 102 def2-SVP inputs with
all orbitals, conventional exchange, tight response thresholds and no RI.
Run each in its own directory with basename `calc` and export orbitals
with `orca_2json calc.gbw`. The audit compares each input, termination,
spin, energy, full X±Y metric and the state-specific gradient to the
property file. For the triplet gradient the JSON export can select S₁.
The triplet amplitudes are identified using the paired binary records
and their energies within the spin sector. Minimum displaced overlap is
0.99960. Two numerical Hessians at 0.002 and 0.001 bohr are extrapolated.

For the LiH S₁ minimum, some exploratory Davidson calculations with 5,
6 or 7 requested roots stalled. Four and eight roots gave the same
selected energy. All LiH excited-state archive jobs use eight roots,
enough for the initial space to span all 24 pairs. Only normally
terminated jobs enter the archive.

| State | Axis | $d\mu/dR$ from dipoles | $-dG/dF$ from gradients | Numerical frequency dipole block |
|---|---|---:|---:|---:|
| LiH S₁ | H z | −0.61204248 | −0.61204248 | −0.47925834 |
| LiH S₄ | H z | −0.07057885 | −0.07057885 | −0.48016821 |
| H₂O S₁ | O y | 5.755780 | 5.755779 | −0.574297 |
| H₂O S₂ | O y | −7.592998 | −7.592998 | −0.574297 |
| H₂O T₁ | O y | 5.687397 | 5.687397 | −0.574297 |

LiH is at 3.599408150406679 and 3.6177948891561997 bohr, respectively.
Mixed energy differences independently give −0.61204238 and −0.07057886.
With the masses from the ORCA Hessian file the predicted frequencies
are 798.227 and 840.336 cm⁻¹, compared with 798.23 and 840.34 cm⁻¹.
The IR intensities are 414.90 and 5.52 km/mol. ORCA reports 254.40 and
255.37 km/mol. All five numerical dipole blocks at 0.001 bohr agree with
the corresponding ground-state frequency block to 1.27 × 10⁻⁷ a.u.
See [the separate discrepancy record](ORCA7_DISCREPANCIES.md#full-tdhf-with-numerical-frequencies).

Across the five states, extrapolated ORCA numerical Hessians agree with
the analytic matrices within 8.39 × 10⁻⁸ Eh/bohr². Explicitly requested
force and dipole derivatives agree within 9.3 × 10⁻⁷ a.u. for the mixed
columns and 2.43 × 10⁻⁶ a.u. for the polarizability columns.

```bash
python -m benchmarks.td_hessian_orca
python -m benchmarks.td_hessian_orca --compare
python -m benchmarks.td_hessian_orca --audit /path/to/jobs --compare --gpu
```
