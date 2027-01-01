# Native GFN electric fields and static response

`GFN` and `xtb.run(backend='native')` accept a fixed three-component
electric field `field` in atomic units and `field_origin` in bohr. The
default origin is the Cartesian zero. The molecule supplies the positions,
elements, charge and spin. GFN1/2 use their own valence AOs. An explicit
field of zero also records a zero `components['field']`. If the field is
omitted, this term is absent. The `xtb.run` result exposes `field`,
`field_origin` and `field_energy` for this path. GFN0, the executable
and tblite backends reject these options.

```python
from pyscf import gto
from electrolites.gfn import GFN

mol = gto.M(atom="O 0 0 0; H .961 0 .015; H -.251 .927 -.06", verbose=0)
mf = GFN(mol, 2, model="moist-cpcm", solvent="water",
         field=(0., .001, 0.), field_origin=(0., 0., 0.)).run()
print(mf.e_tot, mf.components["field"], mf.gradient())
print(mf.dipole(), mf.dipole(origin=(1., 0., 0.)))
r = mf.electric_response()
print(r.polarizability, r.lowest_curvature, r.residuals)
print(r.d_density.shape, r.d_occupations.shape)
print(mf.electric_response(freeze_solvent=True).polarizability)
```

The static response is local to the supplied converged SCF, including
a nonzero reference field. Both common-orbital and spin-polarized
(spGFN) models keep the electron count of each spin fixed. The same
interface works for gas, ALPB, xTB COSMO, the static MOIST cavities and
supported pressure combinations. See [GFN](M6_GFN.md),
[GFN COSMO](M6_GFN_COSMO.md), [MOIST](M6_GFN_MOIST.md) and
[GFN SLIC](M6_GFN_SLIC.md) for model compatibility and optional data.

## Coupling and derivatives

With the dipole operator about a fixed origin $O$, the field contribution
is $-F\cdot\mu(P)$ at the final valence density. The one-electron
Hamiltonian acquires $F\cdot\langle i|r-O|j\rangle$ and the positive
cores contribute $-\sum_A Z_A^{\rm val} F\cdot(R_A-O)$. The valence
core charge is the sum of the shell reference occupations. This term
contains both spin channels once. The total free-energy difference
also includes the electronic relaxation. The analytic geometry gradient
differentiates the AO first moments, core positions and overlap
constraint. For total charge $Q$ its sum over atoms is $-QF$.
Shifting the field origin by $t$ at fixed coordinates adds $QF\cdot t$
to the energy and subtracts $Qt$ from the dipole. Calling
`mf.dipole(origin=...)` only changes the reporting origin.

The external field acts on the solute. In the default equilibrium
response, solvent potentials respond to the perturbed solute, with no
explicit bulk-medium external field. `freeze_solvent=True` instead holds
the equilibrium reaction potential at its reference value. It keeps
the same reference orbitals, occupations and pressure response and
removes only the density Hessian of the solvent terms. For ALPB these
include the charge-dependent hydrogen-bond contribution. A frozen
reaction potential does not specify a frequency or optical dielectric.
A fixed $pV$ term has no density curvature. The GOSTSHYP term retains
its density dependence on the current smooth branch.

The finite-temperature tangent space and curvature are shared with
[thermal response](M6_GFN_MOIST_FOD.md) and the GFN stability analysis.
For canonical finite-temperature density perturbation theory see
[Niklasson et al., Sections II–III](https://arxiv.org/abs/1503.07037).
Here $L$ maps the real scaled spin coordinates to two AO density changes.
Its spin blocks include Fermi divided differences and remove one number
constraint each. With $K$ the interaction density Hessian, solve

$$
 (I + L^\mathsf{T} K L)x_j = b_j,\qquad
 b_j = -L^\mathsf{T} r_j,\qquad
 \alpha_{ij}= b_i^\mathsf{T}x_j .
$$

A constant times the AO overlap drops out of each right-hand side.
The response reports the unsymmetrized derivatives in atomic units.
The field coordinate is first on `d_density`, `d_mo_density` and
`d_occupations`, followed by spin and the valence indices. The latter
quantity gives reference-frame diagonals. Use the full spin MO block
within degenerate subspaces. `d_fod` is a tuple of three derivatives
of [the same population tables](M6_GFN_MOIST_FOD.md). It is `None`
when the fixed FOD partition crosses a gap no larger than `gap_tol`.
The field derivatives of the density and dipole still exist for a
regular minimum. The solver supports `method="dense"`, `"iterative"`
and `"auto"`. The same `cutoff`, `threshold`, `tol` and `max_cycle`
guards apply as for the thermal response. A saddle, a singular response
or a failed solve raises an error.

## ORCA 7.0.0 comparisons

The [archive](../benchmarks/data/gfn_electric_orca7.json) contains
642 inputs, each run in two independent directories with identical
extracted data. The split is 606 native inputs for 43 field series,
32 native geometry displacements and four controls with the external
xTB 6.8.0 executable. Both field and property origins are explicit.
The deck lengths use angstrom, with 0.5291772083 Å per bohr as in
the existing ORCA GFN controls. The library uses bohr regardless of
the molecule input unit.

ORCA 7.0 manual Sections 3.5.2–3.5.3 (pp. 317 and 321) distinguish the
`otool_xtb` interface from the built-in native Hamiltonian. The warning
on p. 231 of Section 2.19.1 applies to the external `! GFN-xTB` and
`! GFN2-xTB` controls here. Each succeeds at zero field and rejects
`%scf EField` with exit code 55. The `! Native-GFN1-xTB`,
`! Native-GFN2-xTB` and corresponding open-shell native keywords
accept a field in these tests. Section 2.19 (p. 233) discusses implicit
solvent and the absence of direct external coupling to the medium.
Sections 5.21.1 and “Numerical polarizabilities” (pp. 1124–1125, 1129)
describe `%elprop Polar 1` and the finite-field alternative.

The benchmark differentiates total free energies and dipoles along
each of the three axes using four off-center fields per axis. With
$h$ in atomic units, the central differences use coefficients
$(1,-8,0,8,-1)/(12h)$ for the first derivative and
$(-1,16,-30,16,-1)/(12h^2)$ for the second. The complete dipole
Jacobian is compared, together with the diagonal negative energy
Hessian. Zero-field and positive-$y$ SCFs independently check energies,
dipoles and the native gradient file. The applied field origins of
formate, ammonium and CuH⁺ are also shifted back to the laboratory
origin for matched controls.

| 300 K H₂O, ALPB water | GFN1 αyy | GFN2 αyy |
| --- | ---: | ---: |
| Negative native energy curvature | 2.66677583 | 3.87422167 |
| Native dipole slope | 2.66677625 | 3.87422125 |
| Equilibrium response | 2.66677571 | 3.87422163 |
| Frozen solvent potential | 2.48460876 | 3.16118665 |
| Native `Polar 1` | 2.48460943 | 3.16118660 |

The native tensors agree with a frozen ALPB potential for these two
tests. The independent frozen-potential test replaces the quadratic
ALPB functional by its first-order expansion at the zero-field density
and repeats the field SCFs. In gas, 300 K water with either SCF mixer
agrees with `Polar 1` to 3.3×10⁻⁶ au across both GFN levels.
At 12000 K GFN2 water and 5000 K common-orbital GFN2 FeCl₂, the
maximum deviations of the printed tensors from the relaxed response
are 0.00399 and 0.30346 au. Both native field stencils favor the
relaxed response. The archive separates the eight successful
`Polar 1` tensors from 30 MOIST input rejections (exit 55) and
five `CopyBlock` errors after a converged SCF. In the latter cases
the ORCA driver returns **zero** despite the SCF RESPONSE error and
missing tensor. The reader checks both diagnostic text and exit code.

For 300 K spGFN2 CuH⁺ the lowest scaled curvature is only 0.000990.
The natural transverse response varies rapidly with field. Reducing
$h$ from 0.00030 to 0.00006 au with tighter SCF thresholds reduces
the largest native dipole-slope discrepancy from 0.0438 to 0.000086 au.
The corresponding energy-curvature error falls from 0.0172 to 0.000445 au
with the final energy printed to 12 decimals. The direct perturbed
calculation starts from the computed density plus its linear field
response for this soft branch. For 5000 K spGFN2 FeCl₂ with SLIC,
$pV$ and GOSTSHYP, tightening the native thresholds at fixed step
changes the maximum dipole-slope error from 0.00709 to 0.00179 au.
Absolute energy-curvature errors in all FeCl₂ controls are below
0.00008 au. The additional local tests use bent FeCl₂ to resolve
individual occupation and FOD projector derivatives.

### Geometry gradient under field

The native nonzero-field `EnGrad` output disagrees with native energy
displacements. For example, at $F_y=0.001$ au the oxygen $y$ derivative
in gas-phase GFN2 water is −0.00580563501 Eh/bohr from `EnGrad`,
−0.00465804437 from native energies, and −0.00465804440 from the
library gradient. The eight scans use a step of 0.0008 bohr and
fourth-order differences. The library gradients agree within
5.2×10⁻⁸ Eh/bohr. Native `EnGrad` differs by at least
2.1×10⁻⁴ Eh/bohr in each scan. The charged native gradient files
also have vanishing net gradient even with a fixed field origin.
The implementation preserves the free-energy derivative and the
net gradient $-QF$. This distinction matters for force calculations.

[The fixed-density operator check](ORCA7_DISCREPANCIES.md#native-gfn-gradients-in-a-uniform-electric-field)
extends this comparison to all 516 nonzero fields and four changes of
origin. Removing the explicit operator derivative while retaining the
field-polarized energy-weighted density reproduces `EnGrad` within
3.77×10⁻⁸ Eh/bohr across these controls.

The CuH⁺ branch predictor solves the signed local Newton equations for
an initial density and reconverges the SCF at the original tolerance
(10⁻¹⁰). At $F_z=-0.00012,-0.00030,-0.00060$ au the lowest scaled
curvatures are −0.000266, −0.00215 and −0.00528. A finite perturbation
with conserved particle numbers lowers the free energy by at least
2.98×10⁻¹⁰, 1.37×10⁻⁸ and 1.06×10⁻⁷ Eh, respectively. The comparison
tracks a stationary branch. These three points cannot establish a
minimum-energy response.

### Replay

Use the optional GFN, spin and ALPB data from [GFN](M6_GFN.md).
The extra local xTB COSMO test uses the [xTB 6.8.0 source
archive](M6_GFN_COSMO.md). The archived replay needs no ORCA executable.
A fresh reference run requires ORCA 7.0.0 and `otool_xtb` 6.8.0.

```sh
python -m pytest -q tests/test_gfn_electric*.py
python -m benchmarks.gfn_electric_orca --case GFN2/water/alpb/300
python -m benchmarks.gfn_electric_orca --device cuda
python -m benchmarks.gfn_electric_orca --folder "$TMPDIR/gfn-electric" \
  --orca "$ORCA_PATH/orca" --workers 2 --write "$TMPDIR/gfn-electric.json"
python -m benchmarks.gfn_electric_orca --folder "$TMPDIR/gfn-electric" \
  --write "$TMPDIR/replay.json"
```
