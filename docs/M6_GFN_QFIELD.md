# Quadratic electric potentials in native GFN

Use `GFN(..., qfield=...)` alone or with `field`. The six coefficients
are in atomic units, ordered **XX, YY, ZZ, XY, XZ, YZ**. A fixed
`field_origin` in bohr applies to both fields. This adds to
[the uniform-field interface](M6_GFN_ELECTRIC.md) for GFN1, GFN2,
spGFN1 and spGFN2, including supported solvent and pressure combinations.
For the equivalent tensor conventions in all-electron HF and KS see
[molecular multipoles](M3_MULTIPOLE_RESPONSE.md).

```python
from pyscf import gto
from electrolites.gfn import GFN

mol = gto.M(atom="O 0 0 0; H .961 0 .015; H -.251 .927 -.06", verbose=0)
mf = GFN(mol, 2, field=(.00043, -.00027, .00018),
         qfield=(.00012, -.00036, .00007, .00017, -.00011, .00031),
         field_origin=(.4, -1.1, 2.5)).run()
print(mf.components["qfield"], mf.gradient())
print(mf.moments())
r = mf.electric_response(quadrupole=True)
print(r.polarizability.shape, r.d_density.shape)
print(r.dipole_quadrupole, r.quadrupole_dipole)
print(r.quadrupole_quadrupole, r.reciprocity_error)
```

`mf.moments(origin=...)` returns the origin, dipole, raw quadrupole and
traceless quadrupole. `xtb.run(backend="native", qfield=...)` reports
`qfield`, `qfield_energy` and `quadrupole` for an explicit QField,
including six zero coefficients. The energy contribution uses the
relaxed density. GFN0 and the executable and tblite backends reject
this option.

## Field convention

For a position $r$ relative to the fixed origin, write
$R=(x^2,y^2,z^2,xy,xz,yz)$. The one-electron potential and core energy
are

$$
 v(r)= F\cdot r+q\cdot R,\qquad
 E_{\rm core}=-\sum_A Z_A^{\rm val}v(r_A).
$$

Each Cartesian product enters once. In $v=F\cdot r+r^t B r/2$,
$B$ has **twice** the input diagonal components and the unscaled
off-diagonal components. This is important when converting from
a physical field-gradient matrix. Both field terms use the GFN
valence basis and shell reference charges. The geometry gradient
differentiates the second AO moments, the explicit core contribution
and the overlap constraint at fixed origin. Its sum over atoms is
$-QF-B\mu$ with total charge $Q$ and dipole $\mu$.

Shifting the field origin by $t$ while replacing $F$ by $F+Bt$
preserves the force and density. The total energy then gains
$Q(F\cdot t+t^tBt/2)$. A separate reporting origin on `moments` or
`electric_response` leaves the reference Hamiltonian unchanged.
A constant multiple of the overlap has zero projection into the
canonical response space. The linear terms from shifting the second
moments must remain.

## Multipole response

`mf.electric_response()` keeps its 3×3 dipole interface, including at
a nonzero QField. With `quadrupole=True` it returns the 9×9 Cartesian
Jacobian in the order X, Y, Z, XX, YY, ZZ, XY, XZ, YZ. The first
index is the observed moment and the second the perturbation. Both
are about `origin` if supplied, otherwise `field_origin`. The
`dipole_dipole`, `dipole_quadrupole`, `quadrupole_dipole` and
`quadrupole_quadrupole` blocks retain both mixed directions without
averaging. `reciprocity_error` measures the maximum discrepancy with
the transpose. The same fixed-spin canonical solver supplies the nine
spin-density derivatives, FOD derivatives where defined, residuals
and stability checks. `freeze_solvent=True` holds the equilibrium
solvent potential fixed.

The trace projection $P$ subtracts a third of the sum of the first
three entries from each diagonal entry. In the conventions of the
[ORCA electric properties chapter](https://www.faccts.de/docs/orca/7.0/manual/contents/spectroscopyproperties/electric.html),
the reported traceless moments, dipole–quadrupole and quadrupole–
quadrupole tensors use $1.5P M$, $1.5\,DQ\,P$ and
$0.75\,P\,QQ\,P$, respectively.

## Independent checks

The [field input manual, §§2.19.2–3](https://www.faccts.de/docs/orca/7.0/manual/contents/essentials/finEfield.html)
and §5.21.1 of the electric properties manual give the field and
property keywords. The archive tests these keywords in ORCA 7.0.0
using its **native** GFN methods. Two independent runs each produced
the same 844 records (SHA-256
`b6dce211f9818d68b86e4a59692b08f19589217a99fb1ef472e132ee66fc096c`).
The generator checks echoed inputs, Hamiltonian, convergence,
field components and origins, agreement of total, electronic and
valence-core moments, and the separate response and gradient jobs.
No ORCA binary or wavefunction is needed for a replay.

Each of 21 series has a central calculation and four independently
converged points per field component. Fourth-order differences yield
the nine negative first energy derivatives, nine negative diagonal
second energy derivatives and all 81 derivatives of the printed
moments. The property file supplies the precision for differencing.
The centers include a mixed field in gas and in SLIC + pV + GOSTSHYP,
and zero field for GFN1/2, regular and special SCF mixers, ALPB,
IEF-PCM, CPCM, LPB and SLIC. Charged, spin-polarized, thermal and
transition-metal cases are included. Eight mixed-field `EnGrad` jobs
automatically switch to numerical gradients with QField present.
Their central differences use 0.0005 bohr with all atoms displaced.
The largest gradient error on CPU and CUDA was below 1.0×10⁻⁷ Eh/bohr.
The largest energy error at a center or mixed field was 7.3×10⁻⁸ Eh,
and all individual moment errors were below 1.0×10⁻⁶ a.u.

Selected maximum absolute errors in a.u. The first two columns compare
the full response to derivatives of ORCA moments and its diagonal to
energy differences. The last two compare to separate native
`PolarDipQuad` and `PolarQuadQuad` jobs.

| GFN2 series | Moment Jacobian | Energy curvature | DQ | QQ |
|---|---:|---:|---:|---:|
| H₂O 300 K | 4.74e-4 | 6.70e-7 | 6.98e-7 | 1.51e-5 |
| H₂O 300 K tight | 3.55e-6 | 7.50e-7 | 1.41e-7 | 3.50e-7 |
| H₂O ALPB 300 K | 1.84e-6 | 1.98e-6 | 3.20 | 14.4 |
| H₂O 12000 K tight | 1.67e-6 | 1.73e-6 | 0.0176 | 175 |
| FeCl₂ 5000 K | 7.59e-2 | 1.20e-3 | 38.6 | 1.15e5 |
| FeCl₂ 5000 K tight | 4.84e-4 | 1.13e-3 | 38.6 | 1.15e5 |

The field step is 0.00025 a.u., with 0.00004 and 0.00002 for FeCl₂
and 0.00006 for the tighter OH jobs. The tight decks set `TolE 1e-13`,
`TolMaxP 1e-10`, `TolRMSP 1e-11` and `Z_Tol 1e-10`. The default table
uses equilibrium response. For ALPB, holding the solvent potential
fixed brings both DQ and QQ and their traceless versions within
1.0×10⁻⁴ a.u. of the native direct tensors. For the two hot GFN2
examples both ordinary and tight native QQ have negative diagonal
entries despite positive independent energy curvatures. The tight
QQ jobs print final CP residuals of 3.27×10⁻¹² and 1.04×10⁻¹¹,
respectively. These discrepancies persist at the tighter settings.
The tests keep these values as diagnostics and independently check
the thermal response against the finite fields.

The archive contains 24 successful direct tensor jobs and 16 negative
controls. Requesting all three `Polar`, `PolarDipQuad` and
`PolarQuadQuad` together failed in SCF RESPONSE on 300 K water
(status 11 for GFN1, 6 for GFN2). Ten MOIST jobs rejected analytical
electric response (55). Four spGFN2 gas OH jobs reported `CopyBlock`
and SCF RESPONSE failure with status **0**. The reader checks for the
diagnostic and absence of normal termination in each case.

```bash
python -m benchmarks.gfn_qfield_orca --folder "$TMPDIR/gfn-qfield" \
  --orca "$ORCA_PATH/orca" --workers 2 --write "$TMPDIR/gfn-qfield.json"
python -m benchmarks.gfn_qfield_orca --folder "$TMPDIR/gfn-qfield"
python -m benchmarks.gfn_qfield_orca --device cuda
pytest -q tests/test_gfn_qfield*.py
```

The live generator requires a fresh directory and the same native
ORCA version. The spin and ALPB replays use the parameter data
described in [the native GFN setup](M6_GFN.md).
