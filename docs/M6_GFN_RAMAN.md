# Analytic static Raman tensors of native GFN

`GFN.raman_response()` differentiates the static Cartesian solute
polarizability with respect to every nuclear coordinate on a stable
GFN1, GFN2, spGFN1 or spGFN2 branch. The field and QField already in
the reference, spin electron counts and electronic temperature are held
fixed. The analytic tensor requires no displaced fields or nuclei.

```python
from pyscf import gto
from electrolites.gfn import GFN

mol = gto.M(atom="O 0 0 0; H .961 0 .015; H -.251 .927 -.06", verbose=0)
mf = GFN(mol, 2, temperature=300., conv_tol=1.e-12).run()
r = mf.raman_response()
print(r.derivative.shape, r.translation_error)
ir = mf.ir_spectrum()
out = mf.raman_spectrum(ir["hessian"], laser_nm=532., temperature=298.15)
print(out["modes"]["activity"], out["modes"]["depolarization"])
```

The illustrative geometry can be replaced with a stationary structure.
`raman_spectrum` projects the Cartesian derivative on the same free
molecular modes as [IR](M6_GFN_IR.md), with optional isotope masses in
amu. Supply a Cartesian Hessian in Eh/bohr² to reuse force constants.
Otherwise the routine differentiates analytic gradients numerically,
using the same `step`, `order` and `strict_surface` options as IR. The
electronic response is analytic in either case. The [mode projector](M3_VIBRATIONS.md)
returns activities in Å⁴/amu and the plane-polarized depolarization
ratio. A positive `laser_nm` requests relative Stokes weights at the
vibrational `temperature` in K. Changing this argument leaves electronic
occupations fixed. Imaginary modes have signed frequencies and zero
Stokes weight. The calculation assumes the static, nonresonant limit.

## Two uniform field derivatives

The [linear solver](M6_GFN_ELECTRIC.md) supplies three first derivatives
of the equilibrium valence density. As in the [canonical cubic response](M6_GFN_HYPER.md),
the occupation function has a separate chemical potential in each spin
channel. Let $K$ and $T$ be the second and third density derivatives of
the interaction energy in the field response. For a uniform direction
$v$, write $V$ for its one-electron operator about the basis center,
$X$ for the first density derivative and $U=V+K[X]$. Subtract the
first chemical-potential change from the diagonal of $U$ to form
$\widetilde U$. In an orthonormal spin MO basis the quadratic source is

$$
 B_{pr}=2\sum_q f[\epsilon_p,\epsilon_q,\epsilon_r]
               \widetilde U_{pq}\widetilde U_{qr}.
$$

The divided differences follow [Rubensson, Eqs. (4.4)–(4.5)](https://arxiv.org/pdf/2306.15814#page=10).
The trace of $B$ is removed with normalized weights $f_p(1-f_p)$ as
in the [fixed-number formulation](https://arxiv.org/pdf/1503.07037#page=7).
The remaining trace-free correction solves

$$
 Y=B+Df[K[Y]+T[X,X]-\mu'' I].
$$

Here $Y$ is the complete second field density. The implementation
contracts orbital triples in slices of `block_size` orbitals. Three
axes and three pair sums determine the six independent field pairs.

For the AO overlap derivative use the spin sum of

$$
 W''=Y\,\mathrm{diag}(\epsilon)+2 XU
             +\mathrm{diag}(f)(K[Y]+T[X,X]).
$$

Differentiating the field Lagrangian with fixed reference coefficients
gives the directional Raman tensor

$$
 -\partial_R\left(\mathrm{Tr}[(h+E_P)Y]
                  +\mathrm{Tr}[(2V+K[X])X]-\mathrm{Tr}[S W'']\right).
$$

The first two terms include spin traces. Density-independent nuclear
and pV contributions vanish in the second field variation. The valence
graph differentiates electronic, multipole, dispersion, ALPB and
xTB-COSMO terms. MOIST and GOSTSHYP use the second field derivative of
their fixed-density nuclear gradients, including surface motion, SLIC
charges and their adjoints or pressure moments as applicable. The
valence operations run on the requested CPU or CUDA device. Surface
pullbacks and output arrays reside on the host.

## Clamping the solvent potential in the field response

By default the solvent equilibrates with the perturbed density.
`freeze_solvent=True` holds the reaction potential fixed for the two
probe fields. Each new geometry or background field still has its own
equilibrium reaction potential. Both cases retain GOSTSHYP response.
Clamping the potential does not introduce an optical dielectric.

For a clamped calculation $K$ and $T$ in the field equations exclude
the solvent. Write $K_s$ for the equilibrium solvent density kernel.
The dependence of its potential on the reference density adds
$\mathrm{Tr}(K_s[Y]P_R)$ to the Lagrangian derivative. To eliminate $P_R$, apply the equilibrium linear solver to the
auxiliary AO operator $K_s[Y]$. If this gives density and
energy-weighted derivatives $Z$ and $W_Z$, use $Y+Z$ and $W''+W_Z$
in the gradient formula, with the full equilibrium $E_P$ but the
clamped $K$. For a MOIST solvent this leaves $Dg[Y+Z]$ from its
fixed-density gradient $g$ and removes $D^2g[X,X]$.

The result gives `derivative` in bohr² with shape `(N,3,3,3)`.
`d2_density` and `d2_weighted` contain the actual second field
responses, before any geometry adjoint. They have shapes
`(3,3,2,nao,nao)` and `(3,3,nao,nao)`, respectively. The energy-weighted
density is spin summed and uses the field origin at the fixed basis
center. The nine solve residuals cover the three first and six second
fields. Clamping a solvent adds six equilibrium adjoint residuals.
`lowest_curvature` is the minimum over the solves.

`hyperpolarizability` contracts $Y$ with the dipole. Differentiating
the polarizability with respect to a background field that can
re-equilibrate the solvent requires $Y+Z$. The resulting
`polarizability_field_derivative` has the background field index first.
When a QField is active a translation changes that background field.
`translation_error` checks the sum over atoms against the product of
the QField potential Hessian and this mixed derivative. Without a
QField the atomic sum should vanish.

## ORCA 7.0.0 checks

[ORCA 7 Raman spectroscopy](https://www.faccts.de/docs/orca/7.0/manual/contents/spectroscopyproperties/vibrations.html)
describes analytical and numerical frequency workflows. The controls
here use native GFN keywords with explicit central differences and the
origin and masses of the [IR archive](M6_GFN_IR.md). A successful
`NumFreq` calculation with `%elprop Polar 1` produces the full Cartesian
polarizability derivative and a Raman spectrum. The parser verifies
the native Hessian against the separate IR job, checks all displacement
numbers, and compares printed mode tensors with the `.hess` file.
Reprojecting each native derivative on that common Hessian agrees to
1.59e-6 Å⁴/amu in activity and 4.82e-7 in depolarization ratio. The
comparison allows a sign reversal of each mode. The negative mode of
FeCl₂ remains in the frequency archive and is excluded from the native
positive-frequency comparison.

All 14 direct `NumFreq Raman` attempts fail in this installation. Eight
terminate in PROPINT during two-electron integral derivatives with
exit status 11 and six are rejected by MOIST with status 55. Of the 14
`NumFreq` + `Polar 1` jobs seven yield spectra. The six MOIST cases again
return status 55. Gas-phase spGFN2 OH reports a CopyBlock failure in
SCF RESPONSE despite status zero. The archive checks the messages and
exit statuses and keeps those cases separate from numerical results.

Maximum absolute discrepancies in the four successful 300 K water
calculations with the special xTB SCF mixer follow. The two ALPB
rows use `freeze_solvent=True` for the direct comparison.

| Reference | Cartesian derivative (bohr²) | Activity (Å⁴/amu) | Depolarization |
|---|---:|---:|---:|
| GFN1 gas | 8.47e-7 | 6.40e-6 | 2.56e-7 |
| GFN2 gas | 5.96e-7 | 3.53e-6 | 4.48e-7 |
| GFN1 ALPB | 8.41e-7 | 6.23e-6 | 3.55e-7 |
| GFN2 ALPB | 5.44e-7 | 3.64e-6 | 4.76e-7 |

Using equilibrium solvent response for the ALPB cases changes the
maximum derivative discrepancies to 0.622 and 2.61 bohr², respectively.
The independent native finite fields below instead support the equilibrium
response. The distinction also appears in the
[static polarizabilities](M6_GFN_ELECTRIC.md).

### Independent displaced CP-SCF jobs

The other three successful spectra disagree with equilibrium response.
The next table gives maximum absolute Cartesian derivative discrepancies
in bohr². All three columns use the same electronic model, the same
0.001 bohr displacements and the same analytic GFN derivative. The
second column of results uses a fresh `Polar 1` single point at each
displacement. The last tightens density, orbital and DIIS thresholds
in those single points.

| Reference | NumFreq + Polar 1 | Separate Polar 1 | Tighter separate Polar 1 |
|---|---:|---:|---:|
| GFN2 H₂O 300 K, regular ORCA mixer | 1.97e-3 | 7.12e-5 | 2.68e-5 |
| GFN2 H₂O 12000 K | 0.0889 | 0.0889 | 0.0889 |
| GFN2 FeCl₂ 5000 K | 36.73 | 36.73 | 36.73 |

For the two hot cases the native displacement derivatives from the
frequency driver and the independent CP-SCF jobs agree to 7.96e-6 bohr².
The discrepancy with re-equilibrated fields persists under tighter SCF
thresholds. These results do not establish which internal CP-SCF terms
differ. All seven sets of 18 single points and the three tighter repeats
are retained alongside the original frequency outputs.

### Field and energy derivatives

An independent native control moves the nuclei by $\pm s u$, where $u$
is a normalized Cartesian vector with zero mean displacement. For each
of the three field axes and each geometry it recomputes the energy and
dipole at $-2h,-h,h,2h$. Applying the coefficients $(1,-8,8,-1)/(12h)$
to dipoles gives a complete polarizability matrix without imposing
symmetry. The diagonal can also be obtained from free energies as
$[A(-h)+A(h)-A(-2h)-A(2h)]/(3h^2)$. Subtract the two geometry
results and divide by $2s$ in both cases.

The first 336 single points use $s=0.0005$ bohr and $h=0.001$ au for
water, ammonium and formate, $0.0005$ for OH and $0.0001$ for FeCl₂.
The maximum equilibrium derivative errors are 3.54e-4 bohr² from
dipoles and 3.27e-3 bohr² from free energies. A second group of 144
points repeats GFN2 water with both mixers, hot water, ALPB water,
formate and FeCl₂ with $s=0.002$ bohr, doubled field steps and tighter
density and orbital convergence. It reduces the largest dipole-based
discrepancy among those six to 2.19e-5 bohr². The remaining eight
systems have errors below 6.0e-6 bohr² in the original group.
The archive keeps all 480 field jobs, including the noisier results.
Two independent executions of the 688 native inputs produced
byte-identical archives.

### Reproduction

```sh
python -m benchmarks.gfn_raman_orca --folder "$TMPDIR/gfn-raman" --orca "$ORCA_PATH/orca" --workers 2 --write "$TMPDIR/gfn-raman.json"
python -m benchmarks.gfn_raman_orca --folder "$TMPDIR/gfn-raman"
python -m benchmarks.gfn_raman_orca --device cuda --case alpb2
pytest -q tests/test_gfn_raman*.py
```

The first command requires an empty directory. The second validates
native outputs already on disk. Without `--folder` the benchmark reads
the saved archive. The full test set uses the optional
[GFN parameter tables](M6_GFN_PARAMETERS.md) and
[xTB-COSMO data](M6_GFN_COSMO.md). Tests independently differentiate
polarizabilities in nuclear coordinates, gradients and densities twice
in the field, and IR tensors once in the field. Two water controls
rebuild the Hessian from gradients before comparing the spectrum
against native Raman activities. The GFN2 ALPB comparison explicitly
matches the native 0.001 bohr stencil with its six observed cutoff
changes, as detailed for [IR](M6_GFN_IR.md).
