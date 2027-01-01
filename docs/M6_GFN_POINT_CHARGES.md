# External point charges in molecular GFN

A fixed environment can polarize a GFN1, GFN2, spGFN1 or spGFN2 solute.
The default site hardness follows native ORCA 7.0.0. For comparison to
ORCA's **external** xTB route select the corresponding nitrogen
hardness explicitly. The [GFN1 discrepancy](#native-gfn1-discrepancy)
matters when selecting reference data.

```python
import numpy as np
from pyscf import gto
from electrolites.gfn import GFN, PointCharges

mol = gto.M(atom="O 0 0 0; H .961 0 .015; H -.251 .927 -.06", verbose=0)
sites = PointCharges([[-3.8, .8, 1.], [4.2, -2.6, -1.4]], [.41, -.31])
mf = GFN(mol, 2, point_charges=sites, conv_tol=1.e-12).run()
p = mf.point_charge_properties()
print(mf.e_tot, p.energy, mf.gradient(), p.gradient)
print(p.potential, p.d_hardness)
t = mf.point_charge_response(charges=np.eye(2))
print(t.hessian, t.d_dipole, t.d_gradient)
```

`PointCharges(coords, charges, hardness=1000.)` copies positions in
bohr, signed charges in e and positive hardnesses in Eh. A scalar
hardness applies to every site. A neutral site has zero coordinate
gradient but can probe the potential and induced polarization.
Reassigning `mf.point_charges` requires another `run()`. For each
site the energy derivatives are `gradient` in Eh/bohr, `potential`
in Eh/e and `d_hardness` in Eh/Eh. `mf.point_charge_gradient()`
returns the same site gradient. The negative gradient is the force.

## File conventions

An [ORCA charge file](https://www.faccts.de/docs/orca/7.0/manual/contents/essentials/coordinates.html#inclusion-of-point-charges)
starts with the site count. Each subsequent row contains `Q x y z`
with coordinates in Å. For native `%pointcharges` use
`PointCharges.from_orca(path)`. One bohr corresponds to 0.5291772083 Å
in these ORCA controls. The following table gives the values verified on
the same four-column file with water.

| ORCA 7.0.0 method | Optional reader argument | Site hardness (Eh) | Energy (Eh) |
|---|---|---:|---:|
| `Native-GFN2-xTB` | default | 1000 | −5.081502002625 |
| `Native-GFN1-xTB` | default | 1000 | −5.768690631326 |
| `GFN2-xTB` | `external_gfn=2` | 0.461493 | −5.078862398450 |
| `GFN-xTB` | `external_gfn=1` | 0.476106 | −5.778082430910 |

The two external methods use the xTB 6.8.0 [default element N](https://github.com/grimme-lab/xtb/blob/v6.8.0/src/setparam.f90#L451)
and the seventh entries of [GFN1](https://github.com/grimme-lab/xtb/blob/v6.8.0/src/xtb/gfn1.f90#L138-L140)
and [GFN2](https://github.com/grimme-lab/xtb/blob/v6.8.0/src/xtb/gfn2.f90#L142-L144).
Use `PointCharges.from_xtb(path)` and `sites.write_xtb(path)` for a count
and **five** numeric columns `Q x y z hardness` with positions in bohr.
The direct executable wrapper supplies all five values in a fresh
[embedding input](https://github.com/grimme-lab/xtb/blob/v6.8.0/src/embedding.f90#L88-L175).

`electrolites.xtb.run` accepts these sites with `backend="native"` or
`backend="xtb"` for GFN1/2 in gas, ALPB and xTB COSMO. Use the existing
[solvation options](M6_GFN_COSMO.md) for each backend. The native
implementation also supports spin polarization and CPU or CUDA
selection. `grad=True` returns both `gradient` and
`point_charge_gradient`. `grad="central"` independently displaces
every QM and site coordinate. `xtb.solvation` returns both gradient
differences using the same sites in solution and in gas.

The model includes solute-site electrostatics only. Site charges carry
no basis, permanent multipoles beyond charge, dispersion, link atoms,
mutual interaction or solvent cavity. Applied fields and reported moments
refer to the solute. ALPB and xTB COSMO polarize the solute in the presence
of the sites. The external charges do not directly polarize the continuum.
The native implementation rejects MOIST, pV and GOSTSHYP combinations.

## Energy, forces and response

The [xTB shell potential and energy](https://github.com/grimme-lab/xtb/blob/v6.8.0/src/embedding.f90#L185-L280)
enter the [self-consistent functional](https://github.com/grimme-lab/xtb/blob/v6.8.0/src/scc_core.f90#L545-L547)
once. Let $s$ denote a QM shell on atom $A$, $i$ a fixed site, and
$\eta_{si}$ the harmonic mean of the two hardnesses for GFN1 or their
arithmetic mean for GFN2. With the standard exponent 2,

$$
 u_{si}=\left(|R_A-X_i|^2+\eta_{si}^{-2}\right)^{-1/2},\quad
 V_s=\sum_i Q_i u_{si},\quad
 q_s=n_s^\mathrm{ref}-\sum_{\mu\in s,\nu}P_{\mu\nu}S_{\mu\nu},\quad
 E_\mathrm{pc}=\sum_s q_s V_s .
$$

The Fock contribution is $-S_{\mu\nu}(V_{s(\mu)}+V_{s(\nu)})/2$.
`p.energy` is this interaction evaluated at the relaxed density.
Subtract two independently converged total free energies to include
the energy cost of polarization. The [site gradient](https://github.com/grimme-lab/xtb/blob/v6.8.0/src/embedding.f90#L285-L365)
is $\sum_s q_s Q_i u_{si}^3(R_A-X_i)$. The QM derivative includes
the overlap and energy-weighted density terms. The implementation
evaluates shell-site pairs in blocks, recomputing large blocks during
the nuclear derivative.

`point_charge_response` takes one direction or a batch of directions in
`coords`, `charges` or `hardness`, with the same shape as those arrays
and an optional leading batch axis. Components can be combined and
omitted components are zero. A direction $t$ changes the shell potential
by $V_t$ and the Fock matrix by replacing $V$ with $V_t$ in the expression
above. Solve the [canonical response](M6_GFN_ELECTRIC.md) for $P_t$ and
the [energy-weighted density derivative](M6_GFN_IR.md) $W_t$. With a fixed
reference density in the explicit derivative, the mixed QM block is

$$
 \nabla_R\left(q^\mathsf{T} V_t+
       \mathrm{Tr}(F P_t)-\mathrm{Tr}(S W_t)\right).
$$

The site block differentiates $q^\mathsf{T} V_t$ explicitly and adds the
change in shell charges from the spin-summed density response. Results
retain the leading direction axis. `d_gradient` and
`d_point_charge_gradient` are the QM and site gradient changes.
`d_potential` and `d_hardness` give the remaining site derivatives.
`hessian` projects onto the requested directions. Use a few directions
for large environments. The general charge Hessian on a stable branch is
negative semidefinite because the explicit energy is linear in $Q$.

`ir_response()` and `raman_response()` additionally return
`point_charge_derivative`, respectively the dipole and polarizability
changes under site displacement. Their translation tests include all
sites. The latter uses the relaxed geometry adjoint also for
`freeze_solvent=True`. Fixed sites break the free-molecule assumption
of the rigid-mode projector. Use the Cartesian derivatives directly
with a suitable constrained-mode calculation. The free-molecule
`ir_spectrum` and `raman_spectrum` calls reject fixed sites.

## Native GFN1 discrepancy

The [ORCA 7 semiempirical methods](https://www.faccts.de/docs/orca/7.0/manual/contents/modelchemistries/semiempirical.html)
have separate native and external routes. The archived water geometry
in Å is O at the origin, H at (0.961, 0, 0.015) and H at
(−0.251, 0.927, −0.06). The two sites are

```text
2
0.41 -1.95 0.43 0.53
-0.31 2.22 -1.4 -0.76
```

Native GFN1 prints −5.768690631326 Eh both with and without this file.
Displacing the first site along x gives a zero energy derivative. Its
`.pcgrad` gives −0.003145210843 Eh/bohr. Using the same 1000 Eh site
hardness in independent xTB gives −5.780083882469 Eh and
−0.003920093563 Eh/bohr, consistent with its own energy stencil.
Electrolites follows the self-consistent xTB functional for GFN1.

This disagreement also occurs with `UseXTBMixer false`, ALPB water
and spGFN1 OH. The benchmark reconstructs the shell charges from the
unembedded density in NumPy, then evaluates just the explicit radial
derivative. Across 44 fixed-geometry controls this reproduces the
native changes of QM gradients within 5.7×10⁻¹⁰ Eh/bohr and site
gradients within 1.5×10⁻¹⁰ Eh/bohr. This diagnoses the observed output
without assuming details of the ORCA source.

## Independent controls

The [archive](../benchmarks/data/gfn_point_charges.json) contains 210
native ORCA 7.0.0 jobs, 8 ORCA external-driver jobs and 271 direct xTB
6.8.0 jobs. Two complete runs gave byte-identical extractions. The
native controls include twelve inline `Q` and six `%pointcharges`
with MOIST rejections, all status 55. No failed energy enters a
derivative. `DoEQ` leaves the tested energies and gradients unchanged.

Maximum absolute differences at the two-site reference geometries on
CPU and A100 are rounded up below. The response columns use the largest
component over charge, position and, where tested, hardness directions.
For the four inconsistent native GFN1 cases use the analysis above.

| Reference | Energy (Eh) | QM gradient (Eh/bohr) | Site gradient (Eh/bohr) | Change in QM gradient (au) | Change in site gradient (au) |
|---|---:|---:|---:|---:|---:|
| Eight native GFN2 and spGFN2 systems | 7.55e−8 | 2.28e−8 | 2.13e−9 | 6.73e−9 | 3.69e−9 |
| Direct xTB, 19 systems and 18 stable responses | 2.52e−9 | 9.80e−9 | 1.55e−9 | 2.90e−8 | 2.75e−9 |

The external ORCA driver used `--acc 0.2`. Its zero-, one- and two-site
energies agree within 6.5×10⁻¹¹ Eh, QM gradients within 3.51×10⁻⁷ and
site gradients within 1.08×10⁻⁸ Eh/bohr. Direct xTB used `--acc 0.001`.
The independent fourth-order stencils use 0.002 bohr for QM and site
displacements, 0.001 e for charges and 0.001 Eh for hardness. Tests
also move several sites and parameters simultaneously, reverse the
order of QM and site derivatives, and split two charges among 100,000
sites on CUDA.

At 300 K direct GFN2 OH retains two 1.5 occupations. Matching this
branch requires `resolve_degeneracy=False`. It has scaled curvature
−0.588. The usual degeneracy resolution lowers the free energy by
0.000283 Eh but leaves a rotational zero mode. Both permit first
derivatives and reject the singular or unstable response. At 600 K
the first curvature is 0.206 and response agrees with direct xTB
differences.

With the [optional GFN dependencies](M6_GFN.md), set
`ELECTROLITES_TBLITE_DATA` and `ELECTROLITES_GFN0_DATA` to the existing
parameter archives for spin, ALPB and COSMO. Set `ELECTROLITES_XTB` to
the xTB executable for the direct driver tests. Fresh calculations need
an empty output folder. Omit both executable options to re-extract it.

```bash
python -m benchmarks.gfn_point_charges --folder "$D/raw" --workers 2 \
    --orca "$ORCA_PATH/orca" --xtb "$ELECTROLITES_XTB"
python -m benchmarks.gfn_point_charges --folder "$D/raw"
python -m benchmarks.gfn_point_charges --device cpu
python -m pytest -q tests/test_gfn_point_charges.py tests/test_gfn_point_charges_gpu.py
```
