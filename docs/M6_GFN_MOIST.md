# Native GFN1/2 with linear MOIST solvation

The [native GFN](M6_GFN.md) solver accepts self-consistent
[MOIST](M3_MOIST.md) polarization in its valence AO basis, including
the spin-polarized variants. The solvent can share a surface with
[GOSTSHYP](M6_GFN_GOSTSHYP.md) and [pV](M6_GFN_PV.md).
See [GFN SLIC](M6_GFN_SLIC.md) for nonlinear interface charges and
their implicit response.

```python
from pyscf import gto
from electrolites.gfn import GFN
from electrolites import xtb

mol = gto.M(atom='O 0 .1 .03; H .91 -.02 .14; H -.21 .93 -.09',
            basis='sto-3g', verbose=0)
mf = GFN(mol, 2, model='moist-iefpcm', solvent='water').run()
print(mf.e_tot, mf.components['moist'], mf.gradient())
print(mf.with_solvent.core, mf.with_solvent.charges(mf.make_rdm1()).sum())

s = xtb.solvation(mol, 2, backend='native', model='moist-cpcm',
                  solvent='acetonitrile', grad=True)
print(s.energy, s.gradient, s.solution.moist_energy)

r = xtb.run(mol, 1, backend='native', model='moist-lpb', solvent='water',
            moist_options={'ionic_strength': .15, 'temperature': 298.15,
                           'cavity': 'CFC-DROP'},
            temperature=300., pv=1., gostshyp=2., grad=True)
print(r.energy, r.moist_energy, r.gostshyp_energy, r.pv_energy, r.volume)
```

The MOIST energy is the polarization contribution at the solution
density. `xtb.solvation` subtracts an independently relaxed gas
calculation at the same geometry, including any shared pressure terms.
Both energies are in hartree. Gradients are in hartree/bohr. These
interfaces exclude standard-state, thermal nuclear and cavity-dispersion
corrections. Use `device='cuda'` for the GFN electronic calculations.

## Model selection

| `model` | ORCA 7 keyword with explicit MOIST cavity | Additional `moist_options` |
| --- | --- | --- |
| `moist-cpcm` | `CPCM(water) SVDW-DROP` | |
| `moist-cosmo` | `COSMO(water) SVDW-DROP` | |
| `moist-iefpcm` | `IEFPCM(water) SVDW-DROP` | |
| `moist-ssvpe` | `SSVPE(water) SVDW-DROP` | |
| `moist-dpcm` | `DPCM(water) SVDW-DROP` | |
| `moist-dpcm-original` | `DPCM-ORIGINAL(water) SVDW-DROP` | |
| `moist-lpb` | `LPB(water) SVDW-DROP` | `kappa` or `ionic_strength` |
| `moist-nle` | `NONLOCAL(water) SVDW-DROP` | `correlation_length` and either `eps_inf` or `refractive_index` |

The ORCA 7.0.0 keyword `CPCM(water)` alone selected the legacy CPCM path
in the native GFN controls. Setting the cavity explicitly selects MOIST.
The separate [xTB COSMO](M6_GFN_COSMO.md) and ALPB implementations use
their own electrostatic conventions.

* `solvent` accepts a static dielectric constant of at least one, or a
  case-insensitive name from the [ORCA controls](../benchmarks/data/gfn_moist_orca7.json).
  The supported names are water, toluene, acetonitrile, ethanol,
  methanol, dichloromethane, THF, hexane and benzene. Water uses 78.355.
* `moist_options` takes a dictionary. `point_potential=True` (default)
  requests point ESP integrals. `False` selects Gaussian ESP. Options for
  `cavity='DROP'` (default SvdW-DROP), `'CFC-DROP'` or `'ISWIG'` match
  the [pressure interface](M6_GFN_PV.md#scope-and-settings), including
  `radii_table=RadiiSet('gauss')`, 170 Lebedev points and DROP pruning
  level 2. With pressure enabled, put each shared setting in either
  `moist_options` or `pressure_options` once.
* [LPB](M3_MOIST_LPB.md) accepts an inverse length in bohr⁻¹.
  ORCA's `Kappa` in Å⁻¹ must be multiplied by 0.529177210903.
  Alternatively use mol/L and a solvent `temperature` in kelvin
  (default 298.15). The outer GFN `temperature` controls electronic
  occupations. At zero salt the discretized LPB and IEF-PCM equations
  can still differ.
* [NLE](M3_MOIST_NLE.md) uses a positive length in bohr. Divide an
  ORCA `Lambda` in Å by 0.529177210903. Native GFN defaults to
  `nle_source='mixed'` to reproduce the [three-field equations](M3_NLE_SOURCE.md)
  in MOIST ba52c8c. Select `'potential'` explicitly to use the
  potential-only alternative.
* The current interface requires molecular GFN1/2, dense linear
  solvent operators and fixed radii. It excludes RI-ESP, dynamic
  contours, GFN0, external programs, and combinations with ALPB or
  xTB COSMO. First nuclear derivatives require a regular branch of
  the surface and a converged electronic solution.

## Electrostatic coupling

The AO basis is built from the GFN valence contractions at the actual
input coordinates. Each effective core charge is the sum of the atomic
reference occupations of its valence shells. For water this gives
$(6,1,1)$. Element identities remain $(8,1,1)$ for the radii and the
cavity. The potential is the sum of the effective-core potential and
the electronic potential evaluated with the full valence AO density.
An initial density distributes the atomic reference populations equally
over the magnetic components of each shell, with a correction for
molecular charge.

With potential $v$, outward normal derivative $v_n$ and apparent charge
$q=Mv+Nv_n$, the polarization energy and field derivatives are

$$
 E=\tfrac12 v^\mathsf{T}q,\quad
 E_v=\tfrac12(q+M^\mathsf{T}v),\quad E_{v_n}=\tfrac12 N^\mathsf{T}v.
$$

For a potential-only model the symmetric part of $M$ suffices. The
normal channel contributes for both DPCM formulations and mixed NLE.
The [MOIST equations and references](M3_MOIST.md) specify the
boundary matrices. The [ORCA 7 solvation manual](https://www.faccts.de/docs/orca/7.0/manual/contents/essentials/solvationmodels.html)
describes the cavity and component choices. The implementation reuses
the existing surface operators and the adjoint nuclear derivative.
The complete electronic gradient of the polarization functional enters
both spin Fock matrices. The native printed one-electron field in the
linear-model records agrees with $\tfrac12 D:V_{\rm pol}$.

Libcint ESP integrals, dense boundary-operator construction and explicit
nuclear derivatives run on CPU. Electronic contractions, operator
application, SCF and first and second density derivatives use PyTorch
on the selected device. Memory must accommodate the dense surface
operators, packed integral blocks and differentiation graph. The
electronic Lagrangian supplies the energy-weighted metric term once.

## Material derivatives

Use `moist_lpb.parameter_derivatives(mf)` or
`moist_nle.parameter_derivatives(mf)` with the converged `GFN` object.
They rebuild an independent valence AO solvent and apply the
[LPB](M3_MOIST_LPB.md) or [NLE](M3_MOIST_NLE.md) adjoint to the
stationary density. The LPB `temperature` derivative holds the electronic
temperature fixed. A solvent-independent vacuum energy at the same
pressure has zero derivative with respect to these material parameters.

## Spin branch controls

A native spGFN2 OH calculation at 300 K can converge to the nearly
half-occupied beta pair. In these controls CPCM, COSMO, DPCM, original
DPCM and LPB did so. Forcing `UseXTBMixer true` or `false` left
the CPCM result unchanged. The output reports the regular ORCA SCF
in both cases. IEF-PCM, SS(V)PE and NLE exhausted 299 cycles. The
three failed records retain only input, temperature and termination
information. All eight models converged at 600 K.

For the 300 K same-branch comparison the benchmark uses
`resolve_degeneracy=False`. The near-half-occupied stationary points
have negative lowest curvature. The default GFN search tries a
lower-energy transfer for a frontier gap up to
$\max(10^{-7}\,E_h,0.01\,k_B T)$ in a spin-polarized MOIST model.
It follows unstable directions using the [finite-temperature stability
matrix](M6_GFN_STABILITY.md) and the [surface SCF correction](M6_GFN_GOSTSHYP.md#occupations-and-the-oh-controls).
An explicit starting density retains the usual SCF restart behavior.

For the archived OH geometry, the default search finds local minima
at 300 K with beta occupations near 0.975 and 0.025 (0.957 and 0.043
for NLE). They lower the energy by 371–557 microhartree. These are
local predictions. Their energies are excluded from native accuracy
statistics. Occupations and stability should be checked separately
for each molecule.

## Reproduction and checks

Two fresh ORCA 7.0.0 runs with MOIST 1.2.1-alpha (ba52c8c) gave
byte-identical archives. Of 178 calculations per run, 175 yielded
reference energies and gradients. The 143 central records include
53,671 solvent points. They cover water, formate, ammonium, OH,
nine solvents, point and Gaussian ESP, three cavities and 16 joint
pressure calculations. Eight fourth-order energy stencils for
the water H-x displacement (step 0.001 bohr) agree with the native
gradients to better than 5e−10 hartree/bohr.

| Quantity | Largest absolute CPU and A100 deviation |
| --- | ---: |
| Total energy, hartree | 2.90e-9 |
| Full Cartesian derivative, hartree/bohr | 6.07e-9 |
| Polarization energy, hartree | 2.50e-10 |
| Explicit MOIST gradient, hartree/bohr | 2.16e-9 |
| Solute potential at a surface point, atomic units | 3.21e-8 |
| Apparent charge at a surface point, e | 3.42e-9 |
| Variational charge at a surface point, e | 2.84e-9 |

The tests also differentiate trial densities and independently displace
nuclei with pressure and solvent active together. Use the
[native GFN dependencies](M6_GFN.md), including spin constants via
`ELECTROLITES_TBLITE_DATA` or `python -m electrolites.gfn_data --download`.

```bash
python -m pytest -q tests/test_gfn_moist*.py
python -m benchmarks.gfn_moist_orca
python -m benchmarks.gfn_moist_orca --device cuda
python -m benchmarks.gfn_moist_orca --case 2/nle/mix --case control/cpcm/auto
python -m benchmarks.gfn_moist_orca --folder "$TMPDIR/gfn-moist" \
  --orca "$ORCA_PATH/orca" --workers 2 --write "$TMPDIR/gfn-moist.json"
```

Use a fresh folder when supplying `--orca`. Omit `--orca` to reparse a
saved run. Reproduction checks the native SCF settings, model and
cavity labels, exact input, surface point identities and termination.
