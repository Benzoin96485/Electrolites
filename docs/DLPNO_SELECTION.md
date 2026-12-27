# Reference screening for DLPNO derivatives

An analytic gradient differentiates a local correlation energy with a specific
set of discrete choices. If a displacement changes a retained rank, a central
energy difference can pick up a term of order ΔE/(2h). Use the same reference
at the center and on **both sides of every displacement**. Orbitals, PAO
orthogonalization, natural orbital projectors, integral values, amplitudes and
continuous energy corrections still respond to the geometry.

## Energy checks and Hessian columns

```python
from pyscf import gto, scf
from electrolites.dlpno.local import LocalDLPNO
from electrolites.dlpno.selection import Selection, evaluate

mol = gto.M(atom='O 0 0 0; H 0 .76 .59; H .07 -.75 .57', basis='6-31g', verbose=0)

def driver(delta):
    x = mol.atom_coords()
    x[1, 1] += delta
    moved = mol.set_geom_(x, unit='Bohr', inplace=False)
    mf = scf.RHF(moved).density_fit().run(conv_tol=1e-13, conv_tol_grad=1e-10)
    return LocalDLPNO(mf, triples='t1', E_CONVERGENCE=1e-11,
                      R_CONVERGENCE=1e-10, MAXITER=150, T_CUT_ITER=0.)

center = evaluate(driver(0.), gradient=True)
center.selection.save('center.json')
ref = Selection.load('center.json')
h = 0.0005
plus = evaluate(driver(h), ref, gradient=True)
minus = evaluate(driver(-h), ref, gradient=True)
print(center.gradient[1, 1], (plus.energy-minus.energy)/(2*h))
column = (plus.gradient-minus.gradient)/(2*h)
print(plus.changes, plus.min_overlap, plus.min_subspace_overlap)
```

`evaluate` works on a private copy of a fresh driver. Energy alone is the
default. The joint calculation calls `energy_and_gradient` and accepts
`gradient_options` for the local adjoint. The level follows the driver.
For the preparatory LMP2 energy set `solver.stop_after = 'mp2'` with
`triples=None`. All triples are iterated throughout the solve
(`T_CUT_ITER=0`), as in the analytic adjoint. The ordinary solver API is
unchanged. Energies are in Eh, gradients in Eh/bohr and the Hessian column
above in Eh/bohr².

A snapshot stores the reference geometry and Boys coefficients for orbital
identification, compatibility settings and discrete choices in versioned
JSON. It contains no solver graph or amplitudes. Use identical atom order,
basis, charge, core, localization and correlation settings. Keep the same
orientation and origin. The snapshot may contain molecular data.

## What is fixed

- AO supports of LMO and PAO coefficients, PAO integral masks, dipole,
  PAO and fitting domains, and pivoted Cholesky column choices.
- Initial and refined pairs, strong pairs, MP2 and CC PNO ranks, and
  screened occupied Fock couplings.
- Triplet membership and importance classification, plus the separate
  prescreen, final (T0) and iterative (T1) TNO ranks. Triplet candidates
  follow from the retained pair and strong-pair lists.

Rank replay keeps the specified number of leading eigenvectors in the
**current** density. The same decisions are used by the energy and
differentiable forward, including subspace checkpoint recomputation.
The keys in `changes` identify differences conditional on earlier replayed
choices. For example, fixing an MP2 rank can prevent a later TNO crossing.
To see the full sequence of current choices, make a separate evaluation
at the same coordinates with `refresh=True`.

## Tracking and refresh

The default `tracking='project'` transports the reference occupied orbitals
into the current RHF space by a polar factor, polishes Boys stationarity,
and checks minimum curvature. Outside the Newton basin it starts Jacobi
descent at the projection. The independent `tracking='match'` mode localizes
from scratch. Both modes use a maximum absolute overlap assignment and
align signs. The smallest occupied-space singular value and the smallest
matched orbital overlap must both reach `min_overlap` (default 0.98).
This is a local safeguard. It cannot certify uniqueness of a Boys minimum.

An incompatible reference, lost orbital match, unavailable rank, degenerate
rank boundary, missing decision or singular reference pivot set raises
`SelectionError`. Reduce the displacement or rebuild the **whole** stencil
from a suitable new reference. Mixing a fresh point into an otherwise
frozen stencil can reintroduce the jump.

For an optimizer, compare a trial endpoint on both branches before declaring
convergence.

```python
locked = evaluate(driver(h), ref, gradient=True)
fresh = evaluate(driver(h), ref, gradient=True, refresh=True)
print(fresh.energy-locked.energy, abs(fresh.gradient).max())
next_reference = fresh.selection
```

If choices changed, avoid carrying BFGS gradient differences across that
change. Use the refreshed gradient for the stopping test. A small gradient
alone does not establish positive curvature.

## Scope

The implementation targets closed-shell, nonrelativistic all-electron RHF
with optional frozen core, dense screening, Boys localization, iterative MP2
and pivoted PAOs. It supports `LocalDLPNO` and the batched energy of
`LocalGPUDLPNO`. The shared local adjoint uses the ordinary subspace builders.
Separate batched or resident gradient workers, fragment/multilevel rules,
the hierarchical dipole tail and open shells are outside this interface.
Use a single GPU and leave `DLPNO_{PNO_BATCH,TNO_BATCH,GRADIENT,RESIDENT_REGION,TRIPLES_RESIDENT}_DEVICES`
unset for the gradient. No global hook or default production setting is
installed by the selection API.
