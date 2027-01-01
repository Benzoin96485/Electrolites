# Zeeman response of a nonorthogonal Kramers manifold

After [spinor NOCI](M6_SPINOR_NOCI.md) at zero field, one field convention
can be used for a selected doublet, transitions between distinct pairs
and the thermal magnetic response.

```python
import numpy as np
from pyscf import gto
from electrolites import spinor_noci, x2c_spinor

mol = gto.M(atom="H 0 0 0; H .7 .1 0; H 0 .9 .1", basis="sto-3g", spin=1, verbose=0)
ref = x2c_spinor.solve(mol)
ci = spinor_noci.solve(ref, rotations=[[0., np.pi/2, 0.], [-np.pi/2, 0., 0.]])
opts = dict(gauge="london", balance="rmb")
Z = ci.zeeman(**opts)
g = ci.doublet(pair=0, **opts).g
thermal = ci.magnetic_response(20., field=(0., 0., .01), **opts)
```

The three Hermitian matrices `Z` are in Bohr magnetons. The temperature
is in kelvin and the field in tesla. `gauge="common"` uses a fixed
origin in bohr (center of nuclear charge by default). London orbitals
use the individual AO centers, so a common origin is rejected. Choose
`balance="rkb"` for restricted kinetic balance or `"rmb"` for restricted
magnetic balance. The default common/RKB case uses the original one-body
operator. The other three choices require zero background electric field.

## What moves

The field derivatives of the overlap, one-electron Dirac Hamiltonian and
two-electron Coulomb integrals follow the [single determinant pair
derivation and phase convention](M6_SPINOR_LONDON.md). The generator
coefficients in these AOs, positive-energy projector coordinates and the
retained CI subspace are fixed at zero field. In particular, reoptimizing
an SCF state in a field would differentiate a different model.

Let \(C^\dagger S C=1\) and \(C^\dagger H C=E\) in the retained space.
Use the symmetric inverse square root of \(C^\dagger S(B) C\) on both
sides. In units with \(\mu_B=1/2\) this gives

\[
 Z_{ij}=2(C^\dagger H' C)_{ij}-(E_i+E_j)(C^\dagger S' C)_{ij}.
\]

Within a degenerate pair this reduces to the usual derivative of
\(2(H-E_i S)\). Between pairs the two energies enter equally. Centering
at the lowest retained energy cancels the nuclear repulsion and reduces
roundoff. Symmetric orthogonalization fixes a connection. Off-diagonal
elements between nondegenerate levels depend on that choice. Thermal
observables include mixing by the resulting *linear* Hamiltonian within
the retained space. There are no explicit second field derivatives,
relaxation of discarded states or changes to the hyperfine operator.

## Singular overlaps

In an occupied singular-vector basis every complementary product of
overlaps is multilinear. For a weak last singular value \(s_n\), the
metric derivative of \(H-E_0 S\) is the derivative at \(s_n=0\) plus
\(s_n\) times the derivative of the problem with row and column \(n\)
removed. A derivative with respect to an entry of that row or column
has zero coefficient of \(s_n\). Apply the recursion until the rest is
safe to invert. Only the compulsory Kramers zero is imposed exactly.
This preserves contributions at two or three zero overlaps and avoids
inverse powers of small singular values. Explicit interaction derivatives
use factored second cofactors. A block of derivative integrals is reused
across as many transition densities as the workspace permits.

## Controls

[The reference](../benchmarks/noci_london.py) uses complex spherical
spinor integrals and expands **every signed permutation** of the occupied
columns. It differentiates each factor independently and checks every
entry of all three matrices. A second comparison displaces the integrals
along their linear tangent, recomputes the determinant polynomials, and
applies the inverse square root afresh at both step sizes. It checks the
metric connection and contraction. It cannot independently validate the
AO tangent. See the [coordinate-space checks](M6_SPINOR_LONDON.md) for
that layer.

```sh
python -m pytest tests/test_noci_london*.py
python -m benchmarks.noci_london --exact
python -m benchmarks.noci_london --label b --gpu
python -m benchmarks.noci_london --label li --gauge common --balance rmb
```

For H₃, H₃ with an additional p shell, LiH₂ and BH₂ at `c=12`,
all 16 combinations of molecule, gauge and balance retain six roots.
On CPU the largest error of the signed Zeeman matrix against the
termwise derivative is 4.98e−12 Bohr magnetons. Within the ground
doublet it is below 6.8e−15 and between distinct pairs below 1.4e−12.
The extrapolated finite-step error at the default step reaches
1.0e−8. The explicit derivative is the more accurate control.
The 20-state positive-space H₃ limit has multiple exact overlap zeros.
The maximum errors there are 3.8e−15 and 4.6e−11 respectively.
