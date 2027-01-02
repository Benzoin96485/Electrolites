# Optical solvent response in a simplified excitation space

Use `solvent='response'` to include a linear reaction field of the
transition density on the existing ground-state cavity. The model is an
extension of the [static orbital calculation](M6_STDA.md#solvent-polarized-orbitals).
The [ORCA 7.0.0 simplified spectra](M6_STDA.md#orca-700-solvent-controls)
agree with the static option. Keep `solvent='orbitals'` to reproduce those
controls.

```python
from pyscf import dft, gto, solvent
from electrolites import stda, stda_grad

mol = gto.M(atom='S 0 0 0; H 0 0 1.34; H .12 1.32 -.07',
            basis='def2-svp', verbose=0)
mf = solvent.PCM(dft.RKS(mol, xc='pbe0'))
mf.with_solvent.set(method='C-PCM', eps=80.151, lebedev_order=17)
mf.run(conv_tol=1.e-12, conv_tol_grad=1.e-9)
opts = dict(tda=False, ethresh=12., solvent='response', optical_eps=1.3328**2)
spectrum = stda.analyze(mf, nroots=3, **opts)
g = stda_grad.analyze(mf, state=3, **opts)
print(spectrum['energy_ev'], g['surface']['coupling'], g['gradient'])
```

The optical dielectric must lie between unity and the static dielectric.
Use an unfrozen, converged C-PCM or COSMO reference. Changing the
cavity or static dielectric requires a new ground-state calculation.
Changing only `optical_eps` leaves the SCF potential and its charges
untouched. Existing restrictions on surfaces and [analytic
gradients](M6_STDA_GRAD.md) apply.

## Coupling and derivative

Let $Q_{ia,g}$ be the potential of one retained occupied–virtual pair at
surface point $g$, and $K$ the symmetric conductor matrix. Build the
ordinary simplified space using the polarized orbitals, including the
usual secondary-pair scores and perturbative shifts. In that space add

$$
\Delta A = \Delta B = -s f_\infty Q K^{-1} Q^T.
$$

Here $s=2$ for a closed-shell singlet, zero for a closed-shell triplet,
and one for spin-conserving unrestricted pairs, with both spins sharing
the same field. The optical scaling $f_\infty$ is
$(\epsilon_\infty-1)/\epsilon_\infty$ for C-PCM or
$(\epsilon_\infty-1)/(\epsilon_\infty+1/2)$ for COSMO.
TDA uses only the A block. The surface solve is tiled over the pairs.
There is no optical contribution to selection, perturbative denominators,
property operators or state-specific relaxation.

For a normalized root let $z=X+Y$ and $u=Q^T z$. At fixed coefficients
the extra term in the eigenvalue derivative is

$$
-s f_\infty \left[2 (du)^T K^{-1}u -
(K^{-1}u)^T(dK)(K^{-1}u)\right].
$$

The orbital derivative uses the symmetrized AO density of $z$. Its
reaction potential, multiplied by $2s$, enters both occupied and virtual
coefficient derivatives before the orbital adjoint. The SCF adjoint
continues to use the **static** dielectric. The returned
`surface['transition_gradient']` is the explicit moving-surface part
only. Its sum with `ground_gradient` and `difference_gradient` from the
same dictionary gives the explicit surface gradient. The top-level
`gradient` already includes all these terms. The reported `coupling` is
$f_\infty\,\partial\omega/\partial f_\infty$, which can differ from a
finite change in the root energy as the eigenvector relaxes.

## Numerical controls

`python -m benchmarks.stda_optical` rebuilds two archived ground-state
cavities. The point-potential COSMO case uses the equivalent C-PCM
dielectric $(2\epsilon+1)/3$ for both static and optical fields.

| System and state | ORCA 7.0.0 (eV) | Polarized orbitals (eV) | With optical response (eV) | Coupling (Eh) |
|---|---:|---:|---:|---:|
| H₂S sTD-DFT 3 | 9.546984 | 9.546988 | 9.357508 | −0.00955326 |
| PH₂ sTDA 1 | 3.039194 | 3.039187 | 2.976904 | −0.00233232 |

A centered difference in the scaling factor gives the coupling within
3.05×10⁻¹² Eh. Reoptimizing the SCF at four displacements gives the
excitation and total derivatives within 9.58×10⁻⁸ Eh/bohr. Tests also
contract each retained pair directly with the underlying PCM response
and check the static and unit-dielectric limits. A closed-shell triplet
has no transition charge. It still feels the polarized reference.
