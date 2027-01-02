# RI-J gradients with direct exchange for molecular SCF and MP2

The SCF reference can fit only J, fit both J and K or evaluate both
directly. This note covers the first choice on GPU4PySCF 1.8.1. The
[MP2 correlation fit](M2_DFUMP2_GRAD.md) remains independent.

```python
from pyscf import gto, scf
import electrolites
electrolites.patch("fastdfj")
electrolites.enable("dfmp2_grad")
from gpu4pyscf.mp import dfump2

mol = gto.M(atom="N .05 .1 0; H 0 .75 .61; H .11 -.82 .63", spin=1,
            basis="6-31g")
cpu = scf.UHF(mol).density_fit("def2-universal-jfit", only_dfj=True)
mf = cpu.run(conv_tol=1.e-12, conv_tol_grad=1.e-9).to_gpu()
scf_gradient = mf.nuc_grad_method().kernel()
mp = dfump2.DFUMP2(mf, frozen=1, auxbasis="def2-svp-ri")
mp.ps, mp.pt = 1.2, 1/3
mp.kernel()
gradient = mp.Gradients().kernel()
dm = mp.make_rdm1_relaxed(ao_repr=True)
```

Apply `fastdfj` before doing an RI-J SCF calculation on the GPU.
The example transfers converged orbitals to isolate the derivative
calculation. Use `DFMP2` on a restricted closed shell and
[`DFROMP2`](M2_ROMP2_GRAD.md) on a high-spin ROHF determinant.
For the latter, the derivative uses both semicanonical occupied
spin spaces. Only doubles receive the spin-component weights.
For GPU4PySCF's DFMP2 and DFUMP2 objects the two weights affect
the Electrolites derivative. Their native energy components remain
unscaled. Combine `mp.ps * mp.e_corr_os + mp.pt * mp.e_corr_ss` for
the corresponding correlation energy.

## Gradient and response

The [mixed derivative driver](../electrolites/_rij_gradient.py) combines
the moving auxiliary basis and Coulomb metric derivative for J with
four-center exchange derivatives. For an unrestricted density the
Coulomb contraction uses the sum of the spin densities. Exchange
retains both spin channels. The fitted gradient is evaluated on a
private copy to protect the SCF's fit and cached integrals.

The same combination enters two terms in the MP2 gradient. The first
is the SCF gradient itself. The second is the explicit derivative of
the SCF potential contracted with the relaxed correction density P.
For a quadratic interaction energy E with density D, this cross term
is the derivative of $E(D+P)-E(D)-E(P)$ at fixed AO coefficients.
The response equations also use direct exchange in every iteration.
The [ROHF conversion](../electrolites/dfromp2.py) carries the RI-J
setting to the semicanonical spin reference. An imported ROHF
reference can have `direct_scf=True`. The full-density ROHF build
uses a temporary copy with the incremental setting disabled.

The direct SCF gradient entry point handles bare molecular RHF, UHF,
RKS and UKS. Wrapped and generalized references keep their previous
dispatch. The [MOIST RI](../electrolites/_moist_ri.py) implementation
uses the shared driver explicitly. The MP2 gradient rejects an
incompatible full-fit gradient driver for a J-only reference.
Standalone gradients on ROHF, the generic DF Hessian and additional
solvent models are outside this change.

## Fixed-density diagnosis

GPU4PySCF 1.8.1's DF gradient evaluates a fitted K derivative even
when the energy uses direct K. The prior Electrolites SCF adapter
warned once and returned this gradient. Its MP2 cross term also
selected the fitted K derivative. To isolate the effect, hold D
and P at their central geometries and form
$\Delta K=K_\mathrm{fit}-K_\mathrm{direct}$. The predicted changes are

$$
\Delta g_\mathrm{SCF} =
-\tfrac12\,\partial_R\sum_s D_s:\Delta K[D_s],
\qquad
\Delta g_\mathrm{cross} =
-\partial_R\sum_s P_s:\Delta K[D_s].
$$

The [independent check](../benchmarks/mp2_rij_gradient.py) uses
PySCF native relaxed densities for this diagnosis. It rebuilds both
AO quartets under displacement and differentiates their contractions.
The table gives signed changes along a fixed oblique direction in
hartree/bohr. The first two columns are the predictions. The last
two sum all terms and compare to displaced energies with reoptimized
orbitals. The previous implementation was tested at `8e24f49d`.

| Reference | SCF prediction | Cross prediction | Previous error | Corrected error |
|---|---:|---:|---:|---:|
| RHF water | +7.77521e−5 | +1.05845e−6 | +7.88104e−5 | −1.21e−10 |
| UHF NH₂ | −1.50641e−6 | −8.57752e−7 | −2.36756e−6 | −3.16e−9 |

For UHF the two predictions sum to −2.36416e−6. The residual 3.4e−9
is comparable to the corrected finite-difference error. Halving the
step in the fixed-density diagnostic changes both predictions by
less than 1e−12. Each previous total gradient also summed to zero
under translations to within 7e−15. Translation alone would therefore
miss the exchange inconsistency.

## Reoptimized controls

The independent energy calculation uses distorted 6-31G water and NH₂,
def2-universal-jfit for the parent, def2-svp-ri for the correlation
energy, one frozen orbital and opposite-spin and same-spin weights
1.2 and 1/3. It solves the SCF again at each displacement, forms AO
quartets with a separate metric solve and contracts the canonical
spin blocks. Fourth-order differences use a step of 0.0008 bohr for
coordinates and 0.0008 atomic units for a dipole perturbation.
The dipole derivative checks the projected spin-summed relaxed density.
On an A100 the maximum absolute errors were

| Parent | Correlation energy (Eh) | Dipole projection (a.u.) | Total gradient projection (Eh/bohr) |
|---|---:|---:|---:|
| RHF | 9.8e−15 | 4.93e−10 | 1.21e−10 |
| UHF | 7.9e−15 | 5.36e−10 | 3.17e−9 |
| ROHF | 1.1e−14 | 2.96e−11 | 1.49e−10 |
| B3LYP RKS | 1.8e−14 | 3.92e−9 | 1.94e−9 |
| B3LYP UKS | 1.6e−14 | 1.62e−9 | 2.02e−9 |

The last two controls add a scaled MP2 term to B3LYP. As in the
existing double-hybrid gradient, they hold XC quadrature points and
weights fixed. Their Cartesian force sums have residuals of 8.31e−6
and 4.91e−6 Eh/bohr on this unpruned (65, 302) grid. The standalone
SCF check separately includes moving-grid response for pure, global
hybrid and range-separated functionals.

```bash
python -m benchmarks.mp2_rij_gradient --kind RHF --exchange-error
python -m benchmarks.mp2_rij_gradient --kind ROHF
python -m pytest tests/test_mp2_rij_gradient*.py tests/test_moist_ri*.py
```
