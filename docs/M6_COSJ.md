# M6 COSX26 and COS-BUPO/J (A01)

This note says what the two chain-of-spheres keywords added in ORCA 7 are, what
is implemented here and what is not. It extends [COSX](M6_COSX.md).

| ORCA 7 | what it is | here |
|---|---|---|
| `COSX26` | another implementation of the same COSX exchange | nothing to add. `electrolites.cosx` is that approximation |
| `COS-BUPO/J` | seminumerical J, with a multipole far field | the seminumerical J, as `electrolites.cosj`. No multipole far field |

```python
from electrolites.cosj import cosj, Coulomb
from electrolites.cosx import cosx

mf = cosj(mol.RKS(xc='pbe').to_gpu(), level=3).run()       # RHF, UHF, RKS, UKS; CPU or GPU
mf = cosj(cosx(mol.RHF()), form='variational').run()       # J and K both seminumerical
g = mf.nuc_grad_method().kernel()                          # needs form='variational'

j = Coulomb(mol, 3, gpu=True).get_j(dm)                    # one J at a given density
```

| argument | default | meaning |
|---|---|---|
| `level` | 3 | J grid, 0 to 7 as in `cosx`. There is one grid for the whole SCF |
| `form` | `'one-sided'` | `'one-sided'` is the published operator, `'variational'` the derivative of the energy |
| `fit_ovlp` | `True` | overlap fit of the density. `False` is the equation in the ORCA manual |

Density fitting stays the better default for J. See Cost.

## COSX26

The ORCA 7.0 manual (Sec. 2.10.4) states that COSX26 uses the same
approximation, grids, overlap fit and auxiliary basis as the standard code. It
reorganizes integral generation, screening and contraction inside the SHARK
integral package. It is off by default, and ORCA uses the standard code for
gradients, Hessians and geometric perturbations even if it is requested. The
manual gives no equations or article for it, and none was found.

With `RIJCOSX` the output differs in the label ("2026" against "legacy
implementation"). The printed grids are the same. In 18 RHF runs (H2O, H2CO,
glycine, two basis sets, DEFGRID1 to 3) COSX26 lies above COSX by 0.18 to 1.33
µEh. This depends little on the grid. The source of this
difference is not documented. It is smaller than the
error of COSX itself at DEFGRID2 (up to 10 µEh in these runs).

## COS-J: equations

With $A_{\mu\nu}(g)=(\mu|\,|r-g|^{-1}|\nu)$ and the density $\rho$ on the grid, the
manual (Sec. 2.16.3) gives

$$J_{\mu\nu}=\sum_g w_g\,\rho(g)\,A_{\mu\nu}(g),\qquad
\rho(g)=\sum_{\mu\nu}D_{\mu\nu}\phi_\mu(g)\phi_\nu(g).$$

One electron is integrated on the grid and the other analytically. The energy is
$E_J=\frac12\mathrm{tr}(DJ)=\frac12\sum_g w_g\rho(g)V(g)$ with $V(g)=\mathrm{tr}(DA(g))$.

**Adjoint.** J is not the derivative of $E_J$ on a finite grid. For symmetric D

$$\frac{\partial E_J}{\partial D}=\frac12\left(J+J^\dagger\right),\qquad
J^\dagger_{\mu\nu}=\sum_g w_g V(g)\phi_\mu(g)\phi_\nu(g).$$

An SCF with J alone is therefore not stationary. `form='variational'` uses the
mean. Both forms have the same energy function.

**Overlap fit.** A charge error $\delta N=\sum_g w_g\rho(g)-N$ is multiplied by the
potential of all electrons, which grows with the molecule. The fit of COSX
(Izsák and Neese, Helmich-Paris and co-workers) removes $\delta N$ when it is applied to the density:

$$\tilde\rho(g)=\phi^T(g)\,R\,D\,\phi(g),\quad R=(S^n)^{-1}S,\quad
\sum_g w_g\tilde\rho(g)=\mathrm{tr}(DS)=N .$$

The adjoint becomes $\mathrm{sym}(YR)$ with $Y=\sum_g w_gV(g)\phi\phi^T$. This use of the
fit for J is a combination made here. The ORCA manual does not mention it.

**Gradient.** At fixed D, `Coulomb.grad` differentiates $\phi$, the integrals, the
moving grid points, the partition weights and R. With $Z=(S^n)^{-1}YD$ the fit gives
$\mathrm{tr}(Z^TdS)-\mathrm{tr}((ZR^T)^TdS^n)$, times 1/2.

## Accuracy

`python -m benchmarks.cosj errors --gpu`, error of $E_J$ in µEh at the RHF density.
"Printed" has no fit.

| molecule, basis | RI-J | level 1, printed / fit | level 2, printed / fit | level 3, printed / fit | level 5, printed / fit |
|---|---|---|---|---|---|
| H2O def2-SVP | -110 | -63 / 70 | -23 / 2.9 | 0.8 / 1.2 | -0.5 / -0.2 |
| H2O def2-TZVP | -160 | 160 / 46 | 1.1 / -0.3 | -0.1 / -0.5 | -0.6 / 0.1 |
| H2CO def2-SVP | -120 | 79 / 630 | 15 / -41 | -8.4 / 1.1 | 0.4 / 0.1 |
| H2CO def2-TZVP | -75 | -260 / -140 | -21 / -11 | -3.9 / 2.2 | 0.5 / -0.3 |
| glycine def2-SVP | -360 | 1200 / 930 | 96 / 89 | -90 / -20 | -0.4 / -0.6 |
| glycine def2-TZVP | -270 | -1000 / 490 | 310 / 27 | -120 / -7.9 | 0.3 / 0.2 |

For these molecules the fit does not always help. It matters for larger ones.
`python -m benchmarks.cosj chain`, all-trans alkanes in def2-SVP, errors in mEh.
The ORCA columns are PBE total energies against its own exact J.

| | ORCA RI-J | ORCA COS-BUPO/J | printed, level 1, 2, 3, 4 | fit, level 1, 2, 3, 4 |
|---|---|---|---|---|
| C5H12 | -0.28 | 0.48 | -4.5, -2.5, 0.5, -0.1 | -0.28, -0.09, 0.05, -0.01 |
| C10H22 | -0.53 | 0.99 | -4.9, -10.1, 1.7, -0.4 | -0.54, -0.23, 0.16, -0.03 |
| C20H42 | -1.03 | 2.03 | -2.5, -30.8, 5.0, -1.1 | -1.03, -0.52, 0.39, -0.06 |

- Without the fit the error grows faster than the chain. With it the error is
  about linear, and from level 2 on it is not larger than that of RI-J.
- The fit corrects only errors inside the basis. For hexane in STO-3G at level 1 it did not
  help (-5.9 mEh without, 5.3 mEh with it).

**SCF.** `python -m benchmarks.cosj scf --gpu`, RHF, errors in µEh, one-sided / variational:

| | printed, level 1 | printed, level 2 | fit, level 1 | fit, level 2 | fit, level 3 |
|---|---|---|---|---|---|
| H2O def2-TZVP | 159.9 / 159.4 | 1.1 / 1.1 | 45.9 / 45.8 | -0.3 / -0.3 | -0.5 / -0.5 |
| H2CO def2-TZVP | -258 / -276 | -21.2 / -21.3 | -135 / -136 | -10.8 / -10.9 | 2.2 / 2.2 |
| glycine def2-SVP | 1218 / 949 | 95.9 / 91.4 | 927 / 918 | 89.3 / 89.2 | -19.9 / -19.9 |

The variational energy is never above the one-sided one, as it must be. All runs converged.

## Comparison with ORCA 7.0.0

ORCA's J grids cannot be rebuilt (see [COSX](M6_COSX.md)), so only the size of
the errors can be compared. `python -m benchmarks.cosj orca`, no ORCA needed.
For PBE the error is against ORCA's exact J. For HF it is the change from
`RIJCOSX` to `COS-BUPO/J` plus the RI-J error.

| µEh | PBE, DEFGRID2 | PBE, DEFGRID3 | HF, DEFGRID2 | HF, DEFGRID3 |
|---|---|---|---|---|
| H2O def2-SVP / TZVP | 46 / 53 | 46 / 53 | 230 / 171 | 49 / 67 |
| H2CO def2-SVP / TZVP | 11 / 26 | 11 / 26 | 118 / 30 | 6 / 23 |
| glycine def2-SVP / TZVP | 131 / 169 | 131 / 169 | 316 / 257 | 162 / 131 |

What the output shows:

- The simple keyword is `COS-BUPO/J`. The manual does not list it.
- The SCF converges on one J grid and the J energy is then recomputed on a
  larger one. This step is -2.0, -1.2 and -3.0 mEh for H2O, H2CO and glycine (PBE/def2-SVP),
  and -20.6 mEh for C20H42. The energy is thus not that of a stationary point.
- For PBE the J grids do not depend on DEFGRID.
- It prints "UseSFitting on" for the J grids, but `NoSFitting` leaves all 18 PBE energies
  unchanged to all printed digits. So there is no sign that the fit acts on J.
- Its error grows linearly along the alkanes. The printed equation on our grids
  does not do this at levels 1 to 4. Whether ORCA's grids or an
  undocumented correction cause this is not established.

## Validation

`tests/test_cosj.py`, unless noted.

| check | result |
|---|---|
| J, adjoint and energy against a dense construction from the definition | 1e-11 |
| $\mathrm{tr}(P\,J[Q])=\mathrm{tr}(Q\,J[P])$, variational form | 1e-8 for random matrices |
| derivative of $E_J$ along $J-J^\dagger$ | variational form 1e-9, the one-sided form fails by more than 1e-4 |
| gradient of $E_J$ at fixed D, level 0, steps 2e-3 and 1e-3 bohr | error below 2e-6 Eh/bohr at the smaller step, decreasing with the step |
| SCF gradient by finite differences, 6-31G, level 1, RHF, UKS PBE with XC grid response, RHF with COSX, with and without the fit | at most 2.8e-7, 6.8e-8, 1.6e-8 Eh/bohr at steps 2e-3, 1e-3, 5e-4 bohr (one-off; the test uses 1e-3) |
| UHF = RHF | 1e-9 Eh |
| GPU against CPU, def2-TZVP, both forms and fits | J 1e-10, $E_J$ 1e-9 Eh, gradient 1e-9 Eh/bohr |
| GPU against CPU SCF, UKS PBE0, exact K and COSX | 2e-7 Eh, 2e-6 Eh/bohr |

## Cost

Icosane, C20H42, one A100. Seconds for one J build (`python -m benchmarks.cosj time`), second call:

| basis | functions | exact J | RI-J | level 1, one-sided / variational | level 2 | level 3 |
|---|---|---|---|---|---|---|
| def2-SVP | 490 | 0.13 | 0.009 | 0.14 / 0.26 | 0.31 / 0.57 | 0.62 / 1.1 |
| def2-TZVP | 872 | 1.07 | 0.019 | 0.50 / 0.82 | 1.1 / 1.8 | 2.2 / 3.4 |

Whole PBE/def2-TZVP runs of the same molecule (one-off, second run), 10 cycles each:

| J | SCF | gradient | energy error |
|---|---|---|---|
| exact | 11.0 | 5.3 | |
| RI-J | 2.3 | 0.8 | -951 µEh |
| COS-J level 2, one-sided | 13.9 | not available | 270 µEh |
| COS-J level 2, variational | 20.4 | 11.8 | 194 µEh |

COS-J is 30 to 120 times slower than RI-J per build at levels 2 and 3, and not faster
than exact J at level 2. Its use here is a J without an auxiliary basis whose
error falls with the grid, for example to check a fitting basis. The CPU code is an unscreened
reference: glycine in def2-TZVP takes 11 s at level 2 with 8 threads, against 0.9 s for exact J.

## Limits

- No multipole far field, so the cost is quadratic in the size of the molecule. The manual
  says that grid batches become the objects of the bottom bubbles, and the bubble
  article defines the hierarchy for shell pairs and auxiliary shells. Its authors report
  a crossover with their RI-J at 30 to 40 glycine units for chains.
  The gain over our RI-J would need a fast near field first.
- Not available: ROHF, GHF, periodic systems, attenuated Coulomb, Hessians. Response
  properties, solvent models, ECPs and heavy elements were not tested.
- The one-sided form has no gradient. ORCA has one. The manual gives no
  equation for it, and its accuracy was not studied.
- A published definition of the J grids, of the final J step and of any fit in
  COS-BUPO/J was not found.

## Sources

The ORCA 7.0.0 manual was read for Secs. 2.10.4, 2.11, 2.16.3 and the change log. ORCA was used as
a program only. The integrals are those of PySCF (libcint) and GPU4PySCF 1.8.1 (Apache 2.0).

- F. Neese, P. Colinet, B. de Souza, B. Helmich-Paris, F. Wennmohs, U. Becker, J. Phys. Chem. A 129, 2618 (2025), [10.1021/acs.jpca.4c07415](https://doi.org/10.1021/acs.jpca.4c07415): the bubblepole method. It has no seminumerical J.
- B. Helmich-Paris, B. de Souza, F. Neese, R. Izsák, J. Chem. Phys. 155, 104109 (2021), [10.1063/5.0058766](https://doi.org/10.1063/5.0058766): grids and one-sided overlap fit.
- R. Izsák, F. Neese, J. Chem. Phys. 135, 144105 (2011), [10.1063/1.3646921](https://doi.org/10.1063/1.3646921): overlap fit. Not read in full.
- F. Neese, F. Wennmohs, A. Hansen, U. Becker, Chem. Phys. 356, 98 (2009), [10.1016/j.chemphys.2008.10.036](https://doi.org/10.1016/j.chemphys.2008.10.036): chain-of-spheres exchange.
