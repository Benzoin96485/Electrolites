# Integral derivatives of stationary FIC functionals

Use `r.properties('fixed')` or `r.properties('casci')` on a converged
[`fic_mrci`](M5_FIC_MRCI.md) or [`fic_ddci3`](M5_FIC_DDCI3.md)
result. Both default to derivatives of `r.e_tot` for real spin-free
operators, including the frozen core. Pass [davidson=True](M5_FIC_MRCI_DAVIDSON.md)
to include the separate MRCI correction and its weight derivative.

| Reference | Fixed quantities | Response included |
|---|---|---|
| `'fixed'` (default) | Orbitals and CAS vector | Stationary FIC amplitudes |
| `'casci'` | Orbital subspaces | Also the isolated CAS root and its contracted basis |
| `'rhf'`, `'casscf'` | Orbital selection rule | Also RHF or CASSCF response and analytic nuclear gradients |
| `'sa-casscf'` | Ensemble weights | Also [shared orbital response and nuclear gradients](M5_FIC_MRCI_STATE_AVERAGE.md) for one target |

Supply the matching `mc` only for the
[orbital and nuclear derivatives](M5_FIC_MRCI_ORBITALS.md).

```python
from pyscf import gto, mcscf, scf
from electrolites.fic_mrci import fic_mrci

mol = gto.M(atom='Be 0 0 0; H 0 .1 1.3; H .05 0 -1.4',
            basis='sto-3g', verbose=0)
mf = scf.RHF(mol).density_fit(auxbasis='weigend').run(conv_tol=1.e-13)
mc = mcscf.CASCI(mf, 2, 2).run()
assert mf.converged and mc.converged
r = fic_mrci(mc, 'mrci', nfrozen=1, conv_tol=1.e-10,
             density_fit=mc.with_df)
p = r.properties('casci')
print(r.e_tot, p.dipole(), p.casci_gap, p.metric_margin)
print(p.make_rdm1(ao_repr=True))
print(p.eri_density().shape)
db, dv = p.fitting_derivatives()
```

- `make_rdm1()` returns $D$ and `eri_density()` returns $\Gamma$ with
  $dE=D:dh+\Gamma:dg/2$ in real chemists' integral notation. The
  eightfold symmetrization of $\Gamma$ defines only its action on
  symmetric ERI variations. MO order is `r.mo_coeff`.
- `one_body(h)` and `two_body(g)` contract a single operator or a batch.
  All four operations accept `ao_repr=True`. `dipole(origin)` gives the
  total dipole in e bohr with nuclear charges included, origin in bohr.
- For [a common fit](M5_FIC_MRCI_RI.md), `fitting_derivatives()` gives
  the raw derivatives for $B_{Pij}=(P|ij)$ and $V_{PQ}=(P|Q)$,
  including the energy prefactors for all ordered AO indices. It
  differentiates $B^\mathsf T V^+ B$ including motion of the retained
  Coulomb metric projector at fixed rank. `df_info` reports the rank,
  auxiliary gap and factorization checks.

## Stationarity and moving contraction

The derivation starts from the [stationary energy definition and
references](M5_FIC_MRCI.md#definition). Let $c$ be the normalized
CAS vector embedded in the correlated space, $U(c)$ the orthonormal
external basis, $y=Ux$, $\Psi=c+y$, $n=x^T x$ and $d=1+\lambda n$.
With $E_0=c^T H c$, the electronic energy is

$$
E=E_0+E_c,\qquad
E_c=\frac{\Psi^T H\Psi-(1+n)E_0}{d}.
$$

The projected amplitude residual $U^T\rho$ vanishes, where
$\rho=H\Psi-(E_0+\lambda E_c)y$. Thus $dx$ drops out of the energy
derivative. For fixed $c$, the response to any operator change is

$$
\delta E=\frac{\Psi^T(\delta H)\Psi-(1-\lambda)n c^T(\delta H)c}{d}.
$$

At $\lambda=1$ this equals the normalized expectation. The same
formula retains the reference subtraction for CEPA(0), ACPF and AQCC.
The unrelaxed `r.make_rdm1()` already gives the one-body derivative via
contracted strings, without the cost of determinant vectors.

For a tangent change of $c$, the remaining derivative is

$$
G^T\delta c=\frac{2}{d}
 \left[(\delta c)^T H y+\rho^T(\delta U)x\right].
$$

The second term includes changes of both the raw strings and the
retained overlap projector. The [block adjoint](M5_FIC_NEVPT_RELAX.md)
couples retained and discarded eigenvectors through their eigenvalue
differences. Rotations within either group cancel. DDCI3 omits IJAB
from the outset. For the same-spin CASCI reduced inverse $R$ of
$H_\mathrm{act}-E_\mathrm{act}$ on the tangent space,
$z=-RG$ adds the transition contribution $z^T(\delta H)c$.
`ci_multiplier` holds $z$ in the original active determinant ordering.
In the fixed calculation `ci_multiplier` and `casci_gap` are `None`.

## Scope

The [implementation](../electrolites/fic_mrci_response.py) reconstructs
two determinant vectors for small systems. It uses the selected energy
backend for excitation maps and pair contractions, with host-side
preparation of the maps and CAS inverse. The result arrays are NumPy.
The default `max_memory=2000` MB is a working-array estimate. The
calculation requires fewer than 64 correlated orbitals, at most 2000
CAS determinants, a converged solver and amplitude residual at most
1.e−6. Use tighter convergence for accurate properties.

CASCI response requires `casci_gap` above `gap_tol` (default 1.e−7 Eh)
and `metric_margin` above `metric_tol` (default 1.e−10), measured from
the external rank cutoff. Derivatives follow one smooth stationary
solution. The checks do not detect every possible root crossing or
loss of stability in the FIC equations. All comparisons below concern
the stated energy functional and make no assumption about an ORCA
property convention.

## Independent field checks

Run `python -m benchmarks.fic_mrci_response` with and without `--fit`.
Options `--case`, `--method`, `--thresh` and `--gpu` select the
system, solver, overlap cutoff and device for the central calculation.
The [benchmark](../benchmarks/fic_mrci_response.py) uses the
[five STO-3G references and dense generalized formulation](M5_FIC_MRCI_RI.md#independent-determinant-comparison)
with MRCI, DDCI3, CEPA(0), ACPF and AQCC. For each perturbed
Hamiltonian it retains the same determinant basis in fixed mode or
solves the CASCI and rebuilds the contracted SVD in CASCI mode.
It checks the class ranks and re-solves the projected functional.
Every field uses two central differences and Richardson extrapolation.
The larger steps are 2.e−4 for $h$, 1.e−4 for $g$ and 5.e−5 for
each of $B$ and $V$. The fitted runs use the Weigend auxiliary basis.

Maximum absolute slope errors on CPU, 25 per populated cell,
`conv_tol=1.e-10` and `thresh=1.e-6`, are

| Integrals | Reference | $h$ | $g$ | $B$ | $V$ |
|---|---|---:|---:|---:|---:|
| Exact | Fixed | 3.91e−10 | 1.54e−10 | — | — |
| Exact | CASCI | 1.95e−10 | 3.80e−10 | — | — |
| Fitted | Fixed | 2.34e−10 | 2.73e−10 | 6.38e−10 | 4.40e−10 |
| Fitted | CASCI | 3.07e−10 | 5.89e−10 | 1.62e−9 | 4.49e−10 |

The [tests](../tests/test_fic_mrci_response.py) also check the contraction
$\sum_r \Gamma_{pqrr}=(N-1)D_{pq}$, the electronic energy identity
$D:h+\Gamma:g/2=E_\mathrm{el}$, and the independent fit scalings
$\frac{\partial E}{\partial B}:B=\Gamma:g$ and
$\frac{\partial E}{\partial V}:V=-\Gamma:g/2$.

The water ground-state CASCI(4,4) MRCI test freezes two core orbitals
and raises the external cutoff to 1.e−4, leaving 25 directions.
Suppressing retained–discarded projector motion changes the seeded
one-body slope by 1.80e−7. The full derivative agrees with the
recomputed field slope to 6.68e−10. Additional tests cover a
70-of-71 auxiliary fit, a full-CAS limit and translation of the dipole
origin in a charged system.

A100 checks compared both fixed and CASCI derivatives with the
host determinant fields for exact BeH₂ CEPA(0), fitted NH₂ DDCI3 and
fitted excited H₂O MRCI. All 20 absolute slope errors were below 1.e−8.
