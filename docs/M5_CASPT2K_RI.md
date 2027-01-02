# RI-CASPT2-K integral response and analytic gradients

The [CASPT2-K response](M5_CASPT2K_ORBITALS.md) accepts one Coulomb
density fit for the reference and the post-CAS calculation. It
differentiates the raw three-centre integrals, the Coulomb metric
and the selected metric projector. RHF, single-state and
[state-averaged CASSCF](M5_CASPT2K_STATE_AVERAGE.md) orbital
response use the same fitted integrals as the CI solve.

## Usage

```python
from pyscf import gto, mcscf, scf
from electrolites.caspt2k import CASPT2K

mol = gto.M(atom='Be 0 0 0; H 0 .1 1.3; H .05 0 -1.4',
            basis='sto-3g', verbose=0)
mf = scf.RHF(mol).density_fit(auxbasis='weigend')
mf.run(conv_tol=1.e-13, conv_tol_grad=5.e-12, max_cycle=100, diis_space=12)
mc = mcscf.CASCI(mf, 2, 2)
mc.canonicalization = False
mc.kernel()
assert mf.converged and mc.converged
pt = CASPT2K(mc, nfrozen=1)
pt.backend = 'cpu'                 # or 'gpu'
pt.h_class = 'store'
pt.conv_tol = 1.e-11
pt.kernel()
assert pt.converged

p = pt.integral_derivatives('rhf')
dB, dV = p.fitting_derivatives()
parts = p.fitting_gradient_components()
total = p.nuclear_gradient(components=True)
print(dB.shape, dV.shape, p.df_info)
print(total['total'])              # gradient in hartree/bohr
```

The reference fit is detected automatically. Use `'casscf'` for one
stationary CASSCF state and `'sa-casscf'` for one target root on
stationary fixed-weight shared orbitals. The default `'casci'` follows only the
selected CI vector at fixed orbital subspaces. This gives `dB` and
`dV` for static integral perturbations. Nuclear motion also needs
the orbital response. The [one-body and effective four-index
derivatives](M5_CASPT2K_ORBITALS.md#usage) keep the same conventions.

`p.fitting_derivatives()` returns NumPy arrays with shapes
`(naux, nao, nao)` and `(naux, naux)`. Use the full, unpacked AO
integrals in the original auxiliary order. Both arrays already
include the energy prefactors. For an atom displacement the sum
of `parts['primary']`, `parts['auxiliary']` and `parts['metric']`
is `total['two_body']`. The other terms in `total` are the
one-electron, overlap and nuclear repulsion derivatives.

## Differential

The [K energy](https://doi.org/10.1063/5.0010019) is evaluated
with a fitted ERI matrix $g=B^T f(V)B$. Here $B_{P,ij}=(P|ij)$,
$V_{PQ}=(P|Q)$ and $f(V)$ is the inverse on the retained positive
eigenmodes and zero elsewhere. Flatten each AO pair in the [relaxed
derivative](M5_CASPT2K_ORBITALS.md#two-electron-derivative) to
form the symmetric matrix $R$ with $\delta E_2^{\rm integrals}
=\tfrac12 R:\delta g$. The subscript denotes the two-electron part
of the total derivative, including the reference.

Write $V=U\,{\rm diag}(w)\,U^T$. The chain rule gives

```math
G_B=f(V)BR,\qquad
G_V=\tfrac12 U\big[L\odot(U^TBRB^TU)\big]U^T,
\qquad
\delta E_2^{\rm integrals}=G_B:\delta B + G_V:\delta V.
```

The divided differences $L_{ij}$ are $-1/(w_i w_j)$ within the
retained block and zero within the discarded block. For retained
$i$ and discarded $j$, they are $1/[w_i(w_i-w_j)]$ in both
off-diagonal blocks. The mixed terms describe rotation of the
retained subspace. At full rank the expression reduces to
$G_V=-G_B B^T V^{-1}/2$.

The [implementation](../electrolites/caspt2k_orbitals.py) applies
the [shared RI adjoint](../electrolites/_dcdcas_df.py) in MO
coordinates, back-transforms $G_B$ and contracts atom blocks of
the derivative integrals. Moving either primary AO gives the
same contribution, as do the two metric slots. This yields
factors of two on those terms. Moving the auxiliary function in
the three-centre integral contributes once. The sign reverses
when converting an electronic gradient of an AO to its centre
derivative.

## Independent validation

The [benchmark](../benchmarks/caspt2k_ri.py) uses independently
rebuilt raw AO integrals and a dense linear solve for $V^{-1}B$.
Each displaced reference sees the explicit four-index product.
The external functions, both Koopmans fits and the coupled
equations are rebuilt in the [determinant basis](M5_CASPT2K_ORBITALS.md#independent-checks).
The central energy agrees within 5.0e−14 Eh. The minimum absolute
overlap of corresponding roots was 0.999898.

All cases use STO-3G and the Weigend auxiliary basis. BeH₂
CASSCF correlates both inactive orbitals and uses $s=0.15$ and
$\eta=0.12$ Eh. The other cases freeze one orbital and use zero
shifts. The random symmetric three-centre and metric perturbations
use seed 317 and normalized directions. Separate displacements
of the primary centres in $B$, auxiliary centres in $B$ and
auxiliary centres in $V$ use the same normalized direction with
seed 518. During these tests only the specified integrals change.
The full gradient checks move the physical molecule and its
auxiliary basis together. The five cases give 62 directions and
248 displaced solves with `--cartesian`.

Initial steps are 0.00005 for the normalized integral probes,
0.0002 bohr for isolated centre derivatives and 0.002 bohr for
physical geometry changes. The table shows absolute errors after
extrapolation from central slopes at $h$ and $h/2$. The last two
columns are maxima over the three isolated centre derivatives and
the nine physical Cartesian components, respectively, in Eh/bohr.

| Reference and fit axes | $G_B$ | $G_V$ | Isolated terms | Cartesian gradient |
|---|---:|---:|---:|---:|
| CH₂ triplet (4,4), CASCI, input | 1.08e−10 | 3.75e−11 | — | — |
| BeH₂ (2,2), RHF, natural | 3.44e−11 | 2.98e−10 | 8.52e−11 | 1.46e−11 |
| BeH₂ (2,2), CASSCF, natural | 6.46e−10 | 6.95e−11 | 1.04e−10 | 1.93e−11 |
| H₂O second singlet (4,3), RHF, canonical | 1.82e−10 | 7.10e−11 | 2.99e−10 | 8.10e−11 |
| NH₂ doublet (3,3), CASSCF, canonical | 4.21e−10 | 6.46e−10 | 2.98e−10 | 5.44e−11 |

The auxiliary and metric contributions nearly cancel. In the NH₂
control they are +0.75727343365 and −0.75576569971 Eh/bohr.
The full directional derivative is +0.08645936834 Eh/bohr.
Independent checks of both large terms are useful even when the
total agrees.

The [tests](../tests/test_caspt2k_ri.py) also force the BeH₂ RHF
input fit to retain 70 of 71 modes using a metric cutoff of 0.005.
The gap is 0.02325455. A perturbation coupling just the two modes
on opposite sides of the cutoff has a zero retained-retained
block. Its absolute slope is 0.00059098093, entirely due to
projector motion. The independent slope agrees within 3.1e−10
at an initial step of 0.0004. Other controls include an arbitrary
infinitesimal auxiliary basis change at full rank, translation,
torque and the analytic PySCF DF-CASSCF gradient for full-CAS H₂.

```bash
python -m pytest -q tests/test_caspt2k_ri.py
python -m benchmarks.caspt2k_ri --cartesian
python -m benchmarks.caspt2k_ri --gpu
```

## Limits

- The [orbital response requirements](M5_CASPT2K_ORBITALS.md#scope)
  still apply. Use a fitted PySCF CAS reference with a co-moving,
  atom-centred full-range auxiliary basis for both J and K. In RHF
  mode the RHF and CASCI states must share the same fit object.
  A post-CAS fit on an exact CAS reference is unsupported.
- `p.df_info` reports the auxiliary size, retained rank, boundary
  gap, the maximum discrepancy of the stored integrals from the
  raw fit (`df_integral_residual`) and from the PT integral tensor
  (`pt_integral_residual`), and a contraction check. Both integral
  checks include frozen orbitals and must pass at 1e−8. Use a
  stable auxiliary rank. An unresolved gap or a different set of
  fitted integrals stops the calculation.
- This small-system response forms dense four-index arrays, with
  an additional memory estimate for the raw fit and its adjoints.
  AO derivative integrals are generated on the host. The metric
  algebra and atom contractions use the chosen solver backend.
  The orbital Hessian solve runs on the host.
