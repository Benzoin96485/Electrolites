# Common-fit RI-FIC-NEVPT energies and derivatives

Pass `density_fit=mc.with_df` to
[`fic_nevpt`](../electrolites/fic_nevpt.py) with a converged fitted
CASCI or CASSCF reference. The default still requires exact integrals.
The fit defines a single approximate electronic Hamiltonian for the
reference and all coefficients of the [FIC-NEVPT series](M5_FIC_NEVPT.md).
The change to the integrals applies to either choice of `renormalize`.
The [shared-diagonal energy](M5_FIC_NEVPT_SHARED.md) on state averages
uses this same fit in the target and ensemble Fock matrices.

The definition of the projected SD energy and the [source and
contraction conventions](M5_FIC_NEVPT.md#checks-against-the-original-definitions)
are unchanged. The extension to fitted static and nuclear derivatives
follows by the chain rule. The comparisons here use independent
determinant calculations. They make no assumption about an ORCA
fitting or property convention.

## Usage

```python
from pyscf import gto, mcscf, scf
from electrolites.fic_nevpt import fic_nevpt

mol = gto.M(atom='Be 0 0 0; H 0 .1 1.3; H .05 0 -1.4',
            basis='sto-3g', verbose=0)
mf = scf.RHF(mol).density_fit(auxbasis='weigend')
mf.run(conv_tol=1.e-13, conv_tol_grad=5.e-12, max_cycle=100, diis_space=12)
mc = mcscf.CASCI(mf, 2, 2)
mc.canonicalization = False
mc.kernel()
assert mf.converged and mc.converged

r = fic_nevpt(mc, order=7, nfrozen=1, density_fit=mc.with_df, backend='cpu')
p = r.properties().relaxed('rhf', mc=mc)
db, dv = p.fitting_derivatives(by_order=True)
g = p.nuclear_gradient(by_order=True)
print(r.e_ref, r.energies)
print(p.dipole(), g.sum(0), p.df_info)
```

Use `backend='gpu'` for the device contractions. The default
`r.properties().relaxed()` follows a single CI vector at fixed orbital
subspaces. Use `'rhf'`, `'casscf'` or [state-averaged CASSCF](M5_FIC_NEVPT_STATE_AVERAGE.md)
(`'sa-casscf'`) with the original `mc` to include
orbital relaxation and basis motion in a nuclear gradient. The
[reference conditions](M5_FIC_NEVPT_RELAX.md) and
[gradient units and components](M5_FIC_NEVPT_NUCLEAR.md) apply.

- `p.fitting_derivatives()` gives the raw three-centre and metric
  derivatives as NumPy arrays with shapes `(naux, nao, nao)` and
  `(naux, naux)`. They use all ordered AO indices, including the
  energy prefactors.
- `p.fitting_gradient_components()` gives `primary`, `auxiliary` and
  `metric` in Eh/bohr. Their sum is the `two_body` contribution of
  `p.nuclear_gradient(components=True)`.
- `by_order=True` prepends the order axis. Derivatives at zero include
  the reference, with nuclear repulsion in the total gradient. Entry
  one is zero. Entries two through `r.order` are individual
  correlation increments. Without this option the derivatives are
  summed through the requested order. `r.energies` itself contains
  only the correlation series, with the reference in `r.e_ref`.
- `p.df_info` reports the auxiliary dimension, retained rank, spectral
  gap, integral reconstruction error and largest contraction error
  across orders. It is `None` for exact integrals.

## Integral and orbital response

With $B_{P,ij}=(P|ij)$ and $V_{PQ}=(P|Q)$, let $g=B^T V^+ B$,
using a fixed number of retained Coulomb eigenmodes. The same fit
enters the frozen and inactive potentials, active Hamiltonian,
canonical inactive and external orbital energies and the full
projected interaction. In particular the Dyall gaps and the
perturbation both depend on the fit.

For each energy increment $E_k$ use its relaxed [four-index
derivative](M5_FIC_NEVPT_RELAX.md#static-derivative-with-respect-to-the-eris)
$R_k$ defined by $\delta E_k=\gamma_k:\delta h+
\tfrac12 R_k:\delta g$ in an orthonormal basis. The orbital
adjoint uses the fitted integrals for both the source and
the RHF, single-state or state-averaged CASSCF Hessian. In AO coordinates the
additional coefficients are

```math
G_{B,k}=V^+ B R_k,\qquad
G_{V,k}=\tfrac12 Df(V)[B R_k B^T],\qquad f(V)=V^+ .
```

The [Coulomb metric differential](M5_CASPT2K_RI.md#differential)
includes motion between retained and discarded eigenmodes.
The [batched implementation](../electrolites/_dcdcas_df.py) solves
the metric problem once for all orders and reuses each atom block
of the derivative integrals. These coefficients replace the explicit
four-centre integral derivative. The overlap multiplier still uses
the complete effective $g$ and its relaxed $R_k$.

## Independent checks

The [benchmark](../benchmarks/fic_nevpt_ri.py) builds explicit fitted
four-index integrals from scratch and re-solves the reference at each
displacement. It constructs the external vectors as full determinants
and retains the right singular vectors above the metric cutoff.
For each displaced reference it computes the energy at 32 complex
couplings on a circle of radius 0.4. It uses a dense linear solve
for the fixed-energy series or the isolated reference-connected
eigenpair for `renormalize=True`. Fourier coefficients recover
the successive perturbation orders. For the latter series the
energy uses the complex symmetric Rayleigh quotient, with transpose
and no conjugation, to control roundoff in the small eigenvalue.

The test cases use STO-3G with the Weigend auxiliary basis. Only
BeH₂ CASSCF has no frozen orbital. The other cases freeze one.
The AO one-body field has seed 42 and initial step 0.0002.
The [raw fields and separate centre tests](M5_CASPT2K_RI.md#independent-validation)
use the same directions and steps as the corresponding K benchmarks.
A random physical direction and each Cartesian component use
0.002 bohr. Every check extrapolates from central slopes at the
initial and half steps. The full run has 67 probes and 268
displaced solves. The smallest absolute root overlap was 0.999898.

Each entry is the maximum absolute discrepancy over all energy orders.
The last two columns also take the maximum over the three isolated
fitting contributions or over nine Cartesian components, in Eh/bohr.

| State | Highest order | Renormalize | One body | Three centre | Metric | Separate terms | Cartesian |
|---|---:|---|---:|---:|---:|---:|---:|
| CH₂ triplet CASCI(4,4) | 4 | Yes | 5.95e−11 | 1.15e−10 | 3.58e−11 | — | — |
| BeH₂ RHF CASCI(2,2) | 7 | No | 1.60e−11 | 6.15e−12 | 3.46e−10 | 7.36e−11 | 1.17e−11 |
| BeH₂ CASSCF(2,2) | 6 | Yes | 7.24e−11 | 7.64e−10 | 4.62e−11 | 1.28e−10 | 2.51e−11 |
| H₂O RHF second singlet CASCI(4,3) | 3 | Yes | 1.47e−11 | 1.03e−9 | 1.05e−9 | 2.58e−10 | 8.80e−11 |
| NH₂ doublet CASSCF(3,3) | 5 | No | 6.19e−11 | 5.75e−10 | 8.34e−10 | 2.97e−10 | 5.57e−11 |

At zero displacement the maximum absolute energy error including
the reference was 4.27e−14 Eh. The [tests](../tests/test_fic_nevpt_ri.py)
compare the second-order term against the separate FIC-NEVPT2
implementation, check electronic scaling order by order and verify
the full-CAS H₂ limit against the PySCF DF-CASSCF gradient.

In an additional BeH₂ RHF control the input fit retains 70 out of 71
modes at a metric cutoff of 0.005. A perturbation connecting the
discarded and first retained modes has zero retained-retained
block. Its absolute seventh-order slope is 9.6735e−6. The maximum
error across orders for this perturbation was 2.85e−10 at an initial
step of 0.0004. The corresponding physical directional derivative
agrees within 5.96e−11 Eh/bohr.

```bash
python -m pytest -q tests/test_fic_nevpt_ri.py
python -m benchmarks.fic_nevpt_ri --cartesian
python -m benchmarks.fic_nevpt_ri --gpu
```

## Scope

Use real orbitals, a single co-moving full-range fit for J and K,
an isolated spin-pure CAS root and stable contraction and auxiliary
ranks. RHF orbital response requires the same fit object as CASCI.
The [small-space bounds](M5_FIC_NEVPT_RELAX.md#same-spin-resolvent-and-safeguards)
include extra storage for the auxiliary dimension and order batch.
The code still forms dense effective four-index integrals. Reference
integral preparation and AO derivative generation use the supplied
fit and host integral library. The metric adjoint and derivative
contractions use the requested backend. Energy order two is allowed,
with the existing properties interface starting at order three.
