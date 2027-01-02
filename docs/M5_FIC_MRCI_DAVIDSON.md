# Analytic response of the FIC-MRCI Davidson correction

Set `davidson=True` in the [integral response](M5_FIC_MRCI_RESPONSE.md)
or [orbital response](M5_FIC_MRCI_ORBITALS.md) of an MRCI result.
This differentiates `r.e_tot + r.e_davidson`, including changes in
the normalized reference weight. The energy solve and the default
`r.make_rdm1()` are unchanged.

```python
from pyscf import gto, mcscf, scf
from electrolites.fic_mrci import fic_mrci

mol = gto.M(atom='Be 0 0 0; H 0 .1 1.3; H .05 0 -1.4',
            basis='sto-3g', verbose=0)
mf = scf.RHF(mol).run(conv_tol=1.e-13, conv_tol_grad=5.e-12,
                      max_cycle=120, diis_space=12)
mc = mcscf.CASCI(mf, 2, 2)
mc.canonicalization = False
mc.kernel()
assert mf.converged and mc.converged
r = fic_mrci(mc, nfrozen=1, conv_tol=1.e-10)
p = r.properties('rhf', mc=mc, davidson=True)
print(r.e_tot + r.e_davidson, p.davidson_gap)
print(p.dipole(), p.nuclear_gradient())
```

The option is restricted to `method='mrci'`. Both conventional and
[common-fit](M5_FIC_MRCI_RI.md) calculations support `'fixed'`,
`'casci'`, `'rhf'`, `'casscf'` and [fixed-weight `'sa-casscf'`](M5_FIC_MRCI_STATE_AVERAGE.md).
In all cases the MRCI amplitudes
respond. `'fixed'` keeps the CAS coefficients and orbitals fixed.
The three orbital modes include nuclear gradients.

## Definition and derivation

We differentiate the [existing energy convention](M5_FIC_MRCI.md#definition).
Here $a$ denotes a unit eigenvector in the orthonormal contracted
basis $B=[c,U]$, with the CAS reference $c$ first. For the intermediate
normalization of the energy solver, $a=a_0(1,x)^T$ and $a_0>0$.
The quantity `r.c0` is the **weight** $w=a_0^2=1/(1+x^T x)$.
The implemented correction is $(1-w)E_c$. Other conventions, including
division by $w$, give different functions and derivatives.

Let $K=B^T H B$, $Ka=Ea$, $E_0=K_{00}$ and $E_c=E-E_0$.
The target $F=E+(1-w)E_c$ has differential

$$
dF=(2-w)dE-(1-w)dE_0-E_c\,dw .
$$

Take an orthonormal complement $P$ of $a$ and form

$$
z=2E_c a_0 P [P^T(K-EI)P]^{-1}P^T e_0,
\qquad -E_c\,dw = z^T (dK) a .
$$

The positive sign in $z$ follows from
$da=-P[P^T(K-EI)P]^{-1}P^T(dK)a$. Thus the direct operator contribution
from the weight is the transition between $Z=Bz$ and $A=Ba$. At
fixed $H$ the additional term from motion of the basis is

$$
[(dB)z]^T(H-EI)A + [(dB)a]^T(H-EI)Z.
$$

This expression uses $d(B^TB)=0$. In the second term the projection
of $(H-EI)Z$ onto $U$ is parallel to the external part of $a$ in
contracted coordinates. Its contraction with an internal rotation of
$U$ vanishes by antisymmetry. The remaining two contributions use
the raw excitation maps and derivatives of the retained metric projector.
The complete CAS source includes $(2-w)$ times the uncorrected source.
The isolated CAS inverse, orbital adjoints and optional Coulomb fit
then apply exactly as for the uncorrected functional. Here `'fixed'`,
`'casci'` and the orbital modes differ only in the allowed response
of the reference.

## Limits

The [weight adjoint](../electrolites/_fic_mrci_davidson.py) explicitly
forms the orthonormal FIC states and projected matrix. In addition to
the [determinant-space limits](M5_FIC_MRCI_RESPONSE.md#scope), memory
grows as $O(kN_\mathrm{det}+k^2)$ with $k$ equal to one plus `r.dimension`, and the
dense tangent solve costs $O(k^3)$. The chosen energy backend builds
the projected Hamiltonian in batches of eight. The tangent solve uses
the host. `max_memory` includes the extra working arrays.

`p.davidson_gap` is the smallest absolute eigenvalue of the tangent
matrix in Eh. It is infinite for an empty external space and `None`
without the correction. The derivative requires a gap above `gap_tol`
even when the CAS reference stays fixed. Use an energy residual small
compared to the gap. The derivative follows the selected eigenpair
locally. Reselecting the largest weight or lowest energy across a
crossing can change the root.

## Independent checks

Run `python -m benchmarks.fic_mrci_davidson` with and without `--fit`.
Add `--case beh2 --case nh2 --cartesian` for individual coordinates
and `--case beh2-casscf --partial` for the selected-state frozen split.
The [benchmark](../benchmarks/fic_mrci_davidson.py) uses the
[static references](M5_FIC_MRCI_RESPONSE.md#independent-field-checks)
and [reoptimization and step protocol](M5_FIC_MRCI_ORBITALS.md#independent-reoptimization).
Each perturbed energy comes from a fresh dense diagonalization in an
SVD basis of full determinant vectors. The first component of the
unit eigenvector is squared to get the actual weight at each point.

The following CPU errors are the largest absolute differences from
two-step Richardson extrapolation. There are 163 directions and 652
displaced energies across fixed, CASCI, RHF and CASSCF settings.
The last four rows are in Eh/bohr.

| Perturbation | Count per model | Exact | Fitted |
|---|---:|---:|---:|
| One-electron field | 17 | 6.02e−10 | 5.37e−10 |
| Two-electron field | 17 | 8.25e−10 | 8.01e−10 |
| Three-centre field | 17 | — | 2.77e−9 |
| Auxiliary metric field | 17 | — | 1.69e−9 |
| Geometry | 23 | 1.09e−10 | 9.22e−11 |
| Primary centres | 5 | — | 3.30e−10 |
| Auxiliary centres | 5 | — | 5.22e−10 |
| Metric centres | 5 | — | 5.01e−10 |

The [regression tests](../tests/test_fic_mrci_davidson.py) isolate
the weight term. In the exact BeH₂ fixed-reference one-body field,
holding the weight constant omits a slope contribution of
−6.1700104e−5. A direct central difference of the normalized
eigenvector weight gives −6.1699722e−5 at step 2.e−4.
Further tests use a 70-of-71 fit and a CASCI(4,4) contracted overlap
cutoff of 1.e−4.

The stretched H₂ test uses 10 bohr, 6-31G and a one-configuration
CASCI. The lowest and largest-reference-weight singlets differ by
0.4651 Eh. The latter has a neighbour only 2.39e−7 Eh away.
A general symmetric one-body field at step 1.e−5 left a maximum
overlap of just 0.725 with the central eigenvector. The test averages
the field with its inversion image, preserving parity, and checks
both branches against overlap-tracked eigenpairs. Raising `gap_tol`
to 1.e−6 rejects the close pair as intended.

A100 checks compared the fixed BeH₂ result, fitted RHF response of
excited H₂O and fitted CASSCF response of doublet NH₂ to the host
determinant calculations. All 18 absolute errors were below 1.e−8.
