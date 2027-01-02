# D05. Static second derivatives of RHF DLPNO-MP2

[Standalone MP2](M1_DLPNO_MP2.md) has a field Hessian for real, static
one-electron potentials. The sign for an electric dipole polarizability
is $\alpha=-E''$ for $h=h_0+\sum_i f_i r_i$. Units are atomic.

```python
from electrolites import dlpno_field
from electrolites.dlpno_mp2 import DLPNO_MP2

job = DLPNO_MP2(mf, E_CONVERGENCE=1.e-11, R_CONVERGENCE=1.e-10, MAXITER=180)
alpha = job.polarizability(backend="cupy")
z = dlpno_field.hessian(job)
print(-z.total, z.components, z.diagnostics[0]["localization"])
```

The public driver runs its usual device energy if needed. Use the
standalone host solver for a CPU-only calculation.

```python
from electrolites import dlpno_field
from electrolites.dlpno.reference_cpu import CPUDLPNO

job = CPUDLPNO(mf, triples=None, E_CONVERGENCE=1.e-11, R_CONVERGENCE=1.e-10, MAXITER=180)
job.stop_after = "mp2"
z = dlpno_field.hessian(job, operators=None, backend="numpy")
alpha = -z.total
```

Supply one symmetric AO matrix or a stack of them for an arbitrary
field Hessian. The electronic gradient is `z.gradient`. There is no
nuclear contribution to a uniform-field curvature at fixed nuclei.
Include the nuclear term separately when forming the permanent dipole.
`gradients` and `components` give the first and second energy
derivatives for `reference`, `lmp2_iter`, `pno_trunc`, `sc_lmp2`
and `dipole`. An energy mismatch in any replayed term stops the calculation.

## Derivation

This differentiates the existing [analytic gradient](DLPNO_ANALYTIC_GRADIENT.md)
and [fixed canonical frame](DLPNO_FOCK_RESPONSE.md) equations. The
working arrays carry the value and both directional derivatives, with
no factorial in the second derivative. For $n$ potentials, $n(n+1)/2$
analytic directions give all entries by polarization, using the sum
of two potentials for each mixed entry. There is no step size.

1. Solve the first occupied RHF response, retaining the frozen-active
   connection. Differentiate $FC=SC\epsilon$ and $C^TSC=I$ twice.
   With $S$ fixed, the second density contains $4C'C'^T$ in addition
   to the terms linear in $C''$. Its potential, $2F'C'-2SC'\epsilon'$
   and the metric constraint $C^TSC''+\mathrm{transpose}=-2C'^TSC'$
   supply the second CPHF right hand side.
2. Apply the same Boys Hessian to the first and second sources.
   For a transported occupied frame $L$ the unrelaxed second localized
   derivative includes $L''+2L'K+LK^2$ with $K$ the first localization
   rotation. The centroid products in the Boys gradient contribute
   both cross terms. Check the lowest scaled curvature before interpreting
   a result as a derivative at a minimum.
3. Keep the pivot set of each PAO overlap. In the reference orthonormal
   frame, a moving metric $M$ has $M(0)=I$ and inverse-square-root
   derivatives $-M'/2$ and $3M'^2/4-M''/2$. Transform to this frame
   before contracting two nearly dependent PAO factors. The virtual Fock
   matrix retains **all** its off-diagonal derivatives. The semicanonical
   amplitudes and distant-pair contractions solve
   $F_i T+T F_j-(f_{ii}+f_{jj})T=-K_{ij}$ at each order.
4. In the eigenbasis $[A,B]$ of each pair density $D$, $A$ spans the
   retained PNOs. For $G_{ba}=w_a-w_b$, use
   $X=(B^TD'A)/G$ elementwise, $A'=BX$, and
   $A''=B\{[B^T(D''A+2D'A')-2X(A^TD'A)]/G\}-A X^TX$,
   with division in the discarded-by-kept block before multiplication by
   $B$. This avoids every denominator inside a retained or discarded
   subspace. A cutoff through a degenerate block is rejected.
5. For iterative MP2, solve $J T'=-R'$ with the explicit right hand
   side at fixed amplitudes. Add $\sum_{ij}(2T_{ij}-T_{ij}^T):R_{ij}$
   to the ordinary MP2 energy, using the full ordered pair list. The
   symmetric projected couplings make this the stationary Hylleraas
   functional, so its curvature needs no $T''$. The benchmark also
   checks eliminated pairs, the PNO correction and the dipole tail
   separately.

## Tests and numerical limits

Run `python -m benchmarks.dlpno_mp2_second` and repeat with
`--backend cupy`. `--branches` reproduces the two diagnostics below.
See [the regression tests](../tests/test_dlpno_mp2_second.py) for
operator mixtures, overlap shifts, projector degeneracies, invalid
references and a matched CPU/device energy calculation.

The water model uses 6-31G, frozen O 1s and cc-pVDZ-RI. With all local
truncations off, all nine entries agree with the independent
[RI-MP2 response](M3_MP2_POLARIZABILITY.md) to $3\times10^{-10}$ for
conventional HF, RI-J and RI-JK. Reoptimizing the localized energy at
fields along (0.32, −0.28, 0.83) checks the signs and sizes of the
individual terms. The local test uses `F_CUT=1.e-4`, field steps
0.0008 and 0.0004, and Richardson extrapolation. The correlation terms agree within
$5\times10^{-7}$ au and the separately differenced HF curvature
within $10^{-5}$ au.

| System and term | Second derivative |
| --- | ---: |
| Water, iterative PNO energy | −0.13760734 |
| Water, PNO correction | −0.00854288 |
| Water, crude eliminated pairs at a raised pair cutoff | −0.06687230 |
| Water, semicanonical mode before correction | −0.07709262 |
| Two hydrogen molecules, distant dipole | +0.00014469 |

The dimer's smallest retained PAO metric eigenvalue is $4.71\times10^{-6}$.
Forming products in the redundant PAO frame gave a CPU/device iterative
curvature difference of $6.29\times10^{-8}$. Contracting the orthogonal
combinations first reduced it to $2.29\times10^{-11}$ on the same branch.
The remaining dipole term difference was $4.80\times10^{-11}$.

**Coupling cutoff.** With the usual `F_CUT=1.e-5`, two water Fock
elements leave the zero-field mask when applying a field of 0.0002 or
0.0004. The apparent iterative curvatures are −0.13644705 and
−0.13644726 even though the PNO ranks agree. At 0.0001 the largest
new coupling is $9.88\times10^{-6}$, below threshold, and the curvature
is −0.13760740. The benchmark checks domains and Fock masks as well as
pairs and ranks. Do not extrapolate across a changed selection.

**Localization.** The host reference localized the same water orbitals
to a stationary saddle (scaled curvature −1.4674, residual
$2.33\times10^{-13}$). The device energy found a minimum (+0.4642).
Their truncated correlation energies were −0.127208011571 and
−0.127256694598 Eh. After one `minimum_boys` repair on the host the
scaled curvature is +0.4642. Supplying the original saddle LMOs with
`c_lmo` to both drivers gives energies within $5.60\times10^{-12}$ Eh.
This is a derivative of the chosen stationary solution. No orbitals are
silently exchanged for a different local minimum.

The current scope is nonrelativistic, all-electron, closed-shell RHF,
Boys localization, dense correlation integrals and no fragments or
solvent. Only smooth branches with a separated occupied space,
a separated frozen core and a nonsingular Boys Hessian are supported.
A null localization mode or split PNO degeneracy is an error. Large
responses near cuts should be checked with changed thresholds. CuPy
runs pair tensor algebra on one device. AO integrals, CPHF, Boys
and the primal iterations and Krylov control run on the host.
