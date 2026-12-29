# Two ground bras for local RHF singlet spectra

The [restricted pair problem](M3_LOCAL_EE_PAIR.md) solves the same
connected excitation-energy eigenproblem for either ground bra.
The choice affects the ordered ground-to-excited transition density
and its contribution to a length-gauge oscillator strength. It is
most useful to check the distinction when weak pairs or discarded
orbitals leave a measurable CCSD singles residual.

```python
from electrolites import local_eom_pair as pair, local_ee_pair as ee
from electrolites import local_eom_pair_dyson as dy

ref = pair.from_dlpno(solver)
p = ee.Problem(ref, mode='projected')
sp = p.local_space()
x = p.solve(sp, 2, properties='fixed_t', check_full=True)
a = x.absorption
b = p.absorption(x, check_full=True)
print(a.singles_residual, a.f, b.f, b.bra.full_residual)

path = dy.refine_lambda(ref, target=1e-8, add=4, max_steps=16,
                        mode='projected', warm_start=True)
if path.converged:
    c = p.absorption(x, bra=path.steps[-1])
    print(x.full_residual, c.bra.full_residual, c.f)
```

* `properties=False` remains the default. Pair the two EE sides
  with `left=True` to support a later call to `p.absorption`.
* `properties='fixed_t'` retains the connected energy adjoint in
  the EE space. Its `lam` belongs to `x.space`.
* `properties='fixed_t_bra'` uses the
  [IP/EA ground bra equation](M3_LOCAL_EOM_PAIR_DYSON.md) in
  that same space. `p.absorption(x)` performs this step for existing
  paired roots. Both reuse the current EE projection. With
  `check_full=True` the newly solved bra includes an independent
  complete-space residual.
* `properties=bra` and `p.absorption(x, bra=bra)` reuse a `dy.Bra`
  solved on the **same reference object**. Its virtual pair frames
  can differ from the EE frames. The supplied bra retains its
  residual diagnostics. Read `b.lam` in `b.bra.space` and `b.left`
  in `x.space`. A complete bra at fixed local roots isolates the
  ground-bra projection error.

## Ground equations

Let \(B_S\) collect the determinant columns \(\tau_\nu|\Phi\rangle\)
of a retained singlet space \(S\) with metric \(G_S=B_S^T B_S\).
Write \(\bar H=e^{-T}He^T\), \(E=\langle\Phi|\bar H|\Phi\rangle\),
\(\eta_S=B_S^T\bar H^T|\Phi\rangle\) for real amplitudes, and

\[
 (G_S J_S)_{\cdot\nu}=B_S^T[\bar H,\tau_\nu]|\Phi\rangle,
 \qquad G_S K_S=B_S^T(\bar H-E)B_S .
\]

In the EE space \(P\), solve the connected adjoint
\(J_P^T z_P=-\eta_P\). The alternative physical ground bra in
space \(Q\) solves \(K_Q^T z_Q=-\eta_Q\). Both return physical
de-excitation coefficients \(\lambda_S=G_S^{-1}z_S\).
In the singles and doubles manifold, \(K_S-J_S\) acts only from
singles to doubles. The term comes from multiplying the trial
singles by \(Z_1=\langle 1|\bar H|\Phi\rangle\), the CCSD singles
residual of the supplied \(T\). In ordered spatial pairs it adds
\(X_{ia}Z_{jb}+Z_{ia}X_{jb}\) before projection.
The two equations therefore agree at \(Z_1=0\) with identical frames.
A nonzero \(Z_1\) generally separates them even in a complete frame.
The latter equation matches the fixed-amplitude bra used by the
[unrestricted implementation](M3_LOCAL_UEE_PAIR_DENSITY.md) and
by the complete-space PySCF Lambda control below.

## Ordered densities

The EE roots use \(J_P\) for both choices. For right coefficients
\(r_k\) and algebraic left coefficients \(l_k\), the physical
excited bra uses \(G_P^{-1}l_k\). Set

\[
 r_{0k}=-\lambda_Q^TB_Q^TB_Pr_k .
\]

For the connected choice take \(Q=P\) and the connected adjoint.
The scalar uses pair overlaps. The density itself contracts all
of \(Q\), including components outside \(P\), one occupied strip
at a time. In active canonical MOs let \(O_{pq}=\sum_\sigma
a^\dagger_{q\sigma}a_{p\sigma}\) and \(\bar O=e^{-T}Oe^T\).
Then `dm_0k[k,p,q]` and `dm_k0[k,p,q]` are

\[
 D^{0k}_{pq}=(\langle\Phi|+\lambda_Q^TB_Q^T)\bar O_{pq}
 (r_{0k}|\Phi\rangle+B_Pr_k),\qquad
 D^{k0}_{pq}=l_k^T G_P^{-1} B_P^T \bar O_{pq}|\Phi\rangle .
\]

Changing the ground bra alone preserves \(D^{k0}\).
Both traces vanish. Contracting each density with the electronic
dipole \(-\mathbf r\) gives \(f_k=\tfrac23\omega_k
\boldsymbol\mu_{0k}\cdot\boldsymbol\mu_{k0}\).
The product is invariant under reciprocal scaling of the roots.
These are unrelaxed fixed-\(T\) singlet properties. For nonstationary
amplitudes the connected excited roots need not solve the shifted
Hamiltonian eigenproblem. Neither ground equation repairs \(T\),
and the calculation omits orbital, domain and amplitude response.

## Measured separation of the approximations

Run `python -m benchmarks.local_ee_pair_density` to compare with
the [archive](../benchmarks/data/local_ee_pair_density.json).
The two-thread reference used PySCF 2.13.0, def2-SVP,
def2-SVP-RI, one frozen core, Boys localization, weak-pair MP2
completion, `T_CUT_PAIRS=0.001` and `T_CUT_PNO=1e-5`.
The last row removes the ground truncations in
[the reference builder](../benchmarks/local_eom_pair.py).
Within each row the first two connected EE roots are held fixed.
Totals over those roots allow rotations of the degenerate HF pair.

| Molecule | EE size | Connected, same space | Physical, local bra | Physical, full bra |
|---|---:|---:|---:|---:|
| H₂O | 1213 | 0.0248706373 | 0.0248708121 | 0.0248725716 |
| H₂O | 3002 | 0.0210709421 | 0.0210503783 | 0.0210706623 |
| HF | 887 | 0.0373516580 | 0.0373525883 | 0.0373318532 |
| HF | 1652 | 0.0342430152 | 0.0342323298 | 0.0342434485 |
| H₂O, uncut | 3002 | 0.0211092791 | — | 0.0211092791 |

For water with truncated \(T\), \(\|Z_1\|=0.00627231\) Eh.
The two complete-space ground solves leave residuals of
\(5.91\times10^{-11}\) and \(1.33\times10^{-11}\) Eh in their
own equations. In the other equation each leaves about
\(1.81\times10^{-4}\) Eh, with a maximum Lambda difference of
\(1.19\times10^{-4}\). The corresponding strength sums differ by
\(2.80\times10^{-7}\). At the uncut limit \(\|Z_1\|\) falls to
\(7.81\times10^{-9}\) Eh and the maximum Lambda discrepancy falls
to \(8.45\times10^{-11}\). Local projection is the larger effect
here. At 1213 coordinates the full EE and physical bra residuals
are 0.431 and 0.107 Eh. A converged retained solve alone says little
about the accuracy of these intensities.

The [benchmark](../benchmarks/local_ee_pair_density.py) compares
with canonical one-body contractions at identical Lambda and also
with a separate dense PySCF Lambda solution on the same reconstructed
\(T\). Maximum absolute differences in the first comparison are
below \(7\times10^{-15}\). For complete physical bras the second
comparison gives maxima below \(2\times10^{-11}\) in Lambda,
\(4\times10^{-11}\) in the density and \(4\times10^{-13}\) in
individual strengths. The canonical expansion occurs only in these
controls.

[Independent H₄ tests](../tests/test_local_ee_pair_density.py)
form both determinant equations, exponentiate \(T\) explicitly and
apply each one-body field in both directions, with either converged
or 0.8-scaled \(T\). They cross local and full frames, check the
origin and root scaling, and recover the singlet strengths in the
closed-shell limit of the unrestricted solver at nonstationary
\(T\). [A100 tests](../tests/test_local_ee_pair_density_gpu.py)
cover projected CuPy and PyTorch graph actions, including a supplied
full bra. The disconnected term, diagnostics and density contractions
remain on the CPU.
