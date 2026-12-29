# Unrestricted spin-conserving transition densities in local pair spaces

The [neutral solver](M3_LOCAL_UEE_PAIR.md) contracts both transition
directions from the retained spin pairs. It returns separate alpha and
beta unsymmetrized active MO densities, electronic dipoles and a signed
length-gauge oscillator strength. This is an unrelaxed fixed-\(T\)
property. Domain selection, weak-pair amplitudes and orbital relaxation
are held fixed.

```python
from electrolites import local_ueom_pair as pair, local_uee_pair as ee
from electrolites import local_ueom_pair_dyson as dy

ref = pair.from_dlpno(solver)
p = ee.Problem(ref, mode='projected')
roots = p.solve(p.local_space(), 2, properties='fixed_t', check_full=True)
a = roots.absorption
print(roots.full_residual, a.bra.full_residual, a.f)
alpha, beta = a.dm_0k

path = dy.refine_lambda(ref, target=1e-8, add=4, max_steps=16,
                        mode='projected', warm_start=True)
if path.converged:
    refined = p.absorption(roots, bra=path.steps[-1])
    print(refined.mu_0k, refined.mu_k0, refined.f)
```

`properties='fixed_t'` requests the paired left roots and solves the
[bra equation](M3_LOCAL_UEE_PAIR.md#fixed-t-bra-and-fields) with the
existing neutral links. `check_full=True` adds a full check for the
automatically solved bra. A separately prepared `dy.Bra` may have
different domains in the same occupied and virtual bases. Pass it
as `properties=bra` when solving, or to `p.absorption` with existing
paired roots. The supplied bra retains its own diagnostics. Additional
bra refinement affects only the ground-bra transition when charged
or neutral excitation vectors are fixed.
For an [external Fock step and induced bra response](M3_LOCAL_UEOM_PAIR_RESPONSE.md)
at the same roots, use `local_ueom_pair_response.estimate`. It
returns all three forward densities and strengths separately.

For a closed-shell comparison at nonstationary amplitudes, choose
[`properties='fixed_t_bra'` in the restricted solver](M3_LOCAL_EE_PAIR_DENSITY.md).
Its original `'fixed_t'` option uses a connected ground adjoint.

## Equations

Let \(\phi\) denote the reference and \(R_k,L_k\) denote the physical
excitation and de-excitation operators, normalized by
\(\langle\phi|L_j R_k|\phi\rangle=\delta_{jk}\).
Set \(r_0=-\langle\phi|\Lambda R_k|\phi\rangle\) using overlaps of
the two pair frames, so the excited ket is orthogonal to the ground
bra. For an operator \(O=a^\dagger_{q s}a_{p s}\), entries
`dm_0k[s][k,p,q]` and `dm_k0[s][k,p,q]` are

\[
 D^{0k}=\langle\phi|(1+\Lambda)\bar O (r_0+R_k)|\phi\rangle,
 \qquad
 D^{k0}=\langle\phi|L_k \bar O|\phi\rangle,
 \qquad \bar O=e^{-T}O e^T.
\]

The connected neutral eigenproblem and the ground bra equation
differ at nonstationary amplitudes by the disconnected singles term.
Here the bra includes it, matching the unrestricted Dyson path.
The scalar \(r_0\) enforces orthogonality even at a nonstationary \(T\).
Interpret the resulting transition as a projected wavefunction model.
Each direction has zero trace separately for both spins because
\(N_\alpha\) and \(N_\beta\) are conserved.

For right amplitudes \(t,D\), bra amplitudes \(\ell,L\) and spectator
spin \(t'\), define

\[
 A_{ij}^s=w_{s t'} L^{s t'}_{imab} D^{s t'}_{jmab},\qquad
 B_{ab}^s=w_{s t'} D^{s t'}_{imae} L^{s t'}_{imbe},\qquad
 H_{ia}^s=D^{s t'}_{imae}\ell^{t'}_{me},
\]

summing repeated internal indices and spectator spins. As for the
neutral equations \(w_{ss}=1/2\) and \(w_{s t'}=1\) for unequal
spins. In the normal-ordered ground density \(\Gamma(T,\Lambda)\)
the spin blocks, suppressing \(s\), are

\[
 \Gamma_{oo}=-\ell t^T-A,\qquad \Gamma_{ov}=\ell,\qquad
 \Gamma_{vv}=t^T\ell+B,\qquad
 \Gamma_{vo}=(t+H-A^Tt-t\Gamma_{vv}^T)^T.
\]

Let \(z_i^a=\sum_{t'jb} L^{s t'}_{ijab} (R_1)^{t'}_{jb}\).
Since excitation operators commute, differentiating the similarity
transformation in direction \(R_k\) gives
\([\bar O,R_k]\). The remaining product with \(R_k\) to the left of
\(\bar O\) changes only the scalar and singles parts of the bra.
Thus

\[
\begin{aligned}
 D^{0k} &= \partial_T \Gamma(T,\Lambda)[R_k]
   +\Gamma(T,(z,0)+r_0\Lambda)-\Gamma(T,0),\\
 D^{k0} &= \Gamma(T,L_k)-\Gamma(T,0).
\end{aligned}
\]

The [implementation](../electrolites/_local_uee_pair_density.py)
contracts the derivative analytically. It fixes one spectator hole
before lifting each T2, Lambda2 or excited-state block, then rotates
the occupied legs back to active canonical coordinates. The density
work arrays scale as \(O(ov^2+o^2+v^2)\) per processed state in
addition to the retained coordinates and returned densities.
The property contractions are on the host.

For active spin MO coefficients \(C_s\), the electronic dipole is
\(-\sum_s \mathrm{Tr}[(C_s^T\mathbf r C_s)D_s]\). The reported
\(f=(2/3)\omega\,\boldsymbol\mu^{0k}\cdot\boldsymbol\mu^{k0}\)
uses both directions with their actual signs. It is invariant to
reciprocal scaling of the two eigenvectors. No positivity clipping
or spin purification is performed.

## Checks

The [tests](../tests/test_local_uee_pair_density.py) evaluate every
spin field element in an independent \(2^{10}\)-dimensional H₅ Fock
space, both for stationary and deliberately altered amplitudes.
They cover identical, full and different bra and excited-state
domains. A closed-shell H₄ control with two separately rotated
occupied spin frames recovers the spin-adapted singlet strengths
and gives triplet strengths below \(10^{-18}\). NH₂ tests change
the coordinate origin and rescale left and right roots reciprocally.

The [driver](../benchmarks/local_uee_pair_density.py) independently
polarizes PySCF's full spin one-body density via
\((\Gamma(T+R,\Lambda)-\Gamma(T-R,\Lambda))/2\), exact because the
one-body density is at most quadratic in the right amplitudes.
The [archive](../benchmarks/data/local_uee_pair_density.json) uses
the [same five controls](M3_LOCAL_UEE_PAIR.md#validation).
For screened \(T\), using the same projected bra gave maximum
density differences below \(5.8\times10^{-15}\) per element. Against
the independently converged DF-UCCSD reference the complete-space
NH₂/def2-SVP discrepancy was \(2.03\times10^{-10}\). The two lowest
neutral states were compared by energy order within each system.

| System | Local EE, local bra | Local EE, full bra | Full EE, local bra | Full EE, full bra |
|---|---:|---:|---:|---:|
| NH₂/6-31G QRO | 0.004949 | 0.004970 | 0.004156 | 0.004196 |
| CH₂/6-31G triplet QRO | 0.000961 | 0.001156 | 0.000538 | 0.000701 |
| NH₂/def2-SVP QRO | 0.003479 | 0.003441 | 0.002969 | 0.002937 |
| NH₂/def2-SVP ROHF | 0.003481 | 0.003443 | 0.002972 | 0.002939 |

These are dimensionless oscillator strengths for the first transition.
On CH₂ even the complete excited-state space underestimates the
fixed-\(T\) strength by about 23% if the bra is kept local. The
unscreened QRO NH₂/def2-SVP strengths are 0.00290830 and
\(2.51251\times10^{-7}\). Tightening either projection alone does
not change the ground-state truncation.

```sh
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
python -m pytest -q tests/test_local_uee_pair_density.py
python -m benchmarks.local_uee_pair_density
python -m pytest -q tests/test_local_uee_pair_density_gpu.py
```
