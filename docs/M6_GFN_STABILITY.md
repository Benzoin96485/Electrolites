# Finite-temperature GFN stability and alternative solutions

A [native GFN](M6_GFN.md) SCF residual tests stationarity. The
following probes ask two further questions. Can an infinitesimal
change of the density reduce the free energy? Can a finite transfer
between degenerate orbitals do so even if the local curvature is
positive?

```python
from pyscf import gto
from electrolites.gfn import GFN

m = gto.M(atom='Cu 0 0 0; H .04 .01 1.45; H .02 .15 -1.45',
          spin=1, verbose=0)
a = GFN(m, 2).run()
s = a.stability(nroots=2)
print(s.stable, s.eigenvalues, s.residuals)
print(s.trial(.001).energy, s.trial(-.001).energy)
result = a.minimum()
b = result.mf
print(result.energies, result.stability.eigenvalues)
print(b.gradient(), result.searches)

# This also works directly from an uninitialized model.
c = GFN(m, 2, temperature=425).minimum().mf
```

`minimum()` preserves the initial object. It accepts a converged
reference, a user density or the usual starting populations. A
successful return requires a converged SCF and no negative mode
below `-threshold` in the tested space. It raises if either check
fails. `energies` records accepted SCF values, `searches` also
records rejected trials, including failures to recover an SCF.
This is a local test for real collinear variations at fixed
\(N_\alpha,N_\beta\) and geometry. It leaves open global minimality,
other spin sectors, complex orbitals and the accuracy of the model.

## Density curvature

Use each spin's orthonormal MO frame, including for a shared Fock
matrix. Write \(f_i\) for its Fermi occupation per spin. The positive
noninteracting response weights, in inverse hartree, are

\[
 w_{ij} = \frac{f_i-f_j}{\epsilon_j-\epsilon_i},\qquad
 w_{ii}=f_i(1-f_i)/(k_BT).
\]

Use the diagonal limit within degenerate blocks. For a finite gap
the implementation evaluates the numerator with `expm1`. The inverse
weights are divided differences of the derivative of the entropy
term, since \(k_BT\,\mathrm{logit}(f_i)=\mu-\epsilon_i\). For
background on number-conserving thermal response see
[Niklasson et al. (2015)](https://arxiv.org/abs/1503.07037).

Construct a linear map \(L\) into AO spin densities. Put
\(\sqrt{w_{ij}/2}\,u_{ij}\) in each of the two symmetric off-diagonal
slots. For the diagonal multiply by \(\sqrt{w_{ii}}\) after taking
an orthonormal basis perpendicular to the vector \(\sqrt{w_{ii}}\).
This removes one trace direction per nonempty spin block. Finally
transform with the MO coefficients on both legs. The noninteracting
quadratic form becomes the identity. For the electronic energy kernel
\(K=\partial^2 E/\partial P^2\), the dimensionless curvature is

\[
 H=I+L^\mathsf{T} K L.
\]

[The implementation](../electrolites/gfn_stability.py) applies \(K\)
by differentiating the density-dependent energy twice, including the
spin and ALPB terms when active. The shared-Fock model uses the spin
sum in the interaction. PyTorch keeps the AO contractions on the
chosen device, SciPy handles the small search vectors on the host.
`method='auto'` diagonalizes explicitly up to dimension 40 or for all
modes, then uses iterative symmetric matrix-vector products. Select
`'dense'` or `'iterative'` to compare. The code checks Ritz residuals.
Defaults are `tol=1e-9`, `threshold=1e-7` and `cutoff=1e-12` in inverse
hartree for the response weights. A truly empty retained space gives
zero modes and a vacuous pass. Near a bifurcation check tolerances and
the eigenvalues themselves.

`directions` always has two spin blocks per root. `trial(step, root)`
returns a physical SCF input with the expected spin shape. It perturbs
the effective Hamiltonian by \(-h (Lu)_{ij}/w_{ij}\) in the MO frame
before the AO transformation, re-diagonalizes and solves for the two
chemical potentials. The initial density tangent is \(Lu\). For
nearly saturated levels the inverse weights can be large. Check
step convergence when testing derivatives. Symmetry can leave zero
curvatures at a minimum.

## Following a negative mode

The optional variational search optimizes a real symmetric auxiliary
Hamiltonian in an orthonormal basis. At each iterate its Fermi
density conserves both spin populations. In its eigenbasis define
\(D=F-\mathrm{diag}(\epsilon)\) with the physical Fock matrix \(F\).
The free-energy gradient with respect to the auxiliary matrix is

\[
 G_{ij}=-w_{ij}\left(D_{ij}-\delta_{ij}
 \frac{\sum_l w_{ll}D_{ll}}{\sum_l w_{ll}}\right).
\]

When all diagonal weights vanish numerically their gradient is zero.
Sum spin gradients for a shared auxiliary matrix. L-BFGS-B with
`maxiter=120` supplies a guess. Saturated occupations can give a tiny
auxiliary gradient even away from self-consistency, so the original
SCF equations are solved again. For an unstable solution, backtrack
from both signs of the lowest mode and compare converged results.
Accept only downhill steps, up to `max_follow=5`. Independently, the
default `resolve_degeneracy=True` explores finite one-against-rest and
frontier-block transfers by scalar minimization. `run(dm0)` preserves
the user's choice of branch by skipping that automatic restart.

## CuH₂ at 300 K

The [initial mixer control](M6_GFN_CUH2.md) established a failure of
the default ORCA 7.0.0 energy derivative. Turning off `UseXTBMixer`
recovers a differentiable state. Its local thermal curvature provides
an additional test.

| Native GFN2 calculation | Free energy (Eh) | First H, z derivative (Eh/bohr) | Lowest scaled curvature |
|---|---:|---:|---:|
| Ordinary SCF | −4.925269152103 | −0.02715165 | −0.16526749 |
| After following the mode | −4.925736455089 | −0.02413874 | +0.01176024 |

The second curvature at the first solution is −0.03788671.
Five-point free-energy differences on the trial paths confirm both
negative signs. The gain is 467.303 μEh. A separate ORCA 7.0.0 run
with the following input converges in 213 cycles at −4.925736452437
Eh. Dropping `KDIIS` and adding `Rotate {5, 6, 45} end` inside
`%scf` gives the same printed energy.

```text
! Native-GFN2-xTB PrintMOs VeryTightSCF EnGrad KDIIS
%scf
  UseXTBMixer false SmearTemp 300 ConvCheckMode 0
  TolE 1e-12 TolMaxP 1e-8 TolRMSP 1e-9 MaxIter 600
end
* xyz 0 2
Cu 0 0 0
H .04 .01 1.45
H .02 .15 -1.45
*
```

ORCA's derivative on this branch is −0.024138737951 Eh/bohr. A
central difference with displacements of \(10^{-6}\) Å gives
−0.024138683086 Eh/bohr. The six step sizes from \(5\times10^{-8}\)
to \(2\times10^{-6}\) Å stay within \(2.4\times10^{-6}\) Eh/bohr.
A native displacement of \(5\times10^{-5}\) bohr with a common
lower-state density reproduces the derivative within \(5\times10^{-9}\)
Eh/bohr. Agreement on this branch separates the saddle point from
the inconsistent mixer output.

## Independent oxygen 2p check

In the GFN2 model, vary the single β electron in the \(n=3\)
triplet O p shell or the \(n=2\) OH π pair. The degenerate orbital
occupations satisfy \(\sum_i f_i=1\). The Cartesian traceless
quadrupole for a p orbital has components \((0.4,-0.2,-0.2)\)
times the radial moment, permuted by direction. At fixed sum this
gives a single coupling \(\kappa=-0.72\,q_\mathrm{kernel}\langle
r^2\rangle^2\). Independent Gaussian products give
\(\langle r^2\rangle=1.642118149\) bohr² and
\(\kappa=0.006034779860\) Eh. The free-energy change from equal
occupations reduces to

\[
 \Delta F=-\frac{\kappa}{2}\sum_i(f_i-1/n)^2+
 k_BT\sum_i\left[f_i\ln(nf_i)+(1-f_i)\ln\frac{1-f_i}{1-1/n}\right].
\]

The equal-state curvature is \(1-\kappa(n-1)/(n^2 k_BT)\).
For one occupation \(x\) and \(n-1\) copies of \(y=(1-x)/(n-1)\)
the split stationary states satisfy
\(k_BT=\kappa(x-y)/(\mathrm{logit}(x)-\mathrm{logit}(y))\).
These equations use the published model inputs and no fitted
temperature or ORCA energies.

| System at 300 K | β occupations | ΔF (μEh) | ORCA 7.0.0 setting |
|---|---|---:|---|
| OH | 0.5, 0.5 | 0 | `UseXTBMixer false` |
| OH | 0.9436, 0.0564 | −282.704 | `UseXTBMixer true` |
| O | 1/3, 1/3, 1/3 | 0 | `UseXTBMixer false` |
| O | 0.4686, 0.4686, 0.0627 | −53.281 | `UseXTBMixer true` |
| O | 0.9182, 0.0409, 0.0409 | −327.607 | `UseXTBMixer false` and `Rotate {0, 1, 45} end` |

The intermediate O state has negative curvature for a transfer
between the two high occupations. Constructing it from the shell
formula reproduces the native Hessian and following a negative mode
recovers the lowest row. The equal OH state becomes locally stable
at 476.408186 K. For O, the equal state becomes locally stable at
423.473943 K, both free energies coincide at **432.914334 K**, and
the split stationary minimum disappears at 434.064159 K. Thus at
430 K a positive local Hessian coexists with a lower finite transfer.
These are electronic smearing temperatures for this parametrization.

For the 11 temperatures around the O crossing compare an unrotated
guess with a 75° guess, `DampFac 0.0 MaxIter 4500`, mixer off.
At 432 K ORCA gives −0.357826 μEh for split minus equal, at 433 K
+0.031138 μEh. Both starts agree at 435 K. Shorter runs including
45° guesses can fail close to the crossing.

## Reproduction

```bash
python -m benchmarks.gfn_stability
python -m benchmarks.gfn_stability --full
python -m benchmarks.gfn_stability --run "$SCRATCH/gfn-thermal-new" --orca "$ORCA_PATH" --workers 4 --archive /tmp/thermal.json
python -m benchmarks.gfn_stability --extract "$SCRATCH/gfn-thermal-new" --archive /tmp/thermal-check.json
python -m pytest -q tests/test_gfn_stability.py
```

The [archive](../benchmarks/data/gfn_stability.json) covers 180
temperature and mixer inputs, 36 rotated guesses, 12 displacements
and 44 near-crossing inputs. Of 272 runs, 245 converged and 27
failed the SCF. Failed records retain cycle counts only. The
[driver](../benchmarks/gfn_stability.py) checks echoed inputs, version,
termination, charge and gradient data. `--full` additionally uses
the native GFN dependencies. The spin and ALPB tests need the
[verified tblite data](M6_GFN_ALPB.md).
