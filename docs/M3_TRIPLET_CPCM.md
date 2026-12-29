# Analytic triplet gradients in LR-C-PCM

[Triplet gradients](M3_TRIPLET_GRAD.md) accept restricted TDHF and TDDFT
with both excitation and de-excitation amplitudes, as well as CIS and TDA.
They differentiate the total state energy $E_{\rm SCF}^{\rm solv}+\omega$
at fixed static and optical dielectric constants. Both the ground state
and the cavity follow the nuclei. The reported derivative is positive
$dE/dR$ in Hartree/bohr. For forces, change its sign.

## Reproducible calculation

This example uses an asymmetric water geometry, the second triplet and
a non-equilibrium optical response. The TDA comparison solves its own
eigenproblem.

```python
from pyscf import gto, scf
from electrolites import triplet_grad

mol = gto.M(atom='O 0 0 0; H .1 .75 .52; H 0 -.78 .6', basis='def2-svp', verbose=0)
mf = scf.RHF(mol).PCM()
mf.with_solvent.set(method='C-PCM', eps=80.151, lebedev_order=17,
                    surface_discretization_method='ISWIG')
mf.run(conv_tol=1.e-13, conv_tol_grad=1.e-10)
for driver in (mf.TDHF, mf.TDA):
    td = driver(equilibrium_solvation=False)
    td.with_solvent.eps = 1.3328**2
    td.with_solvent.build()
    td.set(nstates=4, singlet=False, conv_tol=1.e-9, lindep=1.e-16, max_cycle=200).run()
    r = triplet_grad.analyze(td, state=2)
    print(r['tda'], r['energy'], r['gradient'][0, 1], r['cpcm']['coupling'])
```

With PySCF 2.13.0, the output has the following values.

| Approximation | Energy (Eh) | O y gradient (Eh/bohr) | Direct transition coupling (Eh) |
|---|---:|---:|---:|
| TDHF | −75.5765808021 | −0.07862384540 | 0 |
| TDA | −75.5669534682 | −0.04696588446 | 0 |

Use `mf = dft.RKS(mol, xc='pbe0').PCM()` and `mf.TDDFT` for a hybrid
functional. For GPU4PySCF, create the RHF or RKS object with `.to_gpu()`
before `.PCM()`, import `gpu4pyscf.solvent` and `gpu4pyscf.tdscf`, and
consider `lindep=1.e-22` for small GPU Davidson subspaces. For equilibrium
response pass `equilibrium_solvation=True` and omit the two lines that
change and rebuild the TD solvent.

* `triplet_grad.kernel(td, state)` returns the total gradient. In
  `analyze`, `density` and `difference` are the relaxed spin-summed AO
  densities on the SCF device. The gradient arrays are NumPy arrays.
* `r['cpcm']['gradient']` is the explicit solvent term already included in the
  total. It is the sum of `potential_gradient` and `matrix_gradient`.
  `ground_gradient` is the fixed ground-density part of that sum.
  Compute a solvent shift by subtracting separately converged calculations.
* `cpcm` also records the response regime, the two dielectric constants,
  the discretization, number of retained points, ground-state solvent
  energy and direct transition coupling. `workspace_mb` estimates
  incremental memory, including the surface matrix. The code checks the
  SCF memory limit and, on GPU, available device memory.
* The [TDA gradient and Hessian](M3_TDA_CPCM.md) support either spin.
  Full X/Y response here covers triplet **first** derivatives. A full
  singlet gradient, full-response Hessian and solvent population driver
  are outside this interface.

## Response and cavity motion

[Scalmani et al., JCP 124, 094107 (2006), Eqs. 12–19](https://doi.org/10.1063/1.2173258)
separate the explicit relaxed-density and transition-density terms of
the gradient and give the stationary orbital response. For a closed-shell
singlet reference the two spin components of a triplet transition have
opposite signs. Their scalar transition charge vanishes, including the
$X+Y$ part of the PCM interaction. See also the
[Q-Chem LR-C-PCM discussion](https://manual.q-chem.com/latest/subsec_tddft-cPCM.html)
and [Herbert, Eqs. 5.25–5.26](https://arxiv.org/pdf/2203.06846#page=47)
on linear response and state-specific solvation.

Let $D$ be the ground-state AO density and $R$ the relaxed difference
density. The [response implementation](../electrolites/_td_response.py)
uses both $P=(X+Y)^T$ and $M=(X-Y)^T$ in the orbital adjoint, the
unrelaxed blocks $PP^T+MM^T$ and $-P^TP-M^TM$, and the overlap
derivative. The charge-channel orbital equation contains the **static**
reaction kernel in both regimes. Only the transition kernel would use
the optical dielectric in a non-equilibrium calculation. This distinction
explains the agreement of the two triplet gradients and their difference
from vacuum. The reference field is fixed with respect to the vertical
transition and re-equilibrates at each new geometry.

For the supplied symmetric C-PCM matrix $K$ and negative electronic
surface integrals $B$, write $V_0=V_N+B D$, $V_R=B R$,
$q_i=K^{-1}V_i$ and $f=1-1/\epsilon_{\rm static}$. At fixed AO densities
the explicit solvent Lagrangian and its derivative are

$$
L=-f\left(\tfrac12 V_0^T q_0+V_R^T q_0\right),
$$

$$
L_u=-f\left[(q_0+q_R)^T V_{0,u}+q_0^T V_{R,u}
 -\tfrac12 q_0^T K_u q_0-q_R^T K_u q_0\right].
$$

The [surface derivatives](../electrolites/_tda_cpcm.py) move the nuclei,
AO centers and surface points attached to each atom. $K_u$ includes
the derivative of the switching function in the self term. Setting
`grid_response=False` fixes the KS quadrature only. Surface motion and
the static orbital response remain active. Changing the static dielectric
requires both a new SCF and a new TD solve. After a surface rebuild, the
triplet eigenvector residual alone cannot detect stale reference energies.
Both derivative drivers recompute the static electrostatic energy and
compare it to the SCF record. The absolute tolerance is ten SCF energy
tolerances bounded between 1e−10 and 1e−6 Eh.

The [vacuum restrictions](M3_TRIPLET_GRAD.md#scope-and-equations) on
orbitals, degeneracy and integration still apply. Use a common SWIG or
ISWIG cavity and a differentiable set of retained surface points.
A frozen external field, state-specific PCM, SMD corrections and
geometry-dependent radii require different derivatives. The GPU path
requires the stored cavity factorization. CuPy handles densities, the TD
residual, orbital solve and surface contractions. Nuclear–surface
two-center derivatives use host libcint. GPU4PySCF handles electronic
surface integrals and J/K. Spin derivatives through third order use
the SCF backend's `eval_xc_eff`, subject to its functional support.

## Derivative checks

The [benchmark](../benchmarks/triplet_cpcm.py) rebuilds the SCF, PCM and
TD equations independently at $R\pm h$ and $R\pm h/2$. Each displaced
root is selected by normalized $X+Y$ overlap across the two AO metrics.
All reported errors use $(4g_{h/2}-g_h)/3$ from energies. The separate
field check adds $\pm h z$ to the AO core Hamiltonian and compares
against the contraction with the relaxed total density. These numerical
checks do not enter the analytic implementation.

```bash
python -m benchmarks.triplet_cpcm water-hf-eq water-pbe0-opt --fd all --field --level 0
python -m benchmarks.triplet_cpcm water-hf-opt water-pbe0-eq --state 2 --field --level 0
python -m benchmarks.triplet_cpcm water-cam-opt water-tpss-opt water-tpssh-eq --field --level 0
python -m benchmarks.triplet_cpcm liwater-pbe0-eq liwater-hf-opt --surface SWIG --fd direction --field --level 0
python -m benchmarks.triplet_cpcm water-hf-eq --gpu
python -m benchmarks.triplet_cpcm water-hf-opt water-pbe0-eq --gpu --fast --field
python -m benchmarks.triplet_cpcm water-cam-opt water-tpss-eq --gpu --fast --fd direction --level 0
python -m benchmarks.triplet_cpcm water-hf-opt water-pbe-opt water-pbe0-opt --gpu --fast --iterative --level 0
```

* On CPU, twelve 6-31G controls used 120 retained ISWIG points for water
  and 152 SWIG points for Li⁺···water. They include HF, VWN, PBE, PBE0,
  CAM-B3LYP, TPSS and TPSSh, T₁ and T₂, both dielectric choices and a
  native iterative pure-PBE Casida solve. With steps of 0.001 bohr and
  0.0001 au for the field, the largest errors were 2.4e−10 Eh/bohr
  across 28 nuclear derivatives and 1.5e−9 au across 12 field derivatives.
  HF and PBE0 T₁ include all nine nuclear coordinates. The small level-0
  KS grids serve to test differentiation of the discrete energy.
* [Independent tests](../tests/test_triplet_cpcm.py) also differentiate
  the two scalar factors separately, moving only $V$ or only $K$ at
  fixed densities. Another check compares the explicit term to
  $g(D)+[g(D+R)-g(D-R)]/2$ from PySCF's ground-state PCM gradient.
  Unit dielectric recovers vacuum. A changed optical dielectric leaves
  the triplet unchanged. Changing the static dielectric from 80.151 to
  2 and only rebuilding the surface previously allowed errors up to
  0.00644 Eh/bohr in TDHF and 0.00655 in TDA. The CPU and GPU tests now
  require rejection, including the shared TDA Hessian path.
* The initial seven A100 controls used GPU4PySCF 1.8.1 and CuPy 14.0.1.
  They cover full HF, PBE0, CAM-B3LYP and TPSS, HF TDA, both dielectric
  choices and the charged SWIG example. The maximum GPU–CPU gradient
  difference was below 2.8e−12 Eh/bohr with either restored CPU orbitals
  and amplitudes or independent GPU solves. GPU energy differences
  agreed within 2.2e−10 Eh/bohr and the two field checks within
  1.3e−9 au. The unpatched HF equilibrium example took 33.8 s to solve
  and 6.6 s for the gradient on this small system, versus 0.67 s and
  0.07 s on a single CPU thread. The other six controls enabled the
  optional direct-integral patches with `--fast`. Device compatibility
  is the purpose of this test. These timings include cold starts.
* The default benchmark diagonalizes the small response matrix built
  from the native action. A separate `--iterative` run used native
  GPU4PySCF TDHF, pure-PBE Casida and PBE0 solvers for the center and
  every displaced geometry. The maximum root residual was 2.23e−10 Eh.
  The O y derivative agreed with displaced GPU energies within
  1.23e−10 Eh/bohr and the entire gradient agreed with independent
  CPU solves within 9.18e−12 Eh/bohr. The GPU comparison always uses a
  dense CPU reference. An attempted four-root iterative CPU comparison
  for level-0 PBE0 did not converge all roots at the chosen tolerance.

See the [ORCA 7.0.0 audit](M3_TRIPLET_CPCM_ORCA.md) for the raw
energy versus gradient checks, including predictions for higher roots.

## Native GPU comparison

[The standalone control](../benchmarks/triplet_cpcm_native.py) imports
GPU4PySCF directly. It uses RHF/6-31G, 50 angular directions per sphere,
120 ISWIG points, equilibrium response and 0.001/0.0005 bohr displacements
of water O y. It uses native iterative roots except for the unit-dielectric
TDA control, where Davidson stagnated and the same GPU TDA operator was
diagonalized explicitly.

```bash
python benchmarks/triplet_cpcm_native.py --isolate
```

| Approximation | Native gradient | Native energy slope | Native error | Error with both transition contributions removed |
|---|---:|---:|---:|---:|
| TDHF T₁ | −0.00512978460 | −0.00521283859 | +8.31e−5 | −8.84e−8 |
| TDA T₁ | −0.00274772398 | −0.00283843091 | +9.07e−5 | −8.53e−8 |
| TDHF S₁ | −0.00425112081 | −0.00425105035 | −7.05e−8 | — |
| TDA S₁ | −0.00198589431 | −0.00198582145 | −7.29e−8 | — |

At unit dielectric all four errors are below 6.2e−8 Eh/bohr. In the
installed GPU4PySCF 1.8.1, `solvent/tdscf/pcm.py` omits the triplet
transition charge from the energy response. The gradient path in
`grad/tdrhf.py` still calls `solvent_response` on the symmetric transition
density, and the solvent gradient also contracts `_dmxpy`. The diagnostic
subclasses only a disposable native gradient object. Suppressing just
the former term gives −0.00414617607 for TDHF T₁ and suppressing just
the latter gives −0.00619653553. Removing both gives −0.00521292700.
This supports a spin-cancellation issue in the tested native gradient
path. The production code uses the stationary functional above and does
not modify GPU4PySCF. The default PySCF 2.13.0 PCM TD gradient interface
raises `NotImplementedError`.
