# Relaxed RHF ADC(2) densities, dipoles and gradients (G12, G15)

`electrolites.radc_grad.kernel` differentiates the total energy of an
isolated IP or EA doublet, an EE singlet, or a complete group of such
states. [CVS-IP and CVS-EE](M1_RADC_CVS.md) preserve the input solver's
core selection and permitted double excitations. By default they also
preserve its ground-state correlation space. All quantities are in
atomic units. A single call returns the state, its MP2 reference, and
their differences.
For unrestricted spin densities and derivatives see [UADC gradients](M3_UADC_GRAD.md).
For [directional splittings](M3_ADC_DEGENERATE.md), compute the full
derivative matrices of an isolated degenerate group.
For a geometry path, a centroid Hessian and isotope spectra of a
core excitation see [CVS-EE vibrations](M3_ADC_CVS_VIBRATION.md).

## Water example

```python
from pyscf import gto, scf
from electrolites import radc_grad
from electrolites.adc_gpu import RADC
from electrolites.radc_cvs import CVSEE

mol = gto.M(atom="O 0 0 0; H 0 .8 .4; H .2 -.78 .52",
            basis="cc-pvdz", verbose=0)
mf = scf.RHF(mol).run(conv_tol=1.e-13, conv_tol_grad=2.e-9)

ip = RADC(mf, method_type="ip", frozen=[0])
ip.compute_properties = False
ip.conv_tol, ip.tol_residual = 1.e-12, 1.e-9
ip.kernel(nroots=4)
state = radc_grad.kernel(ip, index=0, origin="charge")
print(state.energy, state.omega, state.gap)
print(state.dipole, state.field_derivative)
print(state.gradient, state.relative_gradient)
print(state.analyze()["lowdin"]["delta_charges"])

ee = CVSEE(mf, core_orbitals=[0], correlate_core=False,
           include_double_core=False).density_fit("cc-pvdz-ri")
ee.conv_tol, ee.tol_residual = 1.e-12, 1.e-9
ee.kernel(nroots=4)
core = radc_grad.kernel(ee, gradient=False)
print(core.dipole, core.reference_dipole, core.relative_dipole)
attachment, detachment = core.ndo().split()
all_occ = radc_grad.kernel(ee, reference="all-active")
print(all_occ.reference_energy, all_occ.gradient)
```

For valence EA and EE choose `method_type="ea"` and `"ee"` respectively.
The [correlation fit](M1_ADC_DF.md) on the GPU solver is independent of
any SCF J/K fit. On CPU pass the parent `pyscf.adc.radc.RADC` after
`kernel` for IP, EA, EE or prefix IP-CVS. PySCF may inherit the SCF fit.
Set `a.density_fit(auxbasis="cc-pvdz-ri")` explicitly for a separate fit.
For nonprefix IP-CVS on either backend, pass the parent returned by
[`adc_charged.solve`](M3_ADC_CVS_IP_WINDOW.md).
For neutral core singlets on CPU or GPU, pass the parent returned by
[`adc_ee.solve(mf, 4, ncvs=1, auxbasis="cc-pvdz-ri")`](M3_ADC_CVS_SOC.md).
`reference_fitted`, `correlation_fitted` and `backend` record the choices.
The derivative itself needs only energies, vectors and MP1 amplitudes.

* `energy = reference_energy + omega` with
  `reference_energy = E(RHF) + E(MP2 correlation)`. The EA sign is
  $E(N+1)-E(N)$, the negative of the affinity. In CVS calculations
  with `correlate_core=False` the default `reference="solver"` excludes
  core pairs from MP2. Choose `reference="all-active"` to restore
  those pairs in the reference **only**. Explicitly frozen orbitals
  stay frozen. This changes total and reference energies and derivatives
  together, leaving excitation or ionization energies, relative
  derivatives and difference densities unchanged. The result records
  `reference_mode`.
* `gradient` is the derivative with respect to nuclear positions in
  hartree/bohr. Forces have the opposite sign. `relative_gradient`
  subtracts `reference_gradient` to give the derivative of $\omega$.
  With `gradient=False`, all three nuclear derivatives are `None`.
* `dm1` is the derivative with respect to a symmetric one-electron
  perturbation in the AO basis. It includes the MP1 amplitude and
  canonical RHF responses. Its overlap trace is $N-1,N+1,N$ for
  IP, EA and EE. These spin sums are independent of the doublet member.
  `difference_dm1` subtracts `reference_dm1`. The relaxed matrix can have
  occupations outside [0,2]. For fixed-orbital ISR populations, individual
  spin components or Dyson orbitals see [adc_population](M3_RADC_CHARGED.md).
* For an applied field $\mathbf F$ add $+\mathbf F\cdot(\mathbf r-
  \mathbf o)$ to the electronic Hamiltonian and the opposite signed
  nuclear term. The total derivative is `field_derivative = -dipole`.
  Shifting `origin` by $\mathbf s$ shifts `dipole` by $-Q\mathbf s$
  for molecular charge $Q$. Supply a point in bohr, `"mass"` or
  `"charge"`. The default is the coordinate origin.
* `ndo()` diagonalizes the relaxed difference in an orthogonal AO basis.
  `analyze(methods=("mulliken", "lowdin", "hirshfeld"))` returns charges,
  charge differences and attachment/detachment populations. Only the
  first two partitions are computed by default. Check numerical grid
  convergence for Hirshfeld.

Use zero-based indices and compute at least one additional root above
the desired state or multiplet. By default adjacent energies within
`degeneracy_tol=1.e-7` hartree form a cluster. With
`group_degenerate=True` the derivative is that of its arithmetic mean.
Individual gradients at exact degeneracy can be direction dependent.
The solver cannot detect a missing lower state in a Davidson search.
Inspect the spectrum and `indices`, repeat with more roots, and track
orbital character along a path. `gap` measures separation from other
returned roots. The code checks the selected residual in the actual
space, the MP1 equation, electron number, energy reconstruction and
orbital stationarity. Check `root_residual`, `density_error` (energy
reconstruction in hartree), `orbital_residual` and `z_residual` before
using sensitive derivatives.

## Derivation in spatial orbitals

The amplitude, orbital and overlap constraints are those of the
[ADC gradient Lagrangian](https://doi.org/10.1063/1.5085117).
See also the [IP/EA supporting information](https://acs.figshare.com/articles/journal_contribution/27103187)
and the [core-excited gradient derivation](https://doi.org/10.1063/5.0058221).
The following form differentiates the PySCF spatial ADC matrix directly.

Let $g_{ijab}=(ia|jb)$, $\Delta_{ijab}=\epsilon_i+\epsilon_j-
\epsilon_a-\epsilon_b$, and $t=g/\Delta$. Set excluded occupied pairs
to zero in $t$ and in the adjoint below. Write $S=2-P_{ab}$ for
exchange of the last two labels and $\Pi X_{ijab}=(X_{ijab}+
X_{jiba})/2$. Each vector has singles $y$ and doubles $d$. The metric
dual of $d$ is $\bar d$. Normalize with $y:y+\bar d:d=1$. For
groups apply the symmetric inverse square root of the full metric Gram
matrix and average the quadratic forms. The metric is independent of
the perturbation, so stationarity of this Rayleigh quotient removes
the need for derivatives of eigenvectors.

| Sector | Singles | Doubles | Dual | Hole matrix $H$ | Particle matrix $P$ |
| --- | --- | --- | --- | --- | --- |
| IP | $y_i$ | $d_{ajk}$ | $(2-P_{jk})d$ | $yy^T$ | 0 |
| EA | $y_a$ | $d_{ibc}$ | $(2-P_{bc})d$ | 0 | $yy^T$ |
| EE | $y_{ia}$ | $d_{ijab}=d_{jiba}$ | $Sd/2$ | $yy^T$ | $y^Ty$ |

At zeroth order insert the Fock matrix on each particle slot with
positive sign and on each hole slot with negative sign, contracting
with the metric dual. Include the off-diagonal elements within occupied
and virtual spaces when differentiating. The first-order terms are

$$
\begin{aligned}
L_{\rm IP}^{(1)} &=-2 y_i \bar d_{ajk} (ja|ki),\\
L_{\rm EA}^{(1)} &= 2 y_a \bar d_{ibc} (ic|ab),\\
L_{\rm EE}^{(1)} &= y_{ia} y_{jb} [2(ia|jb)-(ij|ab)] \\
 &\quad +4\bar d_{ijab}[ y_{ic}(jb|ca)-y_{ka}(jb|ik)] .
\end{aligned}
$$

Repeated labels are summed. Write the second-order scalar including
the reference as $g:[St+B(t)]$, where

$$
B(X)_{ijab}=\Pi\left[-H_{ik}(SX)_{kjab}
-P_{ac}(SX)_{ijcb}+S(y_{ia} z_{jb})\right],\qquad
z_{jb}=y_{ia}(SX)_{ijab}.
$$

The last term occurs only for EE. This map is symmetric on tensors
with pair symmetry. Adding $\lambda:(g-\Delta t)$ gives
$\lambda=[Sg+B(g)]/\Delta$. The explicit derivative with respect
to $g$ is $St+B(t)+\lambda$. The extra Fock derivatives are the
symmetric parts of $-2\lambda_{ijab}t_{kjab}$ and
$+2\lambda_{ijab}t_{ijcb}$, for occupied and virtual blocks.
The matched MP2 reference sets every eigenvector contribution to zero.
For the all-active reference with uncorrelated core holes, keep the
masked $t$ for $B(t)$ and its masked adjoint $B(g)/\Delta$. Add the
independent reference $g:St_{\rm ref}$ with $t_{\rm ref}=g/\Delta$
on the entire active space and adjoint $St_{\rm ref}$. Each amplitude
contracts only with its own adjoint for the Fock derivatives.
Contracting each Fock and ERI derivative with its original integral
recovers the correlation energy plus $\omega$ by homogeneity.

Let $X$ denote the orbital derivative from the explicit two-electron
tensor with $C'=CU$ and $D$ the Fock derivative beyond RHF. For
rotations across frozen/active and core/valence partitions impose
$D_{pq}=(X_{qp}-X_{pq})/[2(\epsilon_p-\epsilon_q)]$. Within each
invariant block the above Fock derivative already applies, even for
degenerate orbital energies. Define
$V[D]=C^T(J-K/2)[CDC^T]C$. Solve the occupied-virtual equation

$$
(\epsilon_a-\epsilon_i)D_{ai}+2V[D]_{ai}
=-(X_{ai}-X_{ia})/2,\qquad D_{ia}=D_{ai}.
$$

Then $Q=X+2\epsilon D+4V[D]P_{\rm occ}$ must be symmetric.
The density correction is $CDC^T$ and the energy-weighted correction
for the negative overlap derivative is $C(Q+Q^T)C^T/4$.
The nuclear derivative combines the RHF gradient, these one-electron
and overlap terms, the J/K derivative linear in the correction, and
the explicit ERI derivative. In a fit $bJ^{-1}b^T$ both three-center
factors and $dJ^{-1}=-J^{-1}(dJ)J^{-1}$ contribute.

## Computational limits

Use a stable, tightly converged, real, complete, occupied-first
canonical RHF reference for an all-electron molecule in vacuum.
Use spherical Gaussians for either density fit. The nuclear derivative
assumes the standard field-free Hamiltonian. ECPs, ghost atoms, Coulomb-only fitting and
rank-truncated correlation metrics are outside this implementation.
Frozen occupied and virtual selections may be noncontiguous. Projectors
that split a nearly degenerate orbital space (below $10^{-7}$ hartree)
are rejected. A nonconverged response or singular partition requires
reconsidering the reference or selected space.

GPU runs form the ADC response densities and solve the RHF response
on device. Conventional explicit ERI gradients use the shared packed
AO derivative contractor on the host, with quartic memory. Fitted GPU
runs form three-index adjoints and contract three-center and metric
derivatives on device. The fit still needs MO-pair times auxiliary
storage and dense ADC doubles. The explicit OVVV adjoint is emitted in
occupied slabs. Returned arrays and atomic partitions are on the host.
State and MP2 response equations are solved separately.

## Reproducing the comparisons

```bash
python -m pytest -q tests/test_radc_grad.py tests/test_radc_grad_gpu.py
python -m benchmarks.radc_grad --cpu-only
python -m benchmarks.radc_grad
python -m benchmarks.radc_grad --published
python -m benchmarks.radc_grad --diagnose
python -m benchmarks.radc_grad --molecular --cartesian
```

The CPU suite includes independent finite derivatives of PySCF
Rayleigh quotients for arbitrary vectors. It changes the full Fock
blocks and the two-electron integrals and rediagonalizes degenerate
orbital blocks at every stencil point. Other tests check NDO
reconstruction, origin shifts, invariance to nonorthogonal changes of
basis in complete clusters, and translation and torque sum rules.
The device tests prevent host or conventional fallback on a fitted
calculation.

For asymmetric water/STO-3G the benchmark reoptimizes RHF and rebuilds
spin-orbital or singlet-projected determinant matrices at each of four
stencil points. It uses an independent AO correlation fit. Across 12
CPU and 44 A100 cases the largest errors for state **or reference** were
$1.72\times10^{-8}$ a.u. for static fields, $5.59\times10^{-9}$
hartree/bohr for atomic displacements and $2.26\times10^{-8}$ a.u.
for arbitrary symmetric one-body perturbations. The device cases cover
all four combinations of the two fits and all combinations of
`correlate_core` and `include_double_core`. The three occupied, two
virtual case gives packed OVVV shape (3,2,3). PySCF 2.13's CPU EA
unpacker mistakes the leading dimension for the packed axis here.
The device tests exercise this case explicitly. CPU valence determinant
comparisons freeze a further occupied orbital.

The `--molecular` comparison requires adcc. It uses CPU unrestricted
ADC for IP and EA, native restricted IP-CVS and adcc for EE and CVS-EE.
For fitted correlation the independent AO fit is supplied to all three.
With adcc 0.17.0 the public MP2 correction includes core-core and
core-valence pairs even for CVS. The comparison contracts just the OOVV
term for the matched uncorrelated-core ground state. The optional
`--cartesian` flag checks all three field directions and all nine
nuclear coordinates, keeping the spherical cc-pVDZ basis throughout.
Across five sectors, two integral choices and both reference and
state energies, the largest errors on A100 were $5.16\times10^{-8}$
a.u. for field derivatives and $3.84\times10^{-8}$ hartree/bohr
for nuclear derivatives. The largest ADC residual was
$8.63\times10^{-11}$ hartree.

### Core-excited reference convention

The optional `python -m benchmarks.radc_grad --published-cvs` requires
adcc and the [authors’ cvs-adc-grad package](https://gitlab.com/iubr/cvs-adc-grad)
on `PYTHONPATH`. Run from scratch storage since the external packages
can create local timing files. This check uses conventional RHF water,
`CVSEE(..., correlate_core=False, include_double_core=False)`, and
both MP2 reference choices. The external program uses the all-active
reference with the core-restricted excitation matrix. On each
coordinate we recompute both adcc energies for a fourth-order central
difference with spacing 0.0005 bohr. The coordinate of largest
disagreement with the authors’ analytic result is checked again with
a sixth-order stencil and spacing 0.001 bohr.

The largest discrepancies to the adcc differences, over all axes and
both references, were $2.33\times10^{-9}$ and $3.85\times10^{-8}$
hartree/bohr for STO-3G and cc-pVDZ, respectively. The excitation
energies agreed within $9\times10^{-13}$ hartree. The following
all-active derivatives illustrate a remaining difference with
`adc_gradient.gradient.compute_ao` in the external code.

| Basis, coordinate | Here | adcc, order 4 | adcc, order 6 | External analytic |
| --- | ---: | ---: | ---: | ---: |
| STO-3G, O y | −0.0792881554 | −0.0792881566 | −0.0792881570 | −0.0792851252 |
| cc-pVDZ, second H y | +0.0656277108 | +0.0656277420 | +0.0656277332 | +0.0656261150 |

Comparing to the solver-matched reference would give much larger
differences of $2.73\times10^{-5}$ and $5.94\times10^{-4}$
hartree/bohr. The smaller residual discrepancy with the all-active
reference is unresolved. The check uses the independently differentiated
adcc energies as the numerical criterion and reports the external
analytic deviation separately.

### Charged diatomic benchmarks

`--published` uses the 1.3 Å distances and the 0.001 Å sixth-order
stencil of [Rehn et al., SI p. 9, Eq. (14) and Tables 1–3](https://ndownloader.figshare.com/files/49410548#page=9).
The values below are total derivatives along increasing bond length
in hartree/bohr. Degenerate entries are centroids.

| System | IP | EA | Published IP | Published EA |
| --- | ---: | ---: | ---: | ---: |
| LiH, STO-3G | −0.08976170 | −0.06581230 | −0.08976170 | −0.06581230 |
| NO⁺, 6-31G, lowest | +0.08023327 | −0.00676811 | −0.10577807 | −0.00676818 |
| NO⁺, 6-31G, next IP pair | −0.10577814 | | | |
| NaF, spherical cc-pVDZ | −0.68235520 | −0.90048865 | −0.67961430 | −0.89761843 |
| NaF, Cartesian cc-pVDZ | −0.67961430 | −0.89761843 | −0.67961430 | −0.89761843 |

`--diagnose` independently diagonalizes the spin-orbital IP matrix for
NO⁺. It finds a doublet at $1.01006300$ hartree and a degenerate pair
of doublets at $1.06188231$ hartree. Sixth-order differences of both
branches agree with the analytic derivatives within
$7.81\times10^{-9}$ hartree/bohr. A one-root PySCF search converges
to the higher pair. Its slope matches the reported first ionization.
This is a reason to inspect extra roots and spin character.
For NaF the SI table does not specify the d-shell convention.
Cartesian functions reproduce both tabulated slopes to the printed
precision. The spherical values also agree with independent numerical
derivatives in the corresponding basis. Over the eight lowest charged
states in the four setups the largest CPU–A100 discrepancy is
$8.14\times10^{-11}$ hartree/bohr and the largest deviation from
sixth-order differences is $4.48\times10^{-8}$ hartree/bohr.

For LiH the MP2 reference gradient is −0.06520130365 hartree/bohr.
Independent sixth-order differences agree within $2.2\times10^{-10}$.
PySCF 2.13's default Krylov cutoff gives −0.06520127594. Reducing
`lindep` to $10^{-26}$ only in the comparison test recovers the
reference value. The production solver checks its own residual.
