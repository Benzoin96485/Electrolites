# Spin-resolved UHF ADC(2) gradients, dipoles and populations (G12, G15)

`electrolites.uadc_grad.kernel` differentiates the total energy of an
[IP, EA or spin-conserving EE](M1_UADC_GPU.md) state, including
[core ionization](M1_UADC_CVS.md) and [core excitation](M1_UADC_XAS.md).
The result includes relaxed alpha and beta AO densities, a static dipole
and a nuclear gradient for both the state and its matched MP2 reference.
An energy-only ADC(2) calculation suffices. For a spatial RHF reference
see [restricted ADC gradients](M3_RADC_GRAD.md).
For tracked core excitations, Hessians and IR intensities see
[CVS-EE vibrations](M3_ADC_CVS_VIBRATION.md).
The open-shell scope here follows [PySCF UADC](https://pyscf.org/user/adc.html).
[ORCA 7.0 §5.5.4](https://www.faccts.de/docs/orca/7.0/manual/contents/spectroscopyproperties/excitedstates.html#excited-states-with-adc2)
describes its ADC2 module for closed-shell references.

## Amidogen example

```python
from pyscf import gto, scf
from electrolites import uadc_grad, uadc_population
from electrolites.uadc_gpu import UADC
from electrolites.uadc_xas import CVSEE

mol = gto.M(atom="N 0 0 0; H 0 .76 -.5; H .1 -.8 -.45",
            spin=1, basis="sto-3g", verbose=0)
mf = scf.UHF(mol).run(conv_tol=1.e-13, conv_tol_grad=2.e-9)
ip = UADC(mf, method_type="ip", compute_properties=True)
ip.conv_tol, ip.tol_residual = 1.e-12, 1.e-9
ip.kernel(nroots=4)

r = uadc_grad.kernel(ip, index=0, origin="charge")
print(r.energy, r.omega, r.delta_occupations)
print(r.dipole, r.field_derivative, r.relative_dipole)
print(r.gradient, r.relative_gradient)
print(r.analyze(spin_resolved=True)["lowdin"]["delta_spin"])

ion, = uadc_population.solve(ip, relaxed=True)
print(ion.pole_strength)
print(ion.analyze()["lowdin"]["charges"])
print(ion.analyze(relaxed=False)["lowdin"]["charges"])

core = CVSEE(mf, core_orbitals=([0], [0]), compute_properties=False,
             correlate_core=False, include_double_core=False)
core.density_fit("cc-pvdz-ri")
core.conv_tol, core.tol_residual = 1.e-12, 1.e-9
core.kernel(nroots=4)
line = uadc_grad.kernel(core, gradient=False, reference="all-active")
print(line.reference_energy, line.dipole)
attachment, detachment = line.ndo(spin_resolved=True).split()
```

For the IP example the energy change is 0.31588286 hartree and the
electron-count change is $(0,-1)$. The relaxed Löwdin charges on
N, H and H are $(0.429225,0.283284,0.287491)$. The fixed pair gives
$(0.480246,0.258274,0.261480)$. Both analyses give the same ISR pole
strength, 0.97235743.

The small orbital basis illustrates the API. Check the UHF solution,
orbital basis, auxiliary basis and selected core space for physical
calculations. Setting `method_type="ea"` or `"ee"` selects attachment
or neutral excitation. For core ionization use `CVSIP(mf, ncvs=1)`
from `electrolites.uadc_cvs`. The derivative also accepts a solved
PySCF `pyscf.adc.uadc.UADC` parent for IP, EA, EE and native prefix
IP-CVS. On GPU call [`density_fit`](M1_ADC_DF.md) for the correlation
fit independently of the SCF fit. PySCF's CPU solver may inherit a
fit from UHF. Set `adc.density_fit(auxbasis="cc-pvdz-ri")` explicitly
to choose a separate auxiliary basis on CPU.
Use [`adc_charged.solve`](M3_ADC_CVS_IP_WINDOW.md) for selected
IP-CVS holes on either backend, including unequal spin selections.
Use [`adc_ee.solve`](M3_UADC_CVS_EE_WINDOW.md) for the corresponding
neutral UHF core excitations.

## Reading the result

- `energy = reference_energy + omega`, with `reference_energy` equal to
  the UHF energy plus the MP2 correlation energy. For attachment the
  sign of `omega` is $E(N+1)-E(N)$, the negative of the affinity.
  For CVS-EE and CVS-IP, `reference="solver"` matches `correlate_core`. The
  `"all-active"` option restores core pairs to the MP2 reference alone.
  It leaves $\omega$, its derivatives and the selected secular matrix
  unchanged. Explicit frozen orbitals remain excluded from MP2.
- `dm1`, `reference_dm1` and `difference_dm1` are NumPy arrays of
  shape `(2, nao, nao)` in alpha, beta order. Their defining property
  is $dE=\sum_s D_s:dh_s$ for a symmetric perturbation of either
  one-electron Hamiltonian. `total_dm1` sums the state blocks and
  `spin_dm1` subtracts beta from alpha. The overlap traces change by
  `delta_occupations`. Removing a beta electron gives `(0, -1)`.
- `dipole` in $e a_0$ includes nuclear charges. `field_derivative` is
  its negative for the perturbation $+\mathbf F\cdot(\mathbf r-\mathbf o)$
  on each electron and the opposite nuclear term. Moving `origin` by
  $\mathbf s$ shifts a dipole by $-Q\mathbf s$ for charge $Q$. Use a
  point in bohr, `"charge"` or `"mass"`. The default is the coordinate
  origin. `relative_dipole` subtracts `reference_dipole`.
- `gradient` in hartree/bohr is the total nuclear derivative. Its
  negative is the force. `relative_gradient` subtracts
  `reference_gradient` and equals the derivative of $\omega$.
  Set `gradient=False` to omit all three nuclear gradients.
- `ndo(spin_resolved=True)` diagonalizes each spin difference in the
  symmetric orthogonal AO basis. The default diagonalizes the spin
  sum. `analyze(methods=("mulliken", "lowdin", "hirshfeld"))` returns
  atomic charges, spin, changes, attachment and detachment. With
  `spin_resolved=True` it also reports attachment and detachment spin.
  Check Hirshfeld grid convergence separately. Relaxed densities need
  not be positive semidefinite.
- For simultaneous access to fixed-orbital densities and ISR transition
  properties, request full moments and use
  [`uadc_population.solve(adc, relaxed=True)`](M3_UADC_POPULATION.md).
  That interface preserves `fixed_ground` and `fixed_excited` and
  retains the original transition densities, pole strengths and Dyson
  amplitudes. `uadc_grad.kernel` uses no transition moment data.

Indices start at zero. Request a buffer root above the desired state
or group. For a verified UHF neutral CVS window, the solver's first
guard serves as that buffer when the independent count covers at
least the requested tolerance. For a complete group within
`degeneracy_tol=1.e-7` hartree
between successive roots, set `group_degenerate=True` to differentiate
the arithmetic mean. For example, the two degenerate IP partners of a
closed-shell limit give $(-1/2,-1/2)$ for the mean electron change.
The inverse square root of the Gram matrix gives a basis-independent
projector on that subspace. In charged sectors we verify that the
compressed alpha projector $V^T P_\alpha V$ is idempotent. This
rejects incomplete mixtures of spin partners even if their total
electron counts happen to be integers. Individual slopes at degeneracies can
depend on the perturbation direction. The [matrix derivative](M3_ADC_DEGENERATE.md)
gives these slopes for a specified tangent. A search can still miss a lower
state. Vary the number of roots and inspect `indices` and `gap` along
a path. Spin labels describe particle counts and $M_s$. Examine the
quality of the reference because [charged](https://doi.org/10.1063/5.0097333)
and [neutral](https://doi.org/10.1063/5.0207684) UHF ADC states can
have substantial spin contamination.

## Spin-block derivation

We differentiate $E_{\rm UHF}+E_{\rm MP2}+v^T M v$ in the orthonormal
UADC configuration basis. The eigenvector derivative cancels by
stationarity. See [Rehn et al., charged ADC](https://doi.org/10.1021/acs.jpca.4c04435),
[Rehn and Dreuw, neutral ADC](https://doi.org/10.1063/1.5085117)
and [Brumboiu et al., CVS](https://doi.org/10.1063/5.0058221) for
the energy Lagrangian and its constraints. The spin weights and signs
below follow the PySCF 2.13 vector packing.

Write $(ia|jb)_{st}=w^{st}_{ijab}$ for spin $s$ on the first pair
and $t$ on the second. Define

$$
g^{st}_{ijab}=w^{st}_{ijab}-\delta_{st}w^{st}_{ijba},\qquad
T^{st}_{ijab}=g^{st}_{ijab}/\Delta^{st}_{ijab},\qquad
\Delta^{st}_{ijab}=\epsilon_i^s+\epsilon_j^t-\epsilon_a^s-\epsilon_b^t .
$$

The opposite-spin permutation with exchanged particles contributes
a second identical contraction, so $m_{st}=2-\delta_{st}$. In the
stored ordering $X^{ts}_{jiba}=X^{st}_{ijab}$. Same-spin doubles are
antisymmetric in holes and particles separately. Denote the orthogonal
projection onto those tensor symmetries by $\Pi$.

For IP the singles are $y_i^s$, with $H_s=y^s(y^s)^T$ and $P_s=0$.
For EA the singles are $y_a^s$, with $P_s=y^s(y^s)^T$ and $H_s=0$.
For EE use $Y^s_{ia}$, $H_s=Y^s(Y^s)^T$ and $P_s=(Y^s)^TY^s$.
The first-order spin sums are

$$
\begin{aligned}
L_{\rm IP}^{(1)} &=-2\sum_{st} d^{st}_{ajk} y_i^t (ja|ki)_{st},\\
L_{\rm EA}^{(1)} &= 2\sum_{st} d^{st}_{icb} y_a^t (ic|ab)_{st},\\
L_{\rm EE}^{(1)} &=\sum_{st}Y^s_{ia}Y^t_{jb}
  [(ia|jb)_{st}-\delta_{st}(ij|ab)_{ss}]\\
 &\quad+2\sum_{st} d^{st}_{ijab}
 [Y^s_{ic}(jb|ca)_{ts}-Y^s_{ka}(jb|ik)_{ts}] .
\end{aligned}
$$

Repeated orbital labels are summed within the indicated spin blocks.
The IP and EA $d^{st}$ labels use spin order $(s,s,t)$, with EA's last
two axes exchanged from PySCF storage. At zeroth order insert the Fock
matrix on each particle slot with positive sign and each hole slot with
negative sign. In the expanded charged doubles use weight $1/2$ for
same spin and $1$ for mixed spin. For the EE doubles the weight is
$m_{st}/4$ per ordered block.

Write $Z^t_{jb}(X)=\sum_{s,ia}Y^s_{ia}X^{st}_{ijab}$. The second-order
form, including the MP2 reference, is $\sum_{st}g^{st}:B(T)^{st}$ with

$$
B(X)^{st}_{ijab}=\Pi\left[
\tfrac{m_{st}}4 X^{st}_{ijab}
-\tfrac{m_{st}}2\left(H^s_{ik}X^{st}_{kjab}+P^s_{ac}X^{st}_{ijcb}\right)
+Y^s_{ia} Z^t_{jb}(X)\right].
$$

The last term is present only for EE. On the physical tensor space
this map is symmetric. The MP1 constraint $\lambda:(g-\Delta T)$
gives $\lambda=B(g)/\Delta$ with the same mask as $T$. The explicit
integral derivative is $B(T)+\lambda$ before undoing antisymmetry
and spin-pair compression. The Fock derivatives include the symmetric
parts of $-2\sum_{t,jab}\lambda^{st}_{ijab}T^{st}_{kjab}$ in occupied
space and $+2\sum_{t,ijb}\lambda^{st}_{ijab}T^{st}_{ijcb}$ in virtual
space. When the MP2 and CVS amplitude masks differ, the first term in
$B$ uses its own all-active amplitude equation and adjoint.

Let $X_s$ be the orbital derivative of the explicit ERI term under
$dC_s=C_s U_s$, and $D_s$ the Fock derivative beyond UHF. For
canonical rotations between frozen/active or selected/other occupied
spaces replace $D^s_{pq}$ by
$(X^s_{qp}-X^s_{pq})/[2(\epsilon_p^s-\epsilon_q^s)]$.
Within invariant blocks the Fock derivative applies even for degenerate
orbital energies. Define $A_s=C_sD_sC_s^T$ and
$V_s[D]=C_s^T(J[A_\alpha+A_\beta]-K[A_s])C_s$. The two spin sectors
are coupled in the single linear system

$$
(\epsilon_a^s-\epsilon_i^s)D^s_{ai}+V_s[D]_{ai}
=-(X^s_{ai}-X^s_{ia})/2,\qquad D^s_{ia}=D^s_{ai}.
$$

Then $Q_s=X_s+2\epsilon^sD_s+2V_s[D]P_{\rm occ}^s$ must be symmetric.
The density correction is $A_s$. The energy-weighted correction for
the negative overlap derivative is $\sum_s C_s(Q_s+Q_s^T)C_s^T/4$.
Nuclear derivatives add the UHF gradient, one-electron and overlap
terms, the linearized J/K derivative and the explicit ERI contraction.
Correlation fitting differentiates both three-center terms and the
inverse Coulomb metric.

## Limits and data placement

Use a stable, tightly converged, real, complete canonical UHF reference
with occupied-first ordering in both spin spaces. Each spin needs an
active occupied and virtual MO. The implementation covers all-electron
molecules in vacuum with the standard field-free nuclear Hamiltonian.
Use full J/K, a full-rank correlation metric and spherical Gaussians for
fitting. ECPs, ghost atoms, X2C, ROHF and spin-flip states are outside
this implementation. Frozen and selected core projectors must stay
separated by at least $10^{-7}$ hartree from the complementary orbitals
of that spin. Avoid following a derivative across a change of reference
or orbital selection.

The code checks MP1 amplitudes, selected-space residuals, energy
reconstruction, both spin traces, orbital stationarity and the true
residual of the coupled Z equation. Inspect `root_residual`,
`density_error` (energy reconstruction in hartree), `orbital_residual`
and `z_residual`. GPU calculations build spin-block adjoints and solve
the coupled response on device. Conventional explicit two-electron
derivatives use the shared host packed AO contractor, with quartic
memory. The fitted GPU path uses device three-index and metric
derivatives, with storage proportional to MO pairs times auxiliary
functions plus the ADC tensors. The OVVV derivative is emitted in
occupied slabs. Molecular gradient arrays and `uadc_grad` partitions
are returned on the host.

## Independent checks

Run from the repository root with a single BLAS and OpenMP thread.

```bash
python -m pytest -q tests/test_uadc_grad.py
python -m benchmarks.uadc_grad --native
python -m benchmarks.uadc_grad --cpu-only
python -m benchmarks.uadc_grad --matrices --cpu-only
python -m pytest -q tests/test_uadc_grad_gpu.py
python -m benchmarks.uadc_grad
python -m benchmarks.uadc_grad --matrices
python -m benchmarks.uadc_grad --molecular --cartesian
```

The last four commands require CUDA. The final one also requires adcc.
Set `--workers N` to split its molecular differences over CPU processes.
The default is one process outside Slurm or up to four within the
task's CPU allocation.
The [benchmark](../benchmarks/uadc_grad.py) reoptimizes UHF at each
perturbed point. The small controls diagonalize explicit spin IP,
particle-hole dual EA and determinant EE matrices on the host. They use
NH₂ (doublet) and CH₂ (triplet) in STO-3G with asymmetric frozen lists.
The fitted cases use cc-pVDZ-JKFIT for J/K or cc-pVDZ-RI for correlation.
All four combinations appear on GPU. The 64 GPU cases include all four
choices of `correlate_core` and `include_double_core` in CVS-EE.
The 24 PySCF CPU cases cover IP, EA, EE and prefix IP-CVS. PySCF can
inherit an SCF fit, so the CPU controls use three fit combinations.

Maximum absolute errors against fourth-order central differences for
both state and reference on an A100-SXM4-40GB node, in atomic units,
are shown below. Each direction combines all three field components,
all nuclear coordinates or arbitrary symmetric alpha and beta AO
potentials, respectively.

| Solver | Field | Geometry | Spin-dependent potential |
|---|---:|---:|---:|
| CPU | 1.97e−9 | 1.34e−8 | 5.17e−8 |
| GPU | 1.99e−9 | 1.33e−8 | 5.18e−8 |

The [CPU tests](../tests/test_uadc_grad.py) also lift a threefold
degenerate helium EE line with a spin-dependent potential and compare
its mean slope with perturbed determinant energies. A separate test
rejects freezing just one alpha orbital of the degenerate p shell.
The [GPU tests](../tests/test_uadc_grad_gpu.py) include HCO/6-31G
with oxygen 1s frozen and carbon 1s selected for CVS-IP. The fitted
analytic gradient and spin-density contractions agree with perturbed
PySCF energies within 3e−7 atomic units. Other tests check a zero MP2
correlation space, different alpha and beta core selections, Cartesian
d functions and the closed-shell limits of all five sectors.

### Spin densities from individual AO perturbations

`--matrices` reconstructs every independent element of each spin
density for the frozen NH₂ cases with conventional UHF. The source
is one on an AO diagonal or one half on each of two symmetric
off-diagonal entries, in just one spin channel. The two $7\times7$
blocks require 56 directions and 224 reoptimized UHF points. The
step is 0.00075 hartree. Ten initial solves missed the requested UHF
gradient tolerance of 2e−9. The benchmark warns on a failed trial and
continues from that point's own density with a longer DIIS history
and unchanged thresholds.

The host reference uses a Cholesky AO basis for signed natural
difference occupations and explicit AO block traces for atomic
populations. Both spin-resolved and spin-summed attachment and
detachment are checked. Across eight CPU and ten GPU cases with
conventional or fitted correlation, the largest errors in the state and reference
AO matrices were 5.05e−8 and 1.88e−9. The signed occupations agreed
within 3.51e−8 and all Mulliken and Löwdin charges, spins, attachment
and detachment populations within 5.69e−8.

### All-electron NH₂ in cc-pVDZ

The Cartesian benchmark uses the example geometry, full conventional
UHF with $\langle S^2\rangle=0.75599008$, no frozen orbitals and
nitrogen 1s selected for CVS. The independent references use PySCF
2.13.0 for charged states and [adcc](https://adc-connect.org/) 0.17.0
for neutral states. For fitted ADC, both external programs receive the
same independently reconstructed AO interaction from cc-pVDZ-RI.
Only the post-SCF interaction changes. The dipole origin is
$(0.23,-0.31,0.47)$ bohr. All table entries are in atomic units for
the first state in each sector. The two gradient columns give the
nitrogen $z$ component for conventional and fitted correlation.

| Sector | $\omega$ | $\mu_z$ | $dE/dz_N$ | Fitted $dE/dz_N$ |
|---|---:|---:|---:|---:|
| IP | 0.38807147 | −0.97924516 | −0.10152044 | −0.10151428 |
| EA | 0.04525868 | −0.00335446 | −0.17878167 | −0.17877949 |
| CVS-IP | 15.00328348 | −1.44654992 | −0.10829134 | −0.10829057 |
| EE | 0.05990949 | −0.37349789 | −0.06794324 | −0.06794751 |
| CVS-EE | 14.61641370 | −0.78283236 | −0.07738348 | −0.07739022 |
| CVS-EE all-active MP2 | 14.61641370 | −0.78308165 | −0.07657849 | −0.07658528 |

For each row, each correlation treatment and both the state and its
reference, the benchmark checks three field components, nine Cartesian
coordinates and one spin-dependent potential. Over these 312 slopes
the largest discrepancies are 2.88e−8, 6.08e−9 and 4.99e−9 in the
three categories. The finite-difference steps are 0.0003 for the
field and spin probe and 0.0005 bohr for nuclear motion. The largest
selected residual is below 5.73e−10 and the nearest computed root in
any sector is more than 0.0407 hartree away.

### UMP2 response tolerance

For the example NH₂ geometry, `--native` compares the reference
derivatives with PySCF 2.13.0. The conventional entry is the nitrogen
$z$ derivative. The fitted entry is the alpha AO density at zero-based
indices (1,1), using conventional UHF. Finite differences here are
sixth order with step 0.001 in atomic units. The final column uses
fresh PySCF UMP2 or DFUMP2 energies.

| Quantity | PySCF default | PySCF tighter | Analytic here | Energy slope |
|---|---:|---:|---:|---:|
| Conventional gradient | −0.249931645980 | −0.249931921351 | −0.249931921354 | −0.249931920630 |
| Fitted density | 0.889529420807 | 0.889530650274 | 0.889530650274 | 0.889530650232 |

Changing only the PySCF Krylov linear-dependence cutoff to $10^{-26}$
in this comparison reduced the maximum discrepancies across the
gradient and density arrays to $1.93\times10^{-10}$ and
$2.14\times10^{-12}$. The benchmark confines this change to the
reference comparison. The production calculation uses its own
residual check. See also the independent determinant tests for
the [PySCF packed-axis case](M1_UADC_GPU.md#pyscf-2130-packed-axis-ambiguity)
with full active CH₂, including the `OVvv` shape `(3, 4, 3)`.
