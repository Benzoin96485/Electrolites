# CASSCF linear response: MC-RPA and MC-TDA

Roadmap H12. `electrolites/mcrpa.py` computes excitation energies, transition
moments, natural transition orbitals (NTOs) and dipole polarizabilities from
the orbital and configuration rotations of one CASSCF state. It is
experimental.

## Usage

```python
from pyscf import gto, scf, mcscf
from electrolites import mcrpa

mol = gto.M(atom='O 0 0 0.1; H 0 0.76 -0.48; H 0.1 -0.75 -0.5', basis='def2-svp')
mf = scf.RHF(mol).run(conv_tol=1e-12)
mc = mcscf.CASSCF(mf, 6, 8)
mc.conv_tol_grad = 1e-5
mc = mcrpa.refine(mc.run())                 # Newton steps to a gradient of 1e-8

r = mcrpa.run(mc, nstates=6)                # tda=True gives MC-TDA
print(r['energy'], r['f_length'], r['f_velocity'], r['converged'])
weights, hole, particle = r['response'].nto(r, state=1)
gamma = r['response'].transition_dm(r, state=1)
alpha = mcrpa.polarizability(mc, omega=0.05)

core = mcrpa.run(mc, nstates=6, core=[0])   # core window, no CI response
trip = mcrpa.run(mc, nstates=3, triplet=True)
```

`refine` returns a copy. Energies are in Eh, moments and polarizabilities in
atomic units, states are numbered from one. `Response(mc).dense()` returns the
full $A$ and $B$ matrices for small cases, and `run(..., dense=True)` uses them.

## Equations

The response vector contains orbital excitations $q^\dagger_{pq}=E_{pq}$
(inactive to active, inactive to virtual, active to virtual) and state
transfer operators $R^\dagger_n=|n\rangle\langle 0|$ in the active space:

$$
\begin{pmatrix}A&B\\B&A\end{pmatrix}\begin{pmatrix}X\\Y\end{pmatrix}
=\omega\begin{pmatrix}\Sigma&0\\0&-\Sigma\end{pmatrix}\begin{pmatrix}X\\Y\end{pmatrix},
\qquad O^\dagger=\sum_i\left(X_iQ_i^\dagger-Y_iQ_i\right),\quad Q\in\{q,R\}.
$$

Here
$A_{ij}=\langle0|[Q_i,[H,Q_j^\dagger]]|0\rangle$,
$B_{ij}=-\langle0|[Q_i,[H,Q_j]]|0\rangle$ and
$\Sigma_{ij}=\langle0|[Q_i,Q_j^\dagger]|0\rangle$. The orbital-CI block of $B$
uses the order $-\langle0|[[q_i,H],R_n]|0\rangle$, which makes $B$ symmetric.

The iterative solver does not form $A$ and $B$. $A+B$ and $A-B$ are the second
derivatives of the CASSCF energy for real and for imaginary rotations,
$E=E_0+z^T(A\pm B)z$. For a rotation matrix $\mathcal X$ (antisymmetric for
$s=+1$, symmetric for $s=-1$) the active two-body exchange term is

$$
\sum \mathcal X_{pm}\mathcal X_{qr}(pn|qs)\left(\Gamma_{mnsr}+s\,\Gamma_{mnrs}\right),
$$

and an antisymmetric first-order density has no Coulomb term. For
singlet-to-triplet response the two-body density in this term is
$\Gamma^{\alpha\alpha}+\Gamma^{\beta\beta}-\Gamma^{\alpha\beta}-\Gamma^{\beta\alpha}$,
the first-order Coulomb term vanishes, and the CI coupling uses
$E^\alpha_{tu}-E^\beta_{tu}$ for the rotated electron.

**Metric and redundancy.** $\Sigma$ is 2 for inactive-virtual, $D_{tu}$ for
active-virtual and $2\delta_{tu}-D_{tu}$ for inactive-active rotations. The
trial vectors use natural active orbitals scaled by $\Sigma^{-1/2}$. Rotations
with a metric eigenvalue below `metric_tol` (1e-8) are removed.
Active-active rotations are not part of the space. Determinant vectors are
projected on the target total spin and orthogonal to the reference.

**Solver.** One orthonormal basis represents $X+Y$ and $X-Y$. Each cycle
solves the small paired problem and adds the preconditioned residuals of
$X$ and $Y$. The guess has a small deterministic admixture of all
coordinates, so that no spatial symmetry is excluded. The polarizability
equations use the same subspace method.

**Properties.** $\gamma_{pq}=\langle0|[E_{pq},O^\dagger]|0\rangle$ is the
transition density. $f_L=\frac23\omega|\langle0|\mathbf r|n\rangle|^2$ and
$f_V=\frac{2}{3\omega}|\langle0|\nabla|n\rangle|^2$. With $g$ the gradient of
the dipole operator,

$$
\alpha(\omega)=2g^T\left[(A+B)-\omega^2(A-B)^{-1}\right]^{-1}g
$$

in the orthonormal coordinates. There is no damping, so $\alpha$ diverges at
an excitation energy.

**NTOs.** The weights are squared singular values with unit sum.
`amplitude='x'` or `'x+y'` uses holes in the inactive and active and particles
in the active and virtual orbitals. It reduces to `nto_gpu` for one
determinant. `amplitude='full'` decomposes the complete $\gamma$ including its
de-excitation part. ORCA prints the singular values of this matrix.

**Core window.** `core` lists inactive orbitals. Only their rotations are
kept and the CI part is omitted (core-valence separation, CVS). Couplings to
valence excitations are neglected. The orbitals of a core excited state do not
relax beyond linear response, so absolute core energies are too high.

## Supported range

* State-specific CASSCF with one root, determinant full-CI active space,
  exact or density-fitted integrals, nonrelativistic, no solvent and no
  point-group symmetry (`mol.symmetry=False`).
* Any reference spin with $S=M_S$ for response at the same spin. Triplet
  response needs a singlet reference.
* CPU references and `electrolites.casscf_gpu` references. On the GPU the
  integrals, J/K, orbital contractions and the CI Hamiltonian use the device.
  The transition densities and the orbital-CI coupling run on the host and
  hold about $n_{act}^2N_{det}$ numbers per vector.
* State averages, frozen or symmetry-restricted orbitals and approximate CI
  solvers raise `ValueError`.

**The reference must be converged.** Excitation energies and $\alpha$ have
first-order errors in the remaining orbital gradient. For water at a gradient
norm of 1.2e-6, the O 1s excitations were wrong by 6e-6 Eh. `Response` stops
above `grad_tol` (1e-5). Use `refine` for final results.

**The reference must be a minimum.** A negative or zero eigenvalue of
$A\pm B$ raises `RuntimeError`. This occurs for real reasons: water CAS(4,4)/6-31G
converged from the same input to −76.037088 or −76.029724 Eh in different
threaded PySCF runs, and the higher point has an $A+B$ eigenvalue of 4e-4.
LiH CAS(2,3) with one of two π components active has an exact zero mode,
because the wavefunction breaks the axial symmetry. Check the active space in
such cases.

## Validation

[Tests](../tests/test_mcrpa.py), 21 passed in 57 s on four threads:

| Check | Result |
|---|---|
| $A$, $B$ against explicit commutators in the complete determinant space (LiH, H₄; singlet, triplet, triplet reference) | < 1e-8 |
| $\Sigma$ = 1, $\Delta$ = 0, transition density, same source | < 1e-9 |
| Second differences of $\langle e^{-K}He^{K}\rangle$, real and imaginary $K$, steps 2e-3 and 1e-3 | < 1e-6 |
| $A+B$ against PySCF `newton_casscf`, exact and density-fitted | < 1e-7 |
| One-determinant CAS against TDHF and TDA, singlet and triplet | 1e-8 Eh, $f$ 1e-6, NTO weights 1e-6 |
| Active space of all orbitals against FCI, H₄ singlet and triplet reference | 1e-8 Eh, $f$ 1e-7 |
| Triplet response in the full active space against triplet FCI | 1e-8 Eh |
| Random inactive, active and virtual rotations (C₂H₄) | 1e-8 Eh, $f$ 1e-6 |
| Iterative against dense solution | 1e-9 Eh |
| $\alpha(\omega)$ against the sum over all states, below and between poles | 1e-5 relative |

The static polarizability of H₄ CAS(2,2)/6-31G was compared with central
differences of the finite-field CASSCF dipole. The largest error is 2.75e-3
for a field of 0.004 and 6.88e-4 for 0.002, a ratio of 4.00. Extrapolation
leaves 4.0e-7 a.u.

Length and velocity strengths agree only for an exact state in a complete
basis. For the first bright state of H₂ (FCI, 0.9 Å) they are 0.5885 and 0.5571
in cc-pVDZ, 0.3680 and 0.3697 with the s and p functions of aug-cc-pVTZ.

[GPU tests](../tests/test_mcrpa_gpu.py) compare products, energies, strengths
and $\alpha(0.1)$ with the CPU for exact and density-fitted integrals, and
check `refine` (3 passed). Three of the ORCA cases below give the same deviations
on the GPU.

## Comparison with ORCA 7.0.0

def2-SVP, exact J/K, `VeryTightSCF NoFrozenCore`, `TolR` 1e-7 (1e-6 for the
water core window). C₂H₄ CAS(2,2), H₂O CAS(8,6), NH₃ CAS(8,7) and triplet CH₂
CAS(6,6), six roots each. The columns are the largest absolute deviations.
ORCA prints energies to 0.1 cm⁻¹, which is 5e-7 Eh.

| Case | Energy (Eh) | $f_L$ | $f_V$ | NTO singular values | $\alpha(0)$ (a.u.) |
|---|---:|---:|---:|---:|---:|
| C₂H₄ RPA (8 roots) | 2.0e-7 | 2.2e-8 | 7.9e-8 | 1.6e-6 | 3.5e-7 |
| C₂H₄ TDA | 2.2e-7 | 2.5e-8 | 6.0e-8 | 6.0e-8 | |
| H₂O RPA | 1.9e-7 | 2.9e-8 | 7.8e-8 | 8.0e-8 | 5.9e-7 |
| H₂O TDA | 2.0e-7 | 7.7e-8 | 6.6e-8 | 6.1e-8 | |
| H₂O O 1s window | 5.3e-7 | 5.5e-8 | 3.9e-8 | 7.5e-7 | |
| NH₃ RPA | 1.5e-7 | 3.9e-8 | 5.7e-8 | 4.7e-7 | 1.1e-6 |
| NH₃ TDA | 1.9e-7 | 6.6e-8 | 4.1e-8 | 6.6e-8 | |
| NH₃ N 1s window | 5.1e-7 | 1.8e-7 | 3.0e-7 | 2.2e-8 | |
| CH₂ (triplet) RPA | 2.1e-7 | 1.8e-8 | 1.7e-8 | 6.4e-8 | 2.3e-7 |
| CH₂ (triplet) TDA | 2.0e-7 | 1.5e-8 | 3.3e-8 | 7.1e-8 | |

The ORCA energies did not change between the def2-TZVP/C and cc-pV5Z/C
auxiliary sets.

**A missed root in ORCA.** With `NRoots 6`, ORCA reports converged RPA roots
for C₂H₄ that start at 0.348454 Eh. The bright state at 0.335272 Eh
($f_L$ = 0.4305) is absent. The same input with `NRoots 8`, or with
`PreCond diag` and `PreConMaxRed 20`, returns it at the energy found here. The
cause is therefore in the start vectors or the iteration, not in the equations.
The stored six-root data are matched by energy.

**H₂CO CAS(4,3)** was not compared. PySCF converged 1.7 mEh below ORCA, to a
different active space. With CAS(2,2), ORCA reported complex root pairs and
stopped.

```bash
python -m pytest -q tests/test_mcrpa.py tests/test_mcrpa_gpu.py
python -m benchmarks.mcrpa              # stored ORCA data, ORCA not needed
python -m benchmarks.mcrpa --gpu
```

As a cost example, benzene CAS(6,6)/def2-SVP with density fitting (2442
coordinates) took 1 s for `refine`, 58 s for eight MC-RPA roots and 18 s for three
triplets on eight CPU threads of a shared node.

## Limits and open points

* Triplet energies have no external comparison, because ORCA 7 has no
  spin-changing MC-RPA. They rest on the commutator, TDHF and FCI checks.
* Triplet or other spin-changing response of open-shell references,
  spin-orbit coupling between roots, rotatory strengths, damped response and
  analytic gradients are not implemented.
* Degenerate references, transition metals and active spaces above eight
  orbitals were not tested. No timing was measured on the GPU.
* Core windows have no relativistic correction. No comparison with experiment
  was made.

## Sources

* J. Olsen, P. Jørgensen, J. Chem. Phys. 82, 3235 (1985), [10.1063/1.448223](https://doi.org/10.1063/1.448223)
* P. Jørgensen, H. J. Aa. Jensen, J. Olsen, J. Chem. Phys. 89, 3654 (1988), [10.1063/1.454885](https://doi.org/10.1063/1.454885)
* B. Helmich-Paris, J. Chem. Phys. 150, 174121 (2019), [10.1063/1.5092613](https://doi.org/10.1063/1.5092613)
* B. Helmich-Paris, Int. J. Quantum Chem. e26559 (2020), core excitations, [10.1002/qua.26559](https://doi.org/10.1002/qua.26559)
* R. L. Martin, J. Chem. Phys. 118, 4775 (2003), NTOs, [10.1063/1.1558471](https://doi.org/10.1063/1.1558471)

The formulas follow from the double commutators and were checked numerically
as listed. The ORCA papers were not read. They are cited for the method that
ORCA implements.
