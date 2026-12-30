# CISDT, CCSDT and CCSDTQ densities and analytic nuclear gradients

[projected_grad](../electrolites/projected_grad.py) differentiates the
converged ground-state energy of [ProjectedTriples](M5_PROJECTED_TRIPLES.md)
or [CCSDTQ](M5_CCSDTQ.md). Use the same molecule, orbitals, active space,
coupling and basis throughout the calculation. See [CC3 and CCSDT-n](M6_APPROX_GRAD.md)
for analytic gradients, dipoles and the separate `integral_derivatives`
interface for approximate triples.

```python
from pyscf import gto, scf
from electrolites.projected_triples import ProjectedTriples
from electrolites import projected_grad

mol = gto.M(atom="N 0 0 0; H .03 1.5 -1.22; H .08 -1.52 -1.21",
            spin=1, basis="sto-3g", unit="Bohr", verbose=0)
mf = scf.ROHF(mol).run(conv_tol=1e-13, conv_tol_grad=1e-9)
calc = ProjectedTriples(mf, "ccsdt", frozen=1, device="cpu")
calc.conv_tol, calc.conv_tol_residual = 1e-13, 1e-11
calc.kernel()
(d_a, d_b), (g_aa, g_ab, g_bb) = projected_grad.make_rdm12s(calc)
r = projected_grad.kernel(calc)
print(r.de, r.dipole, r.fixed_dipole, r.residual)
```

* `make_rdm12s` returns Hermitian parts of the **fixed-orbital** stationary
  1- and 2-RDMs in the original MO basis. The index conventions are
  $D_{pq}=\langle a_p^\dagger a_q\rangle$ and
  $G_{pqrs}=\langle a_p^\dagger a_r^\dagger a_s a_q\rangle$, with the
  first spin on $p,q$. In a real basis the Hermitian part of $G$ averages
  $(p,q,r,s)$ and $(q,p,s,r)$. Antisymmetry within one spin is preserved.
  The default restores the reference and all frozen occupied and virtual
  indices, including explicit lists supported by the parent. Use
  `with_frozen=False` for the two active lists in `calc.active_indices`.
  Coupled-cluster Lagrangian densities need not be positive semidefinite.
* `kernel` gives the **relaxed** total AO density `dm1`, shape
  `(2, nao, nao)`, and the gradient `de` of the total energy in Eh/bohr.
  The force is `-de`. `gradient=False` omits nuclear integral derivatives
  and returns `de=None` while retaining the orbital solve. `dipole` and
  `fixed_dipole` include nuclear charges and use the laboratory origin
  and atomic units. `dipole_debye` converts the relaxed result.
* `amplitude_residual` checks the ground equations again. The adjoint
  diagnostic is relative to the energy derivative for CC, and the
  absolute residual of the normalized left vector for CI.
  `orbital_residual` checks stationarity after adding HF and core
  multipliers. `residual` is the largest of these diagnostics.
  `e_density` checks reconstruction of `e_corr` from the two independent
  integral derivatives. It also applies when `coupling` scales the bare
  fluctuation potential at fixed Fock matrix.
* Orbital relaxation requires stationary real molecular RHF, UHF or
  high-spin ROHF in vacuum, a complete spatial basis and an integer
  count of doubly frozen core orbitals. RHF and UHF must be canonical.
  Use an all-electron basis with conventional or fully fitted HF J and K.
  The correlation integral fit is independent. Choose `auxbasis=None`
  for conventional integrals, `"auto"` for the MP2 fit, or name a basis.
  Check the fit for high-order correlation. Check both SCF and correlated-state
  convergence. A state near a crossing may be ill-conditioned.

## Integral derivatives in a rank-restricted determinant space

Write the stationary correlation functional as $f_0+\lambda R$ with
energies and residuals in [the projected response convention](M3_PROJECTED_RESPONSE.md#from-the-residual-to-the-spectrum).
For CC, the two sides of a Hamiltonian derivative are

$$
  \langle L| = (1,\lambda)e^{-T},\qquad |R\rangle = e^T|0\rangle.
$$

The left support ends at the excitation rank $p=3$ or $4$. The right
support is needed through $p+2$. To differentiate a normalized CI root
write $c=(1,t)$. The adjoint is $t/(c^T c)$ and the two sides are
$c^T/(c^T c)$ and $c$. This follows from the symmetry of the CI Hamiltonian
and the intermediate-normalization term $-t(Hc)_0$ in its residual.
A single residual evaluation checks this root. No CI response matrix is
needed for these ground-state derivatives.

For spin orbital $p$ let $n_p$ be its reference occupation and
$E_{pq}=a_p^\dagger a_q-\delta_{pq}n_p$. Apply these normal-ordered
one-body operators on both sides using [signed determinant links](../electrolites/_projected_derivatives.py).
Every surviving intermediate has rank at most $p_\mathrm{max}+1$.
The contraction of these two sets of intermediates gives
$\langle L|E_{pq}E_{rs}|R\rangle$. With $\gamma_{pq}=\langle L|E_{pq}|R\rangle$,
the adjoint of the normal-ordered two-body term is

$$
 W_{pqrs} =
 \langle L|E_{pq} E_{rs}|R\rangle
 -\delta_{qr}(1-n_q)(\gamma_{ps}+\delta_{ps}n_p)
 +\delta_{ps}n_p\gamma_{rq}.
$$

The deltas include spin. In particular the two subtractions implicit
in normal ordering do not occur for unlike spins. To recover $G$,
add $P_{pq}D_{rs}+\gamma_{pq}P_{rs}$ and its negative exchange under
$q\leftrightarrow s$, with $P$ the occupied reference projector and
$D=P+\gamma$. This includes core–active terms even when the active lists
of the two spins differ.

The gradient works directly with $\gamma$ and $W$. The pair factors
multiply the sum of the same-spin and opposite-spin two-body adjoints.
The [shared derivative contractions](../electrolites/_cc_gradient.py)
process conventional AO shell rows in blocks, or differentiate the
three-center integrals and inverse Coulomb metric in RI. No AO 2-RDM
is formed. A separate derivative of the HF Fock operator restores the
reference cross terms. See also the [CC2 integral and orbital derivatives](M6_CC2_GRAD.md#integral-derivatives-of-the-stationary-lagrangian).

## High-spin orbital constraints

ROHF retains its common real spatial orbitals. Individual spin Focks
need not be diagonal. Let $P_s$ be the diagonal occupation matrix of
spin $s$, $Q_s$ the correlation density including orbital multipliers
and $Y_s$ the explicit two-body MO derivative. Before imposing the
constraints, the gradient in orbital space is the sum over the spins of

$$
 A_s = Y_s+2F_s Q_s+2\,G_s[Q]P_s,
$$

where $G_s$ is the HF response to a pair of spin densities. The skew
part of the sum must vanish. Each independent rotation $ai$ between
different spatial occupations contributes the symmetric multiplier
$z_{ai}(P_{s,ii}-P_{s,aa})$ to $Q_s$. This retains the coupling between
singly-to-virtual and doubly-to-singly occupied rotations. The two
spins have one common frozen projection. Its constraint involves the
off-diagonal frozen/active closed block of $(F_\alpha+F_\beta)/2$.
Separate diagonalizations within the two closed blocks give the
Sylvester denominators. A separation below 0.001 Eh is rejected.

The overlap term contains the symmetric part of $A_s/2$ and the full
occupied block $P_s F_s P_s$. The occupied off-diagonal elements
matter for ROHF. Replacing them by orbital energies alone spoils
invariance under allowed rotations within a block. Tests rotate
the active closed, singly occupied and virtual spaces independently.

## Resources and checks

The parent controls the CPU or CUDA backend. The host prepares the
determinant links. On CUDA, the left solve, spin contractions, AO
adjoints, orbital solve and JK cross terms use CuPy and GPU4PySCF.
Results are returned on the host. The dense CC route is for small
molecules. Check [projected_response.estimate](M3_PROJECTED_RESPONSE.md)
first. For larger CC systems select `solver="krylov"` in `kernel` or
`make_rdm12s`. The [iterative adjoint](M3_PROJECTED_KRYLOV.md)
uses `max_space` and `max_cycle` for the CC solve. The density step adds storage proportional to the number of
intermediates through rank $p+1$ times the square of the active
orbital count, plus fourth-power MO arrays. `max_memory` is in decimal
MB. Conventional AO integrals and auxiliary blocks have their own
memory checks.

The [benchmark](../benchmarks/projected_grad.py) recomputes all SCF and
correlation amplitudes at each perturbation. Directions use two central
step lengths with fourth-order extrapolation. First steps are 0.001 bohr
or 0.0005 a.u. of electric field or one-body perturbation. ROHF and RHF
receive a common symmetric AO probe. UHF receives two independent ones.
Physical charges, energy gradients and dipoles use the same origin as the
[archived native controls](M3_PROJECTED_RESPONSE.md).

```sh
python -m pytest -q tests/test_projected_grad.py
for fit in "" "--fit" "--jfit" "--fit --jfit"; do
    python -m benchmarks.projected_grad --finite $fit
    python -m benchmarks.projected_grad --full $fit --cases water nh2 ch2 nh2_rohf ch2_rohf
done
python -m benchmarks.projected_grad --full --cases h4 h6 h6_plus nh2_all
python -m benchmarks.projected_grad --gpu --finite --cases h8
python -m benchmarks.projected_grad --gpu --finite --cases h6_631g --methods ccsdt
python -m benchmarks.projected_grad --gpu --finite --jfit --fit --cases nh2_631g water_631g --methods cisdt
```

The small set contains H₄, H₆, H₆⁺, H₂O, NH₂, CH₂ and two additional
open-shell ROHF determinants in STO-3G. The optional fitting bases are
def2-SVP-RI for the correlation energy and def2-universal-JKFIT for HF.
Numbers are maximum absolute differences for these controls.

| Check | Count | Maximum difference |
|---|---:|---:|
| Directional total-energy gradient, all four integral combinations | 96 | 6.05e−11 Eh/bohr |
| Relaxed dipole projected along a field | 96 | 3.53e−9 $e a_0$ |
| Independent symmetric AO probes of the relaxed density | 96 | 2.28e−10 |
| Reconstructed correlation energy | 96 | 1.03e−13 Eh |
| Full Cartesian gradient, including all-electron NH₂ | 72 | 1.24e−10 Eh/bohr |
| All three relaxed moments, same 72 systems and method settings | 72 | 1.38e−8 $e a_0$ |
| Active 1-RDM and 2-RDM versus full determinant expressions | 48 | 4.01e−13 and 1.59e−12 |
| ORCA 7.0.0 CISDT and CCSDT gradients, `Z_Tol 1e-11` | 12 | 2.16e−11 Eh/bohr |
| Same native relaxed moments, after translating the printed origin | 12 | 4.99e−10 $e a_0$ |

The independent full-space check uses a CI eigensolve or explicit
matrix exponentials and a separate transposed solve in the full
determinant Hamiltonian. PySCF `direct_spin1.trans_rdm12s` then applies
the spin-string operators to the left and right states. Additional tests
check spin traces, Pauli exchange, reconstruction of the total energy
including frozen orbitals, the charged laboratory-frame shift and
rotation of a noncanonical ROHF determinant.

On an A100 the H₈/STO-3G CISDT, CCSDT and CCSDTQ gradients and the
H₆/6-31G CCSDT gradient agreed with energy slopes to 6.9e−12 Eh/bohr.
For fitted CISDT with fitted HF on NH₂ and H₂O in 6-31G, the errors were
below 4.3e−11 Eh/bohr in the gradient, 9.3e−11 $e a_0$ in the dipole
and 7.4e−11 in the density probe. No native CCSDTQ analytic gradients
were available in the archived tests.
