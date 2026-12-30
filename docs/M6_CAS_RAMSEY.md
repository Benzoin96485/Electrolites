# I07 · Fixed-orbital CASCI spin couplings

[cas_ramsey.spin_spin](../electrolites/cas_ramsey.py) differentiates the
**arithmetic mean of all split energies of one isolated spin multiplet**.
It resolves every initial spin projection and all three allowed changes of
projection. It includes Fermi contact (FC), spin dipole (SD), both FC–SD
products, paramagnetic spin-orbit (PSO) and diamagnetic spin-orbit (DSO).
The result refers to the chosen fixed orbital subspace.

## Example

```python
from pyscf import gto, scf
from electrolites import cas_ramsey

mol = gto.M(atom="H 0 0 0; H 1.7 -.23 .3; H .2 1.9 .4",
            unit="bohr", basis="6-31g", charge=1, spin=2)
mf = scf.ROHF(mol).run(conv_tol=1e-12, conv_tol_grad=1e-9)
q = cas_ramsey.spin_spin(mf, pairs=[(0, 1)], root=1, spin=2)
print(q["e_tot"], q["gap"])                  # Eh
print(q["ms"], q["delta_ms"])               # [1, 0, -1], (-1, 0, 1)
print(q["K_spin_ms"][:, 1, 0, 0, 0])         # longitudinal FC per M
print(q["K_fc"], q["J_fc"])                 # centroid FC
print(q["J"]["total"][0])                   # Hz
```

The lowest FCI state here is a singlet. The first excited multiplet is a
triplet, so selecting root zero with the default spin check would raise an
error. In $10^{19}$ T²/J the three longitudinal FC elements are 11.560756,
20.335963 and 11.560756. The centroid FC is 14.485825. In particular, a
single high-spin determinant sector would miss the middle value.

For frozen orbitals, pass a converged CASCI or CASSCF object, or give the
active space on an SCF object. This NH₂ example freezes three core pairs.

```python
mol = gto.M(atom="N 0 0 0; H 1.7 -.23 .3; H .2 1.9 .4",
            unit="bohr", basis="6-31g", spin=1)
mf = scf.ROHF(mol).run(conv_tol=1e-12, conv_tol_grad=1e-9)
q = cas_ramsey.spin_spin(mf, ncas=4, nelecas=(2, 1), pairs=[(0, 1)],
                          terms=("fc", "sd"), solver="iterative", backend="cpu")
print(q["K"]["fc_sd"][0], q["spin_isotropy_error"])
```

* With an SCF object, omitting both space arguments includes all supplied
  orbitals and electrons. Otherwise the first $(N-N_\text{act})/2$ columns
  are doubly occupied, the next `ncas` form the CAS and the remainder are
  empty. A CAS object fixes the partition. The driver rebuilds the
  spin-free Hamiltonian with exact Coulomb integrals, including core
  exchange. It independently finds the target state. SCF, natural,
  state-averaged and optimized orbitals are usable as a common real,
  overlap-orthonormal basis. An explicit `mo_coeff` can supply such a
  basis even for UHF. Distinct α and β orbital matrices are rejected.
* `root` counts from zero across **all spins** in the minimal-$|M_S|$
  sector. Each multiplet occurs exactly once there, including spin states
  that might be absent in a high-$M_S$ calculation. `spin` checks $2S$,
  by default $|n_\alpha-n_\beta|$ for an active electron pair of counts
  or `abs(mol.spin)` otherwise. These counts do not restrict the response.
  An extra level within `gap_tol` (default $10^{-7}$ Eh) causes an error.
  A sole state has infinite gap. The calculation includes intermediate
  multiplets of both lower and higher energy.
* `K` in $10^{19}$ T²/J and `J` in Hz contain tensors indexed by pair,
  component on the first atom, component on the second. `K_iso` and
  `J_iso` take one third of each trace. `K_fc` and `J_fc` are their FC
  entries. `g_factors` maps zero-based atoms to nuclear g overrides.
  `K_longitudinal` and `K_transverse` are separately contracted FC, SD and
  mixed contributions. `K_spin_ms` retains the underlying scalar-operator
  matrix for each initial `ms`, `delta_ms`, pair and pair of `spin_operators`.
  Conventionally these are FC followed by SD xx, yy, zz, xy, xz, yz.
  Selecting a subset drops unused operators.
* The Hamiltonian is nonrelativistic and all-electron, with point nuclei
  in vacuum. Core orbitals contribute to DSO and the static CAS potential.
  Orbital relaxation, excitations into external orbitals or out of frozen
  core orbitals, dynamical correlation outside the space, electron
  spin-orbit coupling and zero-field splitting are excluded. The PSO and
  DSO names refer to nuclear magnetic perturbations. The method does not
  solve a CASSCF orbital Hessian. These small spaces test response
  equations and do not establish convergence of experimental couplings.

## Which derivative is taken?

Let $H$ have an isolated level of energy $E$ with projector
$P=\sum_{m=-S}^{S}|Sm\rangle\langle Sm|$, $d=2S+1$, $Q=1-P$ and
$R=Q(E-H)^{-1}_Q Q$. Perturb it by $aX+bY+abD$. The trace per state
of the effective Hamiltonian gives

```math
\frac{\partial^2\bar E}{\partial a\,\partial b}\bigg|_0
= d^{-1}\mathrm{Tr}\left[P D P + P X R Y P + P Y R X P\right].
```

This follows from the second-order block diagonalization of
[Bravyi, DiVincenzo and Loss](https://arxiv.org/pdf/1105.0675#page=15),
p. 15 and pp. 17–19, Eqs. (3.6), (3.11), (3.15). For one unperturbed
energy the two denominators in the commutator coincide and cancel the
factor $1/2$. Expanding the perturbation in $a,b$ gives both cross
products as displayed. Equivalently, differentiation of the isolated
spectral projector gives $P_b=RYP+PYR$ and $\bar E_a=\mathrm{Tr}(PX)/d$ at
the origin. Taking the second derivative yields the same formula. The
trace is unchanged under unitary rotation within the degenerate level.

A split member on its own may have a directional cusp at zero field.
The trace stays differentiable as long as the cluster remains isolated.
No intramultiplet matrix element is divided by a small denominator.
A Boltzmann free energy for the same isolated cluster would add the
covariance term
$-\beta[\mathrm{Tr}(PXPYP)/d-\mathrm{Tr}(PX)\mathrm{Tr}(PY)/d^2]$ at the
degenerate origin. Populating other states would introduce still more
terms. [Van den Heuvel and Soncini](https://arxiv.org/pdf/1211.5891#page=9),
pp. 9–11, Eqs. (10), (12), discuss this distinction for NMR shielding.
Here the variables are two nuclear magnetic moments. No thermal or Curie
contribution is assigned to the reported J.

## Operators and spin channels

The one-electron conventions follow [Helgaker, Watson and Handy
(2000)](https://doi.org/10.1063/1.1321296), p. 9403, Eqs. (2)–(6), (11),
and [Helgaker, Jaszuński and Pecul
(2008)](https://doi.org/10.1016/j.pnmrs.2008.02.002), pp. 251–252.
See [the longitudinal derivation](M6_CC_LONGITUDINAL.md#derivation-and-sources)
for the one-centre index and the denominator sign in the printed equations.
With $\alpha^2$ and nuclear moments removed, use Pauli matrices and

```math
F_A=\frac{4\pi}{3}\delta(r_A),\qquad
T_{A,xp}=\frac{3r_{A,x}r_{A,p}-\delta_{xp}r_A^2}{2r_A^5},\qquad
X^\text{spin}_{A,x}=\sum_p(F_A\delta_{xp}+T_{A,xp})\sigma_p .
```

For each $m$, $\sigma_z$ preserves $m$ and applies opposite signs to α and
β. The two ladders flip spin with unit matrix elements. The $\sigma_x$
operator adds both ladders and $\sigma_y$ gives them phases $-i$ and $+i$.
Different destination sectors are orthogonal. In the real Hamiltonian,
the mixed x/y terms are purely imaginary before symmetrization. Thus
the longitudinal scalar responses contract with $\mathrm{diag}(0,0,1)$
and the sum of both flip responses with $\mathrm{diag}(1,1,0)$. The code
evaluates all three channels independently. Spin rotation invariance
predicts equality of the $m$-averaged longitudinal scalar matrix and
the sum of the two averaged flip matrices. `spin_isotropy_error` measures
their largest difference in K units. Both FC–SD orders are included when
both spin terms are selected.

The imaginary PSO operator preserves $m$ and uses the same sign on α
and β. Its phases cancel between bra and ket. Its spin cross products
vanish by phase or spin selection. DSO is the density expectation of
$(e_x\times r_A)\cdot(e_y\times r_B)/(r_A^3r_B^3)$, with the first
nucleus on the left. Consequently the off-diagonal dyad is
$-r_B r_A^\mathrm{T}$. The spatial density is a scalar under spin rotations,
so one partner suffices. The calculation uses the
[radial quadrature](M3_NMR.md) with `nquad=100` by default.


For the raw derivative $B_{xy}$ the conversion to energy is
$U=E_\mathrm{h}\alpha^4(m_e/2m_p)^2$. The output numbers are
$J_{xy}=B_{xy} U g_Ag_B/h$ in Hz and
$K_{xy}=10^{-19} B_{xy} U/\mu_N^2$ in $10^{19}$ T²/J with SI constants.

## Numerical method and bounds

[The CI implementation](../electrolites/_cas_ramsey_ci.py) constructs spin
partners by applying $S_\pm$ from the minimum-$|M_S|$ root. It checks the
ladder norms against $\sqrt{S(S+1)-m(m\pm1)}$ and checks the eigenvalue
residual of each normalized partner. In a destination sector $m'$ there is
one vector to remove if $|m'|\le S$, otherwise none. The reference and
source terms use the same fixed orbitals. For each pair of nuclei the
bilinear contraction is $2\operatorname{Re}\langle X_A m|R|X_B m\rangle$.
Only $m'=m,m\pm1$ need to be visited. No spin-projection sector uses the
inverse of an intramultiplet gap.

* `solver="dense"` builds one determinant Hamiltonian per sector with
  PySCF and diagonalizes it. Every sector must have the predicted number
  of eigenvalues near the target. The code retains the original sector
  while processing the others in turn.
* `solver="iterative"` uses direct CI matrix-vector products, Lanczos
  eigenvectors and diagonally preconditioned MINRES. A second Lanczos
  search from an independent vector finds the lowest level in the
  complement of all accepted lower roots and the target. This catches an
  additional degenerate state even if the first Krylov space sampled just
  one vector of that eigenspace. The removed Ritz vectors are shifted above
  the mean energy of the complement. As with any numerical eigensolve, the
  iterative gap is an estimate. Use the dense solver to inspect all levels
  where affordable. A nontrivial iterative sector requires at least three
  states above the requested index for the Lanczos restart space.
* For each real source $b$ the iteration solves
  $[Q(H-E)Q+P]x=-Qb$ in its target sector. The diagonal preconditioner
  uses $1/\max(|H_{ii}-E|,0.05)$ in atomic units. This changes only the
  convergence rate. A lower state may have a negative eigenvalue of the
  response matrix. Residual corrections use up to three MINRES calls
  with `max_cycle` iterations each. The returned `residual` is the largest
  true projected norm divided by $\max(1,\|Qb\|)$, checked against
  `tol=1e-9`. The state residual is checked against
  $\min(\text{tol},10^{-9},0.01\,\text{gap_tol})$.
* `solver="auto"` selects dense through 500 determinants in the largest
  sector if the memory estimate allows. The determinant count in sector
  $m$ is $\binom n{N/2+m}\binom n{N/2-m}$. For low roots the iterative
  calculation stores vectors linear in this count plus link tables and
  active integrals. `memory_mb` estimates working arrays and is checked
  against `max_memory` (decimal MB, default `mol.max_memory`). The GPU
  calculation also checks 85% of available device memory. Library work
  buffers, the reference object, CUDA context, cached arrays and allocator
  overhead can increase actual process usage. This estimate is not an RSS
  measurement. Limits are fewer than 64 active orbitals, fewer than
  $2^{31}$ determinants per sector and fewer than 65,536 strings of
  either spin per sector for iterative GPU products.
* `backend="gpu"` keeps the CI vectors, eigensolutions, source actions,
  projected response, scalar-operator contractions and DSO density
  construction on the device. Direct CI products use the
  [GPU FCI kernels](../electrolites/fci_gpu.py). PySCF supplies integrals,
  frozen-core preparation, determinant links, diagonal estimates and the
  dense CI matrix on the host. Small eigenvalue lists, diagnostics, final
  operator products and the one-particle density for the host DSO
  quadrature return to the CPU. `backend="cpu"` works without CuPy.

## Independent controls

Run these from the project directory, omitting `--gpu` on CPU-only hosts.

```sh
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m benchmarks.cas_ramsey --fields --gpu --large
python -m pytest -q tests/test_cas_ramsey.py
```

The [benchmark](../benchmarks/cas_ramsey.py) explicitly enumerates the
$\binom{2n}{N}$ spinor determinants using bit operations with no
spin-projection restriction. It builds the Hamiltonian via products of
one-particle excitations including the fermion contraction, constructs
complex Pauli matrices and obtains FC and SD by differentiating the
Coulomb potential by parts. DSO is independently integrated on the
level-6 three-dimensional PySCF grid. The reference spectrum sums over all
states outside the cluster. The finite-field check diagonalizes the full
complex matrix including the bilinear DSO term at each signed field pair.
It follows the cluster by index and verifies projector overlap by singular
values. Every Cartesian component is checked, with both mixed FC–SD
products evaluated separately.

The following measurements use the first two centres at the geometries in
the benchmark, in bohr. The basis is 6-31G except for STO-3G on neutral H₃.
All errors are maximum absolute component errors in
$10^{19}$ T²/J. The spectrum column covers FC, SD, both crossed products
combined, and PSO. The DSO and field columns compare the independent grid
and the full perturbed energy against the analytic result.

| State | Active electrons, orbitals | Gap (Eh) | J(FC) Hz | Spectrum | DSO | Step $h$ | Total at $h$ | Total at $h/2$ | Extrapolated total |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| H₃⁺ singlet | 2, 6 | 0.301708 | 134.693924 | 1.13e−13 | 1.59e−9 | 6e−4 | 3.07e−4 | 7.68e−5 | 3.37e−8 |
| NH₂ doublet | 3, 4 | 0.097871 | 0.052619 | 8.39e−13 | 9.00e−8 | 3e−4 | 2.05e−3 | 5.12e−4 | 1.21e−7 |
| H₃⁺ triplet | 2, 6 | 0.187627 | 174.003963 | 8.93e−14 | 2.01e−9 | 6e−4 | 1.40e−4 | 3.50e−5 | 7.81e−9 |
| CH₂ triplet | 4, 4 | 0.018845 | −17.242937 | 4.33e−13 | 2.64e−8 | 1.5e−4 | 1.21e−3 | 3.03e−4 | 3.64e−7 |
| H₃ quartet | 3, 3 | 0.112910 | 3.478661 | 1.39e−13 | 2.45e−9 | 6e−4 | 1.70e−4 | 4.25e−5 | 4.52e−9 |

The perturbation strength $h$ multiplies the electronic matrices with
the unit factors removed. The extrapolation is $(4D_{h/2}-D_h)/3$.
The smallest squared singular value of the overlaps over these fields
was 0.999958842. The CH₂ triplet has a nearby lower-spin multiplet and
needs a smaller field. The high-spin H₃ quartet has no spin-conserving
excited determinants at $M_S=\pm 3/2$ in this basis. Its FC elements at
those two projections vanish, while the complete multiplet gives
$K_\text{FC}=0.2895984$. The [tests](../tests/test_cas_ramsey.py) also
compare every longitudinal matrix element of a two-electron triplet with
the [15-determinant UHF control](M6_CC_LONGITUDINAL.md) at the same
geometry. Equilateral H₃ at side length 2 and its distortion by $10^{-7}$
bohr give an additional doublet at approximately zero and $3.5\times
10^{-8}$ Eh, respectively. Both are rejected with default tolerances.

A further test compares spin-changing vectors *before* forming the
bilinear products, where a common phase could otherwise cancel. The
spinor reference creates orbitals in ascending order. PySCF puts alpha
before beta with each spin string descending, as seen in
`pyscf.fci.cistring.cre_sign` and `des_sign`. Reversing both strings
therefore multiplies the coordinates in a sector by
$(-1)^{n_\alpha(n_\alpha-1)/2+n_\beta(n_\beta-1)/2}$. We apply this
conversion to both the source and target and test three- and
four-electron vectors with nonsymmetric spatial operators.

For an actual optimized NH₂ CASSCF(3,4) reference the CASCI re-solve
at the same orbitals reproduced the energy within $5.5\times10^{-13}$
Eh. The NH₂ CAS(7,7) test requests 64 MB. The automatic solver uses
direct products in the 1,225-determinant sector and the dense request
fails the memory guard. Raising the limit to 1,024 MB gives a dense
control within $1.11\times10^{-10}$ K units for the FC scalar.

### CPU and GPU

Measurements on a Perlmutter shared node with an A100-SXM4-40GB, PySCF
2.13 and GPU4PySCF 1.8.1 use identical host ROHF orbitals. Timings include
integral preparation, the reference root and every response for one pair.
The GPU context and kernels were already warm for these NH₂ examples.

| CAS | Terms | Largest determinant sector | CPU s | A100 s | CPU / GPU working estimate MB | Largest difference in K |
|---|---|---:|---:|---:|---:|---:|
| 7, 8 | all | 3,920 | 0.473 | 1.458 | 5.21 / 9.16 | 9.08e−11 |
| 9, 10 | FC | 52,920 | 4.171 | 1.071 | 46.05 / 56.78 | 1.13e−10 |

Both use direct CI. A single dense real matrix at 52,920 determinants
would take 22.4 GB. For the five smaller spinor controls, all reported
tensor terms from CPU direct, GPU direct and GPU dense differed from CPU
dense by at most $1.42\times10^{-10}$ K units. Dense CPU is usually
preferable in such small spaces. The projection and state selection here
are part of the definition. The examples make no equivalence claim to
an open-shell experimental J or an ORCA property with different spin or
orbital conventions.
