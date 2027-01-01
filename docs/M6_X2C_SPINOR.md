# Molecular spinor X2C from Dirac–Coulomb Hartree–Fock

`x2c_spinor.solve` optimizes a determinant with complex four-component
orbitals. It decouples the molecular Fock operator after convergence and
returns two-component AO matrices and their four-component embedding.
The Coulomb interaction includes small components on either or both
electrons. The model is all-electron and uses restricted kinetic balance
(RKB) on the supplied spatial basis. It omits Gaunt, Breit and electron
correlation.

[ORCA 7 section 2.13.5](https://www.faccts.de/docs/orca/7.0/manual/contents/essentials/relativistic.html#exact-two-component-theory-x2c)
describes spin-free one-electron X2C. This extension is checked against
a separate four-component implementation. Related methods here are
[scalar Fock decoupling](M6_X2C_MEAN_FIELD.md) and
[scalar one-electron projection of the Coulomb interaction](M6_X2C_COULOMB.md).

## Using the result

```python
from pyscf import gto
from electrolites import x2c_spinor

mol = gto.M(atom="O .1 .2 .3; H .34 -.21 1.16",
            basis="6-31g*", spin=1, verbose=0)
x = x2c_spinor.solve(mol)                  # gpu=True for CUDA
print(x.e_tot, x.residual, x.gap)          # Eh, commutator norm, sea gap
search = x.stabilize(conv_tol_grad=2.e-10)
y = search["state"]
print(search["history"], search["curvature"]["unresolved"])
print(y.gradient(), y.dipole(), y.efg([0])[0]["V"])
```

- `paired=True` enforces time reversal for a closed shell. It defaults
  to `mol.spin == 0`. An unrestricted input uses `mol.spin` to choose a
  starting population. The final spin magnetization is unconstrained.
  In particular an odd electron count alone does not select a unique
  orientation. `dm0` accepts a two-component AO density or collinear
  alpha and beta blocks, and a paired input can use the spin sum.
- `scan_axes(mol)` starts independent unrestricted calculations along
  three orthogonal axes. A list of nonzero vectors can be supplied.
  The scan returns all stationary states and the lowest member.
  All directions may converge to the same saddle. For small systems
  check `stability()` and, if necessary, `stabilize()`.
- Energies are in Eh, gradients in Eh/bohr, dipoles in $e\,a_0$ and
  the electric field in atomic units. The nuclear charge distribution
  follows `mol`. A uniform field contributes $-\mathbf F\cdot\boldsymbol\mu$
  to the total energy. The dipole includes the nuclei. The spin-dependent
  small-component term is retained in both the field and the observable.
  The electric field gradient (EFG) and contact density use the same
  nuclear model as the molecular integrals.
- Spatial AOs may be spherical or Cartesian. The solver never implicitly
  changes their contraction. Test basis convergence, especially for
  properties at a nucleus. ECPs, range-separated Coulomb interactions,
  dependent AOs and a missing spectral gap at $-c^2$ are rejected.

## Representation and contractions

For $n$ AOs the row order is $(L_\alpha,L_\beta,S_\alpha,S_\beta)$.
Each block contains $n$ spatial functions. Small-component coefficients
multiply $(\boldsymbol\sigma\cdot\mathbf p)\chi$, so the raw metric
contains two copies each of $S$ and $2T$. The one-electron LS block
is $2cT$. The SS block contains
$(\boldsymbol\sigma\cdot\mathbf p)V(\boldsymbol\sigma\cdot\mathbf p)-4c^2T$.
We rescale the two metrics separately by their diagonal norms and use
Cholesky factors before subtracting the rest energy. Neither a scalar
one-electron projector nor a simultaneous overlap eigenvalue cutoff is
needed. This keeps both RKB partners for very tight orbitals. All electronic and negative-energy
orbitals remain in the iteration. Each Fock diagonalization must yield
exactly $2n$ eigenvalues on either side of $-c^2$.

Writing $Q=(1,i\sigma_x,i\sigma_y,i\sigma_z)$ expresses the LL, SL and
SS electron-pair kernels using 1, 4 and 16 real spatial tensors.
For a Hermitian density the direct contraction pairs
$\mathrm{Tr}(Q_b D_{lk})$ with its complex conjugate. The exchange
contraction retains ordered pairs and $Q_a D_{jk} Q_b$ including spin
coherences. The four spin blocks form eight real right-hand sides.
The independent test transforms a complex spherical spinor ERI tensor
from libcint, and checks J and K separately on random LL, LS, SS and
general Hermitian densities. See the
[Pauli decomposition](https://arxiv.org/pdf/2103.03416#page=7),
the [molecular Fock transformation](https://research.vu.nl/ws/files/2626232/234919.pdf#page=4)
and the [discussion of two-electron picture change](https://arxiv.org/pdf/2204.03977#page=4).

The polar decomposition of the large component of the electronic
eigenvectors fixes their unitary freedom. `large` and `small` stack to
form the $4n\times 2n$ matrix $R$. Thus $R^\dagger S_4 R=S_2$,
$D_4=R D_2 R^\dagger$ and $E_\mathrm{el}=\frac12\mathrm{Tr}[(h_2+F_2)D_2]$.
`project(operator)` computes $R^\dagger O R$ for raw RKB operators and
accepts leading batch dimensions. `time_reversal` applies to square AO
matrices in this ordering. Use `components=4` for the full raw matrix.
The SCF residual is the Frobenius norm of $[F,D]$ in the orthonormal
RKB basis. When a nearly degenerate frontier is split by the occupation,
the preceding density selects the occupied direction within that block.

At stationarity the gradient uses the core derivative, the explicit
interaction derivative, the energy-weighted Pulay term and the nuclear
derivative. `gradient(components=True)` exposes all four. The interaction
derivative includes all four ordered electron pairs, with 48 components
in the SS derivative. For a full selection the spatial Coulomb kernel
is translationally invariant. The default obtains the two-body derivative
of the largest center from the sum over all others. `translation=False`
or a partial atom list evaluates every selected center independently.

CPU and CUDA calculations share the same host libcint generation. With
`gpu=True` CuPy retains the real pair kernels, complex orbitals, matrix
products, diagonalizations and derivative contractions on the device.
DIIS, small Krylov least-squares problems and the scalar trust-region
equation use the host. Returned observable tensors are NumPy arrays.
With $p=n(n+1)/2$ the resident Coulomb kernels alone require
$8\times21(p^2+n^4)$ bytes. The estimate `workspace_mb` includes shell
tiles and temporary arrays. Check both host and device capacity.
This is an in-core, small-system method.

## Stationarity and electronic stability

A positive-energy determinant is stationary with respect to mixing with
negative-energy orbitals. These directions are normally maxima. For a
complex occupied-to-complement rotation $Z$, we apply the real-linear
orbital Hessian
$$
 HZ=(\epsilon_a-\epsilon_i) Z_{ai}
 +[V^\dagger G(VZO^\dagger+OZ^\dagger V^\dagger)O]_{ai}.
$$
$G$ is the linear Coulomb-minus-exchange map. $O$ and $V$ span the
occupied and complementary subspaces. Real and imaginary coordinates
are interleaved. The convention is half the second derivative, checked
against the energy of directly rotated determinants. If DIIS stalls
near a solution, signed-gap orbital Newton refinement uses real Arnoldi
products in this space. `newton=False` disables this fallback.

`stability()` verifies that $H_{--}$ is negative definite. It reports
both `fixed`, the eigenvalues of $H_{++}$, and `electronic`, those of
$$
 H_{++}-H_{+-} H_{--}^{-1} H_{-+}.
$$
The second expression allows the negative subspace to relax. Counts of
unstable and unresolved modes use this expression and the requested
tolerance. `stabilize()` optimizes the electronic quadratic model in a
trust region and relaxes the negative directions for each trial. At an
exact saddle the step may follow the lowest eigenspace even when its
gradient vanishes. Accepted steps must decrease the energy, with a
residual check for corrections within energy roundoff. The search is
unrestricted and can break time reversal. It cannot certify a global
minimum. Both operations form a dense matrix of dimension
$2N_e(4n-N_e)$ and separately check the memory budget.

### Reversing the direction of an unstable mode

A sign from the eigensolver or roundoff in a zero gradient can select
the higher-energy basin. When the lowest electronic curvature is
negative beyond the requested tolerance, the solver reflects the
component in its lowest eigenspace. If the reflected step also predicts
a decrease, it relaxes the negative-energy spinors for both trials and
chooses the lower-energy trial among those that pass the acceptance
test. The history entry at that radius reports the sorted energy changes
in `trial_changes` (hartree) and the number of failed inner solves in
`failed_trials`. An unconverged trial supplies no energy. If neither
side is admissible, the radius shrinks. This tests a pair of directions within
the current chart. A degenerate eigenspace may contain further downhill
directions, and later local steps may change the ordering of minima.

For a reproducible example use the bent LiH₂ geometry in
`benchmarks.spinor_london.system('li')` with STO-3G and an artificial
$c=16$. At −8.089499582797 Eh the lowest electronic curvatures are
−0.03085, 5.93e−9 and 1.92e−6 Eh. A single sign gave final energies of
−8.100839944827 and −8.094819756363 Eh on two independent runs even
though the initial commutator norms were below 5e−14. At radius 0.35
the two changes are −0.003196202476 and −0.002520536827 Eh. Selecting
the lower admissible trial gives −8.100839944827 Eh even if the first
direction is explicitly reversed. The corresponding electronic
minimum curvature is 5.57e−9 Eh. These are tests of local relaxation
in a finite basis.

```python
from benchmarks.spinor_london import system
from electrolites import x2c_spinor

for c in (12., 16., 20.):
    seed = x2c_spinor.solve(system('li'), light_speed=c, conv_tol=1.e-13,
                            conv_tol_grad=5.e-13, gpu=False)
    out = seed.stabilize(conv_tol_grad=5.e-12)
    print(c, out['history'][0]['trial_changes'], out['state'].e_tot)
```

| $c$ | CPU energy (Eh) | A100 energy (Eh) |
| ---: | ---: | ---: |
| 12 | −8.136437814127945 | −8.136437814127952 |
| 16 | −8.100839944827374 | −8.100839944827378 |
| 20 | −8.084172800229773 | −8.084172800229776 |

### Two different saddles

The benchmark's noncollinear HeH₂⁺ cluster uses $c=12$ and
$\mathbf F=(0.01,-0.02,0.02)$ to amplify small effects. This artificial
speed of light is a numerical check. The x and y guesses reach
−3.248488185236 Eh. The z guess reaches −3.248488179049 Eh with a
commutator norm below 3e−13. The two lowest electronic curvatures on
the first branch are +2.457e−8 and +3.686e−8 Eh, and the z branch has
one at −2.457e−8 Eh. The fixed-positive-space check alone gives negative
curvatures even on the first branch. Relaxing the z solution recovers
the lower energy within 3e−14 Eh on CPU and A100.

For the independently optimized z solutions, a change of AO
orthogonalization exposed the numerical sensitivity to the two soft
modes. Commutator norms of 5.35e−14 and 2.91e−14 still allowed a
1.24e−7 maximum difference in raw density. The soft curvatures agreed
to 3.83e−15 Eh. The largest difference across the 126 electronic
eigenvalues was 1.77e−10 Eh (7.84e−11 relative on that pair of modes).
Reevaluating both Hessians on the identical density reduced the maximum
difference to 1.78e−14 Eh. The regression now checks all three comparisons.

For OH/6-31G* the default spinor solution has four downhill directions,
the lowest at −0.008423 Eh. A separate default PySCF run reaches
−75.435123721820 Eh. Matching the starting density instead recovers the
higher stationary energy −75.433302951535 Eh on both implementations.
The unrestricted trust-region search lowers it to −75.435315159303 Eh
with no resolved downhill direction and one near-zero direction. The
latter is compatible with axial symmetry. Repeating the independent
four-component calculation at the new density changes the energy by
5.7e−14 Eh and the gradient by at most 1.23e−12 Eh/bohr.

## Independent controls and the RKB rank

The reference uses PySCF 2.13.0 DHF, the full SSSS term and no Gaunt
or Breit correction. To transfer an occupied density, stack the two
Clebsch–Gordan matrices from `sph2spinor_coeff` to obtain $U$. With
$W=\mathrm{diag}(U,2cU)$ the starting density is $W^\dagger D_4 W$.
The factor $2c$ accounts for the reference normalization of the small
functions. A separate Cholesky orthogonalizer is attached to that DHF
instance. The positional starting density reaches `kernel` directly.
No process-wide linear dependency setting is changed.

For the specific input decks here
[PySCF's overlap threshold](https://github.com/pyscf/pyscf/blob/v2.13.0/pyscf/scf/hf.py#L1348-L1363)
can remove small-component directions while
[the occupation rule](https://github.com/pyscf/pyscf/blob/v2.13.0/pyscf/scf/dhf.py#L560-L580)
uses half the remaining dimension for the positive space. The table
counts eigenvalues below $-c^2$ of the **one-body** Hamiltonian after
the default metric filter. Indices are zero based. These counts are
obtained before any density iteration.

| Case | Minimum metric eigenvalue | Full → retained | Negative | First occupied index |
|---|---:|---:|---:|---:|
| OH | 1.887e−6 | 64 → 64 | 32 | 32 |
| NH₂ | 6.714e−7 | 160 → 158 | 78 | 79 |
| PH₂ | 3.345e−7 | 220 → 216 | 106 | 108 |
| HBr | 8.681e−7 | 128 → 126 | 62 | 63 |
| HI | 1.292e−6 | 164 → 164 | 82 | 82 |

On PH₂ this skips both partners of the lowest electronic level.
The first electronic core eigenvalue is −113.6622 Eh, but occupation
starts at −29.0769 Eh. A default DHF calculation converged at
−178.40404458 Eh versus −342.69012236 Eh with the complete space.
For NH₂ and HBr the initial default DHF runs did not converge.
Compare runs in equal spaces at equal occupations before using the
difference to assess the Hamiltonian. This diagnosis concerns the
specified PySCF version and basis sets.

| Complete RKB, matched stationarity | ΔE, Eh | Max Δgradient, Eh/bohr |
|---|---:|---:|
| OH, original branch | 8.53e−14 | 1.46e−12 |
| OH, relaxed branch | 5.69e−14 | 1.23e−12 |
| NH₂, uncontracted cc-pVDZ-DK | 2.93e−12 | 7.61e−11 |
| PH₂, uncontracted cc-pVDZ-DK | 2.73e−12 | 6.22e−12 |
| HBr, cc-pVDZ-DK | 4.55e−12 | 2.75e−11 |
| HI, ANO-RCC@6s5p3d on I, cc-pVDZ-DK on H | 1.82e−12 | 1.44e−10 |
| Xe, ANO-RCC@6s5p3d | 3.64e−12 | 3.60e−25 |

HI and Xe use the finite Dyall nuclear charge model. The zero atomic
gradient is a translation check. HI gives a nontrivial force comparison.
For magnetic observables of an odd-electron spinor see
[the Kramers-pair construction](M6_SPINOR_DOUBLET.md).

The spherical spinor ERI test has maximum absolute error 1.28e−13
on CPU and A100. Differentiating an independent spinor Coulomb probe
twice, using steps 0.002 and 0.001 bohr with extrapolation, reproduces
the combined contact and EFG tensor to 5.78e−9 atomic units.

We used 456 reoptimized perturbed determinants per backend. Neutral
HeH₂ and its one-electron trication use $c=12$. HeH₂⁺, LiH and Cartesian
water use the physical speed of light. Every molecule was tested at zero
and nonzero field using all Cartesian nuclear and field directions with
steps 0.001 and 0.0005 in atomic units. These checks used the independent
center derivatives before translation reduction.

| Maximum absolute error | CPU | A100 |
|---|---:|---:|
| Nuclear gradient vs energy differences, Eh/bohr | 3.18e−10 | 3.63e−10 |
| Dipole vs negative field slope, $e\,a_0$ | 5.05e−9 | 5.05e−9 |
| Translational force balance, Eh/bohr | 8.82e−14 | 2.89e−15 |
| Torque balance, Eh | 1.37e−10 | 1.37e−10 |

Across these cases CPU and GPU energies differ by at most 8.53e−14 Eh
and dipoles by 5.07e−14 atomic units. Repeating all 912 displacements
after the separate Cholesky orthogonalizations and translation reduction
gave maximum force errors of 1.23e−10 Eh/bohr and dipole errors of
5.06e−9 atomic units. For HBr the two-body gradient on a single CPU core
took 92.06 s on all centers and 6.95 s with translation reduction.
The largest change in that term was 4.75e−13 Eh/bohr.

## Reproduction

```bash
python -m pytest -q tests/test_x2c_spinor*.py
for device in "" --gpu
do
    python -m benchmarks.x2c_spinor $device
    python -m benchmarks.x2c_spinor --scan $device
    python -m benchmarks.x2c_spinor --label oh --stabilize $device
    for label in one pair cluster lih water
    do
        python -m benchmarks.x2c_spinor --finite --label "$label" $device
        python -m benchmarks.x2c_spinor --finite --field --label "$label" $device
    done
done
for label in oh nh2 ph2 Br I Xe
do
    python -m benchmarks.x2c_spinor --label "$label" --matched
done
python -m benchmarks.x2c_spinor --translation --label Br
```

The last command evaluates all integrals twice for the same determinant.
Use `--label oh` alone for a separate default DHF calculation. A failed
reference SCF has `converged=false` and no reported energy difference.
