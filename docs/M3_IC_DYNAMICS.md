# Internal conversion by finite-mode wavepacket propagation

Use this model to follow populations and coherences through a crossing
of excited states. Keep both sides in a single electronic subspace.
The code propagates a closed system in a finite oscillator basis, with all
linear couplings acting throughout the evolution. Population may flow back.
An irreversible lifetime does not follow from the last recorded population.

For a thermal rate between well separated groups see
[excited-state IC](M3_IC_SUBSPACE.md). For an excited state decaying
to the ground state see [golden-rule rates](M3_NONRADIATIVE.md).
[ORCA 7 ESD §5.6.5](https://www.faccts.de/docs/orca/7.0/manual/contents/spectroscopyproperties/esd.html)
fixes the final IC state to S₀. Its
[NACME §5.7.20](https://www.faccts.de/docs/orca/7.0/manual/contents/spectroscopyproperties/tddft.html)
describes a ground-state and one excited-state pair. Neither section
documents a matching real-time evolution within an excited manifold.
This is an Electrolites extension. There is no ORCA discrepancy claim.

## A crossing with an analytic solution

```python
import numpy as np
from electrolites import nonradiative as nr

r = nr.ic_dynamics(
    [1420.], np.linspace(0., 50., 101),
    hamiltonian=np.zeros((2, 2)),
    slopes=np.array([[0., 610.], [610., 0.]])[..., None],
    levels=32, initial=1, temperature=280., resolve_levels=True,
)
print(r['population'][-1], r['purity'][-1])
print(r['level_population'][0][-1, :4])
print(r['max_norm_error'], r['max_energy_drift'])
print(r['boundary_population'].max(axis=0), r['boundary_residual'].max(axis=0))
```

For frequency $\nu$ and off-diagonal slope $g$, changing to the
eigenbasis of $\sigma_x$ gives two oppositely displaced oscillators.
With $\tau=2\pi c\,10^{-13}t_{\rm fs}$ for $c$ in m/s, set
$D=(g/\nu)^2[1-\cos(\nu\tau)]$ and let $\bar n$ be the Bose occupation.
The infinite-ladder result is
$P_2=[1-\exp(-2D(2\bar n+1))]/2$, $\langle n\rangle=\bar n+D$.
The test includes both the vacuum and a thermal preparation.

## From molecular orbitals

```python
import numpy as np
from pyscf import gto, scf
from electrolites import nonradiative as nr

angles = 2*np.pi*np.arange(3)/3
atoms = [('N', (0., 0., 0.))]
atoms += [('H', (.94*np.cos(t), .94*np.sin(t), .38)) for t in angles]
mol = gto.M(atom=atoms, basis='def2-svp', verbose=0)
mf = scf.RHF(mol).run(conv_tol=1e-12, conv_tol_grad=1e-8)
times = np.arange(0., 20.1, .25)
rho = np.diag([.5, .5, 0., 0.])
d = nr.run(mf, 'ic_dynamics', nroots=6, solver='dense', roots=[4, 5, 2, 3],
           modes=[1, 2], initial=rho, time_fs=times, levels=56)
print(d['frequency'], d['population'][-1, 2:].sum())
# Reuse the same normal coordinates, axes, and projected gradients.
larger = nr.ic_dynamics(d['frequency'], times, hamiltonian=d['hamiltonian'],
                        slopes=d['slopes'], initial=rho, levels=64)
p = d['population'][:, 2:].sum(axis=1)
print(np.max(abs(p-larger['population'][:, 2:].sum(axis=1))))
```

The initial density equally populates the upper doublet and puts both
oscillators in their ground states. The two NH₃ modes here are near
1793.605 cm⁻¹. At 20 fs the lower doublet carries about 0.45822015.
Here is the dependence on the number of levels in **each** mode on the
same grid and axes. Each maximum is over all 81 output times.

| Levels | Lower population at 20 fs | Largest single-mode top population | Largest total boundary residual (cm⁻¹) |
|---:|---:|---:|---:|
| 12 | 0.10049700 | 5.68 × 10⁻² | 4053 |
| 24 | 0.48006598 | 1.59 × 10⁻³ | 850 |
| 32 | 0.45836769 | 1.89 × 10⁻⁵ | 120 |
| 40 | 0.45821938 | 4.02 × 10⁻⁸ | 6.30 |
| 48 | 0.45822016 | 1.55 × 10⁻¹¹ | 0.136 |
| 56 | 0.45822015 | 1.41 × 10⁻¹⁵ | 0.00140 |
| 64 | 0.45822015 | 3.73 × 10⁻²⁰ | 0.00000772 |

The largest population change from 56 to 64 levels is $1.91\,10^{-10}$.
Even the 12-level simulation conserves norm to $2\,10^{-14}$. These
numbers test the finite **two-mode local model**. The structure, selected
roots, missing modes and neglect of higher derivatives limit its physical
interpretation.

### Building and reusing the electronic model

* `ic_lvc_from_td(td, roots, modes=...)` constructs the model without
  propagation. `ic_dynamics_from_td(td, roots, time_fs, ...)` runs both.
  `run` accepts `spin='triplet'` and `tda=False` as in
  [the grouped driver](M3_IC_SUBSPACE.md). Converge all requested
  restricted, real, same-spin response roots. The TD path has no S₀
  row, spin mixing or spin-changing operator. Full TD uses the same
  approximate $X,Y$ metric as [excited-state IC](M3_EXCITED_IC.md).
* `roots` are distinct one-based TD labels. Their given order fixes
  the rows and columns of every electronic array. In the TD drivers,
  integer `initial=4` in the example means **root 4**, the first row.
  In the array API `ic_dynamics` the same row is **initial=1**.
  Vectors, densities and packets always use the supplied order.
* `min_gap` in cm⁻¹ checks the selected manifold against all computed
  roots outside it, with a numerical floor of $10^{-9}$ hartree.
  Include a higher root when truncating a response space. `separation`
  is the smallest external gap, infinite for a complete response space.
  The model never divides by a gap between selected roots. Exact
  degeneracies there are allowed. Phase or basis changes require the
  same transformation of the preparation and observables.
* `gradient_matrix[s,t,A,x]` is a projected total Hamiltonian derivative
  in hartree/bohr obtained by polarizing the response gradient. Diagonals
  include the ground-state force contribution. The default `etf=True`
  uses the electron translation factor convention. At the reference the
  electronic energies are vertical gaps in cm⁻¹. A constant common
  electronic energy shifts the energy and phase only.
  Off-diagonal slopes here already couple the states. Adding the
  kinetic derivative couplings from the golden-rule model would mix
  two different representations.
* Use a native ground-state curvature or one supplied `hessian` in
  hartree/bohr², `mass` in amu. `modes` selects distinct **zero-based**
  entries of `all_frequencies` in cm⁻¹. `mode_index` and `modes` in
  the result give their indices and mass-normalized Cartesian directions.
  For frequency $\nu_m$ and direction $L_m$, the step per unit
  dimensionless displacement in bohr is
  $L_m\sqrt{W/(\nu_m\,{\tt AMU2AU})}$, with $W$ the hartree to cm⁻¹
  conversion. Contract the gradient with this step and multiply by $W$
  to get the reported slopes. Frequencies must exceed `cutoff`.
  Without explicit selection or positive cutoff an unstable mode raises.
* The gradients define a **local** diabatic expansion around one
  geometry. The code does not build a global diabatic basis, follow
  electronic character along a trajectory, or update the Hamiltonian
  at new geometries. Recheck the choice of roots and the linear model
  over the displacements reached by the wavepacket.

## Array model, preparation and outputs

For $s$ electronic states and $M$ oscillators the Hermitian matrices
$H_e$ (`hamiltonian`) and $G_m$ (`slopes[:,:,m]`) may be complex.
All energies and frequencies are in cm⁻¹ and slopes are per unit
dimensionless displacement. With $N_m$ retained levels per mode,

$$
H=H_e\otimes I+\sum_m \nu_m n_m+
        \sum_m G_m\otimes q_m,\qquad
q_m=\frac{a_m+a_m^\dagger}{\sqrt2},\quad
p_m=\frac{a_m-a_m^\dagger}{i\sqrt2}.
$$

Here $n=a^\dagger a$, with levels $0,\ldots,N_m-1$. The common
$\sum_m\nu_m/2$ zero point is omitted throughout. Adding it multiplies
each ket and the autocorrelation by $\exp(-i\tau\sum_m\nu_m/2)$.
`time_fs` contains strictly increasing nonnegative times from a
preparation at zero, even when the first sample is later.

* `initial` accepts a one-based index, normalized complex electronic
  vector, or Hermitian positive semidefinite density with trace one.
  `quanta` is a sequence of retained number states, default all zero.
  With `temperature` > 0 K the oscillators instead start as an
  independent canonical mixture of the uncoupled number states. This
  is vertical preparation, without equilibration on the coupled surface.
* For positive temperature, `thermal_basis_tail` is the probability
  outside the chosen product basis before conditioning,
  $1-\prod_m[1-\exp(-N_m\nu_m/k_BT)]$, using $k_B$ in cm⁻¹/K.
  `thermal_discarded` measures any additional discarded mass **within**
  that conditional distribution. The code keeps whole energy shells,
  dropping at most `thermal_tol` (default $10^{-10}$). Use zero for
  all finite-basis states with representable positive weight.
  The total omitted initial mass is
  `thermal_basis_tail + (1-thermal_basis_tail)*thermal_discarded`.
  Enlarge `levels` as well as decreasing `thermal_tol` when needed.
* Electronic eigenvectors and retained oscillator states give the
  product ensemble `packet_count` with normalized `packet_weights`.
  The default `max_packets=128` rejects a more expensive mixture.
  Propagation streams one packet at a time. Observables are combined
  with these weights. Purity is computed **after** averaging densities.
* Alternatively, supply `packet` alone as a normalized complex ket
  shaped `(s, *levels)`, including entangled states. For a single packet,
  `final_packet` has the same shape and may be used to restart with a
  fresh time origin and unchanged axes. For an initial pure density its
  global phase depends on the eigensolver. For a mixture it is `None`.
  The electronic reduced matrix alone lacks the correlations for restart.

All observable arrays are host arrays, time first. For ket components
$C_{i,\mathbf n}(t)$, sums below also include the ensemble average.

| Field | Meaning |
|---|---|
| `electronic_density` | $\rho_{ij}=\sum_{\mathbf n}C_{i,\mathbf n} C^*_{j,\mathbf n}$ in the supplied electronic basis. Off-diagonals are coherences. This is dimensionless and distinct from a one-electron AO transition density. |
| `population`, `norm`, `purity` | Diagonal of $\rho$, its trace (squared norm for a pure packet), and $\operatorname{Tr}\rho^2$. The propagation does not renormalize frames. |
| `autocorrelation` | Complex $\operatorname{Tr}[\rho_{\rm full}(0)\exp(-i\tau H)]$, unity at time zero. |
| `coordinate`, `momentum`, `occupation` | Means of $q_m$, $p_m=-i\partial_{q_m}$ and $n_m$, dimensionless, in the common oscillator basis. |
| `level_population` | When `resolve_levels=True`, one array per mode of shape `(times, N_m)` with marginal number probabilities, summing to `norm`. Default `None`. |
| `boundary_population`, `boundary_residual` | Probability in each highest retained number state and RMS coupling into its first omitted neighbor (cm⁻¹). |
| `energy`, `initial_energy` | $\langle H\rangle$ in cm⁻¹ on the output grid and at preparation, respectively. |
| `max_norm_error`, `max_energy_drift` | Largest absolute deviation from unity and from the prepared energy (cm⁻¹). |

### Three separate convergence checks

1. **Preparation.** Inspect both thermal tails and the number of retained
   packets. A small omitted probability need not control the error of
   unbounded observables like energy.
2. **Oscillator basis.** Set `levels` to one integer or a sequence of
   integers $\ge2$. For product projector $P$, $(1-P)HP$ can only
   raise one occupied boundary. Its mutually orthogonal contributions give
   `boundary_residual[:,m]` equal to
   $\sqrt{N_m\langle G_m^\dagger G_m\,\Pi_{N_m-1}\rangle/2}$,
   with $\Pi$ the top-level projector in mode $m$. The Euclidean norm
   across modes is the total residual. A dark electronic combination
   can have large edge population and zero residual. For the same
   initial ket in both spaces, variation of constants bounds the
   wavefunction error by the integral of the residual over $\tau$.
   Sampled maxima or a coarse quadrature are only diagnostics. Increase
   the cutoffs and compare the observables over the actual time interval.
3. **Polynomial propagation.** `tol` defaults to $10^{-11}$ per complete
   propagation. `truncation_bound` applies to the propagator polynomial
   on the finite basis in exact arithmetic. Roundoff, thermal omissions
   and physical basis errors are separate. Check norm, energy, a tighter
   tolerance and another `window` where accuracy matters.

## Propagation and device boundary

The matrix-free action contracts $H_e$ and $G_m$ with electronic rows
and gathers oscillator neighbors. No full Hamiltonian or time-evolution
matrix is allocated. The default `max_dimension=1000000` bounds
$D=s\prod_m N_m$. Storage includes up to 12 polynomial vectors and
`window` frames (default 16), plus temporary vectors and returned
observables. A complex vector takes $16D$ bytes. Use a smaller window
when memory is scarce. `max_steps=100000` limits the sum of polynomial
orders for **one** packet. For $K$ packets the work scales with $K$.

The electronic and harmonic spectral midpoints set `energy_center`.
Their half widths plus
$\sum_m\Vert G_m\Vert_2
(\sqrt{(N_m-1)/2}+\sqrt{(N_m-2)/2})$
bound the radius by the maximum row sum of each $q_m$.
The code adds a small safety margin and uses
$A=(H-E_c)/R$, with $E_c$ and $R$ returned in cm⁻¹.
In a window starting at the last propagated time, put $z=R\Delta\tau$.
The Chebyshev series is

$$
e^{-iE_c\Delta\tau}\sum_{k\ge0}(2-\delta_{k0})(-i)^k J_k(z)T_k(A).
$$

The recurrence uses the same polynomial vectors for every requested time
in a window. See [Tal-Ezer and Kosloff, §II](https://openscholar.huji.ac.il/sites/default/files/ronniekosloff/files/jcp1.448136.pdf)
and [Katz, Baer and Kosloff on multiple output times](https://ronniekosloff.huji.ac.il/sites/default/files/ronniekosloff/files/1-s2.0-000926149500499t-main.pdf).
For first omitted order $n>z_{\max}$ take
$a=\operatorname{acosh}(n/z_{\max})$. On the circle of radius $e^a$
the [Bessel generating function](https://dlmf.nist.gov/10.12#E1)
bounds the tail by
$2\exp(z_{\max}\sinh a-na)/(1-\exp(-a))$.
Combining per-window errors $\epsilon_j$ gives
$\prod_j(1+\epsilon_j)-1$. `chebyshev_orders` lists the retained
highest degrees.

Use `backend='gpu'` in the array API or `spectral_backend='gpu'`
in either molecular driver. CuPy runs a fused complex128 Hamiltonian
and recurrence kernel, matrix products for polynomial sums, and
expectation values on device. Validation, normal modes, small electronic
eigensystems, weights, time scheduling and SciPy Bessel coefficients
stay on the host. The molecular `backend` follows the PySCF reference,
independent of `spectral_backend`. The default propagator is CPU.

## Independent checks

```sh
python -m pytest -q tests/test_ic_dynamics*.py tests/test_ic_subspace*.py
python -m benchmarks.ic_dynamics_td h3-s h3-t nh3-s nh3-pbe0-s --gpu
python -m benchmarks.ic_dynamics_td h3-s nh3-s --no-etf
python -m benchmarks.ic_dynamics small medium published --repeat 3 --sparse
python -m benchmarks.ic_dynamics tiny small medium --repeat 3 --sparse
python -m benchmarks.ic_dynamics medium published large larger extended extra fine finest --gpu-only
```

The tests compare complex kets, mixed-state observables, occupations and
the omitted neighbor block with explicit Kronecker matrices and dense
exponentials. They check a displaced oscillator's complex phase and
momentum, the thermal crossing above, and the weak-coupling limit.
For an initially occupied upper state with gap $\Delta$,
$P_{\rm lower}/g^2 \to \tau^2{\rm sinc}^2[(\Delta-\nu)\tau/2]/2$
with $\mathrm{sinc}(x)=\sin(x)/x$. Halving the slope reduces the leading
error by four, both at and away from resonance.

Degenerate electronic rotations, complex rephasing, mode permutations
and reflections transform the observables covariantly. An additional
two-mode $E\otimes e$ test uses $g(q_x\sigma_z+q_y\sigma_x)$.
A cyclic permutation of the Pauli matrices in
[Schultz, Nunner and von Oppen, §II.A](https://www.physik.fu-berlin.de/en/einrichtungen/ag/ag-von-oppen/papers/0702489.pdf#page=2)
gives the conserved pseudorotation
$J=q_xp_y-q_yp_x+\sigma_y/2$. The test checks both the exchange
of vibrational and electronic contributions and the total. Arbitrary
mode rotations need a converged cutoff because a rectangular finite
basis need not be invariant under them.

For H₃⁺ and NH₃ the benchmark independently solves the displaced
electronic problems. It aligns the full four-root space by polar
decomposition of the overlap, then differentiates transported total
energies with dimensionless steps 0.004 and 0.002. After Richardson
extrapolation, the largest slope differences were $1.02\,10^{-6}$
and $1.30\,10^{-5}$ cm⁻¹ for the RHF references of H₃⁺ and NH₃.
Both ETF conventions were checked for RHF singlets. An additional
PBE0/TDA NH₃ test, with one H shifted by 0.0001 Å and PySCF grid
level 1, gave $1.46\,10^{-5}$ cm⁻¹ with ETF.

In the molecular GPU checks, we align the separately converged electronic
solutions by a single rotation of the four-root overlap. Both calculations
use the same supplied ground Hessian to fix the mode axes. This tests
device consistency at a deliberately small cutoff of 12 levels per mode
over 20 fs. The benchmark also propagates the GPU-built Hamiltonian
on CPU to separate electronic and propagation errors.

| Reference and response | Max ΔHₑ (cm⁻¹) | Max ΔG (cm⁻¹) | Max Δρ | Fixed model |
|---|---:|---:|---:|---:|
| H₃⁺ RHF singlet TDA | 1.22 × 10⁻⁶ | 9.98 × 10⁻⁸ | 3.54 × 10⁻¹¹ | 5.33 × 10⁻¹⁵ |
| H₃⁺ RHF triplet TDHF | 1.14 × 10⁻⁶ | 7.66 × 10⁻⁸ | 2.48 × 10⁻¹¹ | 5.33 × 10⁻¹⁵ |
| NH₃ RHF singlet TDA | 3.26 × 10⁻⁴ | 4.15 × 10⁻⁶ | 7.10 × 10⁻⁸ | 1.33 × 10⁻¹⁵ |
| NH₃ PBE0 singlet TDA | 1.26 × 10⁻⁴ | 7.44 × 10⁻⁶ | 3.22 × 10⁻⁸ | 1.78 × 10⁻¹⁵ |

The first three error columns compare the independent solutions. The last
column gives the largest difference in density, purity, coordinates,
momenta, occupations or complex autocorrelation using identical arrays.

### Four-mode pyrazine

[G. A. Worth, QUANTICS, Figs. 4 and 6](https://discovery.ucl.ac.uk/id/eprint/10089048/1/paper_revised.pdf#page=25)
specifies the oscillator axes, Hamiltonian and preparation. The
[operator parameters](https://discovery.ucl.ac.uk/id/eprint/10089048/1/paper_revised.pdf#page=28)
are in eV. With electronic order S₁, S₂, the energies are
$(-0.46165,+0.46165)$. The only off-diagonal slope is 0.1825 on
mode 10a. The table gives the diagonal slopes and the original
primitive oscillator counts.

| Mode | Frequency (eV) | S₁ slope (eV) | S₂ slope (eV) | Levels |
|---|---:|---:|---:|---:|
| 10a | 0.09357 | 0 | 0 | 22 |
| 6a | 0.0740 | −0.0964 | 0.1194 | 32 |
| 1 | 0.1273 | 0.0470 | 0.2012 | 21 |
| 9a | 0.1568 | 0.1594 | 0.0484 | 12 |

Prepare the S₂ vacuum and output every 0.5 fs through 120 fs.
These are populations of fixed diabatic rows throughout the propagation.
The benchmark label `published` denotes **the basis sizes and
Hamiltonian**. The following populations were computed here.
Starting on S₂ at even $n_{10a}$ keeps S₂ on the even levels and
S₁ on the odd levels. The independent `--sparse` check removes the
electronic index entirely, forms a sparse oscillator operator in eV
and uses SciPy `expm_multiply` (scaled Taylor, $\hbar$ in SI).
At 13 times the S₂ populations agree to $2\,10^{-13}$, complex
autocorrelations to $3\,10^{-14}$ and occupations to $5\,10^{-12}$
in the original basis.

The cutoff sweep below compares **all 241** S₂ samples against the
preceding row, with the maximum taken over time. Per-mode counts follow
the order above. The benchmark raises `max_dimension` explicitly.

| Levels | Dimension | S₂ at 120 fs | Largest change | Largest top population |
|---|---:|---:|---:|---:|
| 12,12,12,12 | 41,472 | 0.3133514112 | | 0.140 |
| 22,32,21,12 | 354,816 | 0.1887228304 | 0.154 | 3.77 × 10⁻⁵ |
| 24,34,23,16 | 600,576 | 0.1887318267 | 8.30 × 10⁻⁵ | 3.93 × 10⁻⁶ |
| 28,36,24,18 | 870,912 | 0.1887432655 | 1.33 × 10⁻⁵ | 3.21 × 10⁻⁸ |
| 32,40,28,20 | 1,433,600 | 0.1887435842 | 1.72 × 10⁻⁶ | 4.80 × 10⁻¹⁰ |
| 36,44,30,24 | 2,280,960 | 0.1887435874 | 4.38 × 10⁻⁸ | 4.00 × 10⁻¹² |
| 40,48,32,26 | 3,194,880 | 0.1887435883 | 1.75 × 10⁻⁹ | 1.40 × 10⁻¹⁴ |
| 44,52,34,28 | 4,356,352 | 0.1887435883 | 4.81 × 10⁻¹¹ | 1.78 × 10⁻¹⁶ |


### Independent QUANTICS runs

The public [QUANTICS v1.2 archive](https://doi.org/10.17632/x9dcpc2r5c.1)
contains the original `inputs/pyr4.inp` and `operators/pyrmod4.op`.
We ran the supplied contracted multiconfiguration time-dependent
Hartree (MCTDH) deck, two variants, and an independent full primitive
harmonic-oscillator DVR calculation. The last run uses short iterative
Lanczos (SIL) and retains all 354,816 coefficients. All runs used the
same operator file. Here are the maximum absolute differences from
Electrolites on the same finite basis and with matched unit constants.

| QUANTICS run | S₂ at 120 fs | Max S₂ difference | Max complex autocorrelation difference |
|---|---:|---:|---:|
| `pyr4`, supplied MCTDH | 0.18652458 | 2.44 × 10⁻³ | 2.16 × 10⁻³ |
| `pyr4tight`, tighter integration | 0.18653241 | 2.32 × 10⁻³ | 2.08 × 10⁻³ |
| `pyr4more`, more single-particle functions | 0.18870633 | 1.79 × 10⁻⁴ | 1.40 × 10⁻⁴ |
| `pyr4exact`, full primitive SIL | 0.18872277 | 4.98 × 10⁻⁹ | 4.72 × 10⁻¹² |

The supplied MCTDH result changes little with tighter integration and
moves closer on enlarging the contraction. Full-product agreement is
within the eight printed decimals of population. This comparison
isolates contraction and integration at a fixed primitive cutoff.
The cutoff sweep above tests a separate error.

The comparison uses 241 populations. The supplied `auto=twice` deck
provides 241 complex samples up to 120 fs. In the variants `auto`
writes $C(2t)$, giving 121 samples in that interval. Restore the
common zero point of 0.225835 eV for all autocorrelations. In
`source/lib/utilities/keyunitsmod.f90` the v1.2 constants are
41.34137333656 atomic time units per fs and 27.21138386 eV per hartree.
Using current SI values gives maximum full-product differences of
$3.81\,10^{-7}$ for S₂ and $1.08\,10^{-6}$ for the complex correlation.
The comparator rescales the time grid by the known conversion ratio.
The production API and the cutoff sweep retain current SI constants.

To reproduce with a local QUANTICS installation, use separate run names.
We used serial gfortran 14 with `-O1 -fallow-argument-mismatch` and
external LAPACK. This compiler diagnosed a missing comma in v1.2
`source/propwf/datoutmod.f90`, FORMAT 803 line 225. We inserted the
comma after the first `a2` descriptor for printing state energies.
The numerical routines were unchanged.

1. Run the original `pyr4.inp`. QUANTICS reported one recovered backward
   Lanczos step and normal termination.
2. For `pyr4tight` change the run name, use `auto steps` for output,
   and set `CMF/var = 0.25, 1.0d-7`, `BS/spf = 8, 1.0d-7, 1.0d-5`,
   `SIL/A = 10, 1.0d-9`. Keep the original per-state SPF counts
   (7,7), (12,11), (6,5), (5,4).
3. For `pyr4more` retain the tighter settings and use SPF counts
   (12,11), (18,17), (10,9), (8,7).
4. For `pyr4exact` use `propagation exact` and `auto steps gridpop`.
   Remove the SPF section and use only `SIL/all = 25, 1.0d-11` in
   the integrator section. Our run took 240 successful Lanczos steps
   and required no step retries.
5. Run each file with `quantics -mnd NAME.inp`. Pass the corresponding
   name directories to the checker, which reads `log`, `output` and
   `auto`. Omit `--gpu` to run the Electrolites comparisons on CPU.

```sh
python -m benchmarks.ic_dynamics_quantics --gpu pyr4 pyr4tight pyr4more --exact pyr4exact
```


### Synchronized timings

Perlmutter shared node, one CPU thread or one NVIDIA A100-SXM4 40 GB,
Python 3.13, NumPy 2.3.5, SciPy 1.16.3 and CuPy 14.0.1. The molecular
checks used PySCF 2.13.0 and GPU4PySCF 1.8.1. The table reports median wall
seconds of three runs after a small library warmup. Each call includes
setup, propagation of one pure state over all 241 frames, observables
and transfer of results back to the host. The benchmark synchronizes
the current CUDA stream before and after the call. It excludes
electronic structure and the independent sparse reference.

| Dimension | CPU (s) | GPU (s) | CPU / GPU |
|---:|---:|---:|---:|
| 32 | 0.0415 | 0.0767 | 0.54 |
| 2,592 | 0.254 | 0.108 | 2.36 |
| 41,472 | 3.68 | 0.137 | 26.9 |
| 354,816 | 40.36 | 0.370 | 109 |

The first three rows are deliberately underconverged and illustrate
cost only. Device startup and kernel specialization can dominate small
jobs, including a 0.688 s first measured GPU call at dimension 32.
At 354,816 dimensions the CPU and GPU electronic density matrices
differed by at most $1.34\,10^{-13}$ and the final kets by
$3.1\,10^{-16}$. The largest 4,356,352-dimensional GPU case took
4.98 s in one timed call. Performance varies with the electronic
dimension, sampling grid, basis sizes, preparation and hardware.
