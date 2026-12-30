# Degenerate spin-flip EOM-CCSD derivatives

At a real, isolated semisimple degeneracy the first derivatives of the
total energies depend on the approach direction. The [SF implementation](../electrolites/ueom_sf_degenerate.py)
computes the ordered matrices of nuclear derivatives and relaxed spin
densities in the whole tied subspace. Both raising and lowering transitions
are supported, **one spin direction per calculation**. An energy coincidence
between opposite spin projections does not require a joint solve for the
spin-conserving perturbations considered here.

## Methyl radical

The planar doublet at a C–H distance of 1.08 Å gives a degenerate pair
in the lowering sector. Use a GPU and a converged real molecular DFUCCSD
reference with the same restrictions as [isolated SF gradients](M3_UEOM_SF_GRAD.md#scope-and-numerical-limits).

```python
import numpy as np
from pyscf import gto, scf
from electrolites.dfuccsd import DFUCCSD
from electrolites import ueom_sf_degenerate as sf

phi = np.arange(3) * (2*np.pi/3)
atoms = [('C', (0., 0., 0.))]
atoms.extend(('H', (1.08*np.cos(a), 1.08*np.sin(a), 0.)) for a in phi)
mol = gto.M(atom=atoms, spin=1, basis='sto-3g', verbose=0)
mf = scf.UHF(mol).run(conv_tol=1e-13, conv_tol_grad=1e-10, max_cycle=200)
cc = DFUCCSD(mf)
cc.conv_tol, cc.conv_tol_normt, cc.max_cycle = 1e-13, 1e-11, 200
cc.kernel()

r = sf.kernel(cc, [1, 2], delta_ms=-1)
d = np.zeros((mol.natm, 3))
d[1, 0] = 1.
print(r.energy)                  # -38.7671487123 Eh
print(r.slopes(d))               # [-0.08503285, 0.00218815] Eh/bohr
print(r.branch_gradients(d))     # (2, 4, 3) in the same order
print(r.mean_gradient)           # (4, 3)
print(r.dm1_matrix.shape)        # (2, 2, 2, 8, 8)
speeds, axes = r.branching_plane()
print(speeds)                    # [0.32994820, 0.32994820] Eh/bohr

pairs = cc.eomsf_pairs(4, delta_ms=-1, conv_tol=1e-12)
small = sf.from_pairs(cc, pairs, [1, 2], delta_ms=-1)
np.testing.assert_allclose(small.slopes(d), r.slopes(d), atol=1e-8)
```

At this geometry the two gap slopes coincide. The orientation of axes
within their plane is arbitrary. Compare the Cartesian projectors or
the energy slopes along fixed directions. For a two-state space the
[branching plane](M3_EOM_DEGENERATE.md#first-order-splitting-of-two-states)
describes the gap, while `slopes` includes the common motion of the
energy center. Adding `relative=True` to `slopes`, `directional_matrix`
or `branch_gradients` removes the CCSD reference derivative. The solver
does not normalize the tangent or assign labels across a crossing.

## Selecting the states

Indices are zero-based, consecutive and **within the requested sector**.
This applies even when `pairs` contains both directions. Use a separate
call for each sign of `delta_ms`. A state with a given spin projection
need not have definite total spin.

* `kernel` forms the full Jacobian of the chosen sector with batched
  device actions. A dense host eigensolve and SVD give the two null
  spaces and their conditioning, as in [the complete EOM procedure](M3_EOM_DEGENERATE.md#numerical-safeguards-and-cost).
  Root energies are ordered by their real parts. The complete spectrum
  is checked. This is intended for small spaces.
* `from_pairs` reuses [paired left and right roots](M3_UEOM_SF_LEFT.md).
  Supply the lowest roots through the first root above the tie, unless
  the whole sector is present. The program verifies the spin direction,
  biorthogonality and residuals on the current Jacobian, and checks the
  transformed invariant subspace at the common energy. `nsearched` gives
  the number of supplied states of that spin and `dimension` the full
  dimension of its sector. `gap` is the smallest distance to another
  **examined** root. An incomplete Davidson window can omit a state
  even with small residuals. Check convergence with a wider window or
  with `kernel` when feasible.
* Both paths require at least two roots, an energy spread up to 1e−9 Eh,
  and exclusion of other real roots within 1e−7 Eh in the selected
  sector. They reject a spectral projector whose estimated norm exceeds
  1e5. For isolated roots use [the single-state solver](M3_UEOM_SF_GRAD.md).
  Do not turn a resolved avoided crossing into a degeneracy by changing
  the eigenvalues. A defective root, a singular orbital response or a
  missing part of a multiplet invalidates the analysis.

## Ordered response

For the common center $\omega$ the left and right columns satisfy
$L^\mathsf{T} J = \omega L^\mathsf{T}$, $J R = R\omega$ and
$L^\mathsf{T}R = I$. The result stores both sets as rows in the full
Euclidean packed space, with the opposite spin block zero. For each
Cartesian component $a$ we compute

$$G_{ij,a} = \delta_{ij}\partial_a E_{\rm CC} +
             L_i^\mathsf{T}(\mathrm d_a J)R_j .$$

The second term includes amplitude and orbital relaxation. This is
the restriction to the crossing subspace in
[Kjønstad et al., Eqs. (27)–(33)](https://arxiv.org/pdf/1708.01252#page=6)
with the [spin-flip stationary derivative](M3_UEOM_SF_GRAD.md#stationary-derivative)
applied to every ordered pair. In particular the correction to the
off-solution Lambda singles action involves $L_{2,i}(JR_j)_1 =
\omega L_{2,i} R_{1,j}$ even when $L_i^\mathsf{T} R_j=0$. Only the
explicit scalar reference contribution carries a Kronecker delta.
The response driver differentiates $E_{\rm CC}+L_i^\mathsf{T}J R_j$.
Subtract the common reference response once on off-diagonal entries.

Each `dm1_matrix[i,j]` contains two symmetric orbital blocks in the
full alpha and beta MO bases. It differentiates real symmetric
one-electron perturbations, including shifts on only one spin.
The respective traces are $(N_\alpha+\Delta M_s)\delta_{ij}$ and
$(N_\beta-\Delta M_s)\delta_{ij}$. `difference_dm1_matrix` removes the
reference from each diagonal. These are relaxed derivatives. For
optical transition matrix elements use [the ordered SF transition densities](M3_UEOM_SF_DENSITY.md).

A real nonsingular input `basis=S` changes the right columns to $RS$
and the left rows to $S^{-1}L^\mathsf{T}$ before the solves. Thus both
derivative matrices transform as $S^{-1}G S$. The state indices must
retain their order. Averaging the two off-diagonal blocks can spoil
the eigenvalue slopes. The normalized trace gives the derivative of
the mean energy without choosing a direction. A limiting gradient for
each branch requires a direction that splits all the branches at first
order. Complex directional eigenvalues are reported as an error.

## Independent checks

The [PySCF reference driver](../benchmarks/ueom_sf_degenerate.py) builds
all right Jacobian columns and assigns spin sectors by unpacking the
amplitudes. It uses no left vector or response data from the analytic
calculation. The [archived values](../benchmarks/data/ueom_sf_degenerate_pyscf.json)
cover four STO-3G references, each with one center and 20 displaced
solves. Every point recomputes HF, fitted UCCSD and the full SF
spectrum. Two normalized nuclear tangents use steps of 0.001 and
0.0005 bohr. A dipole combination and two spin-selective fields use
0.0004 and 0.0002 in atomic units. The energy order is reversed on the
negative side of the tie before central differencing. The final
estimate is $(4D(h)-D(2h))/3$. This branch ordering serves only
to check slopes at the center.

| System | ΔMₛ | Indices | Dimension | Center energy, Eh | Largest nuclear slope error | Largest field error |
|---|---:|---|---:|---:|---:|---:|
| H₃⁺, UHF | −1 | 0,1 | 3 | −0.8804085631 | 1.3e−12 | 4.4e−12 |
| H₃⁺, UHF | +1 | 0,1 | 3 | −0.8804085631 | 2.3e−12 | 6.5e−12 |
| CH₃, UHF | −1 | 1,2 | 260 | −38.7671487123 | 2.6e−10 | 1.6e−10 |
| CH₃, UHF | +1 | 0,1 | 144 | −38.5041825311 | 1.2e−8 | 2.5e−10 |
| CH₃, ROHF | −1 | 1,2 | 160 | −38.7670338900 | 6.3e−11 | 9.7e−11 |
| CH₃, ROHF | +1 | 0,1 | 81 | −38.5038212174 | 1.2e−8 | 2.2e−10 |
| CH₄, UHF | −1 | 1,2,3 | 208 | −39.1390721127 | 5.3e−11 | 3.1e−10 |

These are maximum absolute errors for the dense A100 calculation in
Eh/bohr or the corresponding field units. The CH₃ UHF reference has
exact HF integrals and no frozen orbitals. The CH₃ ROHF and tetrahedral
CH₄ calculations fit HF with Weigend's auxiliary basis and freeze C 1s.
All carbon systems fit correlation with PySCF's MP2 auxiliary choice.
The seven paired-root calculations also give nuclear slope errors
below 1.2e−8 and field errors below 3.3e−10. For CH₃ UHF raising,
the nuclear error falls from 7.06e−5 through 1.77e−5 to 1.16e−8 Eh/bohr.
The dense and iterative paths agree in energy with the independent
centers to 4.2e−13 Eh.

### Two-electron limit

Place three protons on a circle of radius 0.702 Å at 120° intervals.
For H₃⁺ both the reference and correlation use the same Weigend fit.
Each final spin sector spans the entire three-dimensional two-electron
determinant space of that spin projection. An independent CI matrix in
symmetrically orthogonalized AOs uses only one-electron integrals,
antisymmetrized fitted Coulomb terms and the nuclear energy. Across the
center, displacements and fields, all three eigenvalues differ from
the independently solved SF energies by at most 3.45e−15 Eh.

Two orthonormal in-plane distortions come directly from the nuclear
coordinates, $(x,-y,0)$ and $(y,x,0)$ divided by the norm of the centered
geometry. Evaluating the CI gap at 12 angular positions, their antipodes
and two radii gives 0.43027807717 Eh/bohr with a spread below 7e−12
after extrapolation. The GPU test compares both slopes and the plane
projector, including after a nonorthogonal mixing of the states.

### Matrix elements and a larger space

A [second check](../benchmarks/ueom_sf_projected.py) tests individual
off-diagonal entries directly. Freeze the left
and right **state basis** at the center and transport the occupied and
virtual columns separately with orthogonal polar factors of the
cross-geometry AO overlaps. Induce the same transformations on the SF
singles and doubles. At each displaced point apply PySCF's right Jacobian
to the transported columns and project with the corresponding left rows.
Differentiating the basis transformation contributes a commutator with
$\omega I$ in the selected block, which vanishes. No coupled-cluster or
orbital amplitudes are held fixed in the displaced Hamiltonian.

To expose a transposed state index, set the first row of a two-state
change of basis to $(1.6,-0.45)$, leaving the second row unchanged.
For the three-state test apply this change to the first two states only.
The table reports the largest absolute errors over **all** matrix elements
after extrapolation using the same two nuclear and three field probes.
Individual entries depend on the chosen central basis.

| System | ΔMₛ | Nuclear derivative, Eh/bohr | One-body derivative, atomic units |
|---|---:|---:|---:|
| CH₃ UHF | −1 | 2.03e−10 | 2.03e−10 |
| CH₃ UHF | +1 | 1.46e−11 | 1.73e−10 |
| CH₃ ROHF | −1 | 6.48e−11 | 1.23e−10 |
| CH₃ ROHF | +1 | 1.04e−10 | 2.22e−10 |
| CH₄ UHF | −1 | 6.16e−11 | 2.82e−10 |
| CH₃ UHF cc-pVDZ | −1 | 3.02e−10 | 9.39e−10 |
| CH₃ UHF cc-pVDZ | +1 | 1.01e−10 | 4.96e−10 |

The last two rows use frozen C 1s, fitted HF and a five-root Davidson
request. The lowering calculation returns six
states after completing a second tie and selects indices 2 and 3 from
a sector of dimension 7300. The raising calculation selects 0 and 1
from dimension 5184. Their total energies are −39.4446618354 and
−39.2939977727 Eh. Requesting eight roots returns eight and nine
respectively. The center energies change by less than 4e−13 Eh and
the new ordered nuclear and field errors stay below 2.6e−10 and
8.9e−10. The matrix check tests derivatives in these
subspaces and does not prove that every lower root was found.

## Cost and reproduction

For multiplicity $m$ the procedure solves one reference and $m^2$
ordered response problems. They run sequentially with the spin-orbital
storage of [isolated SF](M3_UEOM_SF_GRAD.md#scope-and-numerical-limits).
Both packed spin sectors enter the actions. The dense path additionally
needs quadratic host storage in the selected sector dimension for the
Jacobian, eigensolver and SVD. The paired path stores the subspace and
the Davidson basis instead. Host response matrices use order
$m^2 n_\mathrm{MO}^2$ storage.

A single A100-SXM4-40GB with one BLAS and OpenMP thread per process
gave these lowering-sector wall times for fresh processes. Timings
begin after module import and device initialization. The reference
includes molecule, HF and DF-UCCSD setup. The response includes the
verification of reused roots. Shared caches were available. Process
RSS uses the observed Linux high-water mark. Device use sampled every
0.25 s with `nvidia-smi` includes allocator reservations and gives
a lower bound on the peak. The two references have different orbital
and fitting choices, so their timings do not measure a speedup.

| CH₃ model | Requested / returned | HF + CC, s | Paired solve, s | Response, s | Total, s | RSS, MiB | Device, MiB |
|---|---:|---:|---:|---:|---:|---:|---:|
| ROHF/STO-3G | 4 / 4 | 6.63 | 5.79 | 12.60 | 25.02 | 1197 | 634 |
| UHF/cc-pVDZ | 5 / 6 | 4.04 | 10.45 | 15.60 | 30.09 | 1180 | 724 |

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m pytest -q tests/test_ueom_sf_degenerate.py tests/test_eom_degenerate.py
python -m benchmarks.ueom_sf_degenerate --cpu "$SCRATCH/sf-deg.json" --jobs 8

# On a GPU node
file=benchmarks/data/ueom_sf_degenerate_pyscf.json
python -m benchmarks.ueom_sf_degenerate --gpu "$file"
python -m benchmarks.ueom_sf_degenerate --gpu "$file" --reuse
python -m pytest -q tests/test_ueom_sf_degenerate_gpu.py
python -m benchmarks.ueom_sf_projected ch3_ro --delta-ms 1 --jobs 4
python -m benchmarks.ueom_sf_projected ch3_dz --delta-ms -1 --jobs 4
python -m benchmarks.dlpno_resource_monitor --interval 0.25 \
  --output "$SCRATCH/sf-memory.json" -- \
  python -m benchmarks.ueom_sf_projected ch3_dz --nroots 5 --profile
```

The tests use independent Hamiltonian and derivative controls. They do
not assume an ORCA implementation of SF-EOM-CCSD.
