# Momentum and velocity-gauge electric response

Use the same real molecular HF or KS reference as for
[dipole and quadrupole response](M3_MULTIPOLE_RESPONSE.md). The CPU and
GPU implementations accept static, real and imaginary frequencies in
atomic units. The frequency must be off a response pole. Complex damped
response is outside this implementation.

```python
from pyscf import gto, scf
from electrolites import multipole as mp

mol = gto.M(atom="O 0 0 0; H 0 .76 .59; H 0 -.76 .59", basis="def2-svp")
mf = scf.RHF(mol).run(conv_tol=1.e-12, conv_tol_grad=1.e-8)
r = mp.velocity_polarizability(mf, .04)  # or mf.to_gpu()
print(r['velocity_static'], r['sum_rule_error'])
print(r['velocity'], r['modified_velocity'], r['length_velocity'])
print(r['velocity_residual'])
all_tensors = mp.polarizability(mf, .13j, velocity=True)
```

The default `mp.polarizability(mf)` still includes the static momentum
block. By default the dynamic call skips it. Passing `velocity=True`
includes every quantity above. Passing `velocity=False` suppresses all
momentum terms. The dedicated function avoids solving the additional
dipole and quadrupole perturbations. Results are host arrays. The first
index of `length_velocity` is the length component. Its antisymmetric
part is retained.

## Equations

Use the time-even and time-odd orbital blocks P = A+B and M = A−B.
Let r be the occupied-to-virtual position matrix and p the real
coefficient of ⟨a|p̂|i⟩/i, obtained with `int1e_ipovlp`. Stack the two
spin spaces for an unrestricted reference. The occupation factor f is
two for a doubly occupied spatial reference and one per spin otherwise.
For a frequency z we solve

```text
M t = p
P x − z y = t
M y − z x = 0
```

The [real block implementation](../electrolites/_polar_response.py) removes
i from y on the imaginary axis. It applies M and P through the SCF
response kernel. Both solves use Krylov iteration, residual refinement
and the original, unscaled response equations for the final error check.

| Key | Tensor | Interpretation |
|---|---|---|
| `velocity_static` | K(0) = 2f pᵀ t | Static momentum sum in the finite orbital space |
| `velocity` | K(z) = 2f pᵀ P x | Frequency-dependent momentum response |
| `modified_velocity` | 2f tᵀ x | Subtracted velocity-gauge dipole polarizability |
| `length_velocity` | 2f rᵀ x | Mixed electric dipole response |
| `sum_rule_error` | maxₐᵦ \|K(0)ₐᵦ − Nδₐᵦ\| | Diagnostic relative to the complete-space local-Hamiltonian sum rule |

Since P x = t + z² M⁻¹ x, the third tensor is exactly
(K(z) − K(0))/z² away from zero, for a symmetric M. Its regular zero
limit follows by solving P x = t. The direct contraction avoids a loss
of significant digits as the numerator tends to zero. Tests include
real and imaginary frequencies down to 1e−10 and a single transition at
1e−14. We retain the calculated K(0) even in a small basis. For example,
water/STO-3G RHF has diagonal (0.09642, 2.45679, 1.46509) against N = 10.
Treat basis completeness, nonlocal response terms and choice of
functional as separate issues from solver residuals. Canonical momentum
is the default. For [scalar molecular ECPs](M3_MULTIPOLE_ECP.md),
`ecp_velocity='nonlocal'` includes the commutator in p and the
double commutator in the reference sum. This choice is independent
of the meta-GGA kinetic-energy density convention.

## Optional meta-GGA current

Use `tau="dobson"` to include the current term in a meta-GGA response.
The default `tau="canonical"` preserves the previous equations and
reference comparisons. Both options use the same real ground state.

```python
from pyscf import dft

ks = dft.RKS(mol, xc="tpss").run(conv_tol=1e-12, conv_tol_grad=1e-8)
v = mp.velocity_polarizability(ks, .04, tau="dobson")
a = mp.polarizability(ks, .14j, velocity=True, tau="dobson")
```

The keyword also applies to `polar_gpu.polarizability` for the dipole
block. It requires a meta-GGA depending on density, gradient and
kinetic-energy density. The other reference restrictions remain.
Conventional, RI-J and RI-JK interactions are supported.

For each spin the [Dobson variable](M3_MP2_MAGNETIC_DH.md)
$\tilde\tau=\tau-\lvert\mathbf j\rvert^2/(2\rho)$ is invariant when
a vector potential shifts both the mechanical momentum and the current.
The terms $\mathbf A\cdot\mathbf j+\rho A^2/2$ cancel in this
combination. In the fixed electric AO basis only a density response is
needed. At a real reference the odd perturbation changes the current to
first order. A static length perturbation has no such term. A momentum
perturbation and a dynamic length perturbation both involve the odd
orbital block M. The implementation adds the
[current kernel](../electrolites/_london_tau.py) to M in the static
momentum solve and to the antisymmetric density in the dynamic solve.
For a single doubly occupied orbital the
[paired response](M3_PAIRED_MGGA.md) differentiates the combined
kinetic and current contributions directly.

The [dense calculation](../benchmarks/polar_current.py) builds a
separate current matrix from products of occupied and virtual orbitals.
For the transition current
$\mathbf j_{ia}=\phi_i\nabla\phi_a-\phi_a\nabla\phi_i$ its contribution
to M for a spin channel is

$$
-\frac{f}{2}\int \frac{\partial e_{\rm xc}}{\partial\tilde\tau}
 \frac{\mathbf j_{ia}\cdot\mathbf j_{jb}}{\rho}\,d\mathbf r .
$$

Use $f=1$ per spin or $f=2$ with the spin-summed density for a
restricted reference. Diagonalizing the resulting Casida problem
gives all Cartesian dipole, quadrupole and momentum tensors
independently of the iterative response. The [tests](../tests/test_polar_current.py)
also reoptimize complex orbitals with a momentum perturbation at
0.001 and 0.0005 a.u. on each reference. No response equations are
used in this second calculation.

For H₂O/TPSS and NH₂/TPSSh and r²SCAN with STO-3G and an unpruned
(20, 50) grid, the three integral treatments give nine references.
The density fit uses `weigend`. With the four frequencies below, the
maximum absolute tensor discrepancy from the dense mode sum is
$1.46\times10^{-11}$ in atomic units. The static momentum discrepancy
from complex orbitals is at most $1.23\times10^{-9}$. The largest
change in the static momentum tensor on switching from canonical
to Dobson is 0.08279. These comparisons verify the equations on a
common grid and basis. They do not establish basis convergence.

```sh
python -m benchmarks.polar_current --method ri-jk --xc tpssh --spin 1
python -m pytest -q tests/test_polar_current.py tests/test_polar_current_gpu.py
```

## Fitted response

With RI-J or RI-JK the reference interaction also enters the response.
For a real antisymmetric first-order density the direct Coulomb term
vanishes. The static odd solve and the mixed even/odd frequency solve
both use the general density contraction (`hermi=0`). This keeps the
two triangles of the input density distinct. It also avoids the
[spurious fitted Coulomb term](M3_EPR_RESPONSE.md#fitted-exchange-for-antisymmetric-densities)
observed on a different GPU response path with `hermi=2`.

The [fitted Casida check](../benchmarks/polar_ri_odd.py) starts with
conventional A and B at the fitted orbitals and orbital energies.
It forms the four-index difference between the fitted and direct
interactions from the three-centre integrals and the Coulomb metric.
Every fit replaces the direct term in A+B. RI-JK additionally replaces
the exchange terms in both A+B and A−B, using the range-dependent
metric for long-range exchange. The final tensors use a dense mode sum.
The CPU comparison covers RHF, UHF, PBE, PBE0, CAM-B3LYP, TPSS and TPSSh
for H₂O and NH₂ in STO-3G with `weigend`, 18 fitted references in all.
Maxima over frequencies 0, 10⁻¹⁰, 0.04 and 0.14i in atomic units are

| Static momentum | Momentum | Modified velocity | Mixed | Length |
|---:|---:|---:|---:|---:|
| 1.39e-11 | 1.26e-9 | 1.65e-9 | 2.62e-10 | 4.56e-11 |

```sh
python -m benchmarks.polar_ri_odd --xc camb3lyp --spin 1
python -m pytest -q tests/test_polar_ri_odd.py tests/test_polar_ri_odd_gpu.py
```

## Independent checks

* [Explicit Casida tests](../tests/test_multipole.py) form A and B
  independently, factor M = L Lᵀ and diagonalize Lᵀ P L. Orthogonal
  modes Q give the scaled transition matrices rᵀ L Q and pᵀ L⁻ᵀ Q.
  The tests include HF, PBE, PBE0, CAM-B3LYP, TPSS, negative real and
  imaginary frequencies, a rank-deficient case and the static limit.
* For a single electron, HF has only the one-electron Hamiltonian.
  PySCF's HF1e reference diagonalizes the core directly. Combining those
  virtual energies with an induced two-electron potential is inconsistent.
  Conversely a general UHF reference can contain J−K in its virtual block.
  We diagonalize the projected core in the virtual space and omit the
  induced two-electron term for **one-electron HF only**. There is no
  change to the SCF driver or the KS model. The [hydrogen Stark result](https://apelster.physik.rptu.de/Vorlesungen/WS2324/start.pdf#page=41)
  gives α(0) = 4.5. With 36 even-tempered uncontracted s and 36 p shells
  (0.01 to 10⁶), the maximum errors were 3.63e−9 in length, 5.98e−9 in
  modified velocity and 4.80e−9 in mixed response. The sum-rule error was
  2.89e−10. The asymmetric HeH²⁺ test also differentiates a directly
  diagonalized core at displaced fields to check the static first
  hyperpolarizability.
* The [ORCA 7 electric properties manual](https://www.faccts.de/docs/orca/7.0/manual/contents/spectroscopyproperties/electric.html)
  lists a limitation for dynamic `PolarVelocity`. Instead we use a
  [complete set of RPA transition energies and moments](../benchmarks/data/velocity_orca7.json)
  from ORCA 7.0.0. The [collector](../benchmarks/velocity_response.py)
  verifies all occupied and virtual orbitals, the RPA dimension, positive
  excitation energies, oscillator strengths, state labels and both
  transition tables. Each energy Ω contributes with weight
  2Ω/(Ω²−z²). For ORCA's electronic length moments d and printed momentum
  vectors p, use d, p and −p/Ω for the length, momentum and equivalent
  velocity dipoles, respectively. The minus sign in the mixed product
  accounts for the sign of the electronic dipole. No absolute value of
  a Cartesian product is taken.

The twelve references are H₂O (RHF, PBE0, TPSS) and NH₂ (UHF, PBE,
CAM-B3LYP), each in STO-3G and def2-SVP. They have 10 and 95 singlet
roots or 22 and 175 spin-conserving roots, including core excitations.
Truncation to ten roots in RHF/def2-SVP changes a K(0) component by more
than one. The table gives maximum absolute Cartesian deviations at 0,
0.04 and 0.13i over 12 HF and 24 KS comparisons **per backend**.
The KS grid is level 4 with density pruning disabled.

| Model | Backend | Length | K(z) | Modified velocity | Mixed | Largest velocity residual |
|---|---|---:|---:|---:|---:|---:|
| HF | CPU | 1.11e−6 | 5.62e−8 | 1.02e−6 | 2.53e−6 | 2.92e−10 |
| HF | A100 | 1.11e−6 | 5.63e−8 | 2.82e−6 | 2.53e−6 | 2.93e−10 |
| KS | CPU | 1.25e−4 | 5.93e−6 | 2.05e−3 | 3.41e−4 | 1.35e−10 |
| KS | A100 | 1.25e−4 | 5.98e−6 | 2.06e−3 | 3.41e−4 | 8.72e−11 |

## Separating PBE parameters from quadrature

The largest modified-velocity deviation occurs in the xx component of
NH₂/PBE/STO-3G at 0.04. Its first excitation is near 0.08753 Eh. The
factor 1/Ω in each velocity dipole amplifies low-energy discrepancies.
The [controls](../benchmarks/data/velocity_grids.json) include 24 more
ORCA calculations and 16 CPU grid choices. They use the same geometry,
basis and complete orbital space as the original spectra.

The ORCA input with `IntAcc 7` gives 74.05839132. With PySCF levels 4,
5 and 6 the absolute differences are 0.00204, 0.00427 and 0.00408.
With unpruned radial × angular grids 90×590, 110×974, 140×2030 and
180×3470 they are 0.000937, 0.000876, 0.000897 and 0.000897.
The finest CPU value is 74.05928815. Grid refinement alone leaves a
discrepancy. We held the ORCA SCF and TDDFT grids at 375,771 points
each (`GridPruning 0`, `IntAcc 16` and `IntAccXC 16`), then changed
one functional parameter at a time.

| ORCA 7 setting | First Ω (Eh) | Modified velocity xx | Difference from finest CPU |
|---|---:|---:|---:|
| Native PBE | 0.08752818481 | 74.05844916 | −0.00083899 |
| Change only `XMuePBE` | 0.08752795919 | 74.05930843 | +0.00002028 |
| Change only `CBetaPBE` | 0.08752817561 | 74.05847445 | −0.00081370 |
| Change both | 0.08752794999 | 74.05933372 | +0.00004557 |
| `LibXC(PBE)` | 0.08752794999 | 74.05933372 | +0.00004557 |

Native PBE prints μ = 0.219520. The matched settings are
`XMuePBE 0.2195149727645171` and `CBetaPBE 0.06672455060314922`.
The two-parameter result agrees with ORCA's Libxc path to less than
1e−9 over all five tensors. For this example μ accounts for most of
the residual at fixed dense grids. This does not identify a defect in
either implementation. The different numerical integration schemes
still preclude exact agreement, and a smaller discrepancy at a coarser
grid need not indicate convergence.

## ORCA 7.0.0 unrestricted RPA export

The [export check](../benchmarks/velocity_conversion.py) runs
`orca_2json s.gbw` in fresh directories for each of the twelve converged
calculations, varying only the presence of `s.cis` and a JSON
configuration. The [36 results](../benchmarks/data/velocity_conversion.json)
isolate a file-dependent failure in the exporter.

| Inputs | Six closed shells | Six open shells |
|---|---|---|
| `s.gbw` alone | 6 successful | 6 successful |
| `s.gbw` and `s.cis`, default export | 6 successful | 6 failures, exit 92 |
| Both, requesting only MO coefficients and S | 6 successful | 6 successful |

For NH₂ the exporter reports a reshape failure while reading the first
RPA vector. STO-3G has 5×2 + 4×3 = 22 amplitudes. The error reports
22 elements and a target shape of 5×2. In def2-SVP the dimensions
are 5×19 + 4×20 = 175, versus a target of 5×19. Both target sizes
match the alpha sector alone. This is consistent with reshaping both
spins into a single-spin matrix. The test does not establish which
internal routine caused it. All twelve calculations converged and
both absorption tables remain available in `s.property.txt`.

For orbitals only, copy `s.gbw` into an empty directory before export,
leaving the original files intact. Alternatively use `s.json.conf` with
`{"MOCoefficients": true, "1elIntegrals": ["S"]}`. Neither workaround
exports the unrestricted RPA vectors. The spectral comparison uses
the property tables directly and never requires the failed export.

## Reproduction

Run from the repository root with `ORCA_PATH` pointing to ORCA 7.0.0
when regenerating spectra. Use new scratch directories for ORCA outputs.

```bash
python -m benchmarks.velocity_response
python -m benchmarks.velocity_response --gpu
python -m benchmarks.velocity_grids
python -m benchmarks.velocity_conversion
python -m pytest -q tests/test_multipole*.py tests/test_atomic_response*.py

d=$(mktemp -d "$SCRATCH/velocity.XXXXXX")
python -m benchmarks.velocity_response --run-orca "$d/full" --write "$d/spectra.json"
python -m benchmarks.velocity_conversion --check "$d/full" --write "$d/conversion.json"
python -m benchmarks.velocity_grids --run-orca "$d/control" --compute --write "$d/sweep.json"
```
