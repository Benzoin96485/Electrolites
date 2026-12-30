# Direct electron spin–spin coupling in projected unrestricted TDA

The [projected multiplet calculation](M3_SOC_PROJECTION.md) now accepts
the direct dipolar electron spin–spin coupling (SSC). This is a two-electron
rank-two operator in the same orthonormal spin-free sublevel basis used by
spin–orbit coupling (SOC), electric dipoles and the
[magnetic response](M3_SOC_PROJECTED_MAGNETISM.md). Nuclear spin–spin
couplings are a separate property.

## Computing the three contributions

```python
from pyscf import gto, scf
from electrolites import soc_response

mol = gto.M(atom="C 0 0 .1058; H 0 .991 -.3174; H 0 -.991 -.3174",
            basis="def2-svp", spin=2, verbose=0)
mf = scf.UHF(mol).run(conv_tol=1.e-12, conv_tol_grad=1.e-8, max_cycle=150)

# Project the reference alone. This skips the TDA solves.
ref = soc_response.projected_multiplets(
    mf, spin_spin="full", method="1e", magnetic=True)
print(ref.spin_spin_zfs().tensor_cm)

# Pass mf.to_gpu() here for GPU contractions on the same orbitals.
space = soc_response.multiplet_space(mf)
out = space.project(states=[1, 2], lower=[1, 2, 3], higher=1,
                    energy_model="projected_hf", drop_linear=True,
                    spin_spin="full", magnetic=True, somf_device="cpu")
print(out.metadata["sectors"], out.spin_spin_zfs().D_cm)
for mode in ("soc", "ssc", "both"):
    r = out.with_interactions(mode)
    d = r.zfs(parent=0, first=0)
    obs = r.magnetic_response(1., [0., 1., 0.])
    print(mode, d.D_cm, d.E_cm, d.min_weight, d.residual_cm)
    print(obs.moment_mu_b, obs.susceptibility_cm3_mol)
```

* `spin_spin=None` preserves the SOC-only calculation and its requirement
  for at least one excited generator. `"full"` adds all dipolar matrix
  elements allowed by angular momentum. `"same_spin"` keeps those between
  roots of equal total spin, including off-diagonal roots. The choice
  applies only to SSC. A doublet-only space has zero SSC by the triangle
  rule and skips all two-electron dipolar integrals.
* With SSC enabled, omitting the excited roots gives the spin projection
  of the reference determinant. The real, isolated spin-free root has
  zero internal orbital angular momentum and SOC. It gives a direct
  first-order D and a free-electron g. Excited roots are essential for
  orbital mixing, SOC shifts of g and higher-order ZFS.
* Real canonical all-electron UHF and supported UKS references obey
  the existing orbital checks. Both spins need occupied and virtual
  orbitals. UKS provides generators and TDA energies. The dipolar
  operator is evaluated on their projected CIS wave functions.
  `energy_model="tda"` uses the input energies and symmetric
  orthogonalization. `"projected_hf"` rediagonalizes the electronic
  Hamiltonian on the projected span of conventional UHF generators.
  This can change the spin-free parent itself. Check the Gram eigenvalues
  and retained ranks, especially with `drop_linear=True`.
* `out.ssc` and `out.soc` are the two fixed matrices in hartree.
  `out.socc_cm` measures SOC alone. `out.hamiltonian` contains the chosen
  interactions and the diagonal spin-free energies. On an SSC calculation
  the initial mode is `"both"`. `with_interactions` returns a new
  eigensystem without rebuilding integrals. Its dipoles, spectra, EPR
  fits, Zeeman operators and populations follow that choice. The original
  component matrices stay available in every mode.
* `spin_spin_zfs(parent)` fits the SSC block of one spin-free output root
  to $S \cdot D \cdot S$ in cm⁻¹. It requires $S\ge1$ and rejects a parent
  degenerate with a second root of the same S within `tol` in hartree.
  It remains a block property when levels of different spins cross.
  `magnetic=True` also gives `zfs(parent, first)` for an isolated group of
  $2S+1$ eigenlevels of the chosen Hamiltonian. Both indices are zero-based.
  Input excited roots in `states`, `lower` and `higher` are one-based.
  Inspect parent weights, isolation and residual. The principal axes of
  the two terms can differ. Always diagonalize their sum for the joint fit.
* `g_factor` defaults to `pyscf.data.nist.G_ELECTRON`. Setting it to 2
  gives the Dirac prefactor for SSC alone. The Zeeman operator still uses
  the physical electron g magnitude.

## Operator and spin projection

In atomic units the pair operator for $i<j$ is

$$
H_{\mathrm{ss}}=\sum_{i<j}\sum_{ab}s_{ia}T_{ab}(\mathbf r_{ij})s_{jb},
\qquad T_{ab}(\mathbf r)=\left(\frac{g\alpha}{2}\right)^2
\left(\frac{\delta_{ab}}{r^3}-\frac{3r_a r_b}{r^5}\right).
$$

This is the traceless mixed derivative of the Coulomb kernel. Integration
by parts differentiates both factors of each AO product, as in
[Ghosh et al., Eqs. 5–10](https://arxiv.org/pdf/1902.07377).
The trace, including the isotropic contact term, is removed. The spin
normalization agrees with the ordered-pair convention in the
[ORCA 7 QDPT manual, Eqs. 5.208–5.210](https://www.faccts.de/docs/orca/7.0/manual/contents/spectroscopyproperties/qdpt_magnetic_properties.html).
For $U_q=[s_i\otimes s_j]^{(2)}_q$ the nonnegative components are

$$
\begin{aligned}
U_0 &= [2s_z\otimes s_z-(s_+\otimes s_-+s_-\otimes s_+)/2]/\sqrt6,\\
U_1 &= -(s_+\otimes s_z+s_z\otimes s_+)/2,\qquad
U_2 = s_+\otimes s_+/2 .
\end{aligned}
$$

Let the ket spin be $s$ and the bra spin $t=s+\delta$, $0\le\delta\le2$,
$t+s\ge2$. The other ordering follows by Hermiticity. Denote normalized
spin projector matrix units by $P^s_{mn}$, following
[Li and Chan, Eqs. 17–25](https://arxiv.org/pdf/1703.04789).
The following reduction projects **both** sides with one quadrature.

$$
P^t_{tt} U_\delta P^s_{ss}
=\sum_{k=0}^{2-\delta}\frac{a_k}{\sum_j a_j^2}
  U_{\delta+k}P^s_{s-k,s},
\qquad a_0=1,\qquad
\frac{a_{k+1}}{a_k}=-\sqrt{
\frac{(2-\delta-k)(3+\delta+k)}{(k+1)(2s-k)}} .
$$

Each summand has $M=t$. Acting with $S_+$ and requiring cancellation
between adjacent terms gives the recurrence. The projector onto this
highest weight in $2\otimes s$ has first column $a/(a^T a)$. Normalizing
the column as a state vector would change the matrix elements. The
existing one-angle weight acquires the factor
$\sqrt{\binom{2s}{k}}\tan^k(\beta/2)$ from the Wigner matrix. The exact
Gauss–Legendre order of the ket projector still suffices.

For each rotation the two-body kernel is a mixed bra and ket derivative
of overlap times the determinant expectation. The rotated transition
density is generally nonsymmetric. In the packed occupied and virtual
blocks, write $L=F_{vo}F_{oo}^{-1}$ for the rotated occupied coefficients
and $Y'$ for the ket amplitude transformed by the inverse occupied
overlap and virtual Schur complement. The reference and first variations
are

$$
D_0=\binom{I}{L}(I,0),\quad
D_X=\binom{I}{L}X(-L,I),\quad
D_Y=\binom{0}{Y'^T}(I,0).
$$

The rank-two tensor annihilates singlet pairs, so exchange can be taken
purely on spatial indices. For each Cartesian integral component the
potential uses $(pq|rs)-(ps|rq)$ and the $s_z,s_+,s_-$ spin traces.
The reference energy is $\mathrm{Tr}[G(D_0)D_0]/2$. Its product with
the rotated overlap, the transition-trace-subtracted one-body kernel
of $G(D_0)$ and $\det(F_{oo})\mathrm{Tr}[G(D_Y)D_X]$ give the full
matrix element. There is no factor of one half on the mixed term.
Apply the same orthogonalizing transform as for SOC. Recover all magnetic
components with the [CAS rank-two angular recurrence](M2_CAS_SSC.md).
The Cartesian coefficients for $q=0,1,2$ are
$\sqrt{3/2}\,T_{zz}$, $-T_{xz}+iT_{yz}$ and
$(T_{xx}-T_{yy})/2-iT_{xy}$, respectively.

## Independent controls

The [determinant benchmark](../benchmarks/soc_projected_ssc.py) applies an
$S^2$ spectral polynomial to every input column in the full fixed-electron
Fock sector, lowers each projected root and removes every occupied pair
with its fermionic sign. It contracts Pauli spin matrices against the nine
Cartesian components from an independent AO integral transformation.
Both paths use libcint derivative integrals. The test compares **signed
complex** entries including relative phases with SOC. CH₂ and H₂O⁺ in
STO-3G span 3,003 and 2,002 determinants respectively. Both retain 16 magnetic sublevels.
Both energy models were checked on CPU and A100. Maximum differences
were $1.83\times10^{-19}$ Eh for SSC and $7.37\times10^{-19}$ Eh for the
joint Hamiltonian. The largest absolute CH₂ singlet–quintet element
was 0.115723 cm⁻¹. Spin-free singlet–triplet and doublet–doublet SSC
vanish by the triangle rule. A separate H₅/STO-3G quartet-reference
test keeps 72 levels after removing one null vector. It gives nonzero
doublet–sextet SSC with maximum magnitude $1.36\times10^{-6}$ Eh.
All signed entries agree with the explicit calculation to
$3.90\times10^{-21}$ Eh on CPU.

At 3.1 K and $(1.1,-0.33,0.81)$ T an independent matrix exponential and
its Fréchet derivative on the determinant operators agreed to
$2.35\times10^{-11}$ μB in magnetization and
$8.63\times10^{-12}$ cm³/mol in differential susceptibility. Further
tests cover finite field differences, Kramers pairs, real degenerate-root
rotations, molecular rotation and translation, small-memory blocking,
longer quadrature, UKS/PBE0 multicollinear spin flips and rank loss.

A separate integral-free check uses two normalized s Gaussians of exponent
$a=0.71$ at separation $R$ along $(2,-3,6)/7$, with parallel electron spins.
The direct kernel is the negative traceless Hessian of
$\mathrm{erf}(\sqrt a R)/R$. The exchange product is isotropic at the
midpoint. Divide by $1-\exp(-aR^2)$ for determinant normalization, then
by two for the spin-one tensor. The D tensors at 0.4, 2 and 30 bohr,
the exact three-level longitudinal moments and their derivatives agree
with the [numerical tests](../tests/test_soc_projected_ssc.py). This is
a synthetic input to the kernel. It tests short-range overlap and the
long-range $R^{-3}$ limit without invoking the TDA solver.

## ORCA 7 and single-determinant comparisons

A high-spin CAS with $n$ electrons in $n$ active orbitals has a unique
stretched determinant. The [archived ORCA orbitals](../benchmarks/data/qdpt_orca7.json)
and [single-root DoSSC decks and results](../benchmarks/data/ssc_orca7.json)
allow a matched test with identical orbitals. The benchmark feeds these
core and active columns directly to the reference projection kernel.
This fixture makes no assumption about a TDA solution on ROHF orbitals.
The independent SCF column is the largest difference from the
[existing SCF direct contraction](M3_EPR_RESPONSE.md) of the pure open-shell
density. All entries are in cm⁻¹.

| Matched case | ORCA D | Projected D | Largest ORCA tensor difference | Largest SCF tensor difference |
| --- | ---: | ---: | ---: | ---: |
| CH₂/def2-TZVP, CAS(2,2) triplet | 0.765052 | 0.765052445 | 9.40e−8 | 6.67e−16 |
| H₂CN/def2-TZVP, CAS(3,3) quartet | 0.272327 | 0.272327107 | 3.90e−7 | 2.64e−16 |

For a second comparison, run the following ORCA 7.0.0 input twice,
replacing `DSS direct` by `DSS uno` for the second job. Both runs
terminated normally and gave −38.894480561464 Eh and
$\langle S^2\rangle=2.016134$.

```text
! UHF def2-SVP NoSym NoRI NoAutoStart VeryTightSCF
%eprnmr
 DTensor ss
 DSS direct
end
* xyz 0 3
C 0 0 .1058
H 0 .991 -.3174
H 0 -.991 -.3174
*
```

| CH₂ UHF/def2-SVP | ORCA D | Electrolites D | Electrolites E |
| --- | ---: | ---: | ---: |
| SCF DIRECT | 1.012870 | 1.012870607 | 0.077739521 |
| SCF UNO | 0.794404 | 0.794404950 | 0.064685277 |
| Projected reference alone | — | 0.842207575 | 0.067489672 |

The UHF energy here is −38.894480561490 Eh. The two SCF D values agree
with the native runs to 0.000001 cm⁻¹. The ORCA raw tensors are diagonal
to six decimals, with diagonals (−0.415363, 0.675247, −0.259884) and
(−0.329487, 0.529603, −0.200116). The
[ORCA EPR manual, `5.23.3 and Table 5.25](https://www.faccts.de/docs/orca/7.0/manual/contents/spectroscopyproperties/epr.html)
distinguishes the canonical unrestricted spin density from the singly
occupied natural orbitals. Exact projection here retains the spin-pure
component of the full determinant. These prescriptions define different
two-particle densities. No native comparator is identified for the
projected unrestricted TDA manifold or for its joint thermal response.
The multiroot CAS convention inferred in [M2](M2_CAS_SSC.md) applies
to those separate CAS examples.

## Dependence on the selected roots

The table uses the CH₂/def2-SVP UHF calculation above with `projected_hf`,
`drop_linear=True`, the default $10^{-8}$ Gram cutoff, exact SOMF on CPU,
`spin_spin="full"`, and all roots from 1 through the specified count in
each sector. The reference is included separately. D values are in cm⁻¹.

| Counts at ΔM = 0, −1, +1 | Levels | Direct block D | SOC fit D | SSC fit D | Joint fit D |
| --- | ---: | ---: | ---: | ---: | ---: |
| 2, 3, 1 | 17 | 0.842208 | 0.007026 | 0.842208 | 0.849112 |
| 8, 8, 4 | 55 | 0.848697 | 0.021258 | 0.848697 | 0.869840 |
| 20, 20, 6 | 113 | 0.868225 | 0.017375 | 0.868226 | 0.885477 |
| 48, 48, 14 | 265 | 0.873844 | 0.018478 | 0.873846 | 0.892308 |
| 158, 105, 57 | 866 | 0.884290 | 0.018610 | 0.884290 | 0.902901 |

The last calculation uses every single excitation in these three sectors.
It removes one zero-weight direction from the lower sector, retaining
320 spin-free output roots from 321 input generators. The projected-HF
parent energy shifts by −0.00509131 Eh relative to the UHF determinant.
The large parent weights after spin mixing (at least 0.9999989) coexist
with substantial dependence on the generator space. This tests convergence
within the given basis and ansatz. Correlation beyond the selected
projected span and basis errors remain.

At 1 K and 1 T along the molecular y axis, with the common orbital
origin at the center of nuclear charge, the same 866-level calculation
gives the following values. The magnetization and susceptibility use
the full levels and Zeeman matrices throughout.

| Interactions | D in cm⁻¹ | E in cm⁻¹ | $M_y$ in μB | $\chi_{yy}$ in cm³/mol |
| --- | ---: | ---: | ---: | ---: |
| SOC | 0.018610 | 0.000040 | 1.397525 | 0.469983 |
| SSC | 0.884290 | 0.066303 | 0.934036 | 0.476382 |
| Both | 0.902901 | 0.066287 | 0.922398 | 0.474473 |

Across all five selections and three choices of interactions the CPU
and A100 runs differed by at most $2.95\times10^{-10}$ cm⁻¹ in D or E,
$3.01\times10^{-10}$ μB in $M_y$ and $4.98\times10^{-11}$ cm³/mol in
$\chi_{yy}$. These examples illustrate the direct interaction and the
effect of changing the state space. They do not establish experimental
accuracy.

## Memory, execution and reproducibility

The CPU evaluates libcint `int2e_ip1ip2` shell tiles. Each tile includes
two complete shell ranges for the first electron and both AO indices
for the second. The five real traceless components are used for all
roots and quadrature points in a batch. There is no additional distance,
spin-density or matrix-element cutoff. The backend follows the orbital
arrays. On a GPU the tensor compression, transition densities, direct
and exchange products, mixed derivatives and projection contractions
use CuPy float64 arrays. The final expansion in M and the zero-field
state diagonalization use NumPy. The magnetic field scan has its own
device option. `somf_device` selects only the separate SOC integrals.

`ssc_memory_mb` is a workspace estimate in decimal MB, default 256.
It is limited by the molecule's `max_memory` and on a GPU by half of
the reported free device memory. With $m$ angles in one batch, $r$
generators, $n$ AOs and at most $b$ AOs per tile side, the principal
SSC storage scales as $O(mrn^2+mr^2+b^2n^2)$. The code first reduces
the AO tile width, then the quadrature batch size. Multiple angle batches
repeat the integral pass. The minimum workspace fits one angle and a tile
as wide as the largest shell. A smaller budget raises `MemoryError`.
The result metadata includes `ssc_workspace_mb`, `ssc_tiles` per batch,
`ssc_batch`, `ssc_backend` and `ssc_integrals_device`. This estimate excludes
the previously solved TDA spectra, SOMF, projected HF, sublevel matrices,
diagonalization, CUDA context and allocator reservations. Monitor the
total process separately.

Synchronized wall times below start with solved spectra on identical UHF
orbitals. The timing run uses only the spin-conserving sector, TDA energies,
`weight_tol=.01`, one-electron SOC and magnetic operators. The first column
of times for each backend is the first SSC projection after a plain
projection. The second repeats it. One host thread and one NVIDIA
A100-SXM4-40GB were used on 30 December 2026.

| CH₂ basis | AOs | Triplets including reference | Shell tiles | CPU first / repeat, s | GPU first / repeat, s |
| --- | ---: | ---: | ---: | ---: | ---: |
| STO-3G | 7 | 3 | 1 | 0.020 / 0.017 | 0.128 / 0.112 |
| def2-SVP | 24 | 41 | 1 | 0.206 / 0.206 | 0.231 / 0.211 |
| def2-TZVP | 43 | 81 | 6 | 2.126 / 2.118 | 0.963 / 0.902 |

The largest case took 2.208 / 0.940 s on repeat under external memory
monitoring. The complete timing process used 1450.4 MiB host high-water
memory and at least 1734 MiB on the GPU, sampled at 0.2 s intervals.
The SSC workspace estimate for that case was 249.1 MB. The CPU was
faster for the smallest case. TDA construction, GPU initialization
and transfer of the SCF reference are outside these timings.

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m pytest -q tests/test_soc_projected_ssc.py tests/test_soc_projection.py \
    tests/test_soc_magnetism.py tests/test_soc_multiplets.py
python -m benchmarks.soc_projected_ssc
python -m benchmarks.soc_projected_ssc --windows cpu
python -m benchmarks.soc_projected_ssc --windows gpu
python -m benchmarks.soc_projected_ssc --timing
python benchmarks/dlpno_resource_monitor.py --interval .2 --output ssc-memory.json \
    -- python -m benchmarks.soc_projected_ssc --timing
```

The fixed-space magnetic response has no field-dependent orbital relaxation,
diamagnetic $B^2$ operator, nuclear magnetism or two-electron gauge response.
The SOC model remains SOMF or a selected one-electron approximation.
SSC adds only the direct dipolar operator, with no contact interaction,
relativistic picture change or self-consistent spin-density refit.
