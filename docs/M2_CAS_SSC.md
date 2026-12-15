# M2 magnetic properties — dipolar spin–spin coupling and zero-field splitting

This extends the [CAS spin–orbit state interaction](M2_CAS_QDPT.md)
with the electron spin–spin dipolar interaction (SSC), covering parts
of I03 and H13 in the [roadmap](Electrolites_Next_Development_Plan.md).
The electron dipolar operator is separate from the nuclear spin–spin
couplings in `electrolites.ssc`.

## Using the two contributions

```python
from pyscf import gto, scf
from electrolites import qdpt

mol = gto.M(atom='C 0 0 .105; H 0 .99 -.315; H 0 -.99 -.315',
            basis='def2-tzvp', spin=2, verbose=0)
mf = scf.ROHF(mol).run(conv_tol=1e-11)
so = qdpt.casci(mf, 2, 2, {1: 1, 0: 3})
both = so.with_spin_spin()
for d in (so.zfs(), both.spin_spin_zfs(), both.zfs()):
    print(d.D_cm, d.E_cm, d.tensor_cm, d.min_weight, d.residual_cm)
print(both.levels_cm)
```

- `so.zfs()` fits the SOC-only effective Hamiltonian.
- `both.spin_spin_zfs(parent=0)` returns the first-order dipolar term
  within the selected *spin-free* multiplet. It requires S ≥ 1.
- `both.zfs(parent=0, first=0)` fits the joint Hamiltonian after state
  mixing. The parent index selects a spin-free root. The first index
  selects the start of the isolated set of 2S+1 mixed levels. Check the
  projection weight and fit residual before interpreting the tensor.
  Principal axes can differ between contributions. The joint D is
  obtained by diagonalization, so adding two scalar D values is unsafe.

The returned object retains the original SOC matrix, labels and diagonal
energy shifts. Its `ssc` matrix is in the same spin-free basis, in hartree.
The original object remains available for comparisons. All subsequent
operator transformations, magnetic properties and level populations on
`both` use the new eigenvectors and energies. Reapplying SSC is rejected.

`coupling='same_spin'` (default) includes every SSC matrix element between
roots with equal S, including off-diagonal roots. `coupling='full'` also
includes SSC between different multiplicities when |ΔS| ≤ 2 and S+S′ ≥ 2.
Both choices retain the same SOC couplings. The first convention matches
the ORCA 7.0.0 tests below. The second is checked against an explicit
spin-orbital calculation. No orbital or density refit is performed.

## Operator and implementation

The dipolar Hamiltonian, conventions for same-multiplicity matrix
elements and their use in QDPT are described in the
[ORCA 7 QDPT manual, Eqs. 5.205 and 5.208–5.209](https://www.faccts.de/docs/orca/7.0/manual/contents/spectroscopyproperties/qdpt_magnetic_properties.html).
For a pair of electrons the operator is

```text
H_ss = sum_(i<j) sum_ab s_i,a T_ab(i,j) s_j,b
T_ab = alpha² (g/2)² [delta_ab / r³ - 3 r_a r_b / r⁵] .
```

The default g is the free-electron magnitude from PySCF's NIST constants.
`g_factor=2.` uses the Dirac convention. This parameter affects the
dipolar interaction alone. The isotropic contact interaction is omitted.
Spin-paired core contributions vanish for a rank-two spin tensor.

The spatial operator is the traceless part of the mixed derivative of
the Coulomb kernel. Integration by parts differentiates both factors
of each orbital product. The result has shape (3,3,n,n,n,n) in chemists'
order for n active orbitals. Both backends use real spatial orbitals.

- The default CPU route uses the PySCF out-of-core half transformation
  of libcint's nine `int2e_ip1ip2` components. It avoids storing nine
  full AO integral tensors. Provide scratch space for the half transform.
- `backend='gpu'` in `with_spin_spin` evaluates the same integrals by
  expanding AO derivatives in the Cartesian derivative basis used by
  [SOMF](../electrolites/isc/somf_gpu.py). Each differentiated active
  orbital product is an off-diagonal density on the original plus
  derivative basis. Only mixed shell pairs enter the Coulomb build.
  Up to twelve densities are processed at a time. The GPU4PySCF
  McMurchie–Davidson J engine uses its own screened shell-pair cache.
  Derivatives beyond its angular-momentum limit raise an error.

The CI part runs on the host. For each spin-free root only its M=S
component is used. Remove a spin-one electron pair with projections
+1, 0 and −1 into sectors of common residual alpha and beta strings.
Only the triplet pair has a nonzero rank-two spin tensor. Use
antisymmetrized orbital pairs p>r, q>s. Contract the pair-removal
overlaps with the five spherical components of the spatial integral.
For the highest-weight bra and ket the required spin projection is
q=S_bra−S_ket. Recover all other matrix elements by the rank-two spin
commutator recurrence, normalized at that highest-weight element.
The determinant dimension of the removal arrays is blocked. The CI
roots, string maps, active-space integrals and final state matrix still
have to fit in host memory.

## Independent tests

```bash
python tests/test_spin_spin.py
python tests/test_spin_spin.py gpu
```

The [SSC fixtures](../benchmarks/data/ssc_orca7.json) extend the
[matched orbital data](../benchmarks/data/qdpt_orca7.json) with one
additional virtual column for the larger active spaces. Follow the
[ROHF and Molden instructions](M2_CAS_QDPT.md#validation) and run the
four additional input decks per molecule against the same ROHF GBW.
The single-root calculations isolate the dipolar D tensor. The
multiroot calculations use both `DoSOC true` and `DoSSC true`. The
fixture stores scalar results and input decks. Tests do not invoke ORCA.

| ORCA 7.0.0 case | Roots / spin components | Direct D, cm⁻¹ | Matrix elements | Max modulus error, cm⁻¹ | Max level error, cm⁻¹ |
|---|---:|---:|---:|---:|---:|
| CH2 CAS(2,2) | 4 / 6 | 0.765052445 | 5 | 4.58e-4 | 4.85e-5 |
| CH2 CAS(4,4) | 6 / 16 | 0.765097305 | 34 | 4.68e-4 | 5.04e-5 |
| H2CN CAS(3,3) | 4 / 10 | 0.272327107 | 34 | 4.66e-4 | 3.22e-5 |
| H2CN CAS(5,5) | 6 / 20 | 0.271625446 | 102 | 5.48e-4 | 7.80e-5 |

Spin-free energies agree to 6.1e-10 Eh. Each direct D and each entry of
the Cartesian traceless tensor is within 5.1e-7 cm⁻¹ of the printed
value. The matrix comparison uses magnitudes to remove arbitrary CI
phases. ORCA prints real and imaginary parts to three decimals and
relative levels to four. On CH2 the fitted SOC-only and joint effective
D values reproduce 0.021041 and 0.786093 cm⁻¹ for CAS(2,2), and 0.008576
and 0.773533 cm⁻¹ for CAS(4,4). The Dirac convention gives 0.763281137
cm⁻¹ for the direct CAS(2,2) term.

We tested three possible SSC conventions against the same multiroot
outputs. Keeping just the diagonal spin-free roots misses matrix
elements by 0.236 and 0.332 cm⁻¹ in the larger CH2 and H2CN spaces.
Keeping the full cross-multiplicity interaction gives maximum deviations
of 0.050 and 0.627 cm⁻¹. Equal-multiplicity SSC including off-diagonal
roots reproduces the printed values as shown above. This is an inference
from these calculations, with no claim about all ORCA models or versions.

The independent all-M test explicitly lowers the CI states, applies all
ordered spin-orbital annihilator pairs, and contracts Pauli matrices with
the Cartesian integral tensor. It tests the full interaction, including
ΔS=2, without reduced spin tensors. Further checks cover complex phases,
root order, simultaneous rotations of SOC and SSC, Hermiticity, forbidden
blocks and Kramers degeneracies.

The 28-component FeCl4⁻/def2-SVP CAS(5,5) test gives D values near
0.09351 (SOC), −0.00495 (direct SSC) and 0.08893 cm⁻¹ (joint).
The model retains one sextet, four quartets and three doublets. These
numbers test the implementation in a truncated manifold. They do not
establish convergence of a physical prediction. The Fe comparison is
to the independent spin-orbital calculation and CPU integrals.

## Performance and reproducibility

The full GPU test's largest difference between the reduced and explicit
spin-orbital matrices was 5.4e-17 Eh. The largest FeCl4⁻ active-space
integral difference between GPU and libcint was 1.63e-17 Eh. These checks
use identical orbitals. The timings below use separate ROHF calculations
and should not be used to compare the last digits of the levels.

On 15 December 2026 the following runs used 16 host threads and, for the
GPU paths, one A100-SXM4-40GB. The SCF reference is on the CPU. Post-SCF
includes CASCI, SOMF, SSC, both diagonalizations, and magnetic and dipole
properties. Each process ran twice on the same SCF orbitals. The stage
times are for the second run. Host memory is the process high-water
mark. Device memory is the largest external process sample at 0.5 s
intervals, a lower bound.

| Case | SCF s | First post-SCF s | Warm post-SCF s | CASCI s | SOMF s | SSC integrals s | Host MiB | Device MiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| H2CN, 74 AOs, CPU | 0.28 | 2.52 | 2.15 | 0.02 | 1.21 | 0.91 | 2280 | — |
| H2CN, 74 AOs, GPU | 0.25 | 11.89 | 8.70 | 1.25 | 5.12 | 2.33 | 903 | 1564 |
| FeCl4⁻, 103 AOs, CPU | 4.33 | 9.65 | 9.52 | 0.26 | 4.37 | 4.87 | 2853 | — |
| FeCl4⁻, 103 AOs, GPU | 3.89 | 33.98 | 24.57 | 3.14 | 12.58 | 8.81 | 1059 | 1738 |

The reduced spin interaction and second diagonalization took under
0.003 s in every run. The earlier combined J/K engine took 43.00 s for
the warm FeCl4⁻ SSC integrals and 8.11 s on H2CN. Restricting the GPU
build to J cuts those times by factors of 4.9 and 3.5. The CPU path is
still faster in both cases and remains the default for SSC.

```bash
python benchmarks/qdpt_bench.py h2cn --backend cpu --spin-spin same_spin
python benchmarks/dlpno_resource_monitor.py --interval .5 --output fe_ssc.json \
    -- python benchmarks/qdpt_bench.py fecl4 --backend gpu --spin-spin same_spin
```

This is a common-orbital, nonrelativistic CASCI model with perturbative
spin operators. It does not implement a coupled-perturbed SCF or CC
response, finite nuclei, relativistic picture change or an SSC
correction to the CI wave functions.
