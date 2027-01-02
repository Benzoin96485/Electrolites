# Electric multipoles and velocity with a scalar molecular ECP

The [finite-field and response interfaces](M3_MULTIPOLE_RESPONSE.md) use
the explicit electrons and effective ion charges. For example, a 28-electron
def2-ECP on iodine contributes a point charge of +25. Dipoles, raw and
traceless quadrupoles, the static and frequency-dependent response of
both multipoles, and static electric β are valence properties. There is
no core reconstruction. The vacuum, real-orbital and integer-occupation
checks also apply here. Spin-orbit ECPs and periodic pseudopotentials
are excluded.

```python
from pyscf import gto, scf
from electrolites import multipole as mp

m = gto.M(atom='I .17 .08 .04; H .24 .04 1.68', basis='def2-SVP',
          ecp={'I': 'def2-svp'})
mf = scf.RHF(m).run(conv_tol=1.e-12)
o = [.2, -.3, .1]   # bohr
moments = mp.moments(mf, origin=o)
q = [.00013, -.00031, .00024, .00027, -.00018, .00022]
applied = mp.with_field(mf, q, efield=[.0004, -.0002, .00031], origin=o)
applied.kernel()
beta = mp.hyperpolarizability(mf, origin=o)
static = mp.polarizability(mf, origin=o)
both = mp.polarizability(mf, .08j, origin=o, velocity=True,
                         ecp_velocity='nonlocal')
v = mp.velocity_polarizability(mf, .08, ecp_velocity='nonlocal')
```

## Uniform vector potential

`ecp_velocity='canonical'` is the default for ECPs. It reproduces the
ORCA 7.0.0 `PolarVelocity` convention in the tests below. The kinetic
term contributes the usual canonical momentum p and the reference sum
N I. For a nonlocal potential this reference sum is only a comparison
with the local Hamiltonian. The optional `ecp_velocity='nonlocal'`
couples the ECP to the same uniform vector potential A as the kinetic
operator. It requires orbital shells through g and ECP channels through h.

For bra position x and ket position y the potential kernel is
V(A) = exp(i A·(y−x)) V(x,y). Both [optical current paths](M3_ECP_CURRENT.md)
integrate a constant A to the same endpoint difference. Expanding the
phase gives the following additions to the real coefficient of the
momentum and the reference sum.

```text
V′ᵢ/i = (yᵢ−xᵢ) V
V″ᵢⱼ = −(yᵢ−xᵢ)(yⱼ−xⱼ) V
Dᵢⱼ  = N δᵢⱼ + Tr(P V″ᵢⱼ)
```

P is the spin-summed ground density. The real coefficient uses the
bra-gradient convention of `int1e_ipovlp`. A local potential gives zero
for both corrections. Each nonlocal channel uses raised Cartesian
shells on both sides, with no finite-orbital resolution of the identity.
For fixed orbitals and a uniform vector potential, D is the explicit
curvature. After SCF relaxation the energy curvature is D − K(0).
Full velocity results include `velocity_convention`, `velocity_sum_rule`
and `sum_rule_error`, the maximum absolute entry of this difference.
The [modified velocity](M3_VELOCITY_RESPONSE.md) uses the finite-space
K(0) in both conventions. No assumption about basis completeness enters
the subtraction. Static `polarizability` without `velocity=True`
reports only the momentum block, its residual and its convention alongside
the length tensors.

## Independent checks

The [operator tests](../tests/test_multipole_ecp.py) integrate a
synthetic Li ECP over two angular grids at each radius, including the
complex phase at finite A. For a restricted spherical LiH and an
unrestricted Cartesian LiH₂, extrapolation from 0.012 and 0.006 a.u.
gave errors up to 6.46×10⁻¹¹ in V′ and 4.56×10⁻¹⁰ in the trace of V″.
Fresh complex Hartree–Fock energies at these fields reproduced the
directional D − K(0) within 1.16×10⁻⁹. No ECP derivative integrals enter
the angular projection.

Other controls include a charged system translated relative to the field
origin, a single explicit electron, finite scalar fields for HF, PBE0
and PBE, and a spectral decomposition of the full orbital response.
The latter checks both spin sectors, the analytic zero limit and real
and imaginary frequencies. RI-J and RI-JK tests also include a separately
assembled meta-GGA current kernel.

### Single-orbital TPSS diagnostic

The original response used separate kinetic derivatives. For one
occupied orbital τ equals τ_W = |∇ρ|²/(8ρ). With PySCF 2.13 and
LibXC 7.0.0, two mathematically equivalent constructions of ρ, ∇ρ and τ
on the 2,504-point LiH grid differed by at most 8.33×10⁻¹⁷. Evaluating
TPSS on these inputs changed ∂e/∂τ by more than 10⁻⁵ at 151 points
with a maximum difference of 12.04. In the `tau='dobson'` current
term the resulting K(0) difference was 0.00420. The default
`tau='canonical'` calculation agreed with the dense solve within
2×10⁻¹⁵. A four-electron LiH₃ control reduced the Dobson K(0)
difference to 1.34×10⁻¹³. The diagnostic is reproducible with
`pytest -q -s tests/test_multipole_ecp.py -k single_orbital`.
The [paired response](M3_PAIRED_MGGA.md) treats a doubly occupied
orbital directly. The diagnostic reproduces the original formulas.
Unrestricted ECP calculations with at most one electron per spin still
issue a warning when the Dobson current is requested.
The tests impose no particular branch behavior on future LibXC releases.

## Native controls

The [20 ORCA 7.0.0 records](../benchmarks/data/multipole_ecp_orca7.json)
use direct RHF or UHF, def2-SVP, and a 28-electron def2-ECP on each
heavy atom. Each system has a combined electric and quadrupolar field,
static response, real and imaginary responses at 0.08 a.u., and static
β. The input origin and coordinates use 0.5291772083 Å per bohr.
After tightening both SCF calculations and refining the PySCF
commutator to 5×10⁻¹³, the maxima across CPU and A100 comparisons
were 7.82×10⁻¹¹ hartree in energy, 1.97×10⁻⁹ in moments,
3.46×10⁻⁷ across length response tensors and 1.12×10⁻⁶ in β.
The largest β component was 2,580.71 a.u. in RbH. For these controls
the GPU uses the same converged orbitals as the CPU.

Maximum absolute differences from the native static momentum block
on CPU are given in atomic units.

| System | Canonical momentum | Nonlocal velocity |
|---|---:|---:|
| RbH | 3.95e−10 | 1.14103 |
| HI | 6.03e−10 | 1.25042 |
| Rb⁺ | 8.07e−11 | 1.12433 |
| TeH₂⁺ | 7.47e−10 | 1.09553 |

The two columns distinguish operator conventions. Agreement of the first
column with native output and of the second with the independent vector
potential test gives no reason to identify an ORCA defect.

```sh
python -m benchmarks.multipole_ecp
python -m benchmarks.multipole_ecp --gpu --fast-jk
python -m benchmarks.multipole_ecp --root "$SCRATCH/new-ecp-response" \
  --orca "$ORCA_PATH/orca" --jobs 2 --data "$SCRATCH/response.json"
pytest -q tests/test_multipole_ecp{,_gpu}.py
```
