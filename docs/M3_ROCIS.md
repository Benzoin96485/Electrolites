# Spin-adapted ROCIS for high-spin ROHF

`electrolites.rocis` computes vertical excitation energies and absorption
on a real high-spin ROHF determinant. The reference participates in
the diagonalization. The initial state is the lowest **CI eigenstate
of the reference spin**. The transition density includes its excited
configurations. The method extends [scalar ROHF CIS](M3_ROHF_CIS.md)
by coupling the open shells to the promoted electron and the hole.

The spatial classes follow [Roemelt and Neese (2013)](https://doi.org/10.1021/jp3126126)
and [the ORCA 7 ROCIS manual](https://www.faccts.de/docs/orca/7.0/manual/contents/spectroscopyproperties/rocis.html).
The spin adaptation below builds highest-weight vectors directly.
[General-spin ROCIS](https://doi.org/10.1021/acs.jpca.4c05228) also
allows other reference spin couplings. The current interface requires
a high-spin determinant.

## Example

```python
import numpy as np
from pyscf import gto, scf
from electrolites import rocis

mol = gto.M(atom='C 0 0 0; H 0 .96 .56; H 0 -.96 .56',
            basis='def2-svp', spin=2, verbose=0)
mf = scf.ROHF(mol).run(conv_tol=1.e-12, conv_tol_grad=1.e-9)
r = rocis.analyze(mf, nroots=5, higher=3, lower=3, lower_space='complete')
print(r['dimension'], r['reference_weight'], r['ground_shift'])
print(np.column_stack((r['energy_ev'], r['f_length'], r['f_velocity'])))
print(r['lower']['energy_ev'], r['higher']['energy_ev'])
profile = rocis.spectrum(r, np.linspace(0., 20., 2001), fwhm_ev=.25)
```

Use `from gpu4pyscf import scf` for GPU execution. For density fitting
apply `.density_fit(auxbasis='def2-universal-jkfit')` before `.run()`.
Fitted Coulomb with exact exchange is excluded because the determinant
matrix requires one consistent set of integrals. Use a spherical
all-electron molecule in vacuum. The [ROHF checks](M3_ROHF_CIS.md)
require integer occupations, shared real orthonormal MOs and stationary
orbitals. The default orbital gradient threshold is $10^{-6}$ Hartree.
The module can also be enabled with `electrolites.enable('rocis')`.

* `nroots` counts **excited** states of the reference spin. The default
  returns all of them. For this calculation ORCA's `NRoots` includes
  the initial state. All energies are in Hartree except `energy_ev`.
  `ground_shift` measures the change from ROHF and `ground_energy`
  adds it to `mf.e_tot`. The [ORCA reference-energy offset](ORCA7_DISCREPANCIES.md#spin-adapted-rocis)
  is kept separate.
* `ground_coeff` and the rows of `coeff` use the same configuration
  state function (CSF) order as `labels`. The first label is `ref`.
  `reference_weight` is its squared amplitude in the lowest state.
  `root_residual` includes that state, followed by the requested
  excitations. `metric_error` is the largest absolute orthonormality
  error. A gap below $10^{-8}$ Hartree raises because one initial
  vector would give arbitrary absorption in a degenerate manifold.
  Use `matrices` to study such a subspace.
* `transition_density[I,p,q]` is the spin sum of
  $\langle 0|c^\dagger_p c_q|I\rangle$ in `active` MO order. The
  reference contribution to the trace cancels by orthogonality.
  `dipole`, `velocity`, `f_length` and `f_velocity` follow
  [one-photon absorption](M3_OPS.md). Optional `multipoles=True` and
  `semiclassical=True` use the same property code. The origin defaults
  to the nuclear charge center. `spectrum` returns Gaussian density
  per eV. Sum intensities within degenerate groups.
* `higher` and `lower` request additional roots of spin $S+1$ and
  $S-1$. These counts include the first root in each block. The results
  are separate dictionaries with signed energies relative to the
  same initial state. A negative value means a lower state of another
  spin. Spin-free electric dipole intensities vanish between spins.
  Individual class switches apply only in a reference-spin calculation.
* `rocis.matrices(mf, spin_change=0)` exposes `hamiltonian` and
  `transform` on the SCF device. The former is $H-E_{\rm ROHF}$ in the
  orthonormal CSF basis. The latter maps CSF columns to determinant
  coefficients. In each integer determinant mask, the first $n$ bits
  starting at the least significant bit encode alpha occupations and
  the next $n$ bits encode beta, for $n$ active MOs. `spin_change`
  accepts 0, 1 and −1. `analyze` returns host arrays.

## Orbital and spin spaces

Use `orbwin=(first_donor,last_donor,first_acceptor,last_acceptor)`
with inclusive zero-based MO indices. In the last three positions
`-1` leaves a bound open. The default includes all orbitals, including
core donors. Excluded closed orbitals still enter the spin Focks.
All singly occupied orbitals remain available as spin spectators.
Let $i$ denote a doubly occupied MO, $t,u$ distinct open MOs and
$a$ an empty MO. Let $s=2S$ be the number of open MOs.

| Class | Spatial occupation change | CSFs per allowed choice for spin $S$ |
|---|---|---:|
| `ref` | Reference, always retained | 1 |
| `is` | $i\to t$ | 1 |
| `sa` | $t\to a$ | 1 |
| `ia` | Scalar $E_{ai}/\sqrt{2}$ | 1 |
| `isa` | Spin recouplings in the same $i\to a$ configuration | $s$ |
| `ista` | $i\to t$ together with $u\to a$ | 1 per ordered pair |

For `ista` the primary donor $i$ and both acceptors $t,a$ must be
in their windows. Any other open orbital $u$ may supply the second
electron. For `ia` and `isa` only $i,a$ are tested. To retain only
scalar singles use `classes=('is','sa','ia')`. In this limit stationarity
decouples the reference and the excited block agrees element by element
with the scalar CIS matrix. A closed-to-empty window retains `isa`
by default, as in the general-spin ORCA controls. Specify `classes=('ia',)`
for just the scalar direction in that window.

For every occupation pattern, enumerate the determinants at $M=S'$
for the requested spin $S'$. The null space of $S_+$ selects the highest
weights. A QR factorization gives an orthonormal basis. Within $i\to a$
we explicitly put the scalar direction first for $S'=S$. Repeated `isa`
labels span its orthogonal complement. Only their total weight is
independent of the choice of basis in that complement.

For $S+1$ only the aligned $i\to a$ configuration is allowed. For
$S-1$ the input must have at least two open MOs. Include them in both
orbital windows for the first two options below. A separate core
window has only closed donors.

* `lower_space='singles'` includes all spin couplings for the reference
  occupation, open-to-open transfers, `is`, `sa` and `ia` spatial
  singles. It matches the dimensions of the tested GS-ROCIS lower
  blocks. The original ORCA implementation uses a different space.
  This truncation can depend on rotations among the open MOs.
* `lower_space='complete'` allows all occupations of the original
  open MOs while allowing at most one hole in the selected closed
  orbitals and at most one electron in the selected virtual orbitals.
  This optional extension closes the space under rotations within
  each group. It can be substantially larger. In CH₂/STO-3G a 45°
  rotation of the two open MOs changed the lowest singlet gap by
  $1.55\times10^{-4}$ Hartree in the 25-CSF singles space. The 37-CSF
  extension preserved all gaps within $10^{-10}$ Hartree.
* `lower_space='core'` requires one hole in a selected closed donor and
  includes all occupations of the original open orbitals, with at most
  one virtual electron. Include all singly occupied MOs as acceptors
  and none as donors. This sector is available for
  [spin-orbit coupling and 2p absorption](M3_ROCIS_SOC.md).
* [`lower_space='contracted'`](M3_ROCIS_LOWER.md) retains one
  projected spin flip for each donor and acceptor, with all singly
  occupied MOs as acceptors. It works on both references. On ROHF the
  donors may be [singly occupied](M3_ROCIS_LOWER.md#open-shell-donors).

## Hamiltonian and cost

For a determinant with spin-orbital occupation change $\Delta$ from
ROHF, the diagonal shift is
$\sum_p F_{pp}\Delta_p+\frac12\sum_{pq}\langle pq\Vert pq\rangle\Delta_p\Delta_q$.
A single substitution uses the reference spin Fock plus the analogous
first-order change of potential. A double uses the antisymmetrized
integral. Removal parities supply both fermionic signs. The code builds
the necessary MO integrals in `block_size` batches of symmetric transition
densities through the reference `get_j`. A four-virtual integral cannot
connect the selected determinants. Only one electron can be in the
virtual space. This construction also handles noncanonical orbitals.

Enumeration, signs, spin couplings and one-electron property integrals
are host operations. The pair integral transforms, matrix assembly,
CSF projection, dense diagonalization and moment contractions use the
SCF backend. The dense method is intended for small systems and selected
windows. Its memory scales quadratically with the number of determinants
and its eigensolver scales cubically with CSF count. `nroots` limits the
returned states and transition work. `max_memory` defaults to the SCF
limit in MB and checks an estimate before integral transformation.
`workspace_mb` excludes SCF caches, external solver work buffers and
optional property integrals. See [DFT/ROCIS](M3_ROCIS_DFT.md) for
explicit high-spin ROKS scaling in S, S+1 and contracted S−1. General-spin
references and derivatives remain open. See [core PNOs](M3_ROCIS_PNO.md)
for shared virtual truncation and
[ROCIS RIXS](M3_ROCIS_RIXS.md) for two donor windows and scattering.

## Validation and reproduction

Run `python -m pytest tests/test_rocis.py` on CPU. The GPU checks are
in `tests/test_rocis_gpu.py`. Both include the optional larger lower-spin
space. To reproduce individual comparisons from the repository root
with PySCF installed, use

```sh
python -m benchmarks.rocis mainset/ch2-hs limitsset/nh-open-gs
python -m benchmarks.rocis > audit.jsonl
python -m benchmarks.rocis_orca --write controls
```

The last command writes 210 inputs into fresh directories. After
running ORCA 7.0.0 in each directory with `calc.inp` and capturing
`calc.out` and `calc.err`, use `python -m benchmarks.rocis_orca --read controls`
to regenerate the [reference data](../benchmarks/data/rocis_orca7.json).
The [comparison notes](ORCA7_DISCREPANCIES.md#spin-adapted-rocis)
separate failed runs, differences between ORCA drivers and questions
about the lower-spin space. Counts include repeated controls.

* For H₃, H₄, N, NH₂ and CH₂ in STO-3G we projected the PySCF full CI
  matrix in 12 spin blocks. The largest element error was
  $1.71\times10^{-14}$ Hartree. Spin and metric errors were below
  $5\times10^{-16}$. The five reference-spin transition densities
  agreed with full CI contractions to $2\times10^{-16}$.
* Across 170 controls with a nondegenerate initial state and at least
  one excited root of its spin, the largest absolute difference for
  726 gaps was $8.33\times10^{-7}$ Hartree. For 256 higher-spin gaps
  it was $4.85\times10^{-7}$ Hartree. The seven open-orbital-only
  comparisons also pass a separate CASCI check. These thresholds
  do not extend to general lower-spin spectra or to all strengths.

## Two small timing cases

Use `python -m benchmarks.rohf_cis_cost nh2 --rocis` or replace `nh2`
with `ch2`. The GPU runs use `--gpu` alone, `--gpu --fast` with the
Electrolites J/K patches, or `--gpu --fit`. CPU fitting uses `--fit`.
Each process ran SCF and six reference-spin excitations twice after
imports and device initialization on Perlmutter with four AMD EPYC
7763 threads and one NVIDIA A100-SXM4-40GB for GPU runs. NH₂/def2-SVP
has 24 AOs, 252 determinants and 176 CSFs. CH₂/def2-TZVP has 43 AOs,
767 determinants and 653 CSFs.

The first two columns of times are end to end. Stage times are from
the second pass in seconds, synchronized at each boundary. Preparation
includes the MO integral work. Solve includes Hamiltonian assembly,
projection and diagonalization. Response includes these two stages,
transition densities, moments and overhead. Peak host RSS and sampled
device memory (20 ms polling by process ID) are in MiB over both passes.

| System and backend | First | Second | SCF | Prepare | Solve | Response | RSS | GPU |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| NH₂ CPU | 1.001 | 0.120 | 0.064 | 0.006 | 0.049 | 0.056 | 111 | — |
| NH₂ GPU | 9.436 | 5.752 | 5.164 | 0.539 | 0.046 | 0.588 | 1193 | 1604 |
| NH₂ GPU fast | 3.544 | 0.649 | 0.433 | 0.165 | 0.048 | 0.216 | 1215 | 2158 |
| NH₂ CPU DF | 0.453 | 0.123 | 0.071 | 0.003 | 0.047 | 0.052 | 110 | — |
| NH₂ GPU DF | 2.027 | 0.371 | 0.256 | 0.064 | 0.048 | 0.115 | 1195 | 612 |
| CH₂ CPU | 0.747 | 0.467 | 0.110 | 0.038 | 0.317 | 0.357 | 146 | — |
| CH₂ GPU | 20.158 | 18.731 | 16.365 | 2.050 | 0.312 | 2.366 | 1202 | 1646 |
| CH₂ GPU fast | 5.633 | 1.889 | 0.810 | 0.819 | 0.256 | 1.079 | 1242 | 2202 |
| CH₂ CPU DF | 0.706 | 0.461 | 0.117 | 0.012 | 0.330 | 0.344 | 137 | — |
| CH₂ GPU DF | 2.206 | 0.712 | 0.335 | 0.111 | 0.263 | 0.377 | 1197 | 614 |

CPU was fastest overall here. On CH₂, fitting reduced GPU preparation
from 2.05 to 0.11 seconds. These two small examples cannot predict
a crossover size. With the same integral approximation the largest
CPU/GPU differences on the second pass were $1.12\times10^{-9}$
Hartree for a gap and $4.0\times10^{-10}$ for either strength.
Switching from conventional to fitted CPU integrals changed the gaps
by up to $2.87\times10^{-5}$ Hartree.
