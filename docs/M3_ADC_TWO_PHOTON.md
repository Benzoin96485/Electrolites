# Two-photon absorption with the complete intermediate singlet space

[`adc_two_photon.analyze`](../electrolites/adc_two_photon.py) takes
the final states of a [valence RHF EE-ADC(2) solve](M3_ADC_EE.md)
and returns the two electric-dipole amplitudes and their coherent sum.
The two incoming photons can have equal or different energies.
Both orderings propagate every active singlet, even for a single
requested final state.

## Water example

```python
import numpy as np
from pyscf import gto, scf
from electrolites import adc_ee, adc_two_photon as tpa

mol = gto.M(atom="O 0 0 0; H 0 0 1.795239827225189; H 1.693194615993441 0 -.599043184453037",
            basis="sto3g", unit="Bohr", verbose=0)
mf = scf.RHF(mol).run(conv_tol=1.e-11, conv_tol_grad=1.e-9)
adc = adc_ee.solve(mf, 5)
r = tpa.analyze(adc)
print(r.groups, r.photons, r.parallel, r.perpendicular)
x = tpa.analyze(adc, indices=[2, 3], fraction=.31, damping=.014)
left = np.array([1., 1j, 0.])/np.sqrt(2.)
print(x.strength((left, left)))                         # same circular
print(x.strength((left, left.conj())))                  # opposite circular
print(x.strength((left, left), orientational_average=False))
```

The first call gives parallel linear strengths of approximately
0.00272456, 0.04506147, 2.79812364, 0.98470461 and 1.33343990
in atomic units. Use `gpu=True` in `adc_ee.solve` for device response.
The reference, frozen orbitals and optional ADC auxiliary fit come
from the same parent. The ADC fit can differ from the SCF fit.

- `indices` selects zero-based final roots and defaults to the entire
  solved window. Select all members of a degenerate group together.
  `groups` contains the root labels. Flatten those groups to index the
  rows of `energy`, `photons`, `first`, `second` and `tensor`.
- `energy` contains the actual excitation energies. For a group of
  mean energy $\bar E_f$, `photons` gives $(s,1-s)\bar E_f$ where
  $s=$ `fraction` lies strictly between zero and one. `damping` is a
  common nonnegative half width of the **intermediate** levels.
  All energies use hartree. The model has no final line profile.
- `tensor[f,i,j]` uses Cartesian components $i,j$ of the first and
  second photons. Both amplitudes use this same order. Their sum has
  units of squared dipole divided by energy. `strength` returns one
  squared amplitude in atomic units per group. It sums intensities
  over orthogonal final states. The default is a parallel linear
  orientational average. For two specified complex unit polarizations
  `p,q`, either request the powder average or set
  `orientational_average=False` to keep the molecular axes fixed.
- `residual` gives the reduced linear residual for each ordering.
  `final_residual` gives the full redundant spatial norm after
  reapplication of the Hamiltonian to the selected states.
  `metadata["rank_check"]` records the independent inertia counts.
  `metadata["shifts"]` counts distinct frequencies.
- This module describes fixed nuclei and a nonrelativistic singlet
  electronic model with classical light. It excludes spin–orbit
  coupling, core projections, higher multipoles, vibronic structure
  and photon flux factors. There is no conversion to a cross section
  in Göppert–Mayer units. Circular inputs select the incoming fields
  within this electric-dipole model. For [two-photon circular
  dichroism](M3_ADC_TPCD.md) use `adc_tpcd`, which adds magnetic-dipole
  and quadrupole terms in the velocity gauge.

## Tensor and propagation

[Papapostolou et al., Table 1 and Fig. 5](https://www.cambridge.org/engage/api-gateway/coe/assets/orp/resource/item/63a46c0be8047a3e9af22977/original/solving-response-expressions-in-the-adc-isr-framework.pdf#page=12)
([published paper](https://doi.org/10.1063/5.0139721)) give the
resonant equal-energy tensor in the intermediate state representation
(ISR). See also [Rehn, Sec. 5.4](https://d-nb.info/1180608615/34#page=79)
and [Knippenberg et al.](https://doi.org/10.1063/1.3682324).
Keeping the distinct intermediate energies in those two time
orderings gives the two-colour extension used here. For $z_a=\omega_a+i\gamma$,

$$
\begin{aligned}
X_i(z)&=(M-zI)^{-1}F_i,\\
S_{ij}^{(1)}&=\langle f|D_j X_i(z_1)\rangle,\qquad
S_{ij}^{(2)}=\langle f|D_i X_j(z_2)\rangle,\\
S_{ij}&=S_{ij}^{(1)}+S_{ij}^{(2)}.
\end{aligned}
$$

$F$ is the [full ground-to-excited dipole vertex](M3_ADC_POLARIZABILITY.md).
$D_i$ is the [ordered ISR dipole](M3_ADC_ESA.md#ordered-operator)
with the ground expectation subtracted before truncation. A common
sign choice for the two electronic dipoles cancels. The initial
state is the ground state. For real orbitals there is no complex
conjugation on $X$. Interchanging the photon energies transposes $S$.
Equal frequencies give a complex symmetric tensor and need one solve
for the three Cartesian right-hand sides.

For zero damping the ground and final diagonal terms of the
unsubtracted sum combine exactly because $E_f-\omega_1=\omega_2$
and $E_f-\omega_2=\omega_1$. This gives the difference dipole at $k=f$
in the sum over excited states. With damping we define the model by
putting the same positive imaginary shift in each **subtracted**
resolvent. Adding damping separately to the ground and final terms
before combining them would spoil that cancellation.

The solver eliminates all doubles, solves the singles system, then
restores each doubles tile as $(d-CX)/(D_{\rm diag}-z)$ with its
simultaneously exchanged partner. The physical metric is $I-P_{ab}/2$
on the full spatial doubles. The [shifted solver](M3_ADC_POLARIZABILITY.md)
checks the ground-state stability and rejects undamped poles, including
dark ones. Use a positive half width near a resonance. `block_size`
tiles virtual indices and `batch_size` limits simultaneous shifts.
`max_memory` and `metadata["workspace_mb"]` use decimal MB and include
the restored complex columns. The parent solve, integrals, SCF data
and external library workspaces require additional memory.

Each selected eigenvector is checked against the rebuilt matrix with
the same orbitals and ADC fit. The default `degeneracy_tol` is
$10^{-8}$ hartree. [Inertia counts](M1_RADC_LOWEST.md) bracket the
groups through the highest selected root and test the outer boundary
for a missing partner. A tolerance must exceed twice the $10^{-9}$
hartree count clearance. The final residual must be smaller than both
half the grouping tolerance and $10^{-7}$ hartree.

## Polarizations and averaging

Both photons are incoming. The fixed-orientation amplitude is
$p^T S q$ with **no** conjugation on either polarization. The
implementation projects $S$ onto the scalar, antisymmetric and
traceless symmetric Cartesian subspaces. The common real rotation
of both fields averages the squared components within dimensions
1, 3 and 5. Equivalently, put

$$
a=(|p^T q|^2,1,|p^\dagger q|^2),\qquad
b=(|\mathrm{Tr}\,S|^2,\sum_{ij}|S_{ij}|^2,\sum_{ij}S_{ij}S_{ji}^*).
$$

The three isotropic fourth-rank Kronecker tensors have Gram matrix
$6I+3\mathbf{1}\mathbf{1}^T$. Its inverse gives
$\langle |p^T S q|^2\rangle=[5a\cdot b-(\sum a)(\sum b)]/30$.
Parallel linear polarization gives $(b_1+b_2+b_3)/15$.
Perpendicular linear polarization gives $(-b_1+4b_2-b_3)/30$.
The tests integrate the rotated molecular tensors on an independent
Euler-angle grid, including circular and elliptical fields.

## Independent checks

The [benchmark](../benchmarks/adc_two_photon.py) uses a direct
determinant sum on H₂, LiH and water including independently fitted
AO integrals and frozen occupied and virtual orbitals. All 250
intermediate singlets across eight cases contribute to 28 final
states at each of two colour settings. Both orderings are compared
jointly up to a single real rotation of each final eigenspace.
The complex Gram matrices also test their relative phases.
Maximum absolute amplitude errors were $8.5\times10^{-12}$ a.u. on CPU
and $2.81\times10^{-11}$ a.u. on A100.
The diagonal density in this sum is the [subtracted ISR operator](M1_UADC_XAS.md#difference-density-convention).
Starting from an absolute state density minus the MP2 ground density
requires adding back $w_D P_0^{(2)}$, with $w_D$ the doubles weight.
Omitting that term changes a water tensor element by $7.4\times10^{-4}$
a.u. The first H₂ root is one-photon bright and two-photon dark.
Its even-parity partner shows the opposite selection rule.

```sh
python -m benchmarks.adc_two_photon --determinants
python -m pytest -q tests/test_adc_two_photon.py tests/test_adc_two_photon_gpu.py
```

The optional controls use the [authors' Gator source](https://github.com/gator-program/respondo/tree/9abc63460f5de219ccf03efe05a8c42d28027953),
adcc 0.17.0, and Zarr 3.1.3. Follow the
[checkout instructions](M3_ADC_POLARIZABILITY.md#reproduction-and-independent-checks)
for `gator-respondo` and keep the source on `PYTHONPATH`. The
[archived 65-state data](https://wwwagdreuw.iwr.uni-heidelberg.de/respondo_test_data/0.3.0/data_0.3.0.tar.gz)
match the [authors' checksum](https://github.com/gator-program/respondo/blob/9abc63460f5de219ccf03efe05a8c42d28027953/respondo/testdata/SHA256SUMS).
In a fresh directory with Electrolites installed, append `--gpu` to
any benchmark command for the same comparison on CUDA.

```sh
export PYTHONPATH="$PWD/gator-respondo:$PYTHONPATH"
curl -fLO https://wwwagdreuw.iwr.uni-heidelberg.de/respondo_test_data/0.3.0/data_0.3.0.tar.gz
sha256sum -c gator-respondo/respondo/testdata/SHA256SUMS
tar -xzf data_0.3.0.tar.gz h2o_sto3g_adc2.zarr
python -m benchmarks.adc_two_photon --archive h2o_sto3g_adc2.zarr
python -m benchmarks.adc_two_photon --respondo
python -m benchmarks.adc_two_photon --augmented
```

For the [authors' water specification](https://github.com/gator-program/respondo/blob/9abc63460f5de219ccf03efe05a8c42d28027953/respondo/testdata/dump_full_diagonalization.py),
the STO-3G SCF energy is −74.95931928701472 hartree. The two backends
agree with the archived 65 excitation energies within $7\times10^{-13}$
hartree and the [authors' equal-energy SOS implementation](https://github.com/gator-program/respondo/blob/9abc63460f5de219ccf03efe05a8c42d28027953/respondo/sos.py#L79-L98)
within $2.0\times10^{-10}$ a.u. on the full set of 65 tensors.
Using the archived dipoles directly in the damped two-colour sum
at $s=0.31$ and $\gamma=0.014$ gives errors below $1.2\times10^{-10}$
a.u. The [original response code](https://github.com/gator-program/respondo/blob/9abc63460f5de219ccf03efe05a8c42d28027953/respondo/tpa.py)
independently checks the first five equal-energy transitions with
both full and folded solves. Maximum absolute errors were
$2.4\times10^{-12}$ a.u. for tensors and $4.8\times10^{-12}$ a.u.
for parallel strengths. The compatibility adapter exposes the
moved `product_trace` import and supplies adcc's tuple of dipoles
as a list while the old solver runs. The numerical algorithms are
unchanged.

### Augmented basis and limits of the literature comparison

For water/aug-cc-pVDZ use a separately optimized, all-electron
MP2/6-31G* Cartesian geometry in bohr, with O at zero and H at
$(\pm1.442317358,0,1.126865469)$. The augmented basis uses spherical
functions. The first six strengths are 7.38786, 62.61701, 14.43572,
48.67332, 46.73602 and 532.47453 a.u. On precisely these orbitals
the maximum tensor error against Gator is $6\times10^{-9}$ a.u.
and the strength error is below $1.4\times10^{-7}$ a.u.

[Rehn, Table 7.7](https://d-nb.info/1180608615/34#page=98)
lists 7.29, 61.60, 13.80, 49.83 and 504.20 for the corresponding
$B_1,A_2,A_1,B_1,A_1$ excited levels. Following the table, label the
out-of-plane direction $B_1$ (the $y$ axis in our coordinates).
The fifth root is $B_2$, so the final comparison uses root six. The stated
geometry optimization level leaves the exact coordinates unspecified.
Changing Cartesian to spherical functions for the optimization and
varying the O 1s freezing in both steps did not recover those five
values. The difference is unresolved. Only the same-input author-code
and archive comparisons above count as numerical reproductions.
