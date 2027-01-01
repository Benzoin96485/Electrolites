# RHF EOM-CCSD(2) energies and eigenvectors

This part of [G09](Electrolites_Next_Development_Plan.md) supports
singlet neutral excitations (EE), ionization (IP) and electron
attachment (EA) from real, canonical, closed-shell RHF orbitals.
The [ORCA 7 EOM manual](https://www.faccts.de/docs/orca/7.0/manual/contents/spectroscopyproperties/eom.html)
describes the `CCSD2` option. The implementation uses the unpartitioned
EOM-MBPT(2) construction discussed in this
[comparison of second-order EOM methods](https://doi.org/10.1063/5.0061242).

## Use

```python
from pyscf import gto, scf
from electrolites.eom_ccsd2 import EOMCCSD2

mol = gto.M(atom="O 0 0 0; H 0 .757 .587; H .015 -.757 .587",
            basis="cc-pvdz")
mf = scf.RHF(mol).run(conv_tol=1e-11, conv_tol_grad=1e-9, max_cycle=150)
model = EOMCCSD2(mf)
print(model.e_corr)    # MP2 correlation energy in Eh
for sector in ("EE", "IP", "EA"):
    roots = model.solve(sector, nroots=5)
    assert roots.converged.all()
    print(sector, roots.energies, roots.vectors.shape)
```

The model accepts converged PySCF and GPU4PySCF RHF objects. The
correlation calculation requires a GPU. Set `frozen=1` to freeze the
lowest occupied orbital or pass a list of distinct zero-based orbital
indices. Set `density_fit=True` to fit the correlation integrals with
the MP2 auxiliary basis or supply `auxbasis` together with that flag.
The SCF and correlation fits are independent. The driver checks the
occupation order, the active-space gap and the active MO Fock matrix
(maximum off-diagonal element 1e-5 Eh). A noncanonical or partially
occupied reference raises an exception.

Each solve returns host arrays with an explicit root axis, including
for one root. The columns of `vectors` follow PySCF's packed EOM layout.
Energies are in Eh. The IP convention is $E_{N-1}-E_N$ and EA is
$E_{N+1}-E_N$, so a bound attachment has negative energy. Both
`conv_tol` (default 1e-12) and `max_cycle` (150) pass through to the
iterative solver. Check the convergence flag for every root.

The default returns exactly the requested number of right roots,
even if that cuts a degenerate group. For
[paired left and right roots](M3_EOM_CCSD2_LEFT.md) use
`model.solve(sector, nroots=5, left=True)`. This option solves the two
eigenproblems, completes a near-degenerate group at the cut and checks
the residuals of the returned biorthogonal vectors. It can return more
than five rows. Existing right-only calls retain their original layout.

## Construction

In spatial orbitals and chemists' integral notation set

$$
t_i^a=0,\qquad t_{ij}^{ab} =
\frac{(ia|jb)}{\epsilon_i+\epsilon_j-\epsilon_a-\epsilon_b}.
$$

The model builds these amplitudes once, together with
$E_\mathrm{MP2}=\sum_{ijab} t_{ij}^{ab}[2(ia|jb)-(ib|ja)]$.
It bypasses the iterative ground-state CCSD solve. It retains the
complete singles and doubles blocks of the existing
[`eom_gpu`](../electrolites/eom_gpu.py) matrix action evaluated at
these amplitudes. All three sectors use the device block Davidson
solver. Both modes seed the primary and satellite configurations
separately and expand additional Ritz vectors during the right search.
This helps retain low states with negligible singles character. The
default completes only the right eigenproblem and returns the
per-root convergence flags. The private reference is never marked as
converged CCSD.

CC2 and partitioned doubles models have different equations. This
implementation makes no lower-scaling claim for the EOM iterations.
See [analytic gradients, relaxed densities and dipoles](M3_EOM_CCSD2_GRAD.md)
for the corresponding RHF energy derivatives and additional ORCA 7
convergence controls. Transition moments, CVS and open-shell CCSD(2)
require separate implementations. For full open-shell EOM-CCSD see
[charged states](M3_UEOM_DYSON.md) and [neutral states](M3_UEOM_PROPERTIES.md).

## Controls

```sh
python tests/test_eom_ccsd2_gpu.py
python -m benchmarks.eom_ccsd2 --cpu
python -m benchmarks.eom_ccsd2
```

The small-system test checks MP2 amplitudes and energy against PySCF.
It constructs dense IP, EA and EE matrices one column at a time from
independent CPU actions, then checks the lowest energy and residual
in each sector. The three water/STO-3G cases use conventional integrals,
a fitted calculation with O 1s frozen and a noncontiguous occupied and
virtual freeze. The test disables the iterative CCSD kernel.

For each [cc-pVDZ geometry](../benchmarks/data/eom_ccsd2_orca7.json)
use the corresponding charge and multiplicity (all neutral singlets).
The ORCA 7.0.0 input for the water EE control is

```
! RHF EE-EOM-CCSD cc-pVDZ VeryTightSCF NoAutoStart NoSym NoFrozenCore
%mdci
 NRoots 3
 CCSD2 true
 DTol 1e-8
 MaxIter 150
end
* xyz 0 1
O 0 0 0
H 0 .757 .587
H .015 -.757 .587
*
```

Replace `EE` with `IP` or `EA` for the charged runs. Keep
`NoFrozenCore` for HF and water. Use `FrozenCore` for NH₃, H₂CO,
MgH₂ and ZnH₂ (one, two, one and five orbitals respectively).
Add `PrintBasis` for MgH₂. Place `calc.inp` and `control.out`
in one directory per molecule and sector, for example `water-EA`.
Run `python -m benchmarks.eom_ccsd2 --extract DIRECTORY` on their
parent. The parser checks the solver convergence and extracts the
MP2 correlation energy and the first three printed right roots.

**Mg basis convention.** The Mg d exponent printed by ORCA 7.0.0 is
0.1932. The local PySCF cc-pVDZ library uses 0.187. With those different
exponents the CPU control disagreed already at SCF (6.07e-5 Eh) and
by up to 1.83e-4 Eh in the nine EOM energies. Reading the exponent
from the ORCA basis listing reduced the differences below 3.2e-10 Eh
and 4.63e-7 Eh respectively. Only the benchmark constructs this
matched basis. The solver always uses the input molecule.

**Root assignment.** The CPU control fixes indices before comparing
GPU results. Both calculations request five IP, ten EA and five EE
roots for every molecule. ORCA's three printed roots agree with
indices 1, 2 and 3 except in the two EA cases below. Indices here
are one-based and refer to the expanded spectrum.

| EA calculation | Indices compared to ORCA | Intervening roots | Squared norms of their one-particle blocks |
|---|---|---|---|
| HF | 1, 4, 5 | 2, 3 | 2.60e-5, 2.58e-5 |
| H₂O | 1, 2, 5 | 3, 4 | 2.41e-5, 2.99e-5 |

These squared norms are diagnostics of normalized right vectors.
They can vary under rotation within a degenerate pair. For a more
extreme example, see the [N₂ EA rank check](M3_EOM_CCSD2_LEFT.md#nitrogen-root-assignment).
The solver retains all these predominantly 2p1h states. For example,
the water levels at 0.506250 and 0.558036 Eh precede the level at
0.594674 Eh. The benchmark checks the complete expanded spectrum and
the relative residual $\|A_\mathrm{CPU}r-\omega r\|/\|r\|$ of
every GPU vector, including the intervening ones. ORCA energies
are printed to six decimal places in Eh.

## Results and memory

The RHF controls require an energy change below 1e-11 Eh and an
orbital gradient norm below 1e-9, with up to 150 cycles. At the ZnH₂
energy near −1779 Eh the separation of adjacent double precision
values already exceeds 1e-13 Eh. A tighter energy-only setting can
leave the SCF convergence flag unset. The public interface refuses
an unconverged reference.

For small exact calculations containing f or higher shells, the
four-center GPU integral kernel can exhaust memory even for a single
occupied orbital. The model uses the same pair-density construction
as direct CASSCF when the full active MO tensor fits in 256 MiB and
8% of available device memory. In batches of at most 128 pairs, form

$$
D^{pq}=(C_p C_q^T+C_q C_p^T)/2,\qquad
(pq|rs)=[C^T J(D^{pq}) C]_{rs}.
$$

The unfitted GPU Coulomb engine builds these matrices once. All three
sectors reuse the tensor. Larger cases use the existing integral
transformation and remain subject to its device memory requirements.
The density-fitted calculation uses the DFCCSD intermediates.

On a shared A100-PCIe 40 GB the conventional ZnH₂ transformation ran
out of device memory with about 14 GiB free. The new route completed
on that GPU. All 48⁴ active integrals agreed with a CPU PySCF
transformation within 1.63e-12 Eh. A smaller water test adds an f
shell to oxygen and checks that the three solvers preserve every
cached integral.

For the six-molecule comparison, the maximum absolute error against
54 ORCA energies was below 9.35e-7 Eh. The largest difference from
CPU PySCF across all 120 GPU energies was below 6.0e-9 Eh and the
largest normalized residual was below 5.38e-10 Eh. The corresponding
test limits are 2e-6 Eh, 1e-7 Eh and 2e-6 Eh.

| Sector | GPU roots | ORCA energies | Max ORCA difference (Eh) | Max CPU difference (Eh) | Max residual (Eh) |
|---|---:|---:|---:|---:|---:|
| IP | 30 | 18 | 9.35e-7 | 3.78e-9 | 3.52e-10 |
| EA | 60 | 18 | 5.47e-7 | 5.99e-9 | 5.38e-10 |
| EE | 30 | 18 | 6.69e-7 | 4.15e-9 | 2.74e-10 |

On an A100-SXM4 40 GB with four CPU threads and warm kernel caches,
the six SCF calculations took 0.82 s and GPU MP2 setup took 34.60 s
including 30.89 s for the ZnH₂ pair-density transformation. The
right-only IP, EA and EE solves took 6.93, 12.08 and 9.76 s in total,
respectively. These stage times exclude the independent CPU controls.

These checks measure agreement between implementations
of the same approximation. They do not estimate its accuracy relative
to full EOM-CCSD or experiment.
