# MO-DIIS and explicit MO-DIIS/BFGS startup

[SmartSCF](M1_SMARTSCF.md) can combine AO-DIIS with Kollmar's orbital
extrapolation (KDIIS), or use KDIIS after a single physical opening step.

```python
from pyscf import gto, scf
from electrolites import smartscf

mol = gto.M(atom='O 0 0 0; H 0 .8 .6; H .1 -.75 .62', basis='def2-svp', verbose=0)
mf = scf.RHF(mol)
r = smartscf.kernel(mf, start='mo', method='bfgs', conv_tol_grad=1.e-8)
print(r['status'], r['stable'], r['fallback'], r['e_tot'])
print([t['kind'] for t in r['history'] if t['accepted']])
```

| `start` | `method` | Solver sequence | Corresponding ORCA 7 preset |
|---|---|---|---|
| `'mixed'` | `'diis'` | AO-DIIS, MO-DIIS when ready, AO-DIIS on failure | `SmartSCF(MODIIS)`, `SmartSCF(KDIIS)` |
| `'mixed'` | `'nr'` | Same opening, then Newton–Raphson | `SmartSCF(NR)` |
| `'mixed'` | `'auto'` | Same opening, BFGS/BDIIS, possible AH | `SmartSCF(AUTO)` |
| `'mo'` | `'bfgs'` | Physical diagonalization, MO-DIIS, BFGS/BDIIS | `SmartSCF(MODIIS-BFGS)` |
| `'mo'` | `'diis'` | Physical diagonalization, MO-DIIS | Previous preset with `SmartBFGS false` |

Both openings support real, integer-occupation RHF/RKS and UHF/UKS,
including frozen orbitals and orbital windows on CPU or GPU. For ROHF
or ROKS use the existing projected `start='diis'`. This remains the
default. Neither the external SCF driver nor the pure local finalizers
change. The table matches public solver choices. Damping, monitoring,
acceptance criteria and exact iteration sequences can differ.

## Startup and safeguards

The [ORCA 7.0 manual](https://www.faccts.de/docs/orca/7.0/manual/contents/essentials/scf.html),
section 2.8.2, Tables 2.21, 2.24 and 2.26 and Eqs. (2.16)–(2.18), gives the
stages, thresholds and incremental predictor check. Both routes begin
with the [shifted physical diagonalization](M1_SMARTSCF_START.md).
With `start='mixed'`, use the smaller of the maximum absolute AO
commutator entry and maximum absolute free orbital gradient component
to trigger each stage. Either quantity suffices.

| Parameter | Default | Meaning |
|---|---:|---|
| `mo_collect` | 0.0333 | Begin collecting rotations. Clear the history when leaving the region. |
| `mo_start` | 0.01 | Permit a rotation proposal within the collection region. |
| `mo_start_iter` | 3 | Earliest macroiteration, counting the physical opening as 1. |
| `mo_min` | 3 | Minimum number of stored vectors for a mixed proposal. |
| `mo_memory` | 6 | Maximum number of stored vectors in either route. |
| `max_first_order` | 0.1 | Per-component bound on both the shifted first-order estimate and the MO predictor increment. |

With `start='mo'` the first four controls are bypassed. A one-vector
update is available on the second macroiteration. There is no AO
history. Local BFGS, AH or NR can take over at their [usual launch
conditions](M1_SMARTSCF.md). The `modiis` records in `history` include
vector count, shift, largest first-order coefficient and maximum
predictor displacement. `events` distinguishes collection, launch,
vector loss, reset and retirement.

## Common rotation coordinates

The [implementation](../electrolites/_smartscf_kdiis.py) adapts
[C. Kollmar, *Int. J. Quantum Chem.* **62**, 617–637 (1997)](https://doi.org/10.1002/%28SICI%291097-461X%281997%2962%3A6%3C617%3A%3AAID-QUA5%3E3.0.CO%3B2-Z),
pp. 630–633, Eqs. (84), (89), (95)–(99). The article treats restricted
open shells. Here every free occupied–virtual pair within a spin block
has the same occupation difference. That factor cancels in the
diagonal approximation to the rotation step.

1. At collection, diagonalize the occupied and virtual Fock blocks
   separately to define a fixed free-orbital reference $C_0$ per spin.
   Recover $\theta_j$ from the current **accepted projector** relative
   to $C_0$, using the [overlap SVD and Cayley map](M1_SMARTSCF_START.md#steps-and-safeguards).
   This also handles intermediate AO steps, local corrections and
   shortened trials. An arbitrary rotation within an occupied or
   virtual subspace cannot move the represented determinant.
2. In the aligned frame $C_0\,\mathrm{Cay}(K(\theta_j))$, form the
   first-order correction from the current physical Fock. With
   $d_{ai}=F_{aa}-F_{ii}$, use
   $Q_{ai}=-F_{ai}/(d_{ai}+\Delta)$. Choose the smallest nonnegative
   uniform shift per spin that gives
   $d_{ai}+\Delta\ge\max(10^{-6}, |F_{ai}|/c_{\max})$ for all pairs.
   Stack spin blocks before extrapolation.
3. Minimize $\|\sum_j t_j Q_j\|^2$ subject to $\sum_j t_j=1$. Scale
   the Gram matrix by its maximum magnitude and add $10^{-14}I$.
   The MO equations have no AO energy bias. Only the small Gram
   matrix and scalar diagnostics need host transfer. The proposed
   coordinate is $\theta_*=\sum_j t_j(\theta_j+Q_j)$.
4. Test $\max|\theta_*-\theta_{\rm current}|\le c_{\max}$. The
   absolute coordinate can be larger. Map the predicted projector
   back to the live orbitals using the same SVD before the line
   search. This preserves the gauge used by the local secant model.
   Addition of finite rotations is approximate because the generators
   can fail to commute. We use a Cayley transform in place of the
   paper's second-order exponential and reorthogonalization.
5. On a failed Pulay solve, coefficient magnitude above 10, excessive
   displacement, or unsuccessful full and half steps, drop the oldest
   vector and retry. On exhausting usable vectors, clear the MO history.
   A mixed run resumes AO-DIIS and retires MO-DIIS after two such
   failures without an intervening accepted MO step. An explicit run
   can retry down to a single vector. The existing one-time Camp–King
   rescue, stability check and optional TRAH continuation still apply.

## ORCA 7.0.0 explicit MO-DIIS/BFGS stall

The [39 native controls](../benchmarks/data/smartscf_kdiis_orca7.json)
include six failures of `SmartSCF(MODIIS-BFGS)`. The smallest water
control uses this input.

```text
! HF def2-SVP VeryTightSCF NoRI NoCOSX DefGrid3 NoAutoStart SmartSCF(MODIIS-BFGS)
%scf
 MaxIter 100
 TolE 1e-12
 TolG 1e-8
end
* xyz 0 1
O 0 0 0
H 0 .8 .6
H .1 -.75 .62
*
```

The printed launch policy permits BFGS from iteration 3 at a gradient
and DIIS error at most $10^{-4}$. The transferred MO history minimum
is 1 and AO-DIIS is off. Yet the first four step labels in all six
cases are `BFGS, BDIS, BFGS, C-K`. The first gradient exceeds the
BFGS threshold in every case. For RHF the logged BDIS trial increases
the energy by 0.112944 Eh. The program reports restoring the previous
orbitals and taking a Camp–King repair. Iterations 4–99 repeat the
energy and gradient printed at iteration 3. The log reports that no
further repair is available 96 times. Over the six tails, the largest
printed absolute energy change is $2.85\times10^{-13}$ Eh or less.
Each job terminates with `MAXITER` and an error.

Changing only `SmartBDIIS false` in `%scf` restores convergence on
all six inputs. The final energies agree with `SmartSCF(MODIIS)`
within $10^{-11}$ Eh. The plateau energies below are **failed states**.

| System | Initial gradient | Plateau gradient | Plateau E (Eh) | BDIIS off, steps | BDIIS off, E (Eh) |
|---|---:|---:|---:|---:|---:|
| RHF H₂O | 0.162412 | 0.0117424 | −75.9568429522 | 21 | −75.957229516670 |
| UHF H₂O⁺ | 0.0824332 | 0.00948178 | −75.5630107177 | 35 | −75.563382939156 |
| PBE0 RKS H₂O | 0.159909 | 0.0471231 | −76.2686935994 | 23 | −76.274855834098 |
| PBE0 UKS H₂O⁺ | 0.0579223 | 0.0142676 | −75.8271808643 | 20 | −75.827674780712 |
| UHF H₂, 2.5 Å | 0.0290992 | 0.00181326 | −0.8652536228 | 11 | −0.865261876455 |
| UHF N₂, 2.2 Å | 0.108912 | 0.00502671 | −108.1165327608 | 19 | −108.116700481877 |

An exact RHF repeat, `SmartSCF(KDIIS-BFGS)`, `SmartSCF(MODIIS/BFGS)`,
the equivalent block flags and separate `SmartBFGSStart 1e-12`,
`SmartResetFreq 1` or `SmartMonitor false` controls give the same
plateau. At `MaxIter 150` there are 146 repeats. Disabling Camp–King
also fails, at −75.9541546529 Eh. Enabling AO-DIIS restores convergence
in 23 steps. The AO-DIIS/BFGS preset takes 22. These controls implicate
recovery after a rejected BDIIS proposal in this combination of flags.
The printed labels alone cannot identify which internal update was
applied. No conclusion about other ORCA versions follows.

## Two stationary N₂ solutions

Disabling BFGS also gives normal termination on all six problems.
RKS, UKS and N₂ require a continuation outside SmartSCF. The N₂
determinant from that continuation and the one from disabling BDIIS
are distinct spin-symmetric saddles. Both sets of occupied orbitals
are in the archive. The [independent UHF test](../benchmarks/smartscf_start.py)
recomputes the energies within $1.3\times10^{-10}$ Eh, finds
$\langle S^2\rangle<10^{-12}$ and $\|F_{vo}\|<1.56\times10^{-8}$,
and diagonalizes the dense 294-dimensional response Hessian. The
finite differences use rotations of ±0.01 and ±0.005 along the lowest
mode with fourth-order extrapolation.

| Control | ORCA E (Eh) | Lowest curvature | Finite difference | ΔE at either ±0.01 (Eh) | After following instability (Eh) |
|---|---:|---:|---:|---:|---:|
| BFGS off | −108.310592343466 | −0.506954587 | −0.506954579 | −2.53×10⁻⁵ | −108.545310642202 |
| BDIIS off | −108.116700481877 | −0.910331130 | −0.910331124 | −4.55×10⁻⁵ | −108.664374301728 |

The last column uses `start='ao'` with `conv_tol_grad=1.e-7` from
the archived orbitals. Both continuations detect one saddle and
reach a lower energy. The energies of individual broken-symmetry
solutions can depend on root selection. Stationarity alone does
not establish internal stability or the global minimum.

## Independent solver checks

Each opening was run with all five `method` settings and an orbital
gradient tolerance of $10^{-8}$. The regular tests use the four water
systems, def2-SVP, exact J/K, and PySCF level 4 for PBE0 on both
backends. Independent host PySCF solves provide the reference at
matching grids. ORCA DefGrid3 energies above use a different quadrature.

| Backend | Runs | Max absolute energy difference (Eh) | Max density element difference | Max gradient norm |
|---|---:|---:|---:|---:|
| CPU | 40 | 2.85×10⁻¹³ | 1.08×10⁻⁸ | 9.33×10⁻⁹ |
| A100, direct J/K | 40 | 6.83×10⁻¹³ | 2.66×10⁻⁸ | 9.85×10⁻⁹ |

All 80 runs were stable without TRAH. In 30 additional CPU runs with
the difficult UHF guesses, both openings reached the [AO-opening
solutions](M1_SMARTSCF_START.md) for H₂, N₂ and quintet FeO. For each
opening TRAH was used in five H₂, three N₂ and five FeO runs. This
FeO root is the higher of two known internally stable solutions.

```sh
python -m pytest -q tests/test_smartscf_kdiis.py tests/test_smartscf_start.py tests/test_smartscf.py tests/test_trah.py
python -m benchmarks.smartscf_kdiis
python -m pytest -q tests/test_smartscf_gpu.py
for route in mixed mo; do
    python -m benchmarks.smartscf --start "$route"
    python -m benchmarks.smartscf --start "$route" --rough
    python -m benchmarks.smartscf --start "$route" --gpu --fastjk
done
```

To regenerate the native data and orbital audit, use a fresh directory
and a local ORCA 7.0.0 installation containing `orca_2json`.

```sh
python -m benchmarks.smartscf_kdiis --run "$SCRATCH/mo-control" \
    --orca /path/to/orca --data "$SCRATCH/mo-reference.json"
```
