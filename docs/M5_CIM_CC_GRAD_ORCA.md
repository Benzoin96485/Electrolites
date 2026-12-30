# ORCA 7.0.0 CIM-CC gradient and single-point controls

On the He₂ test below, toggling `CIM` and `CIMTHRESH` changes the
**single-point** CCSD and CCSD(T) energies and slopes. The `ENGRAD`
outputs for each method at each response tolerance give the same energy
and all six gradient components with either threshold and with CIM off.
The split-domain `ENGRAD` therefore fails a check against displaced
energies from the **same ORCA executable**. No choice of Electrolites
domain or integral convention is needed for that conclusion.

## Reproduction and selection

Run the [driver](../benchmarks/cim_cc_grad_orca.py) with a fresh scratch
directory, an absolute path to the ORCA 7.0.0 binary and the corresponding
ORCA runtime in the environment.

```sh
python -m benchmarks.cim_cc_grad_orca run /scratch/occ --orca /path/to/orca --jobs 4
python -m benchmarks.cim_cc_grad_orca collect /scratch/occ --compare --json /scratch/occ.json
python -m pytest -q tests/test_cim_cc_grad_orca.py
```

[The archive](../benchmarks/data/cim_cc_grad_orca7.json) retains the
module banners, treatment labels, printed tolerances, subsystem counts,
energies and `.engrad` values. The collector verifies input identity,
normal exit and agreement of the energies in stdout and `.engrad`.
The regression reads the archive without an ORCA installation.

For each of CCSD and CCSD(T), start from this example. Remove `CIM`
and its block together for the unpartitioned control.

```text
! CCSD(T) cc-pVDZ cc-pVDZ/C VeryTightSCF NoSym NoAutoStart NoSOSCF NoTRAH CIM
%scf TolE 1e-12 TolMaxP 1e-10 TolRMSP 1e-11 TolErr 1e-10 TolG 1e-10 TolX 1e-10 ConvCheckMode 0 MaxIter 250 end
%mdci STol 1e-11 MaxIter 180 end
%maxcore 1500
%cim
 CIMTHRESH 2.49
end
* xyz 0 1
He 0 0 0
He 0 0 2.50
*
```

The [CIM parameters in ORCA 7 `3.12.9](https://www.faccts.de/docs/orca/7.0/manual/contents/modelchemistries/mdci.html#cluster-in-molecules-cim)
and [earlier He₂ controls](M5_CIM.md#orca-700-controls) motivate the
2.49 and 2.51 thresholds. The largest displacement here is 0.004 bohr
(0.00212 Å). No displaced point crosses the boundary. For each method
and setting, five separate single points give the central energy and
four energies with atom 2 displaced in $z$. For step $h$ in bohr set

$$
 D_h=[E(z+h)-E(z-h)]/(2h),\qquad
 D_*=(4D_{.002}-D_{.004})/3.
$$

The SP calculation prints the MDCI banner and `STol=1e−11`. All
ten 2.51 single points have one subsystem with four correlated electrons,
ten AOs and eight virtuals. All ten 2.49 single points have two
subsystems with two electrons, five AOs and four virtuals **each**.
There the printed (T) corrections vanish, as required by electron
count, and CCSD(T) and CCSD single points agree. In the unsplit system
(T) contributes about −0.5723 µEh.

## Which tolerances change the gradient?

Each control changes one part of the preceding setup.

1. `engrad` adds only `ENGRAD` to the SP input. The output shows
   `ORCA-MATRIX DRIVEN AUTOCI`, the requested CC treatment and its
   Lambda solve. It reports a maximum-residual tolerance of $10^{-6}$
   despite the MDCI input.
2. `tight` also adds `%autoci STol 1e-10 ETol 1e-12 MaxIter 180 end`.
   The printed right-hand CC residual falls from $7.50\times10^{-7}$
   to $8.18\times10^{-12}$. The corresponding final energy change
   $5.08\times10^{-12}$ Eh still exceeds the requested energy tolerance.
   The last Lambda residuals are $7.59\times10^{-11}$ and
   $1.26\times10^{-11}$, respectively. The Pople solver stops after
   printing its initial Z-vector error.
3. `z` adds only `%method Z_Tol 1e-11 end` to `tight`. The printed
   CC residual and energy are unchanged. The Pople errors after two
   more iterations are $2.46\times10^{-12}$ and $4.80\times10^{-12}$.

| Method | `engrad` | `tight` | `z` | Initial Z error in `tight` and `z` |
|---|---:|---:|---:|---:|
| CCSD | −.000443002012 | −.000442999944 | −.000443031873 | 8.3519e−7 |
| CCSD(T) | −.000441823283 | −.000441820617 | −.000441791949 | 8.0419e−7 |

All slopes in this page are $\partial E/\partial z_2$ in Eh/bohr.
For any row and any column, the AutoCI output has no CIM subsystem
table and all six `.engrad` components and the energy are exactly
unchanged across the three domain choices at the printed precision.

Two additional SP controls, `sp_with_autoci` with CIM off, insert
the `%autoci` block above **without** `ENGRAD`. Both run an extra
AutoCI CISD calculation after MDCI. The final energy for both is
−5.774602254446 Eh. Those last energies are excluded from all CC
differences. The collector checks the actual MDCI treatment and (T)
flag in every SP entering $D_h$.

All 50 SP and `ENGRAD` jobs terminated normally. The SCF log in each
reports `'reasonable' density convergence`. Across these points the
maximum printed absolute energy change was $5.0626\times10^{-14}$ Eh.
Max-density, RMS-density and DIIS changes or errors reached
$1.5764\times10^{-10}$, $4.0682\times10^{-11}$ and $2.1313\times10^{-10}$,
respectively. Some exceed the input requests. The agreement of
independent complete-domain derivatives below is an additional check.

## Native finite differences

Energies are in Eh. The last column subtracts the `z` result from $D_*$.

| Method | Threshold | SP energy | $D_{.004}$ | $D_{.002}$ | $D_*$ | $D_*-g_z$ |
|---|---|---:|---:|---:|---:|---:|
| CCSD | off | −5.775065322457 | −.000443040625 | −.000443034000 | −.000443031792 | +8.14e−11 |
| CCSD | 2.51 | −5.775065322458 | −.000443040750 | −.000443034250 | −.000443032083 | −2.10e−10 |
| CCSD | 2.49 | −5.775074120068 | −.000388188125 | −.000388182500 | −.000388180625 | +5.4851e−5 |
| CCSD(T) | off | −5.775065894759 | −.000441800750 | −.000441794250 | −.000441792083 | −1.34e−10 |
| CCSD(T) | 2.51 | −5.775065894759 | −.000441800750 | −.000441794000 | −.000441791750 | +1.99e−10 |
| CCSD(T) | 2.49 | −5.775074120068 | −.000388188125 | −.000388182500 | −.000388180625 | +5.3611e−5 |

The `z` energies −5.775065322458 and −5.775065894760 Eh agree with
the complete-domain SP values to about $10^{-12}$ Eh. With 2.49 they
lie **above** the corresponding SP by 8.798 and 8.225 µEh.
Thus orbital response tolerance explains the roughly
$3\times10^{-8}$ Eh/bohr full-domain discrepancy seen with `tight`.
The split discrepancy persists at both step sizes and in the
zero-step extrapolation. The different module and subsystem outputs
are consistent with execution of an unpartitioned gradient in this
case. They do not establish which internal option or subroutine
causes this behavior, or how other methods and versions behave.

## Independent model check

With `--compare`, [Electrolites](M5_CIM_CC_GRAD.md) uses RHF,
`integrals='exact'`, `frozen=0` and `virtual_threshold=.03`.
In a complete domain its CCSD and CCSD(T) gradients are
−.000443031903 and −.000441791979 Eh/bohr. The maximum difference
from the tightened ORCA `z` gradients is $3.02\times10^{-11}$ Eh/bohr.
For 2.49, Electrolites retains five spatial virtuals per center and
both atoms in the integral transformation. ORCA reports four virtuals
and one atom per subsystem. The Electrolites slope −.000487431261
Eh/bohr therefore tests a **different** truncation. In each of its
six settings, Electrolites agrees with its own independently
reconverged $D_*$ within $8.1\times10^{-13}$ Eh/bohr.

## Built-in numerical gradients

Twelve additional jobs bring the archive to **62** successful runs.
For each method add only `NumGrad` to the split SP. This still runs
two subsystems and the same split energy, without a `.engrad` file.
Next add `ENGRAD` to that input. The calculation now reports
`ORCA NUMERICAL GRADIENT` and uses six displacements, translation
invariance and second-order central differences at 0.005 bohr.
The module is MDCI. The initial energy equals the full-system energy,
with no CIM subsystem table. Both numerical options converge the
reference with a printed DIIS error $2.34\times10^{-11}$ and no
`reasonable` qualification.

For each method run four further plain SP inputs at **the same step**,
with and without CIM. None crosses the distance cutoff. The built-in
gradient agrees with the off control to $3.40\times10^{-11}$ Eh/bohr.
Thus the split discrepancy also occurs on this numerical route
independently of the AutoCI analytic response.

| Method | `ENGRAD NumGrad` with 2.49 | Manual SP, off | Manual SP, 2.49 | Split minus built-in |
|---|---:|---:|---:|---:|
| CCSD | −.000443045634 | −.000443045600 | −.000388192400 | +5.4853e−5 |
| CCSD(T) | −.000441805693 | −.000441805700 | −.000388192400 | +5.3613e−5 |

Use a scratch path without spaces or shell metacharacters. The numerical
driver passed an absolute directory containing `CCSD(T)` to the shell
in one preliminary run. The shell reported an unexpected opening
parenthesis, no displaced energies were produced, and that run was
discarded. The benchmark uses `CCSD_T` for that directory component.
