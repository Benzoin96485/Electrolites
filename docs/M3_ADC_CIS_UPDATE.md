# CIS-guided simultaneous Davidson for neutral ADC(2)

Use `solver="davidson"` in [`adc_ee.solve`](M3_ADC_EE.md) to choose
a CIS starting space and diagonal updates explicitly. This solver always
uses the physical EE coordinates, even for molecules small enough for
direct diagonalization. The two-step example below computes the three
lowest singlets and inspects how they converged.

```python
from pyscf import gto, scf
from electrolites import adc_ee

mol = gto.M(atom="O 0 0 0; H 0 .75 .49; H 0 -.8 .52",
            basis="cc-pvdz", verbose=0)
mf = scf.RHF(mol).run(conv_tol=1.e-13)
controls = adc_ee.Davidson(ninit_s=3, ndav=4, check_each_root=False,
                           max_memory=6.)
a = adc_ee.solve(mf, 3, auxbasis="cc-pvdz-ri", solver=controls)
info = a.davidson_history[-1]
print(a.E, a.P)
print(info["requested"], info["roots"], info["cis_guess"], info["max_space"])
print(info["steps"], info["restarts"], info["max_residual"])
print(a.rank_check["observed"])
```

The energies are 0.30708717, 0.38316903 and 0.38496354 Eh.
Three requested states plus two guard roots give five working roots.
The initial CIS problem has nine singles. At most 20 basis vectors are
retained at once. We observed 36 iterations, 15 restarts and a maximum
residual below $10^{-9}$ Eh on CPU.

The interface also supports spatial triplets, spin-conserving UHF,
the neutral core selections available in `adc_ee.solve`, conventional
integrals and an independent correlation fit on CPU and CUDA. The
CIS diagonal uses the **correlation** integral choice. Charged
[IP and EA windows](M3_ADC_CHARGED.md) do not have this neutral CIS
model. Use [CIS target matching](M3_ADC_CIS_HOMING.md) for states
selected by overlap with particular excitations. An initial guess
alone leaves the low-energy ordering criterion unchanged.

## Controls and diagnostics

| Argument | Default | Effect |
|---|---:|---|
| `ninit_s` | 0 | Singles per requested root for the starting submatrix. Zero selects a preset. |
| `ndav` | 40 | Maximum search vectors per **working** root, including guards. Minimum 2. |
| `use_cis_update` | `True` | Use the CIS diagonal in the singles correction. `False` uses the Fock gaps. |
| `check_each_root` | `True` | Correct only unconverged roots. `False` submits the whole residual block until the maximum passes. |
| `max_cycle` | 300 | Iterations per window, including all restarts. |
| `max_memory` | `None` | Optional cap in decimal MB on the solver workspace estimate. |

Each attempt appends one `davidson_history` record. `history` contains
triples of basis size, maximum residual and Frobenius norm. `cis_guess`
is the CIS submatrix dimension. `cis_seeds` counts its eigenvectors
among the initial hints. `matvecs` includes the final independent
residual checks. `deflated` counts numerically dependent search directions.
`peak_space` records the largest basis used. `max_space` is the cap
after checking memory. `storage_mb` covers the two allocated arrays for
the basis and its images. `workspace_mb` also estimates QR, projection,
restart, CIS and temporary work arrays. The estimate excludes the
underlying ADC model, the sigma operation, backend library allocations
and the independent rank audit.

For a physical dimension $N$ and $k$ working roots, the basis cap is
at most $\min(N,k\,\mathtt{ndav})$. Allocate space for at least
$\min(N,2k)$ vectors. We apply [the shared workspace check](M3_ADC_LANCZOS.md)
before the CIS build. The cap can shrink automatically. If the minimum
and the requested CIS subproblem cannot fit, the solver raises
`MemoryError`. Reducing `ninit_s` to a small positive value can help.
Neither the sparse search nor this budget controls the separate dense
target problem in `adc_cis_homing.select`.

## Equations and design choices

Let $s$ count the retained singles, $r$ be the requested window size
on this attempt, and $p$ be `ninit_s` if positive, else
$\max(20,\mathtt{ndav})$. Take the $m=\min(s,rp)$ rows with the lowest
[CIS diagonal](M3_ADC_CIS_HOMING.md#target-model-and-selection-rule).
Build the $m\times m$ principal block and diagonalize it. We use that
block as a starting model, retaining diagonal estimates for the other
singles and doubles. Select its $k$ lowest candidates. Each receives an
independent small real probe with expected squared norm $0.005^2$
before orthonormalization. A local generator preserves the caller's
random state. This permits components even in sectors disconnected
from the lowest CIS labels. A low satellite may enter the starting
space directly.

The symmetric block iteration uses the usual projected eigensystem,
residual and restart steps described by
[Zuev et al., p. 275, steps 1–9](https://iopenshell.usc.edu/pubs/pdf/jcc-36-273.pdf#page=3)
([DOI](https://doi.org/10.1002/jcc.23800)). For a Ritz pair $(w,x)$
write $b=Mx-wx$. Each correction is proportional to

$$
t_j=b_j/(w-D_j),\qquad
D_{ia}=
\begin{cases}
A^{\rm CIS}_{ia,ia}&\text{CIS},\\
\epsilon_a-\epsilon_i&\text{Fock}.
\end{cases}
$$

The doubles entries retain the diagonal orbital-energy sums. Replace
denominators of magnitude at most $10^{-8}$ Eh by $10^{-8}$ Eh.
Project the corrections twice out of the search basis and drop
numerically dependent directions by an SVD of the small triangular
factor. On complete rank loss, draw new directions in the complement.
At a restart keep up to $2k$ low Ritz vectors and their matching images
with space reserved for the next corrections. Each iteration tests
**all** working roots again, including those previously converged.
The stopping test in both modes requires the maximum residual below
`tol_residual`. The solver then applies the original operator once more
to each candidate and checks the physical Gram matrix. The settings
above describe this implementation. No internal ORCA vectors or
restart decisions are assumed.

A residual alone cannot prove that a low state was found.
[The independent Schur count](M3_ADC_EE.md#why-ask-for-additional-roots)
still controls acceptance. In the open-shell H₂O⁺/cc-pVDZ test, the
four-root PySCF control had a residual below $6\times10^{-11}$ Eh
but its fourth state at 0.562801854 Eh had ranks [4,5]. A five-root
control recovered the omitted fourth level at 0.548774721 Eh.
With `ninit_s=1, ndav=5` the four-root calculation here obtained the
latter level with ranks [3,4]. A second test injects an interior
omission in a converged calculation and checks both the necessary retry
and the rejection when the window cap forbids it.

## ORCA 7.0.0 observations

[ORCA 7, Sec. 5.5.4.2](https://www.faccts.de/docs/orca/7.0/manual/contents/spectroscopyproperties/excitedstates.html#excited-states-with-adc2)
lists the ADC2 controls and limits the native method to closed shells.
The [44 native inputs and parser](../benchmarks/adc_cis_update_orca.py)
use three roots, conventional RHF, cc-pVDZ/C and no frozen core.
The [portable archive](../benchmarks/data/adc_cis_update_orca7.json)
retains each printed residual, the effective solver controls and
both termination and property diagnostics.

- The manual lists `NDav 20`. The executable printed 40 when omitted.
  For `NInitS 0` the observed initial size agreed with $m$ above
  at `NDav` 3, 5, 10, 19, 20, 21, 30, 40, 64 and 70 in CH₂O.
  For example, values 19, 20 and 21 gave 60, 60 and 63, and 70
  reached the 192-single cap. Explicit `NInitS 6 NDav 3` gave 18.
- `UseCISUpdate true` printed CIS and `false` printed Fock.
  In nine matched pairs the two first residuals at iteration zero
  agreed, and the residuals at iteration one differed. In the default
  water pair they went from 0.317837 to 0.013529 and 0.018790,
  respectively. The following table counts printed iterations from zero.

| System | CIS | Fock | CIS, `NDav 3` | Fock, `NDav 3` | CIS, `NInitS 3` | Fock, `NInitS 3` |
|---|---:|---:|---:|---:|---:|---:|
| H₂O | 14 | 15 | 16 | 18 | 13 | 14 |
| CH₂O | 21 | 23 | 32 | 38 | 18 | 19 |
| LiH | 8 | 9 | 10 | 13 | 8 | 9 |

`CheckEachRoot false` printed a maximum-residual check. Both LiH
updates completed. In water the CIS run terminated with diagonalization
error −5. The Fock run reported convergence and normal termination,
yet all three absolute excitation energies were below $10^{-6}$ eV
and no single amplitudes were printed. The control began at 8.35628 eV.
The archive isolates this output as `collapsed`. In CH₂O both runs
stopped during SVD compression following complex-root warnings. Each
of these four outcomes recurred in three further runs. These outcomes
are specific to the tested inputs and executable.

The two deliberate three-iteration controls also stopped without
convergence. **All five abnormal runs returned process code zero.**
Thirty-eight distinct inputs survived all checks. A normal exit,
a small printed residual and a property file alone did not establish
a usable spectrum.

## Independent reproductions

```bash
python -m benchmarks.adc_cis_update_orca --audit
python -m benchmarks.adc_cis_update_orca --run NEW_DIR --orca /path/to/orca
python -m benchmarks.adc_cis_update --tiny
python -m benchmarks.adc_cis_update --adcc
python -m benchmarks.adc_cis_update --cation
```

Add `--gpu` to the last three commands for CUDA. The tiny controls
compare against independent AO TDA and explicit spin determinants
including nonprefix CVS, unequal occupied and virtual spin spaces
and separate SCF and correlation fits. The larger calculations use
an independent adcc calculation with the same fitted AO integrals.
LiH strengths are summed over its Π pair. Four combinations per
molecule cover both updates and both convergence modes. The smaller
runs use `ninit_s=3, ndav=4` with whole-block corrections.

On CPU the 12 comparisons differed from adcc by at most
$3.14\times10^{-15}$ Eh and $1.62\times10^{-11}$ in grouped length
oscillator strengths. The CIS matrix agreed with the AO response
within $8.89\times10^{-14}$ Eh. On A100 the corresponding maxima
were $2.07\times10^{-13}$ Eh, $1.84\times10^{-11}$ and
$1.24\times10^{-12}$ Eh.

The small-space CH₂O CIS run on CPU retained
at most 20 rows, used 5.9904 MB of basis and image arrays and restarted
20 times. The default run allocated 59.904 MB for 200 rows, used
95 of them and never restarted.

The maximum differences from the accepted native preset spectra were
$9.52\times10^{-6}$ Eh and 0.01179 in grouped left-right strengths.
These compare the native EOM-like moments and the Hermitian ISR
calculation. See [the independent RI analysis](M1_ADC_RI_CONTROL.md)
for the distinction between the native and Hermitian operators.
