# Fixed-orbital regularization on a high-spin ROHF determinant

`oomp2.MP2` accepts a real highest-weight ROHF reference on the CPU or
GPU. Regularization and spin scaling affect the doubles only. The spatial
orbitals remain stationary for **ROHF**. For [orbital optimization](M3_OOMP2_ROHF.md),
`OOMP2` optimizes the doubles-only energy in a common spatial basis.

```python
from pyscf import gto, scf
from electrolites.oomp2 import MP2

m = gto.M(atom='N 0 0 0; H 0 .802 .614; H .1 -.803 .617',
          spin=1, basis='def2-svp', verbose=0)
ref = scf.ROHF(m).run(conv_tol=1.e-12, conv_tol_grad=1.e-9)
mp = MP2(ref, 'def2-svp-ri', frozen=1, kappa=1.1).run()
print(mp.e_tot, mp.e_singles, mp.e_os, mp.e_ss)
da, db = mp.make_rdm1()
print(mp.dipole(unit='AU'), mp.gradient(), mp.response_diagnostics)
```

The relaxed AO densities and semicanonical orbitals are spin resolved.
Replacing `kappa` by `sigma`, `sigma2` or no regularizer works with
the same calls. Exact and fitted SCF J/K are supported separately from
the RI fit of the correlation energy. See the
[fixed-orbital derivation](M3_REGMP2_RESPONSE.md) for the regularizers,
limits and treatment of degenerate energy differences.

## Semicanonical singles

The equations here use the default `rohf_singles=True` of fixed-orbital
ROHF MP2. Set `rohf_singles=False` to omit the energy and density terms
from singles while retaining the common spatial response. This is the
[dedicated RIJK-MP2 convention](M3_OOMP2_ROHF.md#backend-and-singles-controls)
in the archived high-spin calculations.

Arrange common orbitals into doubly occupied $d$, singly occupied $s$
and empty $v$. For each spin, diagonalize the Fock matrix independently
within the full occupied and full virtual spaces. The $s$ orbitals
belong to the occupied space of $\alpha$ and to the virtual space of
$\beta$. Take the lowest `frozen` occupied levels **after** this step
for each spin. This reproduces the bare [RMP2](M2_ROMP2_GRAD.md)
definition, including its frozen-core response.

For active occupied $i$ and virtual $a$, define
$t_{ia}=-F_{ia}/(\epsilon_a-\epsilon_i)$ separately for each spin.
The correlation energy is $E_\mathrm{os}+E_\mathrm{ss}+
\sum_{\sigma ia} F^\sigma_{ia} t^\sigma_{ia}$. The last two spin
contributions are reported in `e_singles`. Setting both scale
factors to zero isolates them. The contribution to the Fock derivative
in active occupied, virtual order is

$$P^{(1)}=\begin{pmatrix}-tt^\mathsf{T}&t\\t^\mathsf{T}&t^\mathsf{T}t\end{pmatrix}.$$

The off-diagonal derivative must be included before contracting the
J/K response. This definition requires positive singles gaps even
when doubles are damped. A separated frozen block is necessary for
properties.

## Response of the common orbitals

Let $U_\sigma$ rotate from the spatial basis to each semicanonical
frame. Solve two independent frozen-active constraints first. Project
the antisymmetric derivative back into the common frame by summing
$U_\sigma(Y_\sigma-Y_\sigma^\mathsf{T})U_\sigma^\mathsf{T}$.
The independent ROHF constraints are $(F_\alpha+F_\beta)_{vd}$,
$(F_\alpha)_{vs}$ and $(F_\beta)_{sd}$, which also define the
stationarity check. The separate Fock $vo$ blocks can be large.

The common multiplier has blocks $vd,vs,sd$. Embed it with its transpose
in each allowed spin $vo,ov$ block and rotate it with $U_\sigma$. For
the resulting spin multipliers $Z_\sigma$, the increment of $Y_\sigma$
is

$$2 F_\sigma Z_\sigma+2 C_\sigma^\mathsf{T}
 G_\sigma[\{C_\tau Z_\tau C_\tau^\mathsf{T}\}] C_\sigma D_\sigma,$$

where $D_\sigma$ projects onto occupied levels. Keep the full first
product through the common projection. Its same-occupation blocks
couple $vs$ to $sd$. A separate occupied-virtual projection per spin
would lose that coupling. The projected linear solve checks both its
physical residual and the final common skew derivative. Only the final
integral derivative uses an unrestricted two-density interface.

## Checks against ORCA 7.0.0

[All 70 inputs](../benchmarks/regmp2_rohf.py) use def2-SVP and
def2-SVP/C with exact SCF J/K. The [compact results](../benchmarks/data/regmp2_rohf.json)
retain raw energies in Hartree and failed runs. For the 53 completed
ROHF calculations on NH₂, O₂ and H₃, the largest absolute discrepancies
in SCF, either singles term and opposite-spin doubles are respectively
$1.27\times10^{-9}$, $6.1\times10^{-10}$ and $1.42\times10^{-9}$ Eh.
Bare, σ and σ² total energies agree to $1.5\times10^{-9}$ Eh.
The same singles energies are printed for bare and κ = 0.0001.

### Rigid rotations at zero field

At 1.197 Å for triplet O₂ with two frozen core orbitals, change only
the axis from $(0,0,1)$ to each of $(1,1,1)$, $(2,-3,7)$ and $(4,5,-1)$
after normalization. The ranges below are maximum minus minimum in µEh.

| κ | ORCA total | ORCA αα | ORCA ββ | Electrolites total |
|---:|---:|---:|---:|---:|
| 0.81 | 262.295123 | 60.047 | 273.231 | < 0.000001 |
| 1.10 | 228.415001 | 24.605 | 232.325 | < 0.000001 |
| 100 | 0.000097 | 0 | 0 | < 0.000001 |

The αα and ββ ranges need not add because their extrema occur at
different orientations. The reference, singles sum and opposite-spin
doubles each change by at most 0.002 µEh. These same-program comparisons
are evidence of a rotational inconsistency in the tested ROHF κ path.
They also explain why agreement with its single orientation cannot
validate a regularizer.

For κ = 1.1 on the $z$ axis the native total is 644.501 µEh lower.
The exported zero-field spatial orbitals leave the degenerate
semicanonical spin directions unspecified. We do not assign this
number to a unique microscopic cause. Applying a transverse field along
$x$ of 0.002, 0.005, 0.010 or 0.020 a.u. gives discrepancies of
−713.825, −713.563, −712.591 and −708.949 µEh. The independent
[same-spin exchange diagnostic](M3_REGMP2_RESPONSE.md#same-spin-κ-exchange)
leaves at most $1.5\times10^{-10}$ Eh on those fields and
$6.3\times10^{-10}$ Eh for NH₂ and H₃. Some spin-level splittings
remain very small. Treat this as a numerical diagnostic only.

### Singlet water control

Twelve attempts with ROHF and no singly occupied orbitals stopped in
`GUESS`. The same stop occurs after removing `RI-MP2`. The output gives
zero open shells and `TMatrix::CopyBlock` on columns 5 through 4. The
process exit status alone can report success for this failure.
Four RHF controls (bare or κ = 1.1, with or without the core) all
finish and agree with the closed limit to $1.5\times10^{-10}$ Eh.
The failed inputs supply no correlation energy.

## Independent checks

[Tests](../tests/test_regmp2_rohf.py) reoptimize the reference at
four displacements of both geometry and a random symmetric one-electron
operator. They also rotate occupied columns across the frozen boundary,
interleave occupations, check electron counts, the closed-shell limit,
triplet H₂ with no β electrons, and compare CPU and A100 with bare
`DFROMP2` as an extra control. For triplet O₂ the absolute error of
the extrapolated operator derivative drops from $2.58\times10^{-5}$
at steps 0.001 and 0.0005 to $5.66\times10^{-9}$ at 0.000125 and
0.0000625. The tighter step is used in the test.

```sh
python -m pytest -q tests/test_regmp2_rohf.py
python -m benchmarks.regmp2_rohf
```

To regenerate the archive, pass `--write DIR`, run
`orca case.inp >case.out 2>&1` in each directory and collect with
`--read DIR --save results.json`. The collector checks input identity,
the native program version and termination messages.
