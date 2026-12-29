# Open-shell EOM-EE-CCSD transition densities and absorption

[Roadmap G09](Electrolites_Next_Development_Plan.md) now covers
spin-conserving excitation from a real UHF or semicanonical high-spin
ROHF reference. The same GPU solver provides valence and [CVS](M3_CVS.md)
left vectors. The properties are unrelaxed ground-to-excited-state
electric dipoles and oscillator strengths in the length gauge.

## Use

```python
from pyscf import gto, scf
from electrolites import cvs
from electrolites.dfuccsd import DFUCCSD

mol = gto.M(atom="N 0 0 0; H .03 .8 .62; H 0 -.82 .59",
            basis="sto-3g", spin=1)
mf = scf.UHF(mol).run(conv_tol=1e-13)
mc = DFUCCSD(mf.to_gpu())
mc.conv_tol, mc.conv_tol_normt, mc.max_cycle = 1e-12, 1e-10, 160
mc.kernel()

valence = mc.eomee_properties(nroots=3, with_density=True)
print(valence["e"], valence["f"])
print(valence["dm_0k"][0][0])  # alpha density for the first excitation

# Both interfaces use the same core projector and full ground state.
roots, core = cvs.absorption(mc, core=0, nroots=3)
print(roots.energies, core["f"])
densities = mc.eomee_properties(3, core=0, with_density=True)

# Independent solves when only eigenvectors are needed.
er, right = mc.eomee_ccsd(3)
el, left = mc.eomee_ccsd(3, left=True, guess=right)
```

The NH₂ example gives valence energies of 2.58573, 9.55170 and
13.37366 eV with the default fit. The first N 1s excitation is at
397.57620 eV. This minimal basis is for testing. The energies returned
by the API are in Hartree.

| Key | Meaning |
|---|---|
| `e`, `f`, `r0` | Excitation energy in Eh, dimensionless oscillator strength and reference coefficient of the right state |
| `right`, `left` | Matched rows in the PySCF spin-conserving packed layout. The overlap `left @ right.T` is the identity to solver precision. |
| `mu_0k`, `mu_k0` | Cartesian matrix elements of the position operator in atomic units, with the ground-state bra and ket respectively |
| `dm_0k`, `dm_k0` | Optional pairs of alpha and beta arrays, shape `(nroots, nactive, nactive)` for each spin. Element `[k,p,q]` is the matrix element of $a_q^\dagger a_p$. |

Pass these ordered densities to an [EE tracker](M3_EOM_TRACKING.md)
to follow the same isolated state through a change of geometry.

The dictionary always has a root axis. The separate `eomee_ccsd` calls
keep PySCF's single-root convention and leave the two normalizations
independent. `eomee_properties` requires convergence of CCSD, both EOM
solves and CCSD Λ. A cached triples Λ is replaced. Select roots by
overlap with full packed `guess` vectors or use `koopmans=True` for
singles guesses. The keyword-only `left` preserves the positional
arguments of `eomee_ccsd`. The combined solver provides right
eigenvectors only. [Spin flip](M3_UEOM_SF_LEFT.md) has separate
left-vector and spin-resolved pair solvers. Transition densities
here require the spin-conserving sector.

A CVS core is a column of the full MO coefficients, indexed from zero.
Keep that column active. The returned transition densities use active
columns only, in the order given by `mc.get_frozen_mask()`. The two
blocks may have different dimensions. To recover each AO density,
use `C @ dm @ C.T` with the corresponding active MO coefficients.

## Left equation and normalization

In the spin-conserving packed basis each same-spin pair occurs once.
With $A$ the CCSD residual Jacobian, the Λ residual has the form
$\eta+A^T\Lambda$. Its homogeneous part gives the left EE action.
The implementation keeps the diagonal Fock terms, removes the energy
derivative and skips division by the orbital denominators. The left
four-virtual term acts directly on the doubles. The Davidson batch
shares the integral slabs across vectors. Both stored and direct
contractions of the three-virtual intermediates are supported.

For repeated applications use `mv, diag = mc.EOMEESpinKeep().gen_matvec(left=True)`
and call `mv` on a list of packed host vectors. The property driver
reuses the diagonal and releases the right intermediates before building
the left ones. CVS applies the same real diagonal projector on both
sides. The projected transpose is therefore $P A^T P$.

The second solve starts from the right vectors. Pairing uses energy
matching with a maximum difference of 1e-7 Eh. Only within groups tied
to 1e-9 Eh does the code allow mixing to invert the overlap matrix.
Singular overlap and failure of biorthogonality raise exceptions.
Phases and individual intensities within an exactly degenerate subspace
can depend on the chosen eigenvectors. Compare the sum over the group.

## Transition densities

Let $G(T,L)$ denote the unsymmetrized CCSD one-body density with
the reference occupation removed. Write $R$ for the excited part of
the right eigenvector and $X$ for its matched left eigenvector. With
the full ground-state Λ, set $r_0=-\Lambda^T R$. Let $Z$ contain
only the singles from contracting $\Lambda_2$ with $R_1$ in both spin
channels. The active transition densities are

$$
D_{0k}=\frac{G(T+R,\Lambda)-G(T-R,\Lambda)}{2}
          +G(T,r_0\Lambda+Z)-G(T,0),
\qquad
D_{k0}=G(T,X)-G(T,0).
$$

The raw density is at most quadratic in $T$. The difference at
$T\pm R$ extracts its exact linear coefficient along $R$. This term
represents the commutator of the transformed one-body operator with
$R$. The other operator ordering contributes $r_0\Lambda+Z$ after
ground-state orthogonality cancels the reference. Each spin trace
vanishes separately. Dipoles use the center of nuclear charge as
origin. The signed strength is
$f_k=(2/3)\omega_k\,\boldsymbol\mu_{0k}\cdot\boldsymbol\mu_{k0}$.
The implementation preserves negative values. For example, the
second ROHF CVS root of the distorted NH₂/STO-3G test has a small
negative strength. The two directions in this non-Hermitian problem
need not be complex conjugates.

## Checks and reproducibility

```sh
python tests/test_ueom_properties.py
python tests/test_ueom_properties_gpu.py
python tests/test_dfueom_solver.py
python tests/test_cvs_gpu.py
python -m benchmarks.ueom_properties
python -m benchmarks.ueom_properties --gpu
python -m benchmarks.ueom_properties --gpu --auxbasis cc-pv5z-ri
```

The CPU determinant test spans all 54 spin-conserving singles and
doubles of a five-electron, ten-spin-orbital example. It evaluates the
matrix elements from creation and annihilation operators and finite
exponentials of the cluster operator. The largest element errors were
4.45e-16 and 2.78e-17 or less in the two directions.

The GPU determinant and transpose tests covered 15 paired roots in
STO-3G. They used three valence and three N 1s roots for each of UHF
and ROHF NH₂, and three valence roots for UHF CH₂ with a frozen 1s
orbital. The largest residual against a dense, independently assembled
PySCF matrix or its transpose was 9.81e-10 Eh. Both transition densities
agreed elementwise to 4.45e-16. The tests also displace the dipole origin,
check both spin traces, replace stale triples Λ, target a root by
overlap and exercise the direct and stored contractions. The weak ROHF
N 1s transition mentioned above gave −1.37723e-5 in both calculations.

The complete GPU test script, including its CPU determinants, took
57.4 s in a fresh process on an A100-SXM4 40 GB with four CPU threads.
Sampling every 0.3 s gave a device peak of at least 1594 MiB and a
host high-water mark of 1270600 KiB. These are test costs, including
initialization and independent controls.

### Valence comparison with ORCA 7.0.0

The [AUTOCI section of the ORCA manual](https://www.faccts.de/docs/orca/7.0/manual/contents/modelchemistries/autoci.html)
describes unrestricted EOM-CCSD and the optical properties switch.
A representative input for the first NH₂ geometry is

```
! UHF cc-pVDZ AUTOCI-EOM-CCSD ExtremeSCF NoFrozenCore NoAutoStart NoSym
%autoci
 STol = 1.0e-09
 NRoots = 5
 EOMCC_RTol = 1.0e-9
 OPS
   DoUV true
 end
end
* xyz 0 2
N 0 0 0
H 1.038390 0 0
H -0.220766 1.014651 0
*
```

The [reference data](../benchmarks/data/ueom_autoci_orca7.json) contain
two NH₂ geometries, triplet CH₂ and NH, OH and H₂O⁺. Use five roots
except for H₂O⁺ (three). Set `MaxIter = 100` for OH and H₂O⁺ and
`EOMCC_Guess ORBEDIFF` for OH. The initial OH left solve failed and
the five-root H₂O⁺ run encountered a near-zero overlap. Only complete
converged spectra from the replacement runs enter the comparison.
To regenerate, place each `calc.inp` and `control.out` in a subdirectory
named after its record and run
`python -m benchmarks.ueom_properties --extract DIRECTORY`.
The parser takes the length-gauge table headed
`SPECTRUM FOR LEFT-RIGHT TRANSITION MOMENTS`. It skips the tables
that square individual transition directions.

Maximum absolute differences over 28 valence roots follow. Compare
intensities summed over each degenerate group (two pairs in NH) and
individual energies sorted within each molecule. All runs use the same
cc-pVDZ orbital basis and conventional UHF.

| Correlation integrals | Energy (eV) | Oscillator strength |
|---|---:|---:|
| CPU PySCF, conventional | 1.43e-6 | 1.07e-9 |
| GPU, default cc-pVDZ-RI | 1.32e-2 | 2.18e-4 |
| GPU, cc-pV5Z-RI | 5.92e-5 | 3.86e-7 |

The CPU control derives the left action by undoing the Jacobi
preconditioner and subtracting the zero-vector offset of PySCF's
Λ update. It uses PySCF density blocks with the same polarization
formula as the GPU. The determinant test checks that formula
independently. For the NH₂ input above, matching the two auxiliary
bases on CPU and GPU reduced their differences to at most 1.35e-9 eV
and 1.05e-9 in strength. The larger discrepancies against the
conventional reference depend strongly on the fit. To request the
larger fit use `DFUCCSD(mf.to_gpu(), auxbasis="cc-pv5z-ri")`.
The default is unchanged.

These AUTOCI checks cover valence UHF only. The CVS and high-spin
ROHF checks use the independent matrix and determinant tests above.
For isolated valence states use [analytic EE gradients](M3_EOM_GRAD.md)
to obtain relaxed densities and nuclear derivatives. Use the separate
[spin-flip module](M3_UEOM_SF_DENSITY.md) for spin-changing densities and
same-sector target-to-target moments. Spin–orbit mixing and transitions
between spin-conserving excited states remain outside this interface.
