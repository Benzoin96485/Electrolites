# Perturbative DFT/MRCI(2) on a selected R2016 Hamiltonian

[Roadmap G13](Electrolites_Next_Development_Plan.md) also has a
[variational DFT/MRCI solver and an ORCA file interface](M5_DFT_MRCI.md).
ORCA 7 exports orbitals and integrals. The independent numerical reference
for this perturbative extension is GRaCI.
See [p-DFT/MRCI](M5_DFT_MRCI_PRUNED.md) for first-order importance
selection and a variational calculation on retained configurations.

## Usage

Install the `selected-ci` extra. For `backend="gpu"` also install CuPy.
All energies are in hartree. `spin` is the total spin $S$.

```python
from pyscf import dft, gto
from electrolites import dftmrci2

mol = gto.M(atom="O 0 0 0; H 0 -.757 .587; H 0 .757 .587", basis="def2-svp")
mf = dft.RKS(mol, xc="bhandhlyp").run(conv_tol=1e-11)
out = dftmrci2.kernel(
    mf, 4, 4, auxbasis="def2-svp-ri", nroots=4, nbuffer=10, max_det=100000,
    refinement=dftmrci2.Refinement(max_cycles=3),
)
print(out.e_tot, out.reference_weight, out.oscillator_strength())
print(out.q_norm, out.stop_reason, out.intruders, out.thresholds)
print(out.rdm1(0, 1))
```

A `dftmrci_io.Interface` can replace the RKS calculation and `auxbasis`.
Use the **same** interface instance to compute signed overlaps across two
runs. The configurations can differ. The states must use the same orbitals
and total spin. An integer `max_det` limits the determinant sector. The
link builder supports up to 128 changing orbitals.

## Effective Hamiltonian and states

The implementation follows [Neville and Schuurman, JCP 2022,
Eqs. (18)–(29)](https://arxiv.org/pdf/2208.02365)
([journal article](https://doi.org/10.1063/5.0118285)).
The underlying Hamiltonian here defaults to **R2016**. The paper's original
Grimme parametrization and numerical data are separate from this comparison.

1. Diagonalize the reference block. Include at most `nbuffer` extra
   eigenvectors. The selection threshold uses the highest **requested**
   root. The extra vectors can mix through the effective Hamiltonian.
2. Build the external diagonal $D_a$ and the sparse rectangular
   external-to-reference block. For $B_{ai}=\langle a|H|\Psi_i^0\rangle$
   and $\Delta_{ai}=E_i^0-D_a$ set $T_{ai}=B_{ai}g(\Delta_{ai})$. The
   default `isa` uses $g(x)=x/(x^2+b)$ with $b=0.005$ in squared hartree.
   `sigmap` uses $g(x)=(1-\exp[-(x/\sigma)^2])/x$ with $\sigma=0.025$
   hartree. Both evaluate to zero at $x=0$. `regfac` overrides $b$ or
   $\sigma$ according to the selected regularizer.
3. Diagonalize $\mathrm{diag}(E^0)+(B^\top T+T^\top B)/2$ and retain
   the requested roots. Apply the resulting mixing to both the model and
   external amplitudes. Normalize each column **before** symmetric
   Löwdin orthonormalization. Omitting that normalization changed the
   largest transition dipole component by $4.42\times10^{-4}$ a.u. on
   the short-window triplet formaldehyde case without buffer roots.
4. Form spin-summed one-body densities from the resulting states, including
   external-to-external single substitutions. `out.space.matrix` is `None`
   whenever an external sector exists. Its square Hamiltonian is never
   formed. The stored pair list for the one-body density is still needed.
   CuPy accelerates integral Gram products, reference diagonalization
   and the contracted perturbative terms. Selection, Slater–Condon links,
   final small diagonalization and densities use the host.

`out.residuals` measures the effective eigenproblem. The approximation
to the full selected CI can still be poor. `raw_reference_weight` reports
$1/(1+\|T X_i\|^2)$, while `reference_weight` is measured on the final
orthonormal states. Inspect the latter together with `history`, `q_norm`
and `intruders`. With `refinement=None` the calculation performs one pass.
With `Refinement()` the default threshold per root is
$\max(0.015,0.055/\cosh^2(3.3\|T X_i\|))$. A strongly coupled
configuration suppressed by the denominator regularization also enters
the next reference. Selection keeps enough CSFs for the model dimension.
The root assignment in each history entry maximizes total squared overlap.
Stationary sets, repeated sets and the iteration limit are reported separately
from the target weight stopping condition.

### Spin coupling after an update

A change of spin tree within a complete spin block preserves variational
eigenvalues. An Epstein–Nesbet partition retains only its diagonal. That
diagonal depends on the spin tree when more than one CSF shares an
occupation. Couple orbitals present in any reference first, then external
orbitals, keeping canonical MO order inside each group. Determinant bits,
fermion signs, one-body operators and overlap keys stay in the original basis.

For the triplet hexatriene second pass, 121 reference occupations became
61 (105 CSFs). The new internal set included MOs 27–32 and 49 but excluded
26. A diagnostic build of GRaCI recorded the external diagonal and
$B$ before regularization. Holding the selected configurations fixed,
coupling in canonical MO order gave a maximum error of $2.06\times10^{-3}$
Eh in the sorted 10,835 diagonal entries and $1.23\times10^{-6}$ Eh
among the first six roots. Coupling the internal sites first reduced the
diagonal error to $7.93\times10^{-13}$ Eh and the error in $|B|$ to
$3.85\times10^{-13}$ Eh in that run. The reference energies already
agreed within $1.5\times10^{-13}$ Eh. The regression also explicitly
permutes the orbitals and integrals of an H₄ reference and compares all
16 densities for each of two spins, including transition signs up to root phase.

## Reproduction and bounds

The [archive](../benchmarks/data/dftmrci2_graci.json) contains 35 calculations
and 174 requested roots. Its pinned [GRaCI revision](https://github.com/schuurman-group/graci/tree/255e2c06196709bf2f69bd7557465f32bbea2b4d)
uses `epshij=1e-12_dp`. The eleven polyene controls additionally use
`tol=1e-10_dp` in `ci/diag_ref/ref_diag.f90`. See the
[variational controls](M5_DFT_MRCI.md) for those source locations. Retain
the generated `truncate=False`, rank bound, MO cut, buffer size and iteration
count. The replay calculates its own BHLYP orbitals, RI-C factors and spectra.

```bash
python -m pytest -q tests/test_dftmrci2.py tests/test_dftmrci_gpu.py
python -m benchmarks.dftmrci2_graci
python -m benchmarks.dftmrci2_graci --gpu --case c6_6_1_2
# Regenerate external inputs and run graci calc.inp > calc.out in each directory
python -m benchmarks.dftmrci2_graci --inputs /path/to/controls
# After all controls have finished, extract their HDF5 and text outputs
python -m benchmarks.dftmrci2_graci --extract /path/to/controls
```

The CPU replay matched all reference configuration counts, selected CSF
dimensions and damped-CSF counts. Absolute maxima against the independent
archive were $8.25\times10^{-13}$ Eh for reference energies,
$8.53\times10^{-13}$ Eh for final energies, $2.34\times10^{-12}$ for
oscillator strengths and $1.38\times10^{-11}$ a.u. for transition
dipole magnitudes. GRaCI prints the reference weights to six decimals.
All differences were within half a printed unit plus rounding tolerance.
The dodecahexaene calculation used 364,466 determinants and 118,286 CSFs.
On one Perlmutter CPU node with three BLAS threads that solve took 49.5 s
after orbital preparation. The entire process peaked at 2.46 GiB RSS.
Timings and last digits depend on hardware, threads and library versions.
