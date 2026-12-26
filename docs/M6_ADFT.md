# Analytic X-alpha DFT and RI-RPA@ADFT (A07)

`electrolites.adft` implements spin-restricted and spin-unrestricted Hartree–Fock–Slater (HFS) or X-alpha SCF using Gaussian fitting throughout the electron interaction. PySCF supplies molecular integrals, the SCF driver and iterative excitation solvers. No numerical exchange grid, ORCA installation or fitted correction to a reference result is needed.

```python
from pyscf import gto
from electrolites import adft, multipole

mol = gto.M(atom='O 0 0 0; H .1 0 .96; H .73 .57 -.33', basis='def2-svp')
mf = adft.ADFT(mol).run(conv_tol=1e-12, conv_tol_grad=2e-9)
assert mf.converged
gradient = mf.nuc_grad_method().kernel()
alpha = multipole.polarizability(mf)['dipole_dipole']
beta = multipole.hyperpolarizability(mf)
td = mf.TDDFT().run(nstates=5, conv_tol=1e-9, max_cycle=120)
assert all(td.converged)
energies, strengths = td.e, td.oscillator_strength()
hess = mf.Hessian(analytic=True)
force_constants = hess.kernel()
dipole_derivatives = hess.dipole_derivatives
raman = mf.raman(hessian=force_constants, laser_nm=532.)
mp = mf.RPA(auxbasis='def2-svp-ri', exx='exact', nw=70, x0=2.5).run()
energy, relaxed_dm, gradient_rpa = mp.e_tot, mp.make_rdm1(), mp.gradient()
```

Energies are in hartree, gradients in hartree/bohr and Hessians in hartree/bohr². Use a molecular system with real spherical Gaussian AOs and symmetry disabled. The default spin treatment is restricted for `mol.spin == 0`. Set `unrestricted=True` for two independent spin densities in a singlet. A one-electron system still has HFS self-interaction. An empty spin contributes zero and admits no density-changing linear response at zero density.

| Control | Meaning |
|---|---|
| `alpha=2/3` or `'xalpha'` | Slater exchange. Also accepts a positive scalar or element mapping, e.g. `{1: .75, 'O': .68}`. Unspecified elements use 2/3. |
| `alpha='HF'` or `'CC'` | Element parameters fitted to atomic HF (H–Kr) or coupled-cluster energies (H–Zn). Both choices still use the X-alpha energy and potential. |
| `auxbasis='def2-universal-jfit'`, `lmax_j=3` | Contracted RI-J basis and angular cutoff. |
| `x_basis=None`, `lmax_x=2` | Reuse the source J basis before its cutoff. Alternatively supply a PySCF basis, or `adft.x_basis_from_output(Path('calc.out').read_text())` for the `NewAuxXGTO` blocks of a single ORCA `PrintBasis` run with XFit/1, 2, 3 or 4. The library does not bundle ORCA's XFit catalogue. |
| `fit_tol=1e-11`, `fit_max_cycle=30` | Maximum absolute fitted-equation residual and Newton step limit, independent of SCF convergence. Inspect `mf.exchange_fit()` for coefficients, residuals and iteration counts by spin. |
| `fit_backend='gpu'` | Store and contract the cubic exchange tensor on a CUDA device via CuPy. The orbital solver, other integrals, small linear systems, gradients and RPA stay on the host. The default is `'cpu'`. |

The three-index tensors are in core. Cost and memory grow rapidly with the exchange auxiliary basis, including a dense `nA × nA × nB` array. The host allocation estimate uses `mf.max_memory` in MB. A singular metric or a nonpositive stationary fit Hessian raises an error. Call `mf.reset(mol)` and reconverge after changing a basis, parameter or geometry.

## Stationary functional

The ORCA 7.0.0 manual §3.8, equations 3.25–3.37 (printed pages 335–338), defines the model. See also [Werpetinski and Cook](https://doi.org/10.1103/PhysRevA.52.R3397), [Zope and Dunlap's robust variational fit, equations 23–25](https://arxiv.org/pdf/cond-mat/0511635), and [the atomic X-alpha study](https://doi.org/10.1021/ct050166w). The HF/CC constants in `_adft.py` are the element parameters observed in the SCF settings printed by ORCA 7.0.0. To inspect them, run `! ADFT(HF) def2-SVP def2/J NoIter` or its CC counterpart with groups of four elements in atomic-number order, separated by 3 Å on the z axis, charge zero and multiplicity one. Read `XAlpha(element)` in the settings. The CC range follows the manual even where other values are printed.

For each spin let `P` be the spin density, `C = −(6/π)^(1/3)` and `Fμ = (3 α_atom(μ)/2)^(3/8)`. In the restricted calculation `P = D/2` and the spin contribution is counted twice. Use uncontracted A and B expansions for the cube root of the density and its square, scaling **only s exponents** by 1/3 and 2/3, respectively. Define

```text
O_μνK = Fμ Fν ∫ χμ χν A_K       q_K = Σμν P_μν O_μνK
T_KLM = ∫ A_K A_L B_M           S_MN = ∫ B_M B_N = (L Lᵀ)_MN
E_X = C [aᵀq − ½ T(a,a,b) + ¼ bᵀSb].
```

Eliminate `b = S⁻¹ T(a,a,:)` exactly. Whiten the last index of T by `L⁻ᵀ` to obtain W. Write `H = W(a,:,:), u = Hᵀa`, so that `b = L⁻ᵀu`. Minimize `Φ = ¼ uᵀu − aᵀq`, whose gradient is `Hu − q` and Hessian is `M = W(:,:,u) + 2 HHᵀ`. The solver scales the initial ray analytically, uses modified curvature when needed away from a minimum and minimizes the exact directional quartic on each Newton step. At stationarity `E_X = ¾ C aᵀq` and `V_X = C O a`. A second set of factors `Fμ Fν` enters the potential through the derivative of q.

The total Coulomb term uses `D = Σσ Pσ`, `r_P = Σμν D_μν (μν|P)`, `J_PQ = (P|Q)` and `c = J⁻¹r`. Its energy is `½ rᵀ c` and its skeleton gradient is `r′ᵀ c − ½ cᵀJ′c`. Exchange gradients differentiate O, T and S in the full stationary functional. All basis centers move. The third center of a three-Gaussian overlap follows from translational invariance. One-electron derivatives, the energy-weighted overlap correction and nuclear repulsion complete the gradient.

## Response, excitations, force constants and RI-RPA

`mf.gen_response()` solves `δa = M⁻¹δq` and returns the induced fitted potential including RI-J. In the spin sum, `δb = 2 L⁻ᵀ Hᵀ δa`. The static first hyperpolarizability uses the third density derivative. Eliminating the stationary variables gives `−C Φ‴[δa₁,δa₂,δa₃]`, with `Φ‴` equal to twice the cyclic sum of `W(δa₁,δa₂,:)ᵀ Hᵀδa₃`. The explicit ADFT term in `multipole.hyperpolarizability` supplies that derivative. `multipole.polarizability` also accepts real and imaginary frequencies.

`mf.TDA()` and `mf.TDDFT()` handle spin-conserving excitations, including restricted triplets via `singlet=False`. The iterative solver applies the induced AO potential. Its `get_ab()` separately constructs the occupied–virtual matrices using transformed three-index integrals. In this real local kernel `A = Δ + B`. The B matrix contains the Coulomb kernel between both spin channels and `C O_iaᵀ M⁻¹ O_jb` within a spin. Restricted singlets double the Coulomb contribution, triplets omit it. Check every root's `converged` flag. If the default search stalls, the iterative solver can retry with one extra root and check all residuals. The benchmark requests five and compares the first four. `td.Gradients().kernel(state=1)` returns a relaxed analytical gradient of the first excited total energy for an isolated root. For small systems, `td.dense_kernel(nstates=4)` gives the full-matrix solution and checks the lowest eigenvalue. See [orbital selection and the ORCA excited-state gradient checks](M6_ADFT_EXCITATION.md).

`mf.Hessian(analytic=True)` computes the [analytical Hessian and dipole derivatives](M6_ADFT_HESSIAN.md), including both auxiliary responses and orbital relaxation. The default `mf.Hessian().kernel()` uses second- or fourth-order central differences of fully reconverged gradients, starting each calculation from the original density. It returns a symmetrized `(natm, natm, 3, 3)` array. Inspect `max_asymmetry` and `min_overlap` for the raw transpose mismatch and minimum singular value of occupied overlaps. A severe change of occupied space (minimum below 0.5) raises an error. Near degeneracies require explicit state checks. For example, a degenerate OH doublet can have a singular electric response even when the ground-state energy converges.

`mf.raman_derivative()` returns the [analytical static polarizability derivatives](M6_ADFT_RAMAN.md). `mf.raman()` combines them with the analytical Hessian, or a supplied one, for harmonic Raman activities and depolarization ratios. The direct field response checks orbital stability in the charge channel, differentiated commutators, rigid motions and tensor symmetry.

`mf.RPA()` uses [the regular RI-RPA implementation](M3_RPA.md). Its default exchange reference on ADFT orbitals is conventional four-center HF energy. The correlation fit (`auxbasis` on the RPA object) is independent of the SCF J fit. The relaxed density and dipole use the ADFT kernel in the Z-vector solve. The RPA gradient needs the skeleton derivative of `Tr p V_ADFT[d]` for relaxed difference density p. The implementation varies the full fitted gradient along p, including `δa`, `δb` and the Coulomb metric response. This is distinct from an HF derivative with the ADFT orbitals inserted. The checks cover direct RPA, including frozen core and optional fitted EXX. No ADFT-specific σ-functional calibration is supplied.

## Reproduction and accuracy

```bash
python -m pytest -q tests/test_adft.py tests/test_rpa.py tests/test_multipole.py
python -m benchmarks.adft
python -m benchmarks.adft --fit-backend gpu
```

The 32 primary cases in [the archive](../benchmarks/data/adft_orca7.json) represent 88 ORCA inputs including the displaced calculations, finite fields, TDDFT and NumFreq. All use ORCA 7.0.0, def2-SVP, def2/J and VeryTightSCF. The benchmark converts coordinates using ORCA's 0.5291772083 Å/bohr convention. To regenerate on a compute node, choose a fresh directory, point `ORCA_PATH` at the ORCA executable directory and run

```bash
python -m benchmarks.adft --inputs "$WORK/adft"
for dir in "$WORK"/adft/*; do
    (cd "$dir" && "$ORCA_PATH/orca" calc.inp >calc.out &&
     "$ORCA_PATH/orca_2json" calc.gbw >extract.log) || exit 1
done
python -m benchmarks.adft --extract "$WORK/adft" --output "$WORK/new-adft.json"
```

Extraction checks convergence, normal termination and input consistency. It verifies transformed `orca_2json` molecular orbitals against the AO overlap and retains scalar fixed-orbital diagnostics. No large orbital files are stored in the archive. Replay recomputes the SCF and derivatives. Regeneration is required to repeat the fixed-orbital extraction.

* For 19 unscaled ground-state cases (atoms, closed and open shells, XFit/1–4 on water and a reduced angular cutoff), maximum absolute errors against ORCA were 1.78 × 10⁻¹⁰ Eh for energy and 1.68 × 10⁻⁷ Eh/bohr for the gradient.
* The original comparison of 16 excitation energies for H₂, H₂O, H₂O⁺ and NH₂ used all occupied orbitals against the ORCA default TD window and rounded printed energies. Reading the actual windows and full-precision energies reduces the maximum difference from 2.29 × 10⁻⁵ to 1.88 × 10⁻⁷ Eh. With tighter SCF and TD convergence a separate 120-geometry archive gives 4.37 × 10⁻¹⁰ Eh on 400 roots. See [TD-ADFT validation](M6_ADFT_EXCITATION.md). On H₂ a two-point central gradient difference at 0.005 bohr agreed with ORCA NumFreq to 4.08 × 10⁻⁸ Eh/bohr².
* Independent tests include exact one-Gaussian H and He, both unwhitened fitting equations, density and field perturbations, translational and rotational invariance, the restricted/unrestricted limit, explicit A/B diagonalization and a directional Hessian check from energies.
* Relaxed RPA dipoles and gradients are tested against fully reconverged field and geometry differences. The direct plasmon sum is a separate check of frequency integration. The largest discrepancy with ORCA correlation at its own orbitals was 2.97 × 10⁻⁸ Eh for the plasmon sum (OH) and 2.94 × 10⁻¹¹ Eh for 70-point integration. With independent SCFs the largest correlation difference was 1.91 × 10⁻⁸ Eh.

## Observed ORCA 7.0.0 differences

These experiments test the printed values and the documented definitions. They do not identify which internal routine is responsible. No empirical offsets are applied to Electrolites.

### RI-RPA@ADFT reference energy

For all ten RI-RPA cases, the printed reference energy minus a fresh conventional HF energy at **the same exported orbitals** equals the printed ADFT Coulomb energy within 3.69 × 10⁻¹⁰ Eh. The fresh calculation evaluates the full four-center J and K directly. This is consistent with counting the fitted J energy twice. For water the respective reference energies were −29.420967937 and −75.952164682 Eh, differing by 46.531196744 Eh. The fitted exchange correction is expected to disappear when replacing the reference with exact exchange.

The following derivatives refer to the z coordinate of the first H displaced by ±0.001 bohr. Columns 3 and 4 difference the **ORCA** total energies, the latter after subtracting the printed ADFT Coulomb energy separately at each endpoint. The last column is the analytic derivative of the independent implementation. All entries are in Eh/bohr.

| Case | ORCA gradient | FD of E | FD of E − J | Electrolites |
|---|---:|---:|---:|---:|
| H₂ | 0.30562426 | −0.35047788 | −0.00843718 | −0.00843697 |
| H₂O | 1.54065351 | −2.17194279 | −0.00358764 | −0.00358746 |
| H₂O XFit/3 | 1.54640259 | −2.17020229 | −0.00359174 | −0.00359157 |
| OH | 1.22904764 | −2.05318503 | −0.01198664 | −0.01198633 |
| H₂O⁺ | 1.87318457 | −1.69692178 | −0.04352035 | −0.04352017 |

The printed ORCA gradients also differ from finite differences of ORCA's raw energy. Subtracting J from endpoint energies accounts for the energy discrepancy and recovers our derivatives to 3.2 × 10⁻⁷ Eh/bohr. It does not fix the printed gradients.

### Element-dependent alpha

For water, fitting the exported density with the manual's scaling reproduced each printed exchange energy to 8.35 × 10⁻¹¹ Eh. The occupied–virtual Fock residuals below test stationarity of those same orbitals. Omitting just the final pair of F factors in the potential reproduces the printed orbital solution much more closely. This is consistent with a missing chain-rule factor in that path.

| Parameter | Variational max Fov (Eh) | Without final factors (Eh) | ORCA gradient | ORCA energy FD | Electrolites gradient |
|---|---:|---:|---:|---:|---:|
| HF | 0.03004 | 4.79 × 10⁻⁸ | 0.023084 | 0.017221 | 0.019350 |
| CC | 0.03193 | 4.66 × 10⁻⁸ | 0.027942 | 0.017255 | 0.017602 |
| H .75, O .68 | 0.04882 | 7.18 × 10⁻⁸ | 0.001668 | 0.006386 | 0.013434 |

The last three columns use the same coordinate and units as above. Electrolites uses both sets of factors. Its converged water energies are lower by 0.003684, 0.003254 and 0.006889 Eh respectively. Its gradients agree with reconverged energy differences at ±0.0001 bohr within 4 × 10⁻⁹ Eh/bohr.

### Third-order field response

The last two columns agree within 8 × 10⁻⁵ atomic units. The middle column uses the negative third derivative of ORCA's **total energies** in nine independent z fields from −0.008 to +0.008 a.u., spaced by 0.002. The same data give the static polarizability zz within 2.2 × 10⁻⁷ a.u. of the fitted response.

| βzzz (a.u.) | ORCA Hyperpol | ORCA energy FD | Electrolites |
|---|---:|---:|---:|
| H₂O | −30.489815 | −30.279726 | −30.279805 |
| H₂O⁺ | −11.319148 | −11.261082 | −11.261130 |
| NH₂ | −46.256820 | −45.866290 | −45.866301 |

The direct ORCA values differ from derivatives of the same program's energies by 0.058–0.391 a.u. A separate test differentiates Electrolites polarizabilities in a mixed Cartesian field to verify the third-order contraction.

The [Raman and finite-field controls](M6_ADFT_RAMAN.md#finite-fields-and-a-separate-static-hyperpolarizability-discrepancy) also differentiate ORCA's polarizabilities with `Z_Tol 1e-10`. They agree with all 162 entries of the analytical static tensor across six systems within 1.51 × 10⁻⁵ a.u. Direct `Hyperpol true` with the same tight CP-SCF criterion retains the diagonal discrepancy and shows permutation defects of 0.006171 and 0.004969 a.u. in H₂O⁺ and NH₂.
