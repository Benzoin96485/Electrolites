# ORCA 7 roadmap release with reference checks

This release starts from `719c99d`. It applies the reviewed work from
`codex/roadmap-independent` at `92c7aba` and the required components of
`integration/roadmap-wave1` at `79581c4`. The two development histories
also contain models whose equations or data still need review. This
selection keeps those histories intact. When continuing an older branch,
compare its changed files against `main` before merging. Commit ancestry
alone cannot identify the selected changes.

The [roadmap](Electrolites_Next_Development_Plan.md) tracks the individual
rows. The [ORCA comparison](ORCA7_COMPARISON_ORCA_ONLY.md) lists supported
references and limitations. A checked formula, a numerical match to ORCA
and a reproduction of an experiment are separate claims.

## Method boundaries

| Area | Included and tested | Limits |
|---|---|---|
| Stationary double hybrids | [RKS and UKS energies, gradients and dipoles](M3_OODH.md) and [native PBE-QIDH controls](M3_OODH_ORCA.md) | Common optimized determinant. Exact fractions differ from the ORCA preset. The O₂⁺ wavenumber remains 2.87 cm⁻¹ above the published value. |
| Regularized MP2 | [Relaxed densities, dipoles and analytic gradients](M3_REGMP2_RESPONSE.md) for fixed RHF, UHF and [high-spin ROHF](M3_REGMP2_ROHF.md) with κ, σ and σ² | A tight stationary reference and separated orbital blocks are required. [RHF and UHF orbital optimization](M3_OOMP2_REGULARIZATION.md) and [common-orbital ROHF](M3_OOMP2_ROHF.md) include σ². ROHF uses doubles only in the optimizer. The open-shell κ exchange diagnostic is restricted to validation. |
| Symmetry | [SCF, CI, CASSCF and unique shell quartets](M4_SYMMETRY.md) in D2h subgroups | Standard integrals remain the default. The optional petite list is in-core, with host shell integrals and NumPy or CUDA contractions for conventional J/K. |
| SCF and scalar relativity | [TRAH](M1_TRAH_SCF.md), [SmartSCF finalizers](M1_SMARTSCF.md), [single-CSF ROHF](M1_CSF_ROHF.md), [ZORA model potential](M6_DKH_ZORA.md) and [scaled orbital energies](M6_DKH_ZORA.md#scaled-zora-orbital-energies) | Both solvers are opt-in. SmartSCF uses the same projected DIIS opening for each mixed route. A converged orbital gradient can still correspond to a saddle point. ORCA's fitted ZORA model densities are unpublished. |
| SmartSCF AO start | [Full diagonalization and AO-DIIS](M1_SMARTSCF_START.md), 35 direct-integral trials and eight ORCA controls | RHF, UHF, RKS and UKS. Includes stability checks and two stationary quintet solutions for FeO. |
| SmartSCF MO step | [Mixed and direct KDIIS openings](M1_SMARTSCF_KDIIS.md), 39 native controls | Preserves current defaults. Includes independent stability tests on two N₂ solutions. |
| SmartSCF Lean handover | [Conventional opening, AH handover and recovery](M1_SMARTSCF_LEAN.md) | Includes 31 native controls and an independent UHF stability audit. No emulation of the separate SOSCF step. |
| SCF stability selection | [72 route comparisons](M1_SMARTSCF_HARD.md) on eight systems, with finite rotations at stationary points | Keeps the lowest internally stable solution found. No guarantee of a global minimum. |
| Solution magnetizability | [GIAO curvature with C-PCM and the meta-GGA current term](M3_MAGNETIZABILITY.md#c-pcm-at-fixed-geometry) on CPU and GPU | Static cavity and real HF/KS determinant. [Explicit scalar ECP paths](M3_MAGNETIC_ECP.md) yield valence-only results. [Spin-rotation and rotational g](M3_SPINROT_PCM.md) use a co-rotating electrostatic cavity and all-electron solute. The ORCA g control combines the raw quadrupole with magnetizability. |
| Fitted SCF tensors | [Magnetizability and rotational response](M3_MAGNETIZABILITY.md#fitted-reference) | Complex-field checks include total, explicit and induced terms. All-electron solutes only. |
| One-electron electric response | [Bare-core and general UHF references](M3_MULTIPOLE_RESPONSE.md#one-electron-ri-j) | Fitting J alone can leave a residual interaction on a general UHF reference. |
| Scalar ECP multipoles | [Velocity choices and field checks](M3_MULTIPOLE_ECP.md) | Valence charge, hyperpolarizability and nonlocal commutators checked against native canonical momentum and independent finite vector potentials. |
| Paired meta-GGA | [Kinetic-density derivatives](M3_PAIRED_MGGA.md) | Single doubly occupied RKS orbital with both electric and velocity checks. |
| Contact and EFG gradients | [RI-J response and one-electron controls](M3_EFG_HFC_GRAD.md#one-electron-nuclear-response) | The one-electron SCF shortcut needs the bare Hamiltonian derivative. A general UHF solver follows its own fitted functional. |
| Scalar RI-J property derivatives | [Fitted Coulomb and exact exchange](M6_SCALAR_PCM_GRAD.md#fitting-only-coulomb) | Vacuum and continuum controls for the supported electric and magnetic picture-change models. |
| Point groups in solution | [Equilibrium CASCI and CASSCF with finite Abelian groups](M3_CAS_CPCM_SYMMETRY.md), including roots with different spins | Real scalar AOs. No vertical or nonequilibrium response in the combined driver. |
| DKH hyperfine response | [One-electron spin, explicit mixed and orbital terms](M6_DKH_HFC.md) for DKH1/2 UHF and UKS, either response order, with [nuclear derivatives](M6_DKH_HFC_GRAD.md) in vacuum or Gaussian PCM, including fitted exchange and the spin-current derivative for tau-dependent meta-GGAs | No two-electron SOC or independent gauge term. See the [NOC discrepancy and RKB control](M6_DKH_NOC_AUDIT.md). |
| Magnetic properties | [Scalar DKH, X2C and ZORA hyperfine operators](M6_MAGNETIC_PC.md) and the spin tensor with point or Gaussian magnetization | One-electron terms only. The ket derivative agrees with independent four-component checks. [The full-text and covariance checks](M6_MAGNETIC_PC_SANDHOEFER.md) identify specific ORCA 7.0.0 output differences. |
| Two-electron picture change | [Scalar X2C Coulomb RHF/UHF](M6_X2C_COULOMB.md) with field and nuclear derivatives. Full RKB checks and 624 displaced SCFs. | The one-electron projector stays fixed during each calculation. No spin-dependent interaction, Gaunt, Breit or DFT terms. ORCA's scalar one-electron model is only a baseline. |
| Molecular mean-field X2C | [Scalar Dirac–Coulomb RHF/UHF](M6_X2C_MEAN_FIELD.md), polar decoupling of the converged molecular Fock operator and 768 displaced SCFs | Uses the supplied basis for both components and retains all scalar repulsion terms. Spinor DHF controls are exact in concentric s bases. |
| Spinor X2C | [Complex Dirac–Coulomb stationary solutions and stability](M6_X2C_SPINOR.md), 912 displaced SCFs, matched four-component energies and gradients, CPU and CUDA | Uses a common spatial basis. An unrestricted solution can converge at a saddle. Stability eliminates the negative branch before testing the electronic curvature. |
| Spinor doublets | [Zeeman and hyperfine matrices](M6_SPINOR_DOUBLET.md) checked with explicit determinants, point ions through Z = 54, real-space fields and CUDA | A single time-reversed pair. [London/RMB](M6_SPINOR_LONDON.md) includes many-electron basis derivatives with an explicit choice of orbital continuation. |
| Nuclear probes and electric fields | [Spinor EFG](M6_SPINOR_EFG.md) and [quadratic fields](M6_SPINOR_MULTIPOLE.md), spherical integrals and reconverged displacements | Track singular principal axes, atomic quadrature errors and the nonrelativistic extrapolation separately. |
| Four-component currents | [Dirac velocity](M6_SPINOR_VELOCITY.md), explicit complex RPA and spherical operators, 10–175 root archived controls | Separate tangent-space commutators, static subtraction, Kramers partner and negative-space projector. |
| One-electron electric lines | [One-electron spectrum](M6_SPINOR_SPECTRUM.md), Kramers averages, angular radial solves, closed-form values for eight charges | An isolated initial pair. Continuum and diffuse-tail convergence must be checked separately. |
| One-electron magnetic curvature | [One-electron magnetic curvature](M6_SPINOR_MAGNETISM.md), separate angular Sternheimer systems, spherical spinors, finite fields and point-ion formulas | Common gauge RKB. A finite basis retains origin dependence. |
| Field-dependent magnetic basis | [London magnetic curvature](M6_SPINOR_MAGNETIC_BALANCE.md), pointwise finite fields, scalar large-speed limit and translated pairs | One electron. The magnetic balance tracks the applied field only. |
| Spinor magnetic response | [Self-consistent spinor magnetism](M6_SPINOR_MAGNETIC_RESPONSE.md), complex RPA, re-converged finite fields and independent DHF shielding | Fixed common-gauge RKB. An undamped driven pole raises. |
| Magnetic balance | [Self-consistent London magnetism](M6_SPINOR_LONDON_RESPONSE.md), independent finite-field spinor SCF, 16 external comparisons and four nonrelativistic limits | Paired states at zero electric field. |
| Relativistic rotor | [Relativistic rotor constants](M6_SPINOR_ROTATION.md), independent finite rotations and velocities, HF nuclear terms and the nonrelativistic limit | Fixed RKB gauge at the mass center. Use at equilibrium. |
| Spinor VCD | [Four-component VCD](M6_SPINOR_VCD.md), 32 mixed-field phase loops, five RHF limits, rigid rotations and peroxide parity | Paired field-free states in a finite molecular basis. |
| Spinor nuclear couplings | [Dirac nuclear couplings](M6_SPINOR_SSC.md), finite fields, independent spinors and projected large-c limit | Finite RKB basis. The negative-energy term can differ from nonrelativistic DSO. |
| Local diamagnetism | [Sternheim approximation](M6_SPINOR_STERNHEIM.md), real-space Dirac spinors, nonrelativistic tensors and 100 native hydride pairs | This approximates the negative branch. Avoid combining the two terms twice. |
| Spinor response | [Complex RPA](M6_SPINOR_RESPONSE.md), [quadratic response](M6_SPINOR_QUADRATIC.md), [Raman reciprocity](M6_SPINOR_RAMAN.md) and [analytic Hessians](M6_SPINOR_HESSIAN.md) with independent DHF force stencils and an ORCA water limit | Dense Dirac–Coulomb. A driven static zero mode raises. Compare different Hamiltonians only after matching their limits. |
| Spinor charge displacement | [Four-component plane integrals](M6_SPINOR_DISPLACEMENT.md), independent DHF through HBr, tilted-plane spinor quadrature and five finite-field checks | Pass unscaled RKB matrices in the reference AO frame. The basis and nuclei are fixed. |
| Spatial spinor Raman response | [Dispersive spinor Raman profiles](M6_SPINOR_SPATIAL_RAMAN.md), direct spinor quadrature, a transported Kramers pair and displaced TDHF through HBr | A fixed incident field and a smooth reference are required. Damped response amplitudes can interfere. |
| Spinor CI | [Time-reversed generators](M6_SPINOR_NOCI.md), explicit positive-space determinants up to dimension 3432 and three-axis cc-pVTZ calculations on CPU and A100 | The no-pair projector, sampling and metric threshold affect g. Test them separately. [London and magnetic balance](M6_NOCI_LONDON.md) are optional. |
| Spin-orbit hyperfine response | [Direct spin and orbital derivative](M6_X2C_MAGNETIC_RESPONSE.md) with spin-linear one- and two-electron sources | Collinear UHF with rotations into both branches. Verified with 84 signed complex SCFs. Two-spin interactions, Gaunt and Breit are omitted. |
| GFN screening charges | [GFN1/2 COSMO](M6_GFN_COSMO.md), analytic and independent finite derivatives | Match the model, solvent, occupancy and SCC solution, especially on transition metals. |
| GFN pressure | [Static pressure on GFN cavities](M6_GFN_PV.md), 132 native jobs, three surface definitions and matched electronic states | Check orbital occupations even at zero pressure when comparing native mixers. |
| GFN electronic pressure | [Electronic pressure on GFN densities](M6_GFN_GOSTSHYP.md), 99 ORCA inputs and analytic force checks | Seven 300 K OH runs failed to converge in ORCA. Local split solutions are predictions. |
| GFN in a dielectric | [Continuum electrostatics for GFN](M6_GFN_MOIST.md), 178 ORCA calculations and three cavity types | Check the cavity and electronic occupations. Three 300 K OH controls failed to converge. |
| Nonlinear GFN solvation | [GFN nonlinear solvation](M6_GFN_SLIC.md), 96 native jobs, force differences and eleven material variations | Use a stable electronic branch. Two OH calculations failed to converge in ORCA. |
| GFN thermal response | [GFN fractional occupations](M6_GFN_MOIST_FOD.md), 200 native inputs and twelve temperature stencils | A degeneracy across the FOD partition can make its thermal derivative undefined. |
| GFN density grids | [GFN real-space densities](M6_GFN_FOD_GRID.md), 211 native cubes with over 7.5 million values | Derivatives from printed grids require explicit rounding bounds. |
| GFN electric fields | [GFN electric response](M6_GFN_ELECTRIC.md), 642 native jobs and 520 field-dependent force comparisons | The native field gradients miss an explicit term. Check local stability before interpreting response. |
| GFN multipoles | [GFN quadratic fields](M6_GFN_QFIELD.md), 844 native records, 21 nine-component field stencils and eight numerical gradients | The hot native direct tensors disagree with finite fields despite tight linear-solve residuals. |
| GFN nonlinear response | [GFN first hyperpolarizability](M6_GFN_HYPER.md), two sets of 1,309 ORCA field jobs plus a separate polarizability derivative | FeCl₂ at high temperature amplifies finite-difference noise at the smallest fields. |
| GFN infrared | [GFN infrared spectra](M6_GFN_IR.md), 35 native calculations repeated twice and independent Hessians on six water systems | Keep the same surface branch for every displacement. The default step shrinks when a boundary is crossed. |
| GFN Raman | [GFN Raman spectra](M6_GFN_RAMAN.md), two batches of 688 native jobs including 480 displaced fields and 180 single-point responses | Native direct hot spectra can differ from derivatives of reconverged energies. The boundary condition is explicit. |
| GFN embedding | [GFN external point charges](M6_GFN_POINT_CHARGES.md), two sets of 489 native ORCA, external driver and direct xTB jobs, with up to 100,000 sites | Fixed sites omit site–site interactions. Native GFN1 reports nonzero forces for a flat energy scan. |
| DFT and semiempirical methods | [Skala](M6_SKALA.md), [analytic DFT](M6_ADFT.md), [NDO](M6_NDO.md), [NDDO](M6_NDDO.md), [xTB interfaces](M6_XTB.md) and [native GFN](M6_GFN.md) | Model weights, xTB parameters and external executables require separate installation. The method guides give the tested versions. |
| Skala TDA and Casida | [Relaxed excited-state densities](M6_SKALA_STATE_DENSITY.md), 36 independent perturbations in the Microsoft CPU package | Isolated states. Common external operators for RKS and separate alpha and beta probes for UKS. |
| Skala with def2-ECPs | [Gradient partition check](M6_SKALA_ECP.md), HI and CdH | Scalar 28-electron cores for Rb–Xe. The derivative issue is specific to the tested PySCF versions. |
| Coupled-pair methods | [pCCSD, BCCD(T) and OOCCD](M5_PCCSD.md) and [ACPF/2, NACPF and NCEPA](M5_CC_FAMILY.md) | These extensions compute energies. NCEPA/2 and /3 require RHF. The cubic singles term in pCCSD has unit weight. See the atom-order and orientation tests for Brueckner triples. |
| Liquid thermodynamics | [openCOSMO-RS 24a](M6_COSMORS.md), [partial enthalpies](M6_COSMORS_RESPONSE.md) and [conformer equilibrium](M6_COSMORS_CONFORMERS.md) | Neutral mixtures. Single conformers and 298.15 K for pure-solvent ΔG. Published parameters and centroid volumes by default. ORCA parameter and volume choices are explicit. |
| Solvation and pressure | [MOIST energies and gradients](M3_MOIST.md), [SvdW-DROP, isodensity and surface energies](M3_CAVITY_TERMS.md), [pV and GOSTSHYP](M3_PRESSURE.md), [analytic pressure Hessians](M3_PRESSURE_HESSIAN.md) and [GPU response controls](M3_PRESSURE_GPU_RESPONSE.md) | Static pressure, area-based DPCM, no CFC. [Isodensity Hessians](M3_ISODENSITY_HESSIAN.md) require fixed projection identities. [Mixed-source NLE](M3_NLE_SOURCE.md) matches eight ORCA HF energy and gradient controls. The default potential-only discretization is unchanged. Explicit nonaqueous number densities for cavitation. The two negative-amplitude conventions differ for small cavities. |
| Material derivatives | [Nonlocal dielectric parameters](M3_MOIST_NLE.md), ORCA energy scans, optical controls and analytic sphere limits | Use one optical parameter at a time. Endpoint geometries and the reported energy definition matter. |
| Canonical CCSD in solution | [PTE, PTE(S), PTES and PTED](M3_CC_PCM.md) with equilibrium field gradients and solute dipoles | Real RHF and UHF. Use `ptes-half` for ORCA 7 setting 2. The paper uses full feedback. Unrelaxed and orbital-relaxed densities differ. |
| RI-RPA and σ-functionals | [Equilibrium fields and CDS](M3_RPA_PCM.md), [GPU response of KS grid points and weights](M3_RPA_GRID.md) | The bare kernel uses solvated orbitals. The dipole belongs to the solute. The cavity follows the nuclei independently of the KS grid option. |
| Iterative triples | [CCSDT-1 through -4, CC3, CCSDT and CISDT](M5_CC_TRIPLES.md) and [independent projected equations](M5_PROJECTED_TRIPLES.md) | The projection supports RHF, UHF and high-spin ROHF on CPU and CUDA. Use `estimate()` before allocating. CISDT follows the reference root. |
| Single-reference correlation | [MP5](M5_MP5.md), [iterative CCSDTQ](M5_CCSDTQ.md) and the [external MRCC interface](M6_MRCC.md) | CCSDTQ uses a rank-restricted determinant space for small molecules. External MRCC requires a separate program. The selected-ci extra installs the compiler for the determinant kernels. |
| CSF-ROPT2 gradients | [Exact or RI perturbation integrals](M5_CSF_ROPT2_ANALYTIC.md#shell-sliced-integral-derivatives) | CPU or GPU orbital and external response. Use an isolated, stationary CSF with exact SCF J/K and a complete MO basis. |
| Open-shell perturbation theory | [CSF-ROPT2](M5_CSF_ROPT2.md) with internal CISD by default, or [projected CEPA(0)](M5_CSF_CEPA0.md) | The spin-adapted projected equations use zero diagonal shifts. They do not reproduce all ORCA `DoCEPA` results. |
| Spin-resolved cluster-in-molecule | [UMP2, UCCSD and UCCSD(T)](M5_UCIM.md), spin-resolved contributions, explicit domains and distant pairs | Real molecular UHF and dense cluster calculations. A small MP2 energy error gives no bound on CCSD fitting error. |
| CIM with local UHF pair spaces | [DLPNO-UMP2, PNO-UCCSD and semicanonical (T)](M5_UCIM_DLPNO.md) | Independent spin domains. Full cluster CC residual projections, dense triples and no triples natural orbital truncation. |
| CIM coupled-cluster forces | [CCSD and central triples, with relaxed density and dipole](M5_CIM_CC_GRAD.md) on CPU and GPU | Fixed canonical RHF or UHF domains. See [the native analytic and numerical gradient controls](M5_CIM_CC_GRAD_ORCA.md). |
| CIM forces | [Analytic MP2 derivatives, relaxed density and dipole](M5_CIM_GRAD.md) | Real RHF or UHF. Freeze discrete domain decisions and differentiate the continuously varying orbitals, integrals and projected equations. |
| Cluster-in-molecule | [RHF MP2 and coupled cluster](M5_CIM.md) with optional DLPNO and multi-GPU workers | Explicit 5.5 Å or DOI selection. Default full virtual space, environmental pair averaging in distance mode. See 57 ORCA controls including unsuccessful CIM-DLPNO-MP2 runs. |
| Local correlation | [Local EOM](M3_LOCAL_EOM.md), [multi-level IP/EA](M5_MULTILEVEL_EOM.md), [local STEOM](M3_LOCAL_STEOM.md), [DLPNO-NEVPT2](M5_DLPNO_NEVPT2.md) | Check pair domains, frozen orbitals, root character and convergence. Full-space and truncated models have different validation tests. |
| Multireference methods | [AC0D](M4_AC0.md), [NEVPT2 densities](M4_NEVPT2_DENSITY.md), [uncontracted MRCI](M5_MRCI.md), [MR-EOM](M5_MR_EOM.md), [DFT/MRCI](M5_DFT_MRCI.md) | RE-PT2 accepts one closed-shell determinant. The general multireference extension awaits the [2009 formulation](https://doi.org/10.1016/j.chemphys.2008.10.004). |
| AC0, AC0D and NEVPTS | [Direct spin-string contractions](M4_AC0_LARGE.md) with explicit workspace target | All nine terms and existing occupation thresholds. The CI vector, integral cache and dense active-pair problems must still fit. The largest determinant test covers AC0 and NEVPTS. |
| Complex-translated MC-PDFT | [Analytic gradients, relaxed densities and dipoles](M4_CT_MCPDFT_GRADIENTS.md) including the response of state-averaged orbitals and CI | Isolated same-spin roots, real all-electron CASSCF, exact integrals or [consistent density fitting](M4_CT_MCPDFT_DF.md). [CI-ct response](M4_CI_CT_MCPDFT.md) uses the whole CAS spin sector. No frozen orbitals. |
| Variational CAS-srDFT | [Nuclear gradients](M4_CAS_SRDFT_GRAD.md) of a stationary CASSCF total or fixed-weight state average | No frozen orbitals or CASCI. [Root derivatives](M4_CAS_SRDFT_ROOTS.md) distinguish nonlinear energies from linearized eigenvalues after averaging. The GPU fitted path uses device integral derivatives. Direct ERI derivatives and short-range libxc use the host. ORCA controls use reoptimized energies. |
| Canonical explicit correlation | [CCSD(2)F12](M5_CCSD_F12.md) with C and D corrections and exact or fitted CCSD amplitudes | RHF and [UHF](M5_UCCSD_F12.md), conventional unscaled triples. The largest matched RHF F12 residual is 1.46e−8 Eh. The UHF comparison isolates a separate quadratic contribution in the ORCA data. |
| Local explicit correlation | [MP2-F12](M5_DLPNO_F12.md) and [CCSD(T)-F12](M5_DLPNO_CCSD_F12.md) in pair spaces, [ROHF and QRO CCSD(2)F12](M5_UDLPNO_CCSD_F12.md) | Dense C and D energies, global fitting kernels, conventional triples. [All-alpha limits](DLPNO_ALL_ALPHA.md) are covered. [Null PAOs](DLPNO_NULL_PAO.md) keep their indices without normalization. Domain truncation and singles affect agreement. |
| Fragment field response | [Relaxed densities and dipoles by energy and fragment pair](DLPNO_FRAGMENT_FIELD.md) | Fixed discrete domains, RHF or high-spin MP2 and CCSD. Global singles do not belong to individual pairs. |
| Fragment gradients | [RHF DLPNO-MP2 and CCSD and high-spin ROHF/QRO MP2](DLPNO_FRAGMENT_GRADIENT.md) and [ROHF/QRO CCSD](DLPNO_FRAGMENT_UCC.md) with fragment-specific pair rules. RHF direct and high-spin CCSD adjoint gradients resolve individual fragment pairs. | Fixed selection and a global frozen core. [RHF](DLPNO_FRAGMENT_TRIPLES.md) and [ROHF/QRO](DLPNO_FRAGMENT_UTRIPLES.md) T0 and iterative triples include gradients, relaxed densities and dipoles. The gross Mulliken and unordered-pair option applies only to RHF fragment MP2. |
| Multi-level RHF with local RI | [Energies and matched derivatives](DLPNO_FRAGMENT_LOCAL.md) | Crude, final and triples domains, coefficient truncation and ordered-pair checks. Four GPU and five CPU finite differences. |
| Fragment response through second order | [Multi-level MP2 on dense RI parents](DLPNO_MP2_FRAGMENT_SECOND.md) | Four displacement controls for the aggregate and a selected pair. Complete-space canonical water IR. |
| Scalar ECP gradients | [Closed-shell DLPNO gradients](DLPNO_ECP_GRADIENT.md) | Nine MgH₂, SiH₂ and TeH₂ slopes at fixed selection. Direct exchange response on GPU for RI-J. |
| Doublet pair spaces | [NEV-PNOs and independent singles](DLPNO_NEV_DOUBLET.md) in CCSD, T0 and LED | One alpha SOMO and at least one active doubly occupied orbital. The [SOMO sign control](DLPNO_SOMO_SIGN.md) changes only the auxiliary pair. No analytic gradients in this mode. |
| RHF pair ranks | [Gross populations, unordered thresholds and optional independent singles](DLPNO_CC_RANKS.md) for DLPNO-CCSD(T) and LED, plus [HFLD controls](DLPNO_CC_RANKS.md#hfld-controls) | Independent singles apply to energies. Analytic gradients require shared spaces. Pair ranks alone do not determine the virtual localization. |
| Local gradients and pair selection | [Virtual Fock response](DLPNO_FOCK_RESPONSE.md) and [distant pair controls](DLPNO_DISTANT_AUDIT.md) for MP2, CC, HFLD and LED | Fixed selections. High-spin weights refer to shared spatial orbitals. The six original HFLD systems contain no distant pairs. |
| Vibrational averages | [Property derivatives, zero-point and thermal averages](M3_VIBRATIONAL_AVERAGE.md) from a VPT2 or compact cubic field, CPU and GPU | Fixed axes and harmonic occupations, or [mixed GVPT2 states](M3_VIBRATIONAL_RESONANCE.md) with a finite ensemble. Optional classical rotation for nonlinear molecules or [quantum rigid rotation](M3_VIBRATIONAL_ROTOR.md) for linear and nonlinear systems. [Spin weights](M3_ROTOR_SPIN.md) for hydrogen and water and [explicit nuclear spin](M3_ROTOR_PAIR.md) for homonuclear pairs. NH₂ g-tensor corrections depend critically on magnetic origin. |
| Vibrational circular dichroism | [VCD response options](M3_VCD_RESPONSE.md), independent field loops, 101 native lines and six moving-grid control cases | An approximate 0.62% relative intensity scale difference remains. |
| Fitted VCD | [RI-J and RI-JK](M3_VCD_RESPONSE.md#fitted-scf) | Independent field and displacement derivatives, with diagnostics on one-electron references and the Coulomb-only Hessian. |
| Gaussian solvent VCD | [Moving continua](M3_VCD_RESPONSE.md#moving-gaussian-continua) | Twelve displacement and complex-field checks for polar and axial tensors and force constants. |
| Static dielectric Raman | [Equilibrium polarizability derivatives](M3_VIBRATIONS.md#equilibrium-dielectric-checks) | Twelve independent displacements with three dielectric models and exact or fitted SCF. |
| Analytic static Raman | [SCF response](M3_SCF_RAMAN.md) | Displacements, finite-field scans and five molecular ORCA controls, including Te and I. |
| Raman with scalar ECPs | [Te and I](M3_VIBRATIONS.md#scalar-ecp-raman) | Three ORCA controls, mass and force-constant checks and a nonlinear field example. |
| Point-solute Raman | [Equilibrium C-PCM](M3_VIBRATIONS.md#point-solute-c-pcm) | Six displaced dipole comparisons and six ORCA checks with documented point screening, internal and external force constants. |
| SCF infrared intensities | [Analytic dipole derivatives](M3_SCF_IR.md) | 16 independent displacements and five ORCA comparisons. Match the orbital response tolerance in the legacy unrestricted driver. |
| ECP modes and two-electron response | [Mass and virtual Fock checks](M3_SCF_IR.md#scalar-ecps-and-partial-isotope-substitution) | Previous partial isotope defaults could give Na the mass of H. A separate TPSSh correction for one occupied spatial orbital was tested against displaced energies and dipoles. |
| Raman with direct exchange and moving grids | [RI-J](M3_VIBRATIONS.md#ri-j-checks) and [KS quadrature motion](M3_VIBRATIONS.md#ks-quadrature-motion) | Fixed and moving quadratures, HF1e and auxiliary metric controls distinguish exchange and grid derivatives. |
| Scalar ECP VCD | [Valence VCD](M3_VCD_ECP.md), two paths for nonlocal operators and independent complex overlaps | Five native molecules, 29 matched signs. The absolute scale difference is retained. |
| Correlated vibrational spectra | [MP2 vibrational spectra](M3_MP2_VCD.md), determinant overlaps, 24 peroxide lines and 16 ORCA controls | Closed-shell, conventional in-core MP2. See the London option below. |
| RI-MP2 VCD | [Common origin and London](M3_MP2_RI_VCD.md), 24 determinant checks and 17 ORCA controls | Closed-shell. Native MP2 frequency and dipole derivatives are available for comparison. Native MP2 VCD was rejected in the tested release. |
| MP2 VCD with scalar ECPs | [Magnetic paths and complex determinant controls](M3_MP2_ECP_VCD.md) | Independent Hessian and intensity tests. No MP2 VCD table in the native jobs. |
| Correlated London spectra | [MP2 London orbitals](M3_MP2_VCD_LONDON.md), eight complex determinant checks and four basis sets | The matching electric observable is the expectation dipole derivative. |
| Correlated Raman | [Analytic MP2 Raman](M3_MP2_RAMAN.md), independent field and displacement checks, 113 ORCA jobs | Closed-shell conventional MP2 and static fields, with optional frozen occupied orbitals. |
| Hyper-Raman | [Static MP2 hyper-Raman](M3_MP2_HYPER_RAMAN.md), 672 ORCA field calculations and two acetonitrile isotopologues | Static in-core RHF-MP2. Table I frequency scaling is discussed separately. |
| RI and spin-scaled MP2 spectra | [Raman and hyper-Raman tensors](M3_MP2_RI_RAMAN.md), 558 field calculations and 84 gradient controls | Static RHF. Internal or supplied Hessians for both conventional and fitted models. Two native RI-JK gradient paths disagree with energy slopes. |
| Valence MP2 vibrations | [Scalar ECP IR and Raman](M3_MP2_ECP_RAMAN.md) | Heavy-element tests include field step convergence for hyper-Raman. |
| MP2 force constants | [Analytic gradients and Hessians](M3_MP2_RI_HESSIAN.md), 24 independent models and 24 native displacements | Canonical all-electron RHF. Optional frozen occupied orbitals, independent reference and correlation fits, and opposite- and same-spin scaling. In-core CPU or GPU. |
| UMP2 force constants and IR | [Mixed derivatives](M3_UMP2_HESSIAN.md) | Conventional and fitted UHF, 42 native jobs, explicit exchange derivative diagnostic and independent spin-resolved energy derivatives. |
| Scalar ECP force constants | [Open-shell and local MP2](M3_MP2_ECP_NUCLEAR.md) | Twelve canonical limits, 28 native TeH₂⁺ calculations, independent displacements and a core derivative diagnostic. |
| MP2 infrared spectra | [Analytic atomic polar tensors](M3_MP2_IR.md) tested against 264 native dipole calculations | RHF. Includes RI and spin scaling. Supply a compatible Hessian or compute it in the same model. |
| MP2 charge transport | [Relaxed MP2 charge transport](M3_MP2_DENSITY_MOTION.md), 532 native runs over seven systems and core choices, plus independent half-space energy probes | In-core canonical RHF-MP2. Check the field step and SCF tolerances before comparing third differences. |
| Spatial Raman profiles | [Spatial MP2 Raman profiles](M3_MP2_SPATIAL_RAMAN.md), 294 native mixed displacements and fields, rigid rotations and independent energy probes | Static conventional MP2. Signed density responses describe amplitudes, with interference between regions. |
| Fitted MP2 density derivatives | [RI-MP2 density response](M3_MP2_RI_MOTION.md), 240 ORCA runs and independent derivatives of fitted energy and density | Full-rank auxiliary metrics, in-core RHF, separate SCF and MP2 fits. Third derivatives of the native densities are step sensitive. |
| RI-J with exact K | [Direct exchange in fitted gradients](M2_MP2_RIJ_GRAD.md) | Includes the reference and MP2 cross terms. Separate ROHF gradients, decorated SCF objects and J-only Hessians are outside scope. |
| Spin-scaled MP2 responses | [SCS, SOS and separate spin components](M3_MP2_SCALED_MOTION.md), 263 native checks and independent energy derivatives | Restricted reference. Conventional or fitted correlation, relaxed density through third order in a field, and spatial Raman and hyper-Raman responses. |
| Electric response | [Static MP2 and double hybrids](M3_MP2_POLARIZABILITY.md) and frequency-dependent [RI-MP2](M3_MP2_DYNAMIC.md) and [two-step double hybrids](M3_DH_DYNAMIC.md) including orbital relaxation | Real RHF, UHF, RKS and UKS references. Undamped real and imaginary frequencies. Avoid poles. |
| Valence MP2 polarizability | [Static and dynamic RI-MP2 with scalar ECPs](M3_MP2_ECP_DYNAMIC.md) | Native static energy controls, dynamic HF controls and independent periodic-energy tests. |
| Valence MP2 charge transport | [Scalar ECP plane profiles](M3_MP2_ECP_MOTION.md) | Compare nuclear motion and electric responses with 122 native relaxed densities. Includes RI and spin scaling checks. |
| Valence double hybrids | [Electric polarizability and a grid diagnostic](M3_DH_ECP_DYNAMIC.md) | Check field steps and the low-density contribution to the third XC derivative before interpreting a difference in RbH. |
| RI-MP2 and double hybrids | [Shielding, EFG, g and hyperfine tensors](M3_MP2_MAGNETIC.md) and [KS response](M3_MP2_MAGNETIC_DH.md) on CPU and GPU | Canonical orbitals. EPR uses UHF or UKS. 48 ORCA jobs cover the raw tensors and controls on translations and the order of requested properties. The meta-GGA comparison still has a residual. |
| MP2 magnetizability | [Orbital curvature](M3_MP2_MAGNETIZABILITY.md) tested against 28 complex energy differences and 20 native controls | Closed-shell, common magnetic origin. The native runs gave no MP2 tensor for comparison. |
| London MP2 magnetizability | [Gauge tests and complex-field energy differences](M3_MP2_LONDON_MAGNETIZABILITY.md) | RHF, optional RI and spin scaling. Native GIAO tensor comparisons cover the SCF part only. |
| Valence MP2 with ECPs | [London magnetizability](M3_MP2_ECP_MAGNETIZABILITY.md), eight complex-field controls | RbH, HI and TeH₂ native jobs report SCF magnetizabilities even when the MP2 energy is available. |
| MP2 rotational tensors | [Spin-rotation and rotational g](M3_MP2_ROTATION.md) with 32 projected energy checks | RHF, conventional or RI. See the index-order discrepancy for anisotropic RI-MP2 tensors. |
| MP2 chemical shielding | [London and common gauges](M3_MP2_SHIELDING.md) with 51 energy projections | Closed-shell MP2 and RI-MP2. The common-origin diamagnetic index order matters for anisotropic probes. |
| MP2 Gaussian magnetic probes | [Orbital response and spin rotation](M3_MP2_GAUSSIAN_MOMENTS.md#orbital-shielding-and-spin-rotation) | 72 complex field and magnetic moment projections against real-space quadrature and explicit orbital phases. |
| Fitted SCF and RI-MP2 shielding | [London integrals](M3_MP2_MAGNETIC.md#fitted-shielding) | 36 independent complex-field checks on NH₂ and ten KS tests. |
| MP2 electric field gradient | [Contact densities and quadrupole coupling](M3_MP2_EFG.md) with 35 external controls | Point probes, conventional or fitted MP2. Includes analytic gradients and vibrational projections. |
| Finite nuclear probes at MP2 | [Gaussian charge and magnetization](M3_MP2_GAUSSIAN_MOMENTS.md) | Independent spatial integration and perturbed energies for EFG, contact densities and five contributions to spin coupling. |
| MP2 nuclear spin coupling | [Ramsey terms and mixed energy derivatives](M3_MP2_SSC.md) | Closed-shell reference. Six completed MP2 calculations printed identical coupling terms to their RHF controls at output precision. |
| CASSCF nuclear couplings | [Analytic orbital and CI relaxation](M6_CASSCF_RAMSEY.md) with four stability checks | Real, stable and isolated ground singlet, exact all-electron integrals, dense orbital Hessian. No spin-orbit or thermal terms. |
| CAS nuclear couplings | [Multiplet response and spin-flip matrix elements](M6_CAS_RAMSEY.md) | Mean of one isolated spin multiplet with fixed orbitals. Degeneracy with other states requires a larger model. No thermal or SOC terms. |
| CC2 gradients | [Gradients, dipoles and AO densities](M6_CC2_GRAD.md), including orbital relaxation on CPU and GPU | Canonical molecular RHF and UHF, exact and fitted integrals. Check the Z-vector threshold when comparing with native data. |
| Approximate triples derivatives | [CC3 and CCSDT-1a through -4](M6_APPROX_GRAD.md) analytic nuclear gradients, dipoles and integral derivatives | Sparse adjoint on CPU and CUDA. Two-electron integral derivatives can violate the particle-number contraction. |
| Higher-order gradients | [CISDT, CCSDT and CCSDTQ](M6_PROJECTED_GRAD.md) gradients, relaxed densities and dipoles, unrelaxed spin 1- and 2-RDMs | Molecular HF references including high-spin ROHF. Core counts for relaxed derivatives. Check memory and state identity. |
| Projected quadratic response | [CISDT, CCSDT and CCSDTQ electric hyperpolarizabilities and frequency slopes](M6_PROJECTED_QUADRATIC.md) | Fixed real orbitals. Independent full-sector second-order states for truncated CC. |
| Higher-order electric response | [CISDT, CCSDT and CCSDTQ](M3_PROJECTED_RESPONSE.md) on CPU or CUDA | Fixed orbitals. [Iterative solves](M3_PROJECTED_KRYLOV.md) also supply stationary CC adjoints for gradients. Dense spectra reject unstable or poorly conditioned eigenbases for pole extraction. |
| Rotational intensities | [Einstein A and LTE absorption](M3_ROTOR_LTE.md) for pure rotation and isolated bands | Check nuclear spin weights, partition convention and population of the highest retained level. [Gas line profiles and bin transmission](M3_ROTOR_PROFILE.md) use caller-supplied collision data and independent lines. |
| Rotational spectra | [Polarization-summed strengths and line positions](M3_ROTOR_LINES.md) | Low-J spin-free electric dipole lines and isolated P/Q/R bands with shared axes. Strengths exclude population and nuclear spin factors. |
| Vibrational sampling and rotations | [VPT2 restart](M3_VPT2_RESTART.md), [quartic centrifugal distortion](M3_ROTOR_DISTORTION.md) and [Watson A and S reductions](M3_WATSON.md) | Reuse samples for identical stencil settings only. Rotational block algebra runs on the host. |
| CCSD magnetic circular dichroism | [Damped orbital MCD, tensor slopes and independent magnetic fields](M6_CCSD_MCD.md) | Single gauge origin, fixed orbitals and one spin projection. The definition of the plotted ordinate affects the absolute scale. |
| CC2 magnetic circular dichroism | [Damped orbital MCD and frequency slopes](M6_CC2_MCD.md) on CPU and GPU | One undamped static magnetic field and two electric dipoles. Fixed orbitals and magnetic origin. UHF requires explicit opt-in. No thermal or spin terms. |
| CC2 quadratic response | [Electric first hyperpolarizability, frequency derivatives of α and β](M6_CC2_QUADRATIC.md) | Fixed real RHF/UHF orbitals, conventional or RI. Includes analytic and independent field controls. Reuse identical orbitals for near-pole comparisons. |
| CCSD frequency derivatives | [Analytic dipole polarizability and first hyperpolarizability slopes](M6_CCSD_SLOPES.md) | Fixed real HF orbitals. Includes derivatives of both independent input frequencies. Check solve residuals near poles. |
| CCSD quadratic response | [Electric first hyperpolarizability](M6_CCSD_QUADRATIC.md) from static to damped frequencies | Fixed real HF orbitals, separable complex frequencies with the sum rule. Includes two-electron FCI and water checks. |
| CCSD electric response | [CCSD and EOM-CCSD](M3_CC_POLARIZABILITY.md) at static, real, imaginary or damped frequencies. C₆ and a static relaxed route. | Real HF determinants, fixed orbitals for dynamic response, one uniform width per frequency. Compare the full tensor near a pole. |
| CC2 electric response | [Dipole, static and dynamic polarizability and C₆](M3_CC2_RESPONSE.md), folded or Krylov solver on CPU and GPU | Fixed canonical RHF/UHF orbitals. Real, imaginary and damped frequencies. Dense spin-orbital doubles arrays. |
| CCSD spin–orbit splitting | [One-electron and mean-field SOC](M6_CC_SOC_ZFS.md), including finite-field controls | The complete model requires an isolated two-electron or two-hole triplet. Truncated CCSD requires explicit selection of the constrained orientation derivative. |
| CCSD magnetic properties | [GIAO, EPR, spin–spin ZFS and nuclear couplings](M6_CC_MAGNETIC.md) on CPU and GPU | Exact-integral canonical RHF or UHF. Full J tensors for closed shells. For open shells select [collinear FC and SD](M6_CC_LONGITUDINAL.md) at fixed spin projection. [Transverse FC and SD](M6_CC_TRANSVERSE.md) require a specified model. The intersite gauge term covers one-electron operators. |
| Local coupled-cluster densities | [QRO/ROHF DLPNO-CCSD HFC, EFG and populations](M5_DLPNO_HFC.md), [doublet controls](DLPNO_HFC_ORCA7.md) and [H₂CO⁺ memory and tensor checks](DLPNO_HFC_MEMORY.md) | Ordinary pair spaces. Choose an unrelaxed density or the total energy derivative. No specialized ORCA HFC presets, SOC or triples. Host memory can limit the property solve. |
| Unrestricted local correlation | [UHF and UKS DLPNO-MP2](M5_DLPNO_UMP2.md) with energies, gradients and relaxed densities | Single GPU accelerates integrals and pair equations. The adjoint runs on the host. Finite-field polarizabilities are sensitive to PNO selection. |
| Unrestricted local MP2 field Hessians | [Analytic response on fixed selections](M5_DLPNO_UMP2.md#analytic-field-derivatives) | Spin-specific potentials, occupied and virtual response, and a finite-field sensitivity study on CH₃OO. |
| Unrestricted local MP2 harmonic IR | [Nuclear and mixed derivatives](M5_DLPNO_UMP2.md#uhf-force-constants-and-infrared-intensities) | Compare spin energies, displaced gradients and dipoles. Includes core correlation and distant pairs. |
| UKS field derivatives | [Analytic local MP2 response](DLPNO_UKS_SECOND.md) | Complete-space canonical controls for NH₂, water and scalar SiH₂, spin fields and a step study for r²SCAN. |
| RHF local MP2 field Hessians | [Analytic polarizabilities and fixed selections](DLPNO_MP2_SECOND.md) | Check the Boys curvature and all cutoff masks. The mixed entries use sums of analytic perturbations. |
| RHF local MP2 vibrations | [Force constants and IR](DLPNO_MP2_SECOND.md#nuclear-motion-and-infrared-intensities) | Analytic mixed derivatives including the nuclear dipole, canonical comparisons and finite displacements. Exact exchange requires dense integrals. |
| RIJCOSX and RI-MP2 | [Screened exchange](M6_COSX_AUDIT.md), [RI-MP2 gradients](M6_COSX_MP2.md) and [ORCA controls](M6_COSX_ORCA7.md) | Molecular CPU or single GPU. The CPU MP2 response uses dense RHF or UHF equations. Gradients require a converged final grid. |
| Molecular HSE-3c | [Screened RKS and UKS, D3, ATM, gCP and analytic forces](M6_HSE_3C.md) | Install `.[composite]`. Reproduces the Table S2 corrections. The benzene SCF energy remains 119 µEh high. No crystal benchmark or complete second derivatives. |
| ECP quadrature | [Moving molecular partitions](M6_ECP_GRID_RESPONSE.md) | Matches element radii in supported CPU moving-grid forces, including CsF. The SCF and user grid stay unchanged. |
| Composite DFT integration | [Fluoride grids](M6_COMPOSITE_3C_GRIDS.md) and [HSE-3c thresholds](M6_HSE_3C.md#numerical-thresholds-and-pw92) | Matches the printed fluorine exponent for the grid controls. The benzene SCF offset remains open. |
| Composite SCF | [HF-3c, PBEh-3c and B3LYP-3c](M6_COMPOSITE_3C.md) on CPU or GPU | Install `.[composite]`. Host D3, gCP and SRB, analytic gradients and differenced correction Hessians. [H–Rn HF-3c](M6_MINIX_ECP.md) with 28 core electrons for In–Xe by default or 46 with `minix_ecp='orca7'`. [HF-3c force constants](M6_MINIX_HESSIAN.md) checked on seven ECP cases. The KS Hessian with moving grids remains open. |
| Hybrid 3c vibrations | [Moving-grid Hessians and IR](M6_KS_3C_HESSIAN.md) | Three external frequency calculations and 18 single-point gradients. Range-separated exchange fits follow the SCF backend. |
| Composite Raman | [Static polarizability derivatives](M6_3C_RAMAN.md) for four 3c methods | Includes finite displacements of polarizability, mixed field tests and six native checks of the integral mode. |
| Raman and static beta of an excited state | [CIS/TDA](M3_TDA_RAMAN.md) and [full TDHF/TDDFT](M3_TD_RAMAN.md) in vacuum and LR-C-PCM | One isolated restricted root. Analytic RHF. RKS uses 12 field-biased solutions and fourth XC derivatives. |
| Thermal resonance Raman | [Vertical-gradient and two-surface scattering](M3_RRAMAN_THERMAL.md) with state-tracked linear dipole derivatives and optional CUDA spectra | One resonant electronic intermediate. The native ORCA 7.0.0 comparison is limited to 0 K. Thermal sums use independent oscillator controls. |
| Excited-state Hessians and IR beyond the TDA | [Full TDHF and TDDFT](M3_TD_HESSIAN.md) energy derivatives, 9×9 static response and IR on CPU and GPU | Conventional RHF/RKS, one isolated positive frequency in a stable spin sector. Dense signed response. Compare selected-state dipoles with numerical frequency output separately. |
| Excitations under pressure | [TDA and full response, forces and pressure slopes](M3_PRESSURE_TD.md), optical and equilibrium solvent, liquid fits and [analytic Hessians including dielectric paths](M3_PRESSURE_TD_HESSIAN.md) | Fixed radii, all orbitals, stable isolated roots. [ORCA 7.0.0 rejects these inputs](ORCA7_DISCREPANCIES.md#pressure-and-excited-states). |
| Open-shell Raman and beta | [Field and geometry derivatives](M3_UTD_RAMAN.md) on CPU and GPU | Analytic UHF or twelve UKS field solves. Monitor grid sensitivity, density cutoffs, overlaps and step convergence. |
| Open-shell Hessians and IR | [Two orbital frames and signed response](M3_UTD_HESSIAN.md), shared or separate spin fields, 9×9 multipole response | Isolated spin-conserving UHF and UKS roots in vacuum and LR-C-PCM. Dense matrices and fourth XC derivatives for DFT |
| Harmonic IR of excited CIS/TDA states | [Analytic dipole derivatives](M3_TDA_IR.md) and isotope-dependent IR on CPU or GPU | Isolated singlet or triplet on a conventional RHF/RKS reference in vacuum or LR-C-PCM. Verify the [selected-state dipole](ORCA7_DISCREPANCIES.md#dipole-derivatives-in-excited-state-frequency-jobs) independently of the frequencies. |
| Anharmonic vibrations | [VPT2, GVPT2 and NEARIR](M3_VPT2.md) with analytic electronic Hessians and dipole derivatives on CPU or GPU. [Mixed-level NEARIR](M3_NEARIR_XTB.md) accepts GFN2-xTB displacements on CPU or GPU | Real vacuum HF and LDA/GGA/global hybrid references or a supplied field. Host oscillator matrices. Validate resonances, phase consistency and displacement size. |
| Koopmans CASPT2 | [CASPT2-K and plain FIC-CASPT2](M5_CASPT2K.md) on CPU and GPU, using the same convergence checks | [Signed orbital permutations](M5_CASPT2K_ITUV.md) change some ORCA CASPT2-K energies. The diagnostic contraction reproducing this behavior is confined to benchmarks. |
| State-averaged orbitals | [CASPT2-K for isolated roots](M5_CASPT2K_STATE_AVERAGE.md) | 30 targets and 426 independent slopes, including equal-spin and mixed-spin ensembles, exact integrals and RI. |
| Multistate CASPT2 reference energies | [Rotated child states](M5_MS_CASPT2_REFERENCE.md) | XMS, XDW and RMS checked against determinant expectation values after CASCI and state-averaged orbital optimization. |
| Multistate CASPT2 one-body matrices | [Transitions and state properties](M5_MS_CASPT2_TRANSITIONS.md) | 98 independent all-electron controls for reference, linear, second-order and normalized densities. |
| Joint contraction | [MS-MR properties](M5_MSMR_CASPT2_TRANSITIONS.md) and [solver residuals](M5_MSMR_CASPT2_PCG.md) | 24 independent SVD checks. Unshifted BeH₂ with a negative eigenvalue recovers the direct solution in nine iterations. |
| CASPT2-K properties | [Fixed-reference densities and moments](M5_CASPT2K_RESPONSE.md) against independent determinant calculations, with shifts and truncation | Fixed orbitals and CAS vector. Fitting and retained subspaces respond. The derivative trace can move away from the electron count with regularization. |
| CASPT2-K with CASCI relaxation | [Fixed-orbital CI response](M5_CASPT2K_CASCI.md) compared with independent solutions in external fields | Includes changes in the contracted metric. Requires an isolated reference root. |
| CASPT2-K integral response | [One- and two-body derivatives and nuclear gradients](M5_CASPT2K_ORBITALS.md) checked on five systems | Exact integrals and isolated roots. Forces include RHF or state-specific CASSCF relaxation. The pair derivative is sensitive to the definition of the denominators. |
| CASPT2-K transitions | [First-order wave functions and state interaction](M5_CASPT2K_TRANSITIONS.md) | Normalized transition density, exact and RI controls for both coupling options and shifts. |
| CASPT2 and FIC/SC-NEVPT2 transitions | [Transition densities and SOC](M5_MRPT2_TRANSITIONS.md) | Independent determinant contractions for exact and fitted integrals. The transition includes both first-order corrections and excludes reference relaxation. |
| Mixed-spin root selection | [Affected calculations and spin-reversal controls](M5_MRPT2_SPIN_ROOTS.md) | Recheck CASPT2 and FIC/SC-NEVPT2 roots from mixed solvers whose active spin counts differ from the parent. |
| RI-CASPT2-K gradients | [Raw three-center and metric derivatives](M5_CASPT2K_RI.md), 62 independent directions | Requires the same fit for the reference and the correction, a stable metric rank and an isolated root. |
| Restricted active spaces | [ORMAS SC, FIC and QD-NEVPT2](M4_ORMAS_NEVPT2.md), [frozen-core diagnosis](M5_FROZEN_CORE.md) and [HF and N₂ curves](M5_FIC_MRCI.md) | One common orthonormal root set for QD. Core repair requires full CI vectors. Published constants depend on the fit window and degree. |
| Bloch QD-NEVPT2 | [Column roots and left/right eigenvectors](M5_QD_NEVPT_BLOCH.md) | Independent SC and FIC contractions, real and complex roots, and native frozen-core comparisons. |
| Partially frozen inactive space | [Fixed and state-specific cores](M5_QD_NEVPT_CORE.md) | Common-space controls verify cross-root overlaps. State-specific freezing reproduces the three native tests. |
| Mixed-root one-body matrices | [QD-NEVPT2 transition densities](M5_QD_NEVPT_TRANSITIONS.md) | 44 determinant controls, ten SC roots with ORCA data and A100 checks for all four orders. |
| Sparse MPS projection | [Spin-adapted extraction, SC and FIC energies](M4_DMRG_CSF.md), [metric projection on the host or device](M4_MRPT_METRIC.md) | The reported total uses the projected reference. Check CSF threshold and bond dimension independently. |
| MPS one-body properties | [Unrelaxed state densities and transitions](M4_DMRG_DENSITY.md) | Compare revised CAS vectors separately from orthonormalized perturbed states. See the [two-hole test](M4_DMRG_DENSITY.md#a-two-hole-diagnostic) and BLOCK failure controls. |
| MPS active spaces | [Spin-adapted DMRG-CI, SCF and transition RDMs](M4_DMRG.md) with [SC, FIC and QD-NEVPT2](M4_DMRG_NEVPT2.md) | Optional block2 0.5.4 on CPU, orbitals and external contractions on CPU or GPU. The 16-orbital SCF check uses only lower RDMs. Check the reference bond dimension and the Hamiltonian fit independently. |
| Selected active spaces | [Selected CI and CASSCF](M4_SELECTED_CI.md) and [FIC/SC-NEVPT2](M4_SCI_NEVPT2.md) | Requires `selected-ci`. CPU determinant connectivity with optional GPU contractions. Compare [fixed spaces and paired metrics](M4_SCI_AUDIT.md) separately from selection. |
| FIC-DDCI3 | [Energies and unrelaxed densities](M5_FIC_DDCI3.md) on CPU and GPU | State-specific CI on a common CAS reference. Six ORCA energies, independent density controls, and a separate lowest-root option for dissociation. |
| Fully internally contracted models | [FIC-MRCI, CEPA(0), ACPF and AQCC](M5_FIC_MRCI.md), [FIC-NEVPT3, NEVPT4(SD) and higher SD orders](M5_FIC_NEVPT.md), [one-electron properties](M5_FIC_NEVPT_PROPERTIES.md) | [Static relaxation](M5_FIC_NEVPT_RELAX.md) follows an isolated CAS root and optionally canonical RHF or stationary single-state CASSCF orbitals. [Nuclear gradients](M5_FIC_NEVPT_NUCLEAR.md) require either orbital response. Two-electron derivatives are for integrals with eightfold symmetry. The projected FIC space retains more directions than the strongly contracted model. The default fixed-energy recurrence follows the manual. The optional renormalized recurrence is checked against the eigenvalues of an explicit finite matrix. |
| Fitted high-order NEVPT | [Order-resolved energies and response](M5_FIC_NEVPT_RI.md) | Explicit shared fit. Orders 3 through 7 checked against independent determinant expansions and displaced references. |
| Shared external orbitals | [Fixed-orbital diagonal approximation](M5_FIC_NEVPT_SHARED.md) | Select explicitly. Common external rotations can change the diagonal approximation in a degenerate subspace. |
| Shared-diagonal derivatives | [Response of the common axes](M5_FIC_NEVPT_SHARED_RESPONSE.md) | Fixed-reference, SA-CASCI and SA-CASSCF, including fitted integrals. Near-degenerate common axes are rejected. |
| State-averaged CASSCF orbitals | [Order-resolved FIC-NEVPT](M5_FIC_NEVPT_STATE_AVERAGE.md) | Selected root, exact or fitted integrals and explicitly differentiated common orbitals |
| Fitted contracted CI | [RI-FIC-MRCI and DDCI3](M5_FIC_MRCI_RI.md) | Five functionals on five references with independent determinant matrices. Fixed-reference densities. |
| Contracted CI response | [Stationary FIC integral derivatives](M5_FIC_MRCI_RESPONSE.md) | 300 slopes, including raw fitting tensors and changes in the retained projector. Excludes orbital relaxation and Davidson corrections. |
| Relaxed contracted CI | [RHF and CASSCF relaxation](M5_FIC_MRCI_ORBITALS.md) with 230 nuclear directions | Single isolated CAS state and regular subspaces. Davidson shifts are separate. |
| FIC-MRCI+Q | [Davidson correction and weight response](M5_FIC_MRCI_DAVIDSON.md) with 163 energy derivatives | MRCI only, including an isolated root check and conventional and fitted orbital response. |
| State-average FIC response | [Selected roots and energy gaps](M5_FIC_MRCI_STATE_AVERAGE.md) for five models and +Q | Complete determinant controls for exact and fitted integrals with reoptimized orbitals |
| FIC-CI transitions | [Transition densities, dipoles and state interaction](M5_FIC_MRCI_TRANSITIONS.md) | 108 ordered pairs against explicit determinants. Off-diagonal overlaps are retained. Direct QDPT requires orthogonal roots. |
| FIC-NEVPT transition densities | [Finite-order wave functions and SOC](M5_FIC_NEVPT_TRANSITIONS.md) | The input states for spin-orbit mixing must be orthogonal. The energy series differs from the truncated wave function expectation. |
| PT2 transition spin blocks | [Contracted spin tensors](M5_MRPT2_SPIN.md) | 24 complete determinant controls. Also exercised on water with an 8 MB estimator constraint. |
| Spin interaction | [MRPT2 state interactions](M5_MRPT2_SPIN_INTERACTION.md) | 24 independent full determinant controls with Zeeman and dipole matrix elements. |
| Mixed PT2 roots | [Multistate spin tensors](M5_MULTISTATE_PT2_SPIN.md) | 42 determinant comparisons across seven models, exact and fitted integrals, with independently canonicalized active spaces. |
| Direct correlated spin interactions | [FIC-CI](M5_FIC_MRCI_SPIN.md), [projected FIC-CI](M5_FIC_MRCI_SPIN_PROJECTED.md) and [FIC-NEVPT](M5_FIC_NEVPT_SPIN.md) | 42 exact and fitted determinant controls, including nonorthogonal roots. |
| Coupled XMS-CASPT2 spin | [MS-MR amplitudes](M5_MSMR_PT2_SPIN.md) | 18 determinant comparisons across all four density orders, including fitted and shifted models. |
| Projected FIC-CI | [Nonorthogonal model spaces](M5_FIC_MRCI_PROJECTED.md) | Requires a shared Hamiltonian. Twelve explicit five-state calculations check the overlap metric and spin–orbit spectrum. |
| DCD-CAS(2) | [Relaxed properties and nuclear gradients](M5_DCDCAS_GRADIENTS.md) including orbital, CI, residue and pole response | Use exact integrals or a common CASSCF and DCD fit. For isolated roots in one spin block use the anchor for state tracking across displacements. Verify stationarity and the curvature diagnostics. For ORCA state averages read the order-resolved energy table. The final printed energy can be the uncorrected average. |
| Excited states | [TDA Hessians](M3_TDA_HESSIAN.md), [core excitation and ionization derivatives](M3_CVS_GRAD.md), [degenerate clusters](M3_EOM_DEGENERATE.md), [CAS/RAS X-ray transitions](M4_CAS_XRAY_VALIDATION.md) | Track the root or subspace at every displacement. The X-ray calculations use explicit energy and population conventions. No empirical absorption-edge correction is assumed. |
| Orbital X-ray spectra | [SGS-DFT](M3_SGSDFT.md) with SOMF, multipole strengths and resonant RIXS | 14 ORCA cases and independent frame and map checks. The core-hole spectrum is unrelaxed and has no empirical alignment. |
| SOC response | [Restricted TDA and TDHF/TDDFT moments and state interaction](M3_SOC_RESPONSE.md), 27 ORCA 7 projected controls and four SCF phosphorescence comparisons | Full two-electron Breit–Pauli requires vacuum RHF. Weak components differ even when averaged lifetimes agree. Effective charges must be supplied. |
| Open-shell multiplets | [Three UHF/UKS TDA sectors](M3_SOC_MULTIPLETS.md), 21 spin projections checked against a determinant calculation. CPU and CUDA. | Rejects incomplete degenerate groups and excessive spin contamination. Finite spin tolerance changed one CH₂ SOC element by 0.53 cm⁻¹ relative to explicit projection. |
| Spin projection | [Single-angle spin integration](M3_SOC_PROJECTION.md). Signed SOC, E1 and projected Hamiltonian matrices checked against 3003 determinants. | Projection removes spin contamination in the supplied space. CH₂ still differs from FCI by 0.03625 Eh in the expanded singles model. |
| Projected TDA magnetism | [Zeeman, spin and angular momentum tests](M3_SOC_PROJECTED_MAGNETISM.md), independent determinant matrices and finite-field scans on CPU and A100 | Common origin, finite state space and linear electronic Zeeman operator. The SI-TDA approximation differs from CPKS. |
| Direct dipolar interaction | [Rank-two spin coupling including inter-multiplet elements](M3_SOC_PROJECTED_SSC.md), explicit determinants, ORCA and 866-level CPU and GPU checks | The spin density depends on projection. Separate SOC, SSC and joint diagonalization are available. |
| Restricted orbital windows | [Analytic parent gradients and densities](M3_TD_WINDOW_GRAD.md) for TDA or full X/Y, including LR-C-PCM, core windows, frozen orbitals and pair masks | Fixed canonical selection, without localization or derivatives of perturbative corrections. Verify reported gradients against reoptimized energies. |
| Scalar ECP excitation windows | [TeH₂ and TeH₂⁺](M3_TD_WINDOW_ECP_GRAD.md) | 168 native calculations, energy slopes, printed gradients and a diagnostic source test. |
| Scalar ECP excited states | [TDA and full TD gradients](M3_TD_ECP_GRAD.md) | Displaced energies, 18 ORCA controls and a multi-step check of RbH triplet TDA. |
| RHF RI-CIS(D) gradients | [Nuclear gradients and static permanent dipoles](M3_CIS_D_GRAD.md) with independent spin scales, frozen spaces and masks | Isolated conventional RHF CIS parents in vacuum. The matched reference includes the pair correlation energy. Transition moments remain open. |
| Doubles shifts in optical spectra | [Absorption and ECD](M3_DH_TD_STRENGTH.md) for RI-CIS(D) and double hybrids | Parent transition densities, corrected gaps. The native control has 322 roots, of which 312 use matched fits. |
| Linear molecule frequencies | [Rigid-body projection](M3_LINEAR_MODES.md) for rotated geometries | Corrects a lost stretch when the PySCF projection removes six modes from a rank-one geometry. |
| Double-hybrid TD derivatives | [Analytic gradients and dipoles](M3_DH_TD_GRAD.md) of 24 models including frozen lists, pair masks and two transition projections | Conventional RKS and [UKS](M3_UDH_TD_GRAD.md) in vacuum with fitted correlation. Corrected transition strengths are open |
| CIS(D) and double hybrids | [Spin-resolved orbital lists](M3_TD_WINDOWS.md) for response and all four RI doubles terms | Real RHF/UHF CIS or RKS/UKS TDA and full TDDFT, both backends. Independent determinants cover three missing ORCA calculations. [Parent RI-J and RI-JK fits](M3_TD_DF.md) and [singles pair masks](M3_TD_PAIR_MASK.md) are optional. Corrected transition moments remain open. |
| Triplet state gradients | [Vacuum](M3_TRIPLET_GRAD.md) and [LR-C-PCM](M3_TRIPLET_CPCM.md) TDA and full response for conventional RHF/RKS | The full-response extension is for first derivatives. The [ORCA displacement tests](M3_TRIPLET_CPCM_ORCA.md) include a separate [integral reconstruction](M3_TRIPLET_VACUUM_REFERENCE.md). |
| Simplified TD gradients | [sTDA and sTD-DFT](M6_STDA_GRAD.md) with relaxed densities and discarded-pair energy shifts | Fixed local screening decisions and isolated states in vacuum or static C-PCM or COSMO. The external controls use single-point energies and orbital replays. |
| Simplified TD optical response | [Projected PCM transition field and gradient](M6_STDA_OPTICAL.md) with independent AO and displacement checks | Model extension for C-PCM and COSMO. Selection uses the polarized orbitals. Static spectra retain their original definition. |
| Simplified TD with scalar ECPs | [Def2 orbital replay and excited-state gradients](M6_STDA_ECP.md) | Includes five gas-phase molecules, two spin sectors and both models. Canonical-momentum velocity strengths, with near-degenerate groups reported separately. |
| Nonlocal ECP transition current | [Optical multipoles through second order](M3_ECP_CURRENT.md) | Ground-to-excited transitions. Explicit path choice, independent angular projectors and line integration. |
| ECP transient absorption | [Core windows and excited-state pairs](M3_ECP_TRANSIENT.md) on 25 external runs | Explicit shells only. See the IO missing root, the open-shell origin test and the export limitation. |
| ECP plane waves | [Finite-wavelength currents](M3_ECP_WAVE.md) | 71 ground-state lines and 30 transient pairs, with independent endpoint and translation checks. |
| Circularly polarized plane waves | [Finite-wavelength ECD](M3_OPS_ECD.md) | Natural CD on 80 all-electron and 101 scalar ECP transitions. Includes TDA pairs and a stability check for the cation. |
| EOM-CCSD absorption and CD | [Spin-conserving EE spectra](M3_EOM_OPS.md) | Ground and excited initial states, ordered spin densities, determinant and full-CI controls, [ORCA diagnostics](M3_EOM_OPS.md#orca-700-diagnostics) |
| Charge-dependent solvation | [DRACO](M6_DRACO.md) on iSwiG or DROP surfaces with C-PCM, SMD and COSMO | External DRACO 1.0.0 data. Analytic EEQ or [spin-resolved CEH](M6_DRACO_OPEN_CEH.md) with numerical xTB or tblite response. [Analytic Hessian and harmonic IR](M6_DRACO_HESSIAN.md) for equilibrium EEQ conductors on iSwiG surfaces. Use separate numerical terms for CDS and other cavity models. |
| GPU pressure and DRACO Hessians | [Restricted meta-GGA response](M3_RKS_HESSIAN_RESPONSE.md) via the AO kernel on affected GPU4PySCF installations | Electronic and equilibrium solvent terms enter once. Fixed-grid restricted meta-GGA response uses separate device buffers for XC, including DF and common C-PCM settings. |
| Solvated TD gradients | [Singlet and triplet](M3_TD_CPCM.md) and [unrestricted spin-conserving](M3_UTD_CPCM.md) LR-C-PCM gradients, relaxed densities and populations for TDA and full TDHF/TDDFT | Conventional RHF/RKS and UHF/UKS, isolated roots, static or optical response with a common moving cavity. [Point solute potentials](M3_TD_POINT_POTENTIAL.md) are optional for gradients and populations, with [two Gaussian width tables](M3_CPCM_WIDTHS.md). Analytic excited-state Hessians require restricted TDA with native solute integrals. |
| Scalar ECP charges | [Excited-state populations](M3_EXCITED_POPULATION_ECP.md) | Ten ORCA comparisons and local potential derivatives. Matching both Hg ECP exponents and coefficients removes the small basis mismatch. |
| Selected orbital windows | [Restricted TD populations](M3_EXCITED_POPULATION_WINDOW.md) | Local potential derivatives and field energies for valence and core windows. Keep the printed ORCA relaxed population discrepancy separate. |
| Spin-resolved windows | [Unrestricted populations](M3_UTD_POPULATION_WINDOW.md) | NH₂ and TeH₂⁺ with independent local fields, two-step native field slopes and charge and spin diagnostics. |
| Unrestricted TD gradients with windows | [Canonical spin pairs](M3_UTD_WINDOW_GRAD.md) | 84 native NH₂ calculations with root tracking. The printed gradient discrepancy also follows the population source diagnostic. |
| Spin-flip EOM-CCSD | [Left vectors and paired roots](M3_UEOM_SF_LEFT.md) with both residuals for DF-UCCSD on UHF or semicanonical high-spin ROHF, [densities and interstate spectra](M3_UEOM_SF_DENSITY.md), [tracking](M3_UEOM_SF_TRACKING.md), [gradients and relaxed densities](M3_UEOM_SF_GRAD.md), [relaxed charge, spin and natural difference orbitals](M3_UEOM_SF_RELAXED.md) and [optimization](M3_UEOM_SF_SCANNER.md) | Real collinear ΔMₛ = ±1 sectors. Gradients require isolated roots and no frozen virtual orbitals. Optical moments require two roots in one sector. The solver completes observed clusters at the cutoff. Independent starts may be needed for disconnected symmetry sectors. |
| EOM-CCSD(2) derivatives | [Analytic nuclear gradients, relaxed AO densities and dipoles](M3_EOM_CCSD2_GRAD.md) | RHF EE singlets, IP and EA. Compare the same root or [complete cluster and first-order splittings](M3_EOM_CCSD2_DEGENERATE.md) at each geometry. Check the signed change from the MP2 reference. |
| EOM-CCSD(2) | [IP, EA and singlet EE](M3_EOM_CCSD2.md), including [left eigenvectors](M3_EOM_CCSD2_LEFT.md) for conventional or fitted RHF | Paired searches retain the whole degeneracy at a cut. Compare eigenvector subspaces and excitation ranks before comparing root numbers. Transition moments are outside this extension. |
| Thermal nonradiative transitions | [CUDA rate integration](M3_NONRADIATIVE_GPU.md), including vibronic IC in a finite basis | Harmonic golden-rule models. Converge the basis and broadening and inspect the quadrature error for the chosen gap. |
| Vibronic dynamics | [Finite harmonic basis and real-time propagation](M3_IC_DYNAMICS.md) on CPU and GPU, checked against QUANTICS | A local linear model with explicit cutoffs. The TD adapter uses same-spin restricted excited states. A population trace alone does not determine a lifetime. |
| Thermal vibration spectra | [Independent choice of CPU or GPU quadrature](M3_ESD_GPU.md) for absorption, fluorescence, phosphorescence, radiative rates, CD and CPL | Harmonic surfaces with optional linear dipole derivatives. Mode preparation and sublevel averages run on the host. |
| ASA fitting | [Thermal absorption and resonance Raman profiles](M3_ASA_GPU.md) on CPU or GPU | Harmonic surfaces. SciPy fitting and rank assessment stay on the host. |
| RHF ADC(2) populations and tracking | [Doublet components, Dyson orbitals and cross-geometry matching](M3_RADC_CHARGED.md) | Fixed orbitals, full moments. Supply complete groups. This restricted neutral path uses singlets. |
| Verified neutral ADC(2) | [Adaptive windows with physical rank checks](M3_ADC_EE.md) | Canonical gas-phase RHF or UHF. Overlapping groups share one count interval. |
| Triplet EE-ADC(2) | [Spin-odd projection, transitions, densities and gradients](M3_RADC_TRIPLET.md) and [core triplets](M3_RADC_TRIPLET_CVS.md) on CPU and GPU | Real closed-shell RHF. The extra root flags split groups. No spin-orbit interaction. |
| EE-ADC(2) vibrations | [Geometry scans, IR and Herzberg–Teller derivatives](M3_ADC_VIBRATION.md) | Isolated RHF singlets or spin-conserving UHF valence roots. Analytic gradients at displaced geometries. SCF on the host, ADC and response on CPU or GPU. |
| Core-state vibrations | [Core-excited ADC vibrations](M3_ADC_CVS_VIBRATION.md), independent adcc gradients, five stationary points and H/D checks | Isolated core roots and explicit window selection. |
| Quadratic core coupling | [Quadratic core coupling](M3_ADC_CVS_QUADRATIC.md), two HCN K edges, independent determinants and adcc | The selected subspace must remain isolated from outside roots. |
| Local ADC vibronic model | [Parallel transport of excitation labels](M3_ADC_IC.md), determinant controls and three-state formaldehyde dynamics on CPU and A100 | Fixed transport convention, no correlated intermediate-state basis derivative or ground-state nonadiabatic coupling. |
| Complete core response | [RHF](M3_ADC_CVS_RESOLVENT.md) and [UHF](M3_UADC_CVS_RESOLVENT.md) Schur solves, explicit adcc matrices, determinant tests | Includes all intermediates in the selected CVS space. Distinguish final-state truncation, admixed spin and linewidth. |
| Complete valence RIXS | [Singlet RIXS](M3_ADC_RIXS_FINAL_RESOLVENT.md), all valence roots and explicit moments | Resonant contribution at common final linewidth. |
| Open-shell final-state RIXS | [UADC(2) final-state RIXS](M3_UADC_RIXS_FINAL_RESOLVENT.md), explicit determinants and direct adcc controls in two integral representations | Spin preserving only. Resonant term without SOC. |
| Neutral core ADC | [CVS SOC](M3_ADC_CVS_SOC.md), [resonant SOC RIXS](M3_ADC_SOC_RIXS.md), determinant and adcc references, Ar and H₂S | Check absolute core-energy bias, state truncation and interference separately. |
| Solvent electric derivatives | [MOIST electrical response](M3_MOIST_ELECTRIC.md), [variable radii](M6_DRACO_ELECTRIC.md), tightened finite fields and native displacements | Check the field origin, nuclear translation and surface branch. Static equilibrium polarization only. |
| Boundary solvers | [MOIST boundary solvers](M3_MOIST_KRYLOV.md), 228 native gradients plus surface potentials and charge residuals | The streamed path reduces boundary storage. See the remaining gradient workspace limits. |
| Fitted potentials | [Fitted MOIST surface potentials](M3_MOIST_RI_ESP.md), seeded native calculations, independent geometry differences and 30 device replays | The incremental report depends on the supplied starting density. |
| Cavity screening | [MOIST iSwiG screening](M3_MOIST_ISWIG.md), 5246 native points and 8 numerical Hessians | The set of retained points must remain locally constant for derivatives. |
| Fine cavity | [CFC on DROP grids](M3_CFC_DROP.md), 5748 native points, 85 gradient jobs and 11 numerical Hessians | MOIST implicit surfaces only. Original triangulation remains separate. |
| Solvation thermochemistry | [GSOLV thermochemistry](M3_MOIST_GSOLV.md), independent partition functions, two-phase optimizations and low-frequency controls | Both phases use the same ideal-gas standard state. |
| Cavity radii | [MOIST radius tables](M3_MOIST_RADII.md), 704 radii, 6244 matched surface points and 12 numerical Hessians | The charge-independent tables have no implicit radius response. |
| Solvation asymmetry | [Nonlinear SLIC response](M3_MOIST_SLIC.md), 90 native jobs and 11 fourth-order checks of material derivatives | Fixed geometry. Inspect convergence and explicit parameter choices. |
| Electrolytes | [Electrolyte response](M3_MOIST_LPB.md), 142 ORCA jobs, finite differences and five grid levels | Fixed geometry. The zero-salt limit is one-sided in screening. |
| Angular weights | [DROP pruning](M3_DROP_PRUNING.md), 9787 surface points and 41 native gradients | Check point membership across a derivative stencil. |
| Isodensity electric response | [Isodensity electric response](M3_ISODENSITY_ELECTRIC.md), 793 native fields and 23 frequency checks in 13 models | Third derivatives use local numerical differentiation. |
| CEH-v2 charges | [Native CEH-v2](M6_DRACO_NATIVE_CEH.md), 700 tblite single points and 70 ORCA structures | Requires the tblite 0.8.0 tables. The existing CEH backend is unchanged. |
| Solvent geometry response | [OpenCOSMO-RS](M6_COSMORS_GEOMETRY.md), opencosmorspy slopes and [MOIST Hessians](M3_MOIST_HESSIAN.md) with displaced ORCA 7 gradients | Fixed topology. Check surface switches before using a finite displacement. |
| Single-center measurements | [Data fits](M3_ANISO_DATA.md), [finite-field blocks](M3_ANISO_ZEEMAN.md), [ZEEM scans](M3_ANISO_ZEEM_SPECTRUM.md) and [torque](M3_ANISO_TORQUE.md), independent dimers and complete native tables | Resolve exact and avoided crossings. Verify the program input, subprocess exit and field units. |
| Coupled magnetic sites | [POLY_ANISO local data](M3_POLY_ANISO_LOCAL.md), independently perturbed exchange and magnetization | Account for the finite probe field in the local operator table. |
| Coupled-site exchange | [Effective exchange](M3_POLY_ANISO_EXCHANGE.md), 18 native inputs including phase and doublet rotations | Isotropic and antisymmetric pieces require specified local frames. |
| Equivalent magnetic centers | [Magnetic symmetry](M3_POLY_ANISO_SYMMETRY.md), 52 native inputs, independent inversion controls and 97 dipolar tensors | Improper rotations can disagree with the native symmetry shortcut. |
| Magnetocaloric effects | [Magnetocaloric response](M3_ANISO_MAGNETOCALORIC.md), ORCA field tables, Maxwell integrals and measured Gd materials | Equilibrium spin models. Specify lattice and mass normalization for experimental comparisons. |
| Giant-spin models | [Giant-spin spectra](M3_ANISO_GIANT_SPIN.md), native multiplet spectra and Mn₁₂ resonance | Check for states entering from beyond the selected manifold. |
| Reversal paths | [Magnetic reversal paths](M3_MAGRELAX_PATHWAYS.md), 18 repeated native UBAR inputs and kinetic models | A magnetic moment alone does not give a reversal time. |
| Two-phonon rates | [Quadratic spin phonons](M3_MAGRELAX_QUADRATIC.md), a quantized oscillator pair, eight native scaling controls and 54 displacements | Partial modes and finite steps can change the relaxation gap. |
| Field sweeps | [Magnetic hysteresis](M3_MAGRELAX_HYSTERESIS.md), finite-speed loops, pulsed fields and energy balance | V₆ uses a published rate model. |
| Finite phonon reservoirs | [Resonant phonon bottleneck](M3_MAGRELAX_PHONON_BOTTLENECK.md), energy balance, independent integration, isolated equilibrium and V₁₅ doublet limits | A kinetic model for fixed fields. Table I does not reproduce one common fitted constant. |
| Virtual exchange | [Virtual magnetic excitations](M3_POLY_ANISO_VIRTUAL.md), 16 native full spaces and a 1600-state product | Perturbative, requires a separated manifold. |
| Tunnel splitting | [Magnetic tunneling](M3_ANISO_TUNNELING.md), Fe₈, direct propagation and native spin levels | Separate a two-level passage from multilevel propagation. |
| Cluster scattering | [Magnetic neutron scattering](M3_ANISO_INS.md), five native cluster controls and two experimental systems | The scattering cross section is an independent extension. |
| Sublattice response | [Ordered molecular fields](M3_ANISO_WEISS.md), 180 driver versus standalone values, negative feedback and spin-flop controls | The MnF₂ fit overestimates the transition temperature. |
| Periodic dipoles | [Crystal dipole fields](M3_ANISO_DIPOLAR_LATTICE.md), Mn₁₂ crystal fields, MnF₂ modes and folded cells | The dipole-only ordering temperature omits exchange. |
| Magnetic dispersion | [Crystal spin waves](M3_ANISO_SPIN_WAVE.md), local-state and finite-ring checks, MnF₂ doublet splitting of 179.419 μeV | Harmonic theory about a supplied stationary magnetic structure. |
| Field-swept EPR | [Continuous-wave EPR](M3_ANISO_CW_EPR.md), ZEEM frequencies, thermal weights, independent Liouville response and polarization data | Linear equilibrium absorption with user-supplied widths. |
| Hyperfine spectra | [Electron–nuclear EPR](M3_ANISO_HYPERFINE_EPR.md), 31 native inputs, Breit–Rabi levels, hydrogen and nitrogen-vacancy data | Static spin Hamiltonian. Select isotope parameters explicitly. |
| Nuclear resonance | [Pulsed ENDOR](M3_ANISO_ENDOR.md), Si:P at 344.2 mT, two NH₂ isotopologues and independent propagation | Microwave band projection, no relaxation during the pulses. |
| Electron spin echoes | [Spin echo modulation](M3_ANISO_ESEEM.md), projected SOC operators, phase cycles and two ¹⁵N cross peaks | Independent radical sites provide peak coordinates only. |
| DEER | [Pulsed dipolar spectroscopy](M3_ANISO_DEER.md), Fresnel integration, 625 phase cycles and a measured 2 nm distance standard | Molecular spin pairs. The rigid ruler fit assumes a specific background. |
| Spin baths | [Nuclear spin bath](M3_ANISO_NUCLEAR_BATH.md), 416 measured points and an 80-state NH₂ control | Test projection and cluster truncation when the central spin couples strongly. |
| Radical pairs | [Spin-selective radical pairs](M3_ANISO_RADICAL_PAIR.md), 17 nuclear spins, measured traces and independent theoretical curves | The frozen nuclear approximation can reverse the inferred effect of exchange. |
| Muon polarization | [Muon spectroscopy](M3_ANISO_MUSR.md), calcium fluoride and three copper magnets | Check the cluster size and the assumed background before inferring a site. |
| Nuclear quadrupole spectra | [Nuclear quadrupole resonance](M3_NQR_SPECTRA.md), three ORCA inputs, potassium chlorate and sodium nitrite | Select the correct isotope and check the applied field convention. |
| Single-electron DNP | [Solid-effect dynamic nuclear polarization](M3_ANISO_DNP.md), 212 experimental FIDs, laboratory-frame propagation and 1441 molecular frequencies | The single-electron model misses satellite features and requires a frequency offset in the experimental comparison. |
| Cross-effect DNP | [Cross-effect dynamic nuclear polarization](M3_ANISO_CROSS_EFFECT.md), 297 numerical reference points, measured TEMPOL spectra and six molecular profiles | Frequency separation alone cannot uniquely identify the mechanism. |
| Photochemical CIDNP | [Photochemical nuclear polarization](M3_ANISO_CIDNP.md), raw FAD field and NMR archives, 1240 field samples and independent spin propagation | The saved plot scores and complete residuals favor different curves. |
| Ultralow-field spectra | [Zero- and ultralow-field NMR](M3_ANISO_ZULF.md), nine measured and simulated traces and five-spin field ramps | One measured 40 nT line remains unresolved. |
| Triplet ODMR | [Optically detected magnetic resonance](M3_ANISO_ODMR.md), NH tensors, 142 line positions and 12781 withheld data points | Rates and detection windows are experiment specific. |
| Pulsed ODMR | [Pulsed ODMR](M3_ANISO_PULSED_ODMR.md), 24 experimental traces, 727 held-out Ramsey points and a carbon-13 echo limit | Distinguish detuning inferred from the trace from nominal bias fields. |
| Nuclear spin pumping | [Optical nuclear polarization](M3_ANISO_OPTICAL_POLARIZATION.md), nitrogen-14 and nitrogen-15 scans, NH tensors and an independent two-state calculation | A published fit is inconsistent with its stated parameters. Keep modeled signals and traced curves separate. |
| Optical readout | [Optical nuclear free induction](M3_ANISO_OPTICAL_FID.md), deposited photon maps, field scans and gate additivity on CPU and GPU | Published parameter sets and alternative fits are kept separate. Inspect the density positivity check. |
| AC magnetometry | [Finite-pulse magnetometry](M3_ANISO_DD_SENSING.md), 393 published points, pulse timing and an independent NH tensor calculation | Pulse duration can shift the peak and produce harmonics absent in an instantaneous-pulse calculation. |
| Synchronized spin readout | [Synchronized spin readout](M3_ANISO_SEQUENTIAL_READOUT.md), Ghimire spectra, pulse amplitudes, sampling clocks and NH tensor propagation | The reported gain and the first minimum in the supplement differ. Both calibrations are shown. |
| Spin locking | [Spin locking and rotating-frame relaxation](M3_ANISO_SPIN_LOCK.md), Loretz pulse and line shapes, relaxation scans and NH tensors | An inferred field tilt is nonunique. Sparse frequency samples can mask the linewidth. |
| Nuclear polarization | [Hartmann–Hahn exchange](M3_ANISO_HARTMANN_HAHN.md), 858 points from the London figure, direct driven propagation and NH hyperfine controls | The illustrative NH optical model assumes electronic reset. Secular and full propagation predict different peaks. |
| Molecular magnetism | [Projected U-TDA](M3_PROJECTED_SPIN_PHONON.md), [AC susceptibility](M3_AC_MAGNETISM.md), [crystal axes](M3_ANISO_CRYSTAL_AXES.md) and [finite fields](M3_ANISO_XFIE.md) | Distinguish powder, three-axis and single-crystal averages. [ABCC subprocess failure](M3_ANISO_ABCC_ORCA.md) can coexist with normal outer termination. |
| ADC spin–orbit spectra | [Pauli and spin ladder tests](M3_ADC_SOC.md), independent adcc spin-flip controls and 24 ORCA weak lines in the CIS limit | Closed-shell valence roots and effective one-body SOC. Inspect root truncation and interference. |
| Charged ADC(2) vibrations | [Dyson weights, modes and vibrational bands](M3_ADC_ION_VIBRATION.md) for IP, EA and CVS-IP | Isolated roots. Restricted doublet sum or one unrestricted spin channel. No continuum electron or absolute cross section. |
| ADC(2) RIXS | [Coherent resonant amplitudes and spectra](M3_ADC_RIXS.md) on CPU and GPU | Selected neutral core and valence states. Electric dipoles, explicit widths. Interference can depend strongly on the number of retained poles. |
| Vibronic RIXS | [Vibrationally resolved ADC RIXS](M3_ADC_RIXS_VIBRONIC.md), LiH, Holstein oscillators and adcc | Check truncations in both vibrational manifolds. |
| Four-center GPU integrals | [Stable s/p quadrature and signed range separation](M1_ERI_SINGLE_ROOT.md) | MP2 and general occupied-first transforms. Tested against analytic primitives and libcint on GPU4PySCF 1.8.1. |
| GPU integral workspace | [GPU Hermite integrals](M1_ERI_HERMITE.md), 68 Cartesian classes, glycine and four X2C edges | Coulomb s through g with a checked GINT interface. |
| ADC(2) | [Restricted](M1_ADC_PROPERTIES_ECD.md) and [unrestricted](M1_UADC_GPU.md) transition amplitudes, strengths and state densities, [spin-adapted RHF core spectra](M1_RADC_CVS.md), [UHF core ionization and XPS](M1_UADC_CVS.md), [neutral XAS](M1_UADC_XAS.md) and [spin-resolved populations](M3_UADC_POPULATION.md) and optional [correlation fitting](M1_ADC_DF.md) | UHF requires a populated occupied and virtual space in each spin. See the [independent RI-ADC energy and amplitude controls](M1_ADC_RI_CONTROL.md). See the [PySCF 2.13 packed-axis control](M1_UADC_GPU.md#pyscf-2130-packed-axis-ambiguity) for coincident tensor dimensions. [Symmetry and low-root checks](M1_UADC_GPU.md#low-roots-spin-channels-and-degeneracies) compare full subspaces. Above 512 configurations per spin block the finite trial space cannot guarantee completeness. |
| EE-ADC(2) optical spectra | [Both gauges, multipole expansion and plane waves](M3_ADC_OPS.md) on RHF or UHF references | Valence or CVS-EE with full transition moments. Complete degenerate groups share an adjusted origin. Scott et al. Table III differs at published precision. |
| UHF RI-CIS(D) gradients | [Spin-resolved response and dipoles](M3_UCIS_D_GRAD.md) | Isolated spin-conserving roots, conventional HF, vacuum. Keep windows and masks fixed during differentiation. |
| ADC(2) level counts and memory | [Restricted](M1_RADC_LOWEST.md) and [spin-orbital](M1_UADC_COUNT.md) valence and core roots and [AO exchange](M1_ADC_EXCHANGE.md) | Counts exclude unresolved cuts. Both conventional EE solvers keep full moment order by default. Three-virtual blocks and subspaces still need memory. |
| ADC(2) block Lanczos | [ADC(2) block Lanczos](M3_ADC_LANCZOS.md), adcc, projected residuals and 15 native inputs | Neutral roots only. The default algorithm is unchanged. |
| Sequential ADC(2) | [Rootwise ADC(2)](M3_ADC_ROOTWISE.md), adcc, independent root counts, and per-batch checks on 26 native inputs | Hard locking targets the lowest remaining roots. The default is simultaneous. |
| CIS state selection | [CIS-guided ADC(2)](M3_ADC_CIS_HOMING.md), 42 native ADC jobs, independent CIS spectra and complete ADC projections | Character can be shared between states. Inspect the assignment diagnostics. |
| ADC iterations | [CIS updates in ADC](M3_ADC_CIS_UPDATE.md), 44 native jobs, 48 restart cases and 12 adcc comparisons | Check the final root count and residuals even after a normal termination. |
| ADC configurations | [ADC configuration weights](M3_ADC_CONFIGURATIONS.md), 368 determinant roots and 53 native roots | Thresholds and mixing near degeneracies affect line counts. |
| Ionization and attachment | [Charged ADC configurations](M3_ADC_ION_CONFIGURATIONS.md), 544 independent determinant roots and fitted cc-pVDZ controls | Dyson intensities and configuration weights have distinct meanings. |
| Core-excited radicals | [Open-shell core windows](M3_UADC_CVS_EE_WINDOW.md), 836 determinant roots, external adcc spectra and derivative checks | The six native UHF controls produced no ADC roots. |
| Charged ADC | [Charged ADC(2) windows](M3_ADC_CHARGED.md), 443 explicit poles, particle-hole duality and independent fitted windows | 24 native runs terminated abnormally. Their printed roots were excluded. |
| CVS-IP windows | [Core ionization windows](M3_ADC_CVS_IP_WINDOW.md), 356 determinant roots, 336 PySCF roots, 16 derivatives and four K edges | The large X2C examples were verified on CPU and A100. |
| EE-ADC(2) state pairs | [Transient absorption and ECD](M3_ADC_ESA.md) | Neutral states in the same active space and core projector. Include whole clusters. Valence on CPU or GPU, CVS on GPU. |
| Neutral core–valence spectra | [Mixed absorption and XES](M3_ADC_CORE_VALENCE.md) with ground-state contraction and matched spin projections | Disjoint, matched CVS and frozen-core valence spaces. Charged holes excluded |
| Mixed ADC root counts | [Complete ADC core windows](M3_ADC_CORE_WINDOW.md), 486 determinant roots, 498 cutoffs and 76 adcc transitions | The mixed-state count certificate applies to the projected host solver. |
| ADC dipole response | [Dispersive ADC response](M3_ADC_POLARIZABILITY.md), author data for formaldehyde, direct determinants and respondo | The parent is a restricted molecular ground state. |
| Two-photon ADC spectra | [ADC two-photon absorption](M3_ADC_TWO_PHOTON.md), 65 archived states, 250 determinants and same-orbital Gator comparisons | The independent literature geometry is incompletely specified. Absolute strengths for that table remain unresolved. |
| Two-photon dichroism | [ADC two-photon circular dichroism](M3_ADC_TPCD.md), authors’ H₂O₂ calculations, full-space determinant controls and a degenerate chiral H₆ pair | Origin invariance applies to the combined observable. Rounded intensities depend on response convergence. |
| ADC first hyperpolarizability | [ADC first hyperpolarizability](M3_ADC_HYPERPOLARIZABILITY.md), 250 explicitly summed states, finite fields and independent responsefun tensors | Compare damping and signs per frequency leg. Frozen cores affect the last printed digit. |
| ADC light scattering | [ADC elastic and inelastic light scattering](M3_ADC_LIGHT_SCATTERING.md), Gator comparisons, a 65-state archive and differential Rayleigh measurements | Fixed-nuclei H₂ cross sections are about 6–7% below experiment. |
| ADC cubic response | [ADC second hyperpolarizability](M3_ADC_SECOND_HYPERPOLARIZABILITY.md), six responsefun processes, a 65-state Gator control and supplementary water values | Four-decimal input frequencies match the table. Exact wavelengths can change the last displayed digit. |
| ADC vibrational Raman | [ADC vibrational Raman scattering](M3_ADC_RAMAN.md), 39 native vibrational modes and independent Gator and determinant response calculations | The ORCA controls test the vibrational projection. The H₂ spectrum retains the computed harmonic wavenumber. |
| Excited-state tensors | [Excited-state ADC polarizability](M3_ADC_EXCITED_POLARIZABILITY.md), Floquet field tests, a 65-state Gator archive, responsefun and formaldehyde Table III | Root accuracy matters near resonances. Tight and historical tolerances are compared separately. |
| Faraday B response | [ADC Faraday B terms](M3_ADC_MCD_B.md), 65 author states, finite Zeeman fields and large-basis Gator response | Check the sign convention and completeness of the final-state window. |
| Finite-field ADC spectra | [ADC finite-field dichroism](M3_ADC_MCD_FIELD.md), 65 independent weak-field derivatives and unshifted water absorption | An apparently converged absorption band can still have a window-dependent magnetic difference. |
| Degenerate ADC(2) derivatives | [Projected gradients, dipoles and limiting states](M3_ADC_DEGENERATE.md) with complete isolated groups | Real RHF and UHF. Finite-gap derivative couplings and MP ground-state crossings remain open |
| UHF ADC(2) state derivatives | [Relaxed spin densities, gradients and dipoles](M3_UADC_GRAD.md) | Canonical UHF, fixed spaces, all-electron. Isolated states or complete centroids. Conventional derivative contractions include host AO pairs. |
| Restricted ADC(2) state derivatives | [Relaxed densities and gradients](M3_RADC_GRAD.md) for EE, IP, EA, CVS-EE and CVS-IP | RHF states or complete degenerate centroids. Choose the MP2 reference explicitly for comparisons to other CVS conventions |
| Full TD excited-state absorption | [Restricted](M3_TD_ESA.md) and [unrestricted](M3_UTD_ESA.md) quadratic response and unrelaxed controls on CPU and GPU | All orbitals, real spin-conserving transitions, equal multiplicity for restricted references. Near a pole the adiabatic response can diverge |
| Correlated CAS magnetism | [CAS state mixing with scalar energy corrections](M5_CAS_MAGNETIC.md) including QD-NEVPT2, MS-CASPT2 variants and MRCI | Common CAS orbitals and first-order operators. SC and FIC Van Vleck couplings on CPU and GPU. See [numerical degeneracy and the residual ¹D splitting](M5_CAS_MAGNETIC.md#numerical-degeneracy-in-rms-caspt2) for RMS-CASPT2. No CASPT2-K or MRPT2-RE. |
| Solution NMR | [GIAO, orbital and natural shielding, NICS and spin couplings](M3_NMR_CPCM.md) with Gaussian or point solute potentials, CPU and GPU | Real HF and KS references. The unrestricted longitudinal spin response carries the total first-order density into the reaction field. |
| Gaussian dielectric models | [Magnetic properties](M3_MAGNETIC_DIELECTRICS.md) and [EPR](M3_EPR_RESPONSE.md) | Equilibrium COSMO, IEF-PCM and SS(V)PE, checked against independent finite fields. |
| Fitted SCF | [Shielding and NICS](M3_NMR.md#fitted-and-finite-moment-shieldings), [spin couplings](M3_NMR.md#finite-magnetic-moments-and-fitted-scf), [one electron](M3_NMR.md#one-electron-references) and [EPR](M3_EPR_RESPONSE.md#fitted-london-g) | See the [A100 odd exchange check](M3_EPR_RESPONSE.md#fitted-exchange-for-antisymmetric-densities) |
| GPU UHF and UKS | [Fitted UKS shielding](M3_NMR.md#gpu-uhf-and-uks-class) | An isolated induced-response test reproduces a 375 ppm error in the former UHF driver. Independent complex fields check the fix. |
| Current-dependent magnetic response | [Meta-GGA g and hyperfine](M3_EPR_RESPONSE.md#meta-gga-current) | Complex-field XC energy and direct SCF controls in both GIAO and common-origin gauges |
| NMR | [Orbital contributions](M3_NMR.md#division-over-orbitals), [thermal spin response](M3_PNMR.md), [coupled spectra and isotope fractions](M3_NMR_SPECTRUM.md) | One spin-bearing isotope per element and independent labels. Heteronuclear secular approximation. Complete homonuclear spin coupling within each retained cluster. |
| Nuclear relaxation | [Paramagnetic nuclear relaxation](M3_PNMR_RELAXATION.md), full density-matrix resolvents, radial diffusion and two Gd complexes | Weak coupling. Central solution-model predictions are 8% and 15% high. |
| Mössbauer relaxation | [Dynamic iron spectra](M3_MOSSBAUER_DYNAMICS.md), Fe₁₃ at six temperatures and a time-domain check | Classical electronic jumps. A weak low-temperature feature remains unresolved. |
| Nuclear isotopes | [Magnetic isotopes](M3_NUCLEAR_ISOTOPES.md), 323 nuclear records, explicit H/D, C, N and O controls | Magnetic parameters are separate from dynamical masses. |
| Electric and magnetic response | [Velocity gauges](M3_VELOCITY_RESPONSE.md), [hyperfine and EFG derivatives](M3_EFG_HFC_GRAD.md), [scalar-relativistic spin derivatives](M6_MAGNETIC_PC_GRAD.md), [electric and spectral response with picture change](M6_ELECTRIC_PC_GRAD.md), [equilibrium PCM](M6_SCALAR_PCM_GRAD.md), [scalar point potentials](M6_SCALAR_POINT_POTENTIAL.md), [Kramers gauge term](M5_KRAMERS_GAUGE.md), [anisotropy](M3_ANISO.md) and [relaxation](M3_MAGRELAX.md) | The electron-pair gauge term is optional. The relaxation model uses harmonic modes, linear spin–phonon coupling and a secular approximation. |
| Dynamic polarizability | [RI-J and RI-JK controls](M3_VELOCITY_RESPONSE.md#fitted-response), [optional spin currents](M3_VELOCITY_RESPONSE.md#optional-meta-gga-current) | Independent spectral expansion and complex fields for length, velocity and mixed gauges |
| Three-shell absorption | [E1 and E2 lines and polarized spectra](M4_AILFT_INTENSITIES.md) | One coupled block, fixed origin. Compare degenerate manifolds. The native tests use RAS transition moments at common orbitals. |
| Three-shell orbital optimization | [State averages and analytic curvature](M4_AILFT_ORBITAL.md) | Supply the parent orbitals, shells, rotations and root set. A negative curvature can signal symmetry breaking. [Native full-block controls](M4_AILFT_CAHF.md) check the trace at fixed orbitals. |
| Ligand fields | [Single-shell AILFT](M4_AILFT.md), [two shells and extended spaces](M4_AILFT_SHELLS.md), [fixed three-shell fits and CI](M4_AILFT_THREE.md), [three-shell spin-orbit spectra and fits](M4_AILFT_THREE_SOC.md) | Check the spin and spatial subspaces before fitting. The three-shell solver keeps the physical dd monopole. Some ORCA spin-free jobs stop after the CI roots. See the independent Kramers tests before comparing SOC. Published tables can constrain Slater parameters differently from a free fit. |
| Multistate ligand fields | [Coupled effective Hamiltonians](M4_AILFT_MULTISTATE.md) | Exact or fitted integrals and spin-free X2C, complete spin sectors in one, two or three shells. The underlying QD root dependence remains. |
| Exchange coupling | [Pair decomposition, network fits and recomposition](M3_EXCHANGE_ANALYSIS.md) | The two-center projection follows ORCA 7 section 5.29. The published multicenter recomposition applies to spin-½ centers. For higher spins, the network definition is specific to Electrolites. |
| Natural populations and shieldings | [NAO, NPA, NBO, NLMO and deletion](M3_NBO.md) plus [GIAO contributions](M3_NCS.md) | CPU partition of CPU or GPU references. No external NBO binary used. Formaldehyde O xx contributions still differ by 11.0–12.5 ppm from the 1997 example. |
| FILE47 archive import | [NBO archive import](M3_NBO_ARCHIVE.md), seven Psi4 files and 83 ORCA exports through two converter builds | Check both spin spectra before using energies from Molden2AIM. Commercial GenNBO was unavailable. |
| Iron spectra and atomic populations | [Mössbauer calibration](M3_MOSSBAUER_WATER.md), [spectrum derivatives](M3_MOSSBAUER_GRAD.md), [heavy-atom Hirshfeld](M3_HIRSHFELD_HEAVY.md) and [MBIS](M3_MBIS_ECP.md) | Check calibration family, basis, PCM, electronic state and auxiliary Coulomb fit. The 109 Hirshfeld profiles cover atomic numbers 1–105 and 109–112. |
| Valence populations | [Neutral ECP reference atoms](M3_HIRSHFELD_VALENCE.md), 50 atomic references, 14 molecules and nine numerical basis controls | The nine missing ORCA profiles use an alternative reference model with an explicit warning. |
| Valence atomic polarizabilities | [Scalar ECP decompositions](M3_ATOMIC_RESPONSE_ECP.md) | Eighteen molecular calculations and six localized probes separate integration accuracy from signed partition weights. |
| Electrostatic charges | [CHELPG charges](M3_CHELPG.md), 236 exclusion probes and 49 ORCA molecular grids | BW is restricted to H through Ar. Check the orientation of degenerate open shells. |
| RESP charges | [Restrained electrostatic charges](M3_RESP.md), 72 native jobs, 48 orientation controls and ten AmberTools fits | The native dipole solver fails for some orientations of LiF. Restraint strengths depend on sampling. |
| Frontier populations | [Frontier orbital populations](M3_FRONTIER.md), 67 independent SCF controls and 16 transition-metal exports | Single orbitals can rotate. In ROHF, a printed LUMO can carry a partial or single occupation. |
| Local dispersion | [DID, atomic LED/HFLD, VV10 and cube output](M3_ADLD_DID.md), [open-shell QRO choices](HFLD_QRO.md), [single-SOMO HFLD](HFLD_NEV.md) | The default uses spin-average QROs. Compare the optional spin blocks at fixed thresholds. TightPNO and individual VV10 atomic values still differ. |
| Fragment analysis | [Double-hybrid EDA](M3_EDA_DH.md), [RI-MP2 in a PCM field](M3_SOLVENT_CORR.md), [D3/D4 atomic dispersion](M3_ADLD.md) | The reaction field is the SCF reference field. CCSD solvent response is outside this comparison. The local dispersion tests are listed separately. |
| Fragment relaxation | [EDA fragment optimization](M3_EDA_PREPARATION.md), 141 native records, 21 adduct calculations under both counterpoise choices and CPU and A100 gradients | Use a fresh native gradient at the final coordinates. Supply relaxed double hybrids and maximum-overlap states explicitly. |
| NOCV channels | [EDA fragment populations](M3_EDA_CHANNELS.md), 102 native records, four parser controls, ECPs, signed spins and degenerate rotations | Explicit third-fragment inputs were rejected. The independent multi-ligand checks preserve the native open-shell endpoint discrepancy. |
| Ghost grids | [Counterpoise angular grids](M3_EDA_GHOST_GRID.md), twelve density replays, radial tests and three orientations of the Li tricarbonyl ligand | Converge the separate electrostatic term. A higher pruned level can leave a directional error near a ghost. |
| Charge displacement | [Directional charge displacement](M3_EDA_DISPLACEMENT.md), 60 native NOCV grids, oblique-plane quadrature, analytic moments and eight A100 calculations | The line search returns each resolved crossing. Scalar ECPs can give extra roots near the core. |
| Moving EDA boundaries | [Vibrating fragment boundaries](M3_EDA_BOUNDARY_MOTION.md), 12 displaced HF and PBE comparisons including moving ghost centers and three simultaneous roots | Vacuum SCF deformation at resolved simple crossings. See the NOCV group response for isolated pairs and clusters. |
| Pauli and orbital response | [Moving planes](M3_EDA_MOTION.md), 20 independent four-point derivatives including empty spin blocks, moving ghosts and repeated overlap eigenvalues | Vacuum SCF with point nuclei or scalar ECPs. The projected densities and charge derivatives are on the host. |
| NOCV group response | [Paired electron flow](M3_EDA_SUBSPACE_MOTION.md), 18 independently displaced systems and settings, and a splitting degenerate cluster | A group must stay isolated. Omitted pairs and density changes in the null space remain in the residual. |
| Valence profiles with ECPs | [Scalar potential derivatives](M3_EDA_ECP_MOTION.md) for NaH, Na₂, Au⁺–CO, Ag⁺–CO and two XeF₂ core choices | Vacuum HF and KS. Effective charges, explicit electrons and resolved simple roots. The extra inner crossing can be a property of the pseudodensity. |
| Vibrational charge transport | [Vibrational charge displacement](M3_DISPLACEMENT_MOTION.md), 35 native RHF jobs, independent plane quadrature, polar tensors, normal modes, displaced RKB checks, [co-rotating light](M3_DISPLACEMENT_MOTION.md#moving-incident-polarization) and [direct regional quadrature](M3_DISPLACEMENT_MOTION.md#electronic-moments-between-planes) | A signed displacement derivative depends on the mode convention and frame. Only the total dipole includes the ions. |
| Coulomb-fitted charge motion | [RI-J and direct exchange](M3_DISPLACEMENT_MOTION.md#fitted-coulomb-and-direct-exchange) | Includes moving coordinates and fragment response, with and without ghost functions. |

## Reproducing the checks

Run from the repository root. Set `TMPDIR` and `PYSCF_TMPDIR` to the
same writable scratch directory. The compiled tests use the
`selected-ci` extra. The following commands exercise small independent
controls. Some tests require an actual CUDA device.

```bash
export PYTHONPATH="$PWD"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m pytest -q -rs tests/test_pressure*.py tests/test_cavity_terms.py tests/test_moist*.py
python -m benchmarks.pressure_hessian --case water_rhf_pv --surface DROP
python -m benchmarks.pressure_shift --gpu --check-denominator
python -m benchmarks.pressure_grid_control
python -m pytest -q -rs tests/test_dlpno_nev_doublet.py
python -m pytest -q -rs tests/test_dlpno_cc_conventions.py tests/test_dlpno_led*.py tests/test_hfld*.py
python -m pytest -q -rs tests/test_dlpno_fragment*.py tests/test_fic_nevpt*.py
python -m benchmarks.dlpno_fragment_gradient gross
python -m benchmarks.dlpno_fragment_gradient ccsd
python -m benchmarks.dlpno_fragment_open nh2 --kind qro --qro-fock spin_blocks --driver gpu --singles
python -m benchmarks.fic_nevpt_relax --solver-control
python -m benchmarks.fic_nevpt_core
python -m benchmarks.fic_nevpt_nuclear
python -m benchmarks.fic_nevpt_nuclear_orca --resolve
python -m benchmarks.fic_nevpt_eri
python -m pytest -q -rs tests/test_magnetizability*.py tests/test_magnetic_pcm*.py tests/test_magnetic_ecp*.py tests/test_spin_rotation_pcm.py
python -m benchmarks.spin_rotation_pcm --tensors
python -m benchmarks.magnetizability_ecp
python -m pytest -q -rs tests/test_dso_radial.py tests/test_nmr_pcm*.py tests/test_nmr_j_pcm.py
python -m benchmarks.nmr_pcm benzene-pbe0 benzene-cam-b3lyp
python -m benchmarks.nmr_j_pcm water-hf nh2-hf --diagnose
python -m benchmarks.magnetizability_pcm h2o2_camb3lyp h2o2_camb3lyp_shift --diagnose
python -m pytest -q -rs tests/test_cas_pcm*.py
python -m benchmarks.cas_pcm_symmetry --orders 17 29
python -m pytest -q -rs tests/test_eom_ccsd2_grad*.py tests/test_eom_ccsd2_degenerate*.py
python -m benchmarks.eom_ccsd2_grad --gpu
python -m benchmarks.eom_ccsd2_grad_orca
python -m benchmarks.eom_ccsd2_degenerate --gpu --dz
python -m benchmarks.eom_ccsd2_degenerate_orca
python -m pytest -q -rs tests/test_eom_ccsd2_left*.py
python tests/test_eom_ccsd2_gpu.py
python -m benchmarks.eom_ccsd2_left_nitrogen
python -m pytest -q -rs tests/test_triplet_cpcm*.py tests/test_triplet_vacuum_reference.py
python -m benchmarks.triplet_cpcm_orca
python -m benchmarks.triplet_vacuum_reference --full
python -m pytest -q -rs tests/test_uadc_inputs.py tests/test_uadc_gpu.py
python -m pytest -q -rs tests/test_uadc_cvs.py tests/test_uadc_cvs_gpu.py
python -m benchmarks.uadc_cvs
python -m benchmarks.uadc --axis-only
python -m benchmarks.uadc_roots
python -m benchmarks.uadc_roots --iterative
python -m pytest -q -rs tests/test_sgsdft.py
python -m benchmarks.sgsdft_controls
python -m benchmarks.sgsdft_map
python -m pytest -q -rs tests/test_soc_response.py tests/test_rocis_soc_gpu.py
python -m pytest -q -rs tests/test_soc_multiplets.py tests/test_soc_projection.py
python -m benchmarks.soc_projection
python -m pytest -q -rs tests/test_soc_magnetism.py tests/test_adc_ic*.py
python tests/test_soc_td.py
python -m benchmarks.soc_response
python -m benchmarks.soc_formaldehyde
python -m benchmarks.soc_hobr_roots
python -m pytest -q -rs tests/test_petite*.py tests/test_symmetry*.py
python -m benchmarks.symmetry_orca --petite --gpu
python -m pytest -q -rs tests/test_scaled_zora.py tests/test_scalar_rel.py
python -m pytest -q -rs tests/test_trah.py tests/test_csf_rohf.py tests/test_csf_cepa0.py
python -m pytest -q -rs tests/test_csf_ropt2*.py tests/test_csf_projection.py
python -m benchmarks.csf_ropt2_analytic --gpu
python -m benchmarks.csf_ropt2_analytic --blocked --full-fd
python -m benchmarks.csf_ropt2_analytic --gpu --refine-hno
python -m benchmarks.csf_ropt2_blocked --gpu --ri
python -m pytest -q -rs tests/test_smartscf.py tests/test_smartscf_gpu.py
python -m benchmarks.smartscf_orca
python -m pytest -q -rs tests/test_nbo.py tests/test_ncs.py
python -m benchmarks.ncs_audit
python -m pytest -q -rs tests/test_magnetic_pc.py tests/test_magnetic_pc_gpu.py
python -m benchmarks.magnetic_pc
python -m pytest -q -rs tests/test_magnetic_pc_grad.py tests/test_magnetic_pc_grad_gpu.py
python -m benchmarks.magnetic_pc_grad
python -m pytest -q -rs tests/test_nuclear_response.py tests/test_electric_pc_grad*.py
python -m benchmarks.electric_pc_grad --gpu --spectra
python -m pytest -q tests/test_magnetic_pc_sandhoefer.py
python -m benchmarks.magnetic_pc_sandhoefer
python -m pytest -q -rs tests/test_dkh_hfc*.py tests/test_dkh_operator_grad.py tests/test_dkh_noc_audit.py
python -m benchmarks.dkh_noc_audit
python -m benchmarks.dkh_operator_grad
python -m benchmarks.dkh_hfc_grad
python -m benchmarks.dkh_hfc_grad_orca --predict
python -m benchmarks.dkh_hfc
python -m benchmarks.dkh_hfc_field
python -m benchmarks.dkh_hfc_orca
python -m pytest -q -rs tests/test_ueom_sf_tracking.py tests/test_ueom_sf_tracking_gpu.py
python -m benchmarks.ueom_sf_tracking
python -m pytest -q -rs tests/test_ueom_sf_relaxed.py tests/test_ueom_sf_relaxed_gpu.py
python -m benchmarks.ueom_sf_relaxed --gpu benchmarks/data/ueom_sf_relaxed_pyscf.json
python -m pytest -q -rs tests/test_cpcm_widths.py tests/test_cpcm_widths_gpu.py
python -m benchmarks.cpcm_born --scf
python -m benchmarks.cpcm_widths --iron
python -m pytest -q -rs tests/test_fic_ddci3.py tests/test_fic_nevpt_properties*.py
python -m benchmarks.fic_ddci3
python -m benchmarks.fic_ddci3 --gpu
python -m pytest -q -rs tests/test_fic_mrci.py tests/test_fic_nevpt.py tests/test_fic_models_gpu.py
python -m pytest -q -rs tests/test_fic_nevpt_properties.py tests/test_fic_nevpt_properties_gpu.py
python -m benchmarks.fic_nevpt_field
python -m benchmarks.fic_nevpt_properties --gpu
python -m pytest -q -rs tests/test_mrci.py tests/test_dlpno_nevpt2.py tests/test_ops.py
python -m pytest -q -rs tests/test_pccsd.py tests/test_cc_family.py tests/test_cc_family_grad.py
python -m benchmarks.pccsd_audit
python -m pytest -q -rs tests/test_mp5.py tests/test_ccsdtq.py tests/test_ccsdtq_gpu.py
python -m pytest -q -rs tests/test_cc_triples.py tests/test_projected_triples.py
python -m benchmarks.projected_triples --gpu
python -m pytest -q -rs tests/test_cc_pcm.py
python -m pytest -q -rs tests/test_cc2_response.py
python -m pytest -q -rs tests/test_ccsd_slopes{,_gpu}.py
python -m pytest -q -rs tests/test_cc_polarizability{,_gpu}.py
python -m benchmarks.ccsd_damping
python -m pytest -q -rs tests/test_{cc2_grad,projected_response,vpt2_restart,rotor_distortion,watson}.py
python -m benchmarks.watson --scf
python -m benchmarks.cc2_grad --gpu
python -m pytest -q -rs tests/test_projected_grad.py tests/test_projected_krylov.py tests/test_projected_approx_grad.py
python -m benchmarks.projected_approx_grad --null --cases water h6_plus
python -m benchmarks.projected_grad --approx --gpu --finite --cases water nh2_rohf h6_plus
python -m benchmarks.projected_krylov --gpu --finite --cases water_631g --methods ccsdtq --memory 21800
python -m benchmarks.projected_grad --gpu --finite --cases h6 h6_plus water nh2_rohf
python -m pytest -q -rs tests/test_projected_quadratic.py
python -m benchmarks.projected_quadratic --gpu --reference --finite --cases nh2_rohf h6 --auxbasis def2-svp-ri
python -m benchmarks.projected_response --gpu --finite --cases h4 nh2 nh2_rohf h6
python -m benchmarks.projected_properties_orca --gpu
python -m benchmarks.cc2_response --dense --finite --poles
python -m benchmarks.cc_pcm --gpu
python -m benchmarks.cc_pcm --finite nh2 --gpu
python -m pytest -q -rs tests/test_rpa.py tests/test_rpa_pcm*.py tests/test_rpa_grid_gpu.py
python -m benchmarks.rpa_pcm --replay
python -m benchmarks.rpa_pcm_grid --case "water PBE"
python -m benchmarks.rpa_pcm_grid --replay smd --grid 140 974 --fd
python -m pytest -q -rs tests/test_adld*.py tests/test_hfld*.py tests/test_dlpno_led*.py
python -m benchmarks.adld_did --gpu --qro-fock spin_blocks oh2 toh
python -m benchmarks.adld_vv10 --gpu --level 3
python -m benchmarks.hfld_nev water_oh_fixed weak normal_loose weakonly --backend gpu
python -m pytest -q -rs tests/test_eda_dh.py tests/test_solvent_corr.py
python -m pytest -q -rs tests/test_ailft*.py tests/test_exchange_analysis*.py
python -m benchmarks.ailft_intensities --molecule --gpu
python -m benchmarks.ailft_orbital --gpu --extended
python -m benchmarks.ailft_three_soc --gpu
python -m pytest -q -rs tests/test_aniso.py tests/test_magrelax.py tests/test_cas_xray.py
python -m pytest -q -rs tests/test_cas_magnetic.py tests/test_fic_nevpt2_host.py tests/test_qd_nevpt2_host.py
python tests/test_mrpt2_multistate.py
python -m benchmarks.cas_magnetic cpu --coverage
python -m benchmarks.cas_magnetic_ac0
python -m pytest -q -rs tests/test_dcdcas_df_gradient.py tests/test_dcdcas_excited.py
python -m benchmarks.dcdcas_gradient_orca --ri --root 1
python -m pytest -q -rs tests/test_oodh*.py
python -m benchmarks.oodh_orca
python -m benchmarks.oodh --oxygen --gpu --finite
python -m pytest -q -rs tests/test_regmp2_*.py tests/test_oomp2*.py
python -m benchmarks.oomp2_regularization
python -m benchmarks.regmp2_kappa
python -m benchmarks.regmp2_response
python -m benchmarks.regmp2_rohf
python -m benchmarks.oomp2_rohf
python -m benchmarks.oomp2_rohf_response --fit --core --cases nh2 o2
python -m pytest -q -rs tests/test_ct_mcpdft_gradient*.py tests/test_ct_mcpdft_df*.py tests/test_ct_mcpdft_ci*.py
python -m pytest -q -rs tests/test_dlpno_fragment_ucc.py
# Install the optional block2 worker to run the MPS cases.
python -m pytest -q -rs tests/test_dmrg.py tests/test_dmrg_orbitals.py tests/test_dmrg_nevpt2.py
python -m benchmarks.dmrg_nevpt2
python -m pytest -q -rs tests/test_dmrg_density.py tests/test_nevpt2_density.py
python -m benchmarks.dmrg_density
python -m benchmarks.dmrg_nevpt2 --full-ci
python -m pytest -q -rs tests/test_dmrg_csf.py tests/test_mrpt_metric.py
python -m benchmarks.dmrg_csf --gpu --cutoffs .003 .0001 .00003 .00001
python -m pytest -q -rs tests/test_selected_ci.py tests/test_sci_nevpt2.py
python -m pytest -q -rs tests/test_caspt2k.py tests/test_qd_nevpt2_host.py tests/test_fic_nevpt2_host.py
python -m benchmarks.caspt2k_reference
python -m benchmarks.caspt2k_reference --gpu
python -m benchmarks.caspt2k
python -m pytest -q -rs tests/test_ormas*.py tests/test_frozen_core.py tests/test_fic_mrci_curves.py
python -m benchmarks.fic_mrci_curves
python -m benchmarks.sci_audit selection
python -m benchmarks.sci_audit metric
python -m benchmarks.sci_audit gpu
OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3 MKL_NUM_THREADS=3 python -m benchmarks.cas_magnetic_rms
python -m pytest -q -rs tests/test_pnmr.py tests/test_nmr_response*.py tests/test_nmr_spectrum*.py
python -m benchmarks.nmr_ab
python -m pytest -q -rs tests/test_cosmors*.py
python -m benchmarks.cosmors_response --gpu
python -m benchmarks.cosmors_conformers --gpu
python -m benchmarks.cosmors --gpu "acetone in water" "methanol in water"
python -m pytest -q -rs tests/test_x2c_mean_field*.py tests/test_x2c_magnetic_response*.py
python -m benchmarks.x2c_mean_field --oh-rotation
python -m pytest -q -rs tests/test_x2c_spinor*.py
python -m benchmarks.x2c_spinor --scan
python -m benchmarks.x2c_spinor --stabilize --label oh
python -m pytest -q -rs tests/test_spinor_doublet*.py
python -m benchmarks.spinor_doublet --atom 54 --gpu
python -m pytest -q -rs tests/test_spinor_london*.py
python -m benchmarks.spinor_london --label b --gpu
python -m pytest -q -rs tests/test_{cosmors_geometry,moist_hessian,adc_cvs_soc,adc_soc_rixs}*.py
python -m pytest -q -rs tests/test_{magrelax_ac,aniso_crystal,aniso_xfie,soc_phonon}.py
python -m pytest -q -rs tests/test_noci_london*.py tests/test_spinor_{response,quadratic,raman,hessian}*.py
python -m benchmarks.noci_london --exact
python -m benchmarks.spinor_hessian --physical --dhf
python -m benchmarks.spinor_hessian_water
python -m pytest -q -rs tests/test_spinor_noci*.py tests/test_adc_soc*.py tests/test_soc_projected_ssc.py
python -m pytest -q -rs tests/test_adc_ion*.py tests/test_stda_grad*.py
python -m pytest -q -rs tests/test_draco*.py
# The molecular comparison below needs the optional DRACO 1.0.0 archive.
python -m benchmarks.draco_compare --matched --controls
python -m pytest -q -rs tests/test_ccsd_f12.py tests/test_uccsd_f12.py
python -m benchmarks.uccsd_f12
python -m benchmarks.ccsd_f12 --gpu
python -m pytest -q -rs tests/test_dlpno_{ccsd_f12,f12,fock_frame,degenerate}.py
python -m pytest -q -rs tests/test_dlpno_{dipole_bound,distant_pairs,distant_orca}.py
python -m benchmarks.dlpno_fock --molecule bh3 ch3 --complete --rotate --slope
python -m benchmarks.dlpno_distant_audit --gpu
python -m benchmarks.dlpno_ccsd_f12 --gpu
python -m pytest -q -rs tests/test_{udlpno_f12,dlpno_null_pao,dlpno_local_boys,dlpno_all_alpha}.py
python -m benchmarks.udlpno_f12 --gpu ch_quartet h3_rohf h4_rohf h5_quartet
python -m pytest -q -rs tests/test_vibrational_average.py tests/test_vibrational_resonance.py tests/test_vibrational_rotor.py
python -m pytest -q -rs tests/test_rotor_spin.py tests/test_rotor_pair.py
python -m benchmarks.vibrational_rotor hf hdo df --gpu
python -m benchmarks.vibrational_average_orca --verify
python -m pytest -q -rs tests/test_mp2_magnetic.py tests/test_mp2_polar.py tests/test_mp2_dynamic.py tests/test_dh_dynamic.py
python -m benchmarks.mp2_magnetic
python -m benchmarks.mp2_magnetic --dh
python -m benchmarks.mp2_magnetic_diagnostics h2co-b2plyp --grid 120 770
python -m benchmarks.mp2_magnetic_noc
python -m pytest -q -rs tests/test_cc_magnetic*.py tests/test_cc_transverse.py tests/test_cc_soc_zfs.py
python -m benchmarks.cc_soc_zfs --fields
python -m pytest -q -rs tests/test_dlpno_fragment_triples.py tests/test_dlpno_fragment_utriples.py
python -m pytest -q -rs tests/test_casscf_ramsey.py tests/test_cas_srdft_roots*.py
python -m pytest -q -rs tests/test_dlpno_fragment_field*.py
python -m pytest -q -rs tests/test_cas_ramsey.py tests/test_dlpno_ucc_empty.py
python -m benchmarks.cas_ramsey --fields
python -m benchmarks.cc_longitudinal
python -m benchmarks.cc_transverse --compare-fci
python -m benchmarks.cc_magnetic nh-j-631g nh2-j-631g ch2-j-631g
python -m benchmarks.cc_magnetic_origins --verify
python -m benchmarks.cc_magnetic water-j-all n2-j-all
python -m pytest -q -rs tests/test_cim.py tests/test_cim_exact.py tests/test_cim_orbitals.py
python -m pytest -q -rs tests/test_ucim{,_cc}.py
python -m pytest -q -rs tests/test_ucim_{dlpno,pno_cc,pno_triples}.py
python -m pytest -q -rs tests/test_rotor_lte.py tests/test_cc2_mcd*.py
python -m benchmarks.rotor_lte --water --scf
python -m pytest -q -rs tests/test_rotor_{profile,transmission}.py
python -m benchmarks.rotor_profile --gpu --water
python -m pytest -q -rs tests/test_ccsd_mcd*.py tests/test_cim_{cc,triples}_grad.py tests/test_cim_cc_grad_orca.py
python -m benchmarks.ccsd_mcd --finite --poles --verdet
python -m benchmarks.cc2_mcd --finite --poles
python -m pytest -q -rs tests/test_ccsd_quadratic*.py tests/test_rotor_lines.py tests/test_cim_grad.py tests/test_ucim_grad.py
python -m pytest -q -rs tests/test_cc2_quadratic*.py
python -m benchmarks.cc2_quadratic --dense h4 water nh2 ch2 --fields --slopes
python -m benchmarks.rotor_band --vpt2 --gpu
python -m benchmarks.ccsd_quadratic --determinants
python -m benchmarks.ccsd_quadratic_water --gpu --yz 1.450286023505892 1.0876697305037901
python -m benchmarks.ucim_fit
python -m benchmarks.cim scan --system ice3 --distance 2.5 3.5 5.5
python -m benchmarks.cim cc
python -m pytest -q -rs tests/test_dlpno_spin_field.py tests/test_dlpno_hfc*.py
python -m benchmarks.dlpno_hfc_fields
python -m benchmarks.dlpno_hfc_projection
python -m pytest -q -rs tests/test_dlpno_open_ccsd_upload.py tests/test_dlpno_open_ccsd_fused.py
python -m pytest -q -rs tests/test_dlpno_ump2.py
python -m benchmarks.dlpno_ump2_audit --screen --energies
python -m pytest -q -rs tests/test_cosx.py tests/test_cosx_variational.py tests/test_cosx_mp2.py tests/test_cosx_orca_diagnostics.py
python -m pytest -q -rs tests/test_composite_3c.py tests/test_3c_overlap.py tests/test_hse_3c.py
python -m benchmarks.hse_3c --gpu --gradient --benzene 3
python -m benchmarks.composite_3c_pairs
python -m benchmarks.composite_3c_gradient
python -m pytest -q -rs tests/test_vpt2.py tests/test_harmonic_modes.py tests/test_nearir_xtb.py
python -m benchmarks.vpt2
python -m benchmarks.vpt2_zpe
python tests/test_qdpt.py
python tests/test_features.py
```

Run standalone scripts separately. Some older tests execute on import
and exit the interpreter. Collecting those files in a single pytest call
can end a run before the other tests start. For fourth derivatives of
the exchange-correlation functional, use the matching CPU Libxc described
in [the TDA Hessian guide](M3_TDA_HESSIAN_XC.md). Run the CUDA controls
with the corresponding GPU4PySCF libraries.

The [discrepancy log](ORCA7_DISCREPANCIES.md) gives numerical evidence
and distinguishes program output, manual conventions and printed tables.
For example, the [CoH₂ analysis](M3_ANISO.md) separates the operator
expansion from the final conversion of the reported coefficients. The
[Fe Kβ comparison](M4_CAS_XRAY_VALIDATION.md) reproduces the effect of
changing initial populations with the very same lines.
