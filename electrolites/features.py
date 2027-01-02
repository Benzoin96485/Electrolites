"""The interface for features Electrolites *adds* to GPU4PySCF.

Every module listed in ``electrolites.MODULES`` *replaces* a GPU4PySCF entry
point, and ``_TARGETS`` names the attribute it overwrites, so a GPU4PySCF
whose API moved fails loudly before anything is patched.  A feature that
GPU4PySCF does not have at all -- stability analysis, CCSD(T), CASSCF, COSX,
… (`docs/FEATURE_TARGETS_PYSCF_2.13.md`) -- needs the inverse check: the
attribute it provides must be **absent** upstream (missing, ``None`` or
``NotImplemented``), so that the day GPU4PySCF ships its own version this
repository notices instead of silently shadowing it.

A feature is declared with :func:`register` and turned on with
:func:`enable`::

    import electrolites
    electrolites.enable('stability')        # or electrolites.enable_all()

and it does three things, all through the helpers below:

* :func:`attach` binds a method onto a GPU4PySCF class (``RHF.stability``,
  ``RHF.CASSCF``, …), after checking that the class does not already have a
  working one;
* :func:`register_gpu_module` puts a module where PySCF's ``to_gpu()`` looks
  for it: ``pyscf/lib/misc.py`` maps ``pyscf.X.Y`` to ``gpu4pyscf.X.Y``, so
  ``pyscf_obj.to_gpu()`` reaches the GPU version once that name resolves;
* :func:`cpu_fallback` is the one way a case the feature declines goes back
  to PySCF: with a warning in the object's log, never silently and never by
  computing something else (`docs/FEATURE_TARGETS_PYSCF_2.13.md` §0 rule 4).

``python -c "import electrolites; print(electrolites.check_absent())"``
reports, for every registered feature, whether its upstream slot is still
empty.
"""
import importlib
import sys
import warnings

#: name -> spec dict (see :func:`register`)
FEATURES = {}
_enabled = []


def _resolve(mod_path, attr_path):
    obj = importlib.import_module(mod_path)
    for part in attr_path.split('.'):
        obj = getattr(obj, part)
    return obj


def is_absent(obj):
    """True when a GPU4PySCF slot is empty: missing, None or NotImplemented."""
    return obj is None or obj is NotImplemented


def register(name, module, absent=(), gpu_modules=(), doc=''):
    """Declare a feature.

    ``module``      -- the ``electrolites`` submodule whose import provides it;
    ``absent``      -- ``(module path, dotted attribute)`` pairs that must be
                       empty in GPU4PySCF for the feature to be enabled;
    ``gpu_modules`` -- ``gpu4pyscf.<path>`` names the feature registers for
                       PySCF's ``to_gpu()``, which must not already exist.
    """
    FEATURES[name] = dict(module=module, absent=tuple(absent),
                          gpu_modules=tuple(gpu_modules), doc=doc)


def check_absent(names=None):
    """``{feature: None}`` when every upstream slot it fills is still empty,
    else ``{feature: reason}``."""
    out = {}
    for name in (names or FEATURES):
        spec = FEATURES[name]
        out[name] = None
        for mod_path, attr_path in spec['absent']:
            try:
                obj = _resolve(mod_path, attr_path)
            except AttributeError:
                continue                         # missing: absent
            except ImportError as exc:
                out[name] = f'{mod_path} cannot be imported ({exc})'
                break
            if str(getattr(obj, '__module__', '')).startswith('electrolites'):
                continue                         # ours, from an earlier enable
            if not is_absent(obj):
                out[name] = (f'{mod_path}.{attr_path} now exists upstream '
                             f'({obj!r}); compare it with this feature '
                             'before shadowing it')
                break
        if out[name] is None:
            for path in spec['gpu_modules']:
                try:
                    importlib.import_module(path)
                except ImportError:
                    continue
                if not getattr(sys.modules[path], '_electrolites_feature',
                               False):
                    out[name] = f'{path} already exists upstream'
                    break
    return out


def enable(*names, strict=True):
    """Enable the named features; ``strict`` raises if an upstream slot is
    no longer empty (otherwise that feature is skipped with a warning)."""
    names = [n for group in names for n in
             ((group,) if isinstance(group, str) else group)]
    unknown = [n for n in names if n not in FEATURES]
    if unknown:
        raise ValueError(f'unknown feature(s) {unknown}; '
                         f'known: {list(FEATURES)}')
    clash = {k: v for k, v in check_absent(
        [n for n in names if n not in _enabled]).items() if v}
    if clash:
        if strict:
            raise RuntimeError(f'GPU4PySCF now provides what these features '
                               f'add: {clash}')
        warnings.warn(f'skipping features GPU4PySCF now provides: {clash}')
        names = [n for n in names if n not in clash]
    for name in names:
        importlib.import_module(f'electrolites.{FEATURES[name]["module"]}')
        if name not in _enabled:
            _enabled.append(name)
    return tuple(_enabled)


def enable_all(strict=True):
    return enable(list(FEATURES), strict=strict)


def enabled():
    return tuple(_enabled)


def attach(cls, name, fn, replace_broken=False):
    """Bind ``fn`` as ``cls.name``.

    The slot must be empty (missing, None, NotImplemented) unless
    ``replace_broken`` -- for a slot that exists but is known wrong or
    crashing, which the caller has to say explicitly.
    """
    cur = getattr(cls, name, None)
    if not (is_absent(cur) or replace_broken):
        raise RuntimeError(f'{cls.__module__}.{cls.__name__}.{name} already '
                           'exists; refusing to shadow it')
    setattr(cls, name, fn)
    return fn


def register_gpu_module(path, module):
    """Make ``import gpu4pyscf.<path>`` (and so ``pyscf_obj.to_gpu()``)
    resolve to ``module``."""
    assert path.startswith('gpu4pyscf.')
    module._electrolites_feature = True
    sys.modules[path] = module
    parent_path, _, leaf = path.rpartition('.')
    parent = importlib.import_module(parent_path)
    setattr(parent, leaf, module)
    return module


def cpu_fallback(obj, what, reason):
    """Hand ``obj`` to PySCF on the CPU, loudly.

    Logs a warning on ``obj``'s logger (and a Python warning, which survives
    ``verbose=0``) and returns ``obj.to_cpu()``.
    """
    from pyscf.lib import logger
    msg = (f'{what}: {reason}; running it on the CPU through PySCF '
           '(electrolites cpu_fallback)')
    logger.warn(obj, msg)
    warnings.warn(msg, RuntimeWarning, stacklevel=3)
    return obj.to_cpu()


def not_available(what, reason):
    """A method that raises NotImplementedError with the reason, for a slot
    upstream fills with something wrong."""
    def method(self, *args, **kwargs):
        raise NotImplementedError(f'{what}: {reason}')
    method.__name__ = what.rsplit('.', 1)[-1]
    method._electrolites_guard = True
    return method


# ------------------------------------------------------------ the catalogue
# FEATURE_TARGETS_PYSCF_2.13.md IDs in brackets.

register('stability', 'stability',
         absent=[('gpu4pyscf.scf.hf', 'RHF.stability'),
                 ('gpu4pyscf.scf.uhf', 'UHF.stability'),
                 ('gpu4pyscf.scf.rohf', 'ROHF.stability')],
         gpu_modules=['gpu4pyscf.scf.stability'],
         doc='[S2] RHF/RKS, UHF/UKS internal + external, ROHF/ROKS internal')
register('smartscf', 'smartscf',
         doc='[A03, M1] Orbital BFGS, AH and Newton SCF finalizers '
             'with Lean startup, frozen orbitals, subspace constraints and stability checks')
register('sgsdft', 'sgsdft',
         doc='[A09] Orbital XAS, XES and direct or coherent RIXS from HF or KS, including SOMF.')
register('soc_magnetism', 'soc_magnetism',
         doc='[G07, I01, I03] Projected spin Zeeman operators, state and powder '
             'magnetic response, direct dipolar coupling, effective g and spin Hamiltonians')
register('soc_response', 'soc_response',
         doc='[B03, G07] Spin-forbidden moments, lifetimes and SOC state interaction. '
             'Full two-electron Breit-Pauli response for RHF in vacuum. '
             'Unrestricted TDA multiplets with spin-conserving and spin-flip roots, '
             'optional exact spin projection and polarized spectra.')
register('symmetry', 'symmetry',
         doc='[A02, M4] Symmetry-adapted SCF, CI and CASSCF in D2h subgroups '
             'and optional unique shell quartets for conventional J/K')
register('scalar_rel', 'scalar_rel',
         doc='[B01, B02] Molecular DKH, sfX2C and ZORA Hamiltonians, gradients '
             'and post-SCF scaled ZORA orbital energies')
register('x2c_coulomb', 'x2c_coulomb',
         doc='[B02] Projected scalar X2C Coulomb RHF and UHF, electric and spin '
             'observables and analytic nuclear forces on CPU and CUDA.')
register('x2c_mean_field', 'x2c_mean_field',
         doc='[B02] Molecular mean-field X2C from the scalar Dirac-Coulomb '
             'RHF/UHF equations with nuclear gradients, fields and spin tensors')
register('x2c_spinor', 'x2c_spinor',
         doc='[B02] Full spinor Dirac-Coulomb Hartree-Fock with molecular '
             'Fock decoupling, nuclear forces, dipoles, EFG and stability on CPU and CUDA')
register('spinor_vcd', 'spinor_vcd',
         doc='[B02, I13] Project moving Dirac spinors onto nuclear and magnetic tangents for harmonic VCD.')
register('spinor_rotation', 'spinor_rotation',
         doc='[B02, I06] Rigid spin-rotation and rotational g from a paired Dirac-Coulomb determinant.')
register('spinor_ssc', 'spinor_ssc',
         doc='[B02, I07] Four-component coupling of nuclear moments with signed isotope factors.')
register('spinor_london_response', 'spinor_london_response',
         doc='[B02, I04, I05] Static Dirac magnetism with field-dependent Coulomb, exchange and metric terms.')
register('spinor_magnetic_response', 'spinor_magnetic_response',
         doc='[B02, I04, I05] Static and damped magnetic response of stationary Dirac-Coulomb states.')
register('spinor_response', 'spinor_response',
         doc='[B02, I11] Complex electric response of Dirac-Coulomb spinors')
register('spinor_quadratic', 'spinor_quadratic',
         doc='[B02, I12] Damped four-component first hyperpolarizabilities')
register('spinor_raman', 'spinor_raman',
         doc='[B02, I13] Four-component dipole and Raman derivatives')
register('spinor_hessian', 'spinor_hessian',
         doc='[B02, I13] Four-component nuclear response and analytic Hessians')
register('aniso', 'aniso',
         doc='[I10] SINGLE_ANISO magnetism and principal axes in crystal cells')
register('soc_phonon', 'soc_phonon',
         doc='[I10] Spin-phonon derivatives of spin-projected unrestricted TDA')
register('spinor_magnetism', 'spinor_magnetism',
         doc='[B02, I04, I05] Kramers pair magnetizability and shielding with common or London orbitals.')
register('spinor_spectrum', 'spinor_spectrum',
         doc='[B02, I11] Dirac doublet spectra, signed dipole and quadrupole sum rules and currents.')
register('spinor_velocity', 'spinor_velocity',
         doc='[B02, I11] Dirac current, commutator, regular and mixed gauges, optional spin constraint.')
register('uadc_rixs_final_resolvent', 'uadc_rixs_final_resolvent',
         doc='[G06, G12] Spin-conserving unrestricted ADC(2) core and final RIXS propagators.')
register('adc_rixs_final_resolvent', 'adc_rixs_final_resolvent',
         doc='[G06, G12] Full singlet intermediate and valence resolvents for resonant scattering.')
register('aniso_spin_wave', 'aniso_spin_wave',
         doc='[I10] Resolve crystal spin waves and polarized neutron intensities at general wave vectors.')
register('aniso_dipolar_lattice', 'aniso_dipolar_lattice',
         doc='[I10] Evaluate Ewald dipole interactions and collective magnetic modes of periodic systems.')
register('aniso_weiss', 'aniso_weiss',
         doc='[I10] Solve self-consistent molecular fields and check stability of ordered states.')
register('aniso_ins', 'aniso_ins',
         doc='[I10] Compute polarized and powder magnetic neutron spectra for a finite spin cluster.')
register('aniso_tunneling', 'aniso_tunneling',
         doc='[I10] Resolve avoided crossings, quenched tunneling and magnetic sweep probabilities.')
register('aniso_virtual', 'aniso_virtual',
         doc='[I10] Second-order exchange and transformed magnetic moments from virtual local states.')
register('aniso_exchange', 'aniso_exchange',
         doc='[I10] Local magnetic axes and raw-state representations of pair exchange and dipolar couplings.')
register('aniso_giant_spin', 'aniso_giant_spin',
         doc='[I01, I03, I10] Spectra and isolation tests for high-rank effective spin Hamiltonians.')
register('aniso_magnetocaloric', 'aniso_magnetocaloric',
         doc='[I10] Magnetic entropy, heat capacity, isothermal and adiabatic field sweeps.')
register('aniso_endor', 'aniso_endor',
         doc='[I01, I02, I10] Simulate pulsed electron nuclear double resonance with finite RF pulses.')
register('aniso_hartmann_hahn', 'aniso_hartmann_hahn',
         doc='[I02, I10] Simulate Hartmann-Hahn exchange with optical resetting and a laboratory-frame drive.')
register('aniso_spin_lock', 'aniso_spin_lock',
         doc='[I02, I10] Evaluate rotating-frame spin locking and RF field detection.')
register('aniso_sequential_readout', 'aniso_sequential_readout',
         doc='[I02, I10] Simulate synchronized electronic spin readout, phase aliases and photon counts.')
register('aniso_dd_sensing', 'aniso_dd_sensing',
         doc='[I02, I10] Evaluate gated AC field detection with finite microwave pulses.')
register('aniso_optical_fid', 'aniso_optical_fid',
         doc='[I02, I10] Predict optically prepared nuclear free induction traces and gated photon counts.')
register('aniso_optical_polarization', 'aniso_optical_polarization',
         doc='[I02, I10] Compute optical nuclear pumping and conditional and unconditional polarization.')
register('aniso_pulsed_odmr', 'aniso_pulsed_odmr',
         doc='[I02, I10] Evolve finite carrier-resolved microwave sequences followed by gated optical detection.')
register('aniso_odmr', 'aniso_odmr',
         doc='[I02, I10] Calculate triplet ODMR spectra and fluorescence with incoherent optical pumping.')
register('aniso_zulf', 'aniso_zulf',
         doc='[I01, I02] Simulate coupled nuclear spectra after field transfer in the zero- to ultralow-field regime.')
register('aniso_cidnp', 'aniso_cidnp',
         doc='[I01, I02, I10] Resolve nuclear polarization after spin-selective recombination and escape.')
register('aniso_cross_effect', 'aniso_cross_effect',
         doc='[I02, I10] Solve the driven dynamics of an exchange-coupled electron pair and nuclear spin.')
register('aniso_dnp', 'aniso_dnp',
         doc='[I02, I10] Calculate driven solid-effect dynamic nuclear polarization with thermal relaxation.')
register('nqr', 'nqr',
         doc='[I02, I10] Compute single-crystal and powder nuclear quadrupole spectra with weak applied fields.')
register('aniso_musr', 'aniso_musr',
         doc='[I02, I10] Propagate muon polarization in finite electron and nuclear spin clusters.')
register('aniso_radical_pair', 'aniso_radical_pair',
         doc='[I01, I02, I10] Resolve spin-selective yields, transient populations and quantum nuclear effects.')
register('aniso_nuclear_bath', 'aniso_nuclear_bath',
         doc='[I02, I10] Compute Hahn and CPMG coherence in interacting nuclear spin clusters.')
register('aniso_deer', 'aniso_deer',
         doc='[I10] Simulate four-pulse DEER and fit a calibrated distance ruler.')
register('aniso_eseem', 'aniso_eseem',
         doc='[I01, I02, I10] Propagate Hahn, stimulated and four-pulse electron spin echoes.')
register('aniso_hyperfine_epr', 'aniso_hyperfine_epr',
         doc='[I01, I02, I10] Finite electron and nuclear spin Hamiltonians for polarized EPR.')
register('aniso_cw_epr', 'aniso_cw_epr',
         doc='[I10] Polarized CW-EPR lines, field sweeps, field derivatives and first harmonics.')
register('aniso_local', 'aniso_local',
         doc='[I10] Local moments, exchange derivatives and intersite thermal response.')
register('spinor_efg', 'spinor_efg',
         doc='[B02, I02, I08] Four-component field-gradient, contact and quadrupole derivatives.')
register('displacement_motion', 'displacement_motion',
         doc='[J01, I13, B02] Differentiate molecular electron populations across fixed and moving planes.')
register('spinor_spatial_raman', 'spinor_spatial_raman',
         doc='[B02, I13, J01] Resolve dynamic Raman amplitudes from mixed nuclear and electric RKB densities.')
register('spinor_displacement', 'spinor_displacement',
         doc='[B02, I11, J01] Integrate Dirac densities and complex electric response over parallel half-spaces.')
register('spinor_multipole', 'spinor_multipole',
         doc='[B02, I11] Spinor electric multipoles, mixed response and atomic partitions.')
register('aniso_data', 'aniso_data',
         doc='[I10] Joint fits on independent magnetic temperature and field grids.')
register('aniso_zeeman', 'aniso_zeeman',
         doc='[I10] Finite-field Zeeman blocks and thermal response under energy cutoffs.')
register('aniso_torque', 'aniso_torque',
         doc='[I10] Magnetic torque, field rotations, stiffness, harmonics and principal directions.')
register('aniso_zeem', 'aniso_zeem',
         doc='[I10] Field-dependent levels, transition strengths and tracked crossings.')
register('uadc_cvs_resolvent', 'uadc_cvs_resolvent',
         doc='[G06, G12] Spin-resolved full CVS-EE-UADC(2) absorption and resonant scattering.')
register('adc_cvs_resolvent', 'adc_cvs_resolvent',
         doc='[G06, G12] Full CVS-ADC(2) response for absorption and resonant scattering.')
register('moist_electric', 'moist_electric',
         doc='[C02, C03, I11-I13] MOIST and EEQ DRACO electric and Raman response.')
register('spinor_noci', 'spinor_noci',
         doc='[B02, I01] Kramers-paired nonorthogonal CI in a common '
             'positive-energy space with spin and Zeeman observables')
register('spinor_doublet', 'spinor_doublet',
         doc='[B02, I01, I02] Kramers-pair Zeeman and magnetic hyperfine tensors, '
             'many-electron London orbitals and restricted magnetic balance')
register('x2c_magnetic_response', 'x2c_magnetic_response',
         doc='[B02, I02] Hyperfine response of an RKB mean field with linear '
             'one- and two-electron SOC and both energy branches')
register('rohf_grad', 'rohf_grad',
         absent=[('gpu4pyscf.scf.rohf', 'ROHF.nuc_grad_method'),
                 ('gpu4pyscf.dft.roks', 'ROKS.nuc_grad_method')],
         doc='[S3] ROHF/ROKS gradients, direct and DF')
register('sap', 'sap',
         absent=[('gpu4pyscf.scf.hf', 'SCF.init_guess_by_sap')],
         doc='[S8] the SAP initial guess (Gaussian fit)')
register('mp2_rdm', 'mp2_rdm',
         absent=[('gpu4pyscf.mp.mp2', 'MP2Base.make_rdm1'),
                 ('gpu4pyscf.mp.mp2', 'MP2Base.make_fno')],
         doc='[P5] MP2 unrelaxed 1-RDM and frozen natural orbitals')
register('casscf', 'casscf',
         absent=[('gpu4pyscf.scf.hf', 'SCF.CASSCF'),
                 ('gpu4pyscf.scf.hf', 'SCF.CASCI')],
         doc='[M1-M5, M2] CASSCF/CASCI (DF or exact) with integrals, J/K and FCI on the GPU')
register('dfmp2_grad', 'dfmp2_grad',
         absent=[('gpu4pyscf.mp.dfmp2', 'DFMP2.make_rdm1_relaxed')],
         doc='[P3, M2] DF-MP2 relaxed density and nuclear gradient (RHF/RKS and UHF)')
register('dfromp2', 'dfromp2',
         doc='[M2] high-spin ROHF-MP2 (RMP2) energy, relaxed density and gradient (DFROMP2)')
register('dhdft', 'dhdft',
         doc='[P4, M2] double-hybrid DFT energies and gradients, RKS and UKS (DoubleHybrid)')
register('dfccsd', 'dfccsd',
         doc='[P1, E04, M2] closed-shell DF-CCSD energy, Λ, (T), CCSD and CCSD(T) nuclear gradients (DFCCSD)')
register('dfuccsd', 'dfuccsd',
         doc='[P7, E01, E04, M2] open-shell DF-UCCSD and UCCSD(T) energies, Λ and gradients on UHF and semicanonical ROHF')
register('dfueom', 'dfueom',
         doc='[G09, M2/M3] DF-UCCSD IP/EA left and right vectors and Dyson orbitals, '
             'spin-conserving EE left and right vectors, absorption and transition densities, '
             'and paired spin-flip EE roots on UHF and high-spin ROHF')
register('ueom_sf_density', 'ueom_sf_density',
         doc='[G09, G15] Spin-flip EOM-CCSD state densities, spin transition '
             'orbitals and same-sector interstate absorption')
register('ueom_sf_spin', 'ueom_sf_spin',
         doc='[G09, G15] Biorthogonal spin-square matrices and group traces '
             'for DF-EOM-SF-CCSD with an optional UCCSD parent')
register('ueom_sf_tracking', 'ueom_sf_tracking',
         doc='[G10, M3] Follow isolated EOM spin-flip states across geometries '
             'using both ordered spin-changing transition densities')
register('ueom_sf_grad', 'ueom_sf_grad',
         doc='[G10, M3] Analytic total energy gradients and relaxed densities of '
             'isolated DF-EOM-SF-CCSD states on UHF and high-spin ROHF')
register('ueom_sf_degenerate', 'ueom_sf_degenerate',
         doc='[G10, M3] Ordered analytic derivative and density matrices for '
             'degenerate DF-EOM-SF-CCSD states in a single spin sector')
register('ueom_sf_relaxed', 'ueom_sf_relaxed',
         doc='[G15, M3] Relaxed atomic populations and natural difference orbitals '
             'for isolated spin-flip targets relative to a DF-UCCSD parent')
register('ueom_sf_scanner', 'ueom_sf_scanner',
         doc='[G10, M3] Track and optimize a DF-EOM-SF-CCSD state with a '
             'PySCF gradient scanner in one spin-flip sector')
register('cvs', 'cvs',
         doc='[G09, M3] CVS-EOM-IP and EE with selected core holes on RHF, UHF and '
             'high-spin ROHF, including spin-conserving absorption')
register('cvs_grad', 'cvs_grad',
         doc='[G10, M3] Analytic CVS-EE/IP-EOM-CCSD gradients, relaxed densities '
             'and tracked scans for isolated core states')
register('eom_degenerate', 'eom_degenerate',
         doc='[G10, M3] Analytic derivative matrices and directional slopes for '
             'isolated degenerate EOM-CCSD EE, IP, EA and CVS-EE/IP subspaces')
register('eom_ccsd2_degenerate', 'eom_ccsd2_degenerate',
         doc='[G09/G10, M3] RHF EOM-CCSD(2) directional splittings and relaxed '
             'matrices for isolated semisimple EE, IP and EA clusters.')
register('eom_ccsd2_grad', 'eom_ccsd2_grad',
         doc='[G09/G10, M3] RHF EOM-CCSD(2) singlet EE, IP and EA analytic '
             'gradients, relaxed densities and dipoles on CPU and GPU.')
register('eom_ccsd2', 'eom_ccsd2',
         doc='[G09, M3] RHF EOM-CCSD(2) singlet EE, IP and EA left and right eigenvectors')
register('eom_tracking', 'eom_tracking',
         doc='[G10, M3] Track EOM-EE-CCSD roots by both transition densities across geometries')
register('eom_grad', 'eom_grad',
         doc='[G10, M3] Analytic valence EOM-EE-CCSD gradients and tracked geometry scans')
register('eom_charged_grad', 'eom_charged_grad',
         doc='[G10, M3] IP/EA-EOM-CCSD gradients, densities and tracked geometry scans')
register('cc_triples', 'cc_triples',
         doc='[E02, E03, M5] CC2, CC3, CCSDT-n, CCSDT and CISDT tensor equations '
             'for RHF and UHF, and singlet CC2 excitation energies for RHF.')
register('projected_triples', 'projected_triples',
         doc='[E02, E03, M5] CISDT, CC3, CCSDT-1a to -4 and CCSDT in determinant '
             'space on CPU or CUDA for RHF, UHF and high-spin ROHF.')
register('ccsdtq', 'ccsdtq',
         doc='[E03, M5] Iterative CCSDTQ energies on CPU or one CUDA GPU for '
             'RHF, UHF and high-spin ROHF. Requires the selected-ci extra.')
register('cc_family', 'cc_family',
         doc='[E02, M5] Single-reference CI, CCD, QCISD(T), CEPA, ACPF, '
             'NACPF and NCEPA energy models.')
register('pccsd', 'pccsd',
         doc='[E02, M5] Parametrized CCSD with up to three parameters, '
             'Brueckner CCD with optional triples, and orbital-optimized CCD.')
register('mp5', 'mp5',
         doc='[D08, M5] MP5 energies, analytic gradients and dipoles with '
             'exact or fitted integrals, RHF or UHF')
register('eom_population', 'eom_population',
         doc='[G15, M3] EOM-EE-CCSD state and transition populations, '
             'natural difference orbitals and both sets of natural transition orbitals')
register('radc_count', 'radc_count',
         doc='[G12] Count physical RHF ADC(2) roots below energy cuts by '
             'block elimination for valence and core states')
register('uadc_count', 'uadc_count',
         doc='[G12] Count UHF and spin-projected RHF triplet ADC(2) '
             'levels by sector in valence and core windows')
register('adc_charged', 'adc_charged',
         doc='[G12] Lowest removal and attachment poles with complete multiplets and Dyson moments.')
register('adc_ion_configurations', 'adc_ion_configurations',
         doc='[G12] Resolve spin-labelled principal and satellite configurations for IP and EA roots.')
register('adc_configurations', 'adc_configurations',
         doc='[G12] Resolve spin and orbital configurations of neutral ADC roots and groups.')
register('adc_cis_homing', 'adc_cis_homing',
         doc='[G12] Select ADC states by CIS character and bound the strength outside the computed window.')
register('adc_ee', 'adc_ee',
         doc='[G12] Neutral ADC(2) with complete low-energy groups and '
             'independent spectral rank checks for RHF and UHF')
register('uadc_grad', 'uadc_grad',
         doc='[G12, G15] Unrestricted ADC(2) gradients, permanent dipoles and '
             'relaxed spin densities for IP, EA, EE, CVS-IP and CVS-EE')
register('radc_grad', 'radc_grad',
         doc='[G12, G15] Restricted ADC(2) gradients, permanent dipoles and '
             'relaxed densities for IP, EA, EE, CVS-IP and CVS-EE')
register('steom', 'steom',
         doc='[G11] Restricted STEOM-CCSD and IH-FSMR-CCSD with singlets and triplets')
register('steom_pcm', 'steom_pcm',
         doc='[C06, G11] Solvated STEOM-CCSD in a continuum reaction field')
register('steom_soc', 'steom_soc',
         doc='[B03, G11] Spin-orbit mixing for STEOM-CCSD and IH-FSMR-CCSD')
register('adc_soc_rixs', 'adc_soc_rixs',
         doc='[B03, G06, G12] Resonant neutral ADC(2) RIXS in coupled spin manifolds')
register('adc_soc', 'adc_soc',
         doc='[G12, B03] Valence and core EE-ADC(2) singlet and triplet '
             'densities, spin-orbit state interaction and intensity borrowing')
register('adc_ic', 'adc_ic',
         doc='[G12, G14] Local valence EE-ADC(2) vibronic matrix derivatives, '
             'label transport, linear models and wavepacket dynamics')
register('adc_vibration', 'adc_vibration',
         doc='[G12, G14] State-following EE-ADC(2) scans, optimization, '
             'semianalytic Hessians, IR and vibronic dipole derivatives')
register('adc_excited_polarizability', 'adc_excited_polarizability',
         doc='[G06, G12] Evaluate static and complex-frequency excited-state polarizabilities with projected ADC resolvents.')
register('adc_raman', 'adc_raman',
         doc='[G12, I11, I13] Resolve Stokes and anti-Stokes scattering with a frequency-dependent ADC polarizability.')
register('adc_second_hyperpolarizability', 'adc_second_hyperpolarizability',
         doc='[G12, I12] Evaluate the third-order ADC electric response with all intermediate states.')
register('adc_light_scattering', 'adc_light_scattering',
         doc='[G06, G12] Resolve Rayleigh and electronic Raman amplitudes with both photon time orderings.')
register('adc_hyperpolarizability', 'adc_hyperpolarizability',
         doc='[G12, I12] Compute all six frequency orderings of the damped ADC(2) first hyperpolarizability.')
register('adc_mcd_b', 'adc_mcd_b',
         doc='[G08, G12, I10] Compute signed ADC(2) Faraday B terms with full singlet response.')
register('adc_tpcd', 'adc_tpcd',
         doc='[G08, G12] Evaluate equal-frequency ADC(2) two-photon circular dichroism.')
register('adc_two_photon', 'adc_two_photon',
         doc='[G08, G12] Calculate two-photon absorption tensors with all ADC(2) singlet intermediates.')
register('adc_polarizability', 'adc_polarizability',
         doc='[G12, I11] Evaluate ground-state ADC(2) polarizabilities on the real and imaginary axes and at complex frequencies.')
register('adc_cvs_quadratic', 'adc_cvs_quadratic',
         doc='[G12, G14] Resolve quadratic couplings and curvatures in isolated core-excited subspaces.')
register('adc_cvs_vibration', 'adc_cvs_vibration',
         doc='[G12, G14] Follow neutral core excited states through nuclear displacements and band scans.')
register('adc_ion_vibration', 'adc_ion_vibration',
         doc='[G12, G14] IP, EA and CVS-IP ADC(2) vibrational spectra, '
             'tracked ionic surfaces and Dyson weight derivatives on CPU and GPU')
register('adc_degenerate', 'adc_degenerate',
         doc='[G12, G15] Derivative matrices and directional splittings in '
             'complete degenerate ADC(2) subspaces on CPU and GPU')
register('radc_triplet', 'radc_triplet',
         doc='[G12, G15] Valence and core triplet EE-ADC(2), spin transition '
             'densities and relaxed response on CPU and GPU')
register('adc_rixs_vibronic', 'adc_rixs_vibronic',
         doc='[G06, G12] Sum coherent vibronic scattering paths for ADC(2) resonant inelastic X-ray spectra.')
register('adc_rixs', 'adc_rixs',
         doc='[G06, G12] Coherent resonant electric-dipole X-ray scattering '
             'through selected neutral core ADC(2) states on CPU and GPU')
register('adc_ops', 'adc_ops',
         doc='[G06, G08, G12] EE-ADC(2) absorption and circular dichroism from ground '
             'or excited states, including plane waves, matched core–valence spectra and XES')
register('adc_population', 'adc_population',
         doc='[G12, G15] Fixed-orbital RHF ADC(2) populations, neutral transition '
             'orbitals and doublet Dyson analysis on CPU and GPU')
register('adc_tracking', 'adc_tracking',
         doc='[G12, G15] Track RHF ADC(2) roots or subspaces by AO transition '
             'or Dyson overlaps, including core ionization and absorption')
register('mcpdft', 'mcpdft_gpu',
         doc='[M8] MC-PDFT energies on the GPU CASSCF (mcpdft_gpu.MCPDFT)')
register('nevpt2', 'nevpt2_gpu',
         doc='[M7] SC-NEVPT2 with GPU 3-RDM/4-RDM-ERI intermediates (nevpt2_gpu.NEVPT)')
register('multistate_pt2_spin', 'multistate_pt2_spin',
         doc='[H13] Spin and orbital transitions between Hermitian multistate PT2 roots.')
register('mrpt2_spin', 'mrpt2_spin',
         doc='[H13] Contract spin-resolved transition tensors from CASPT2, CASPT2-K or NEVPT2.')
register('mrpt2_transitions', 'mrpt2_transitions',
         doc='[H04, H06, I03] Single-state CASPT2 and FIC/SC-NEVPT2 transitions and SOC')
register('caspt2k_transitions', 'caspt2k_transitions',
         doc='[H04, I03] Transition densities and spin-orbit matrix elements of normalized CASPT2-K states')
register('caspt2k', 'caspt2k',
         doc='[H04] Koopmans FIC-CASPT2 energies on CPU and GPU, with '
             'regularization, per-class denominators, convergence checks and '
             'fixed-reference one-body properties.')
register('caspt2', 'caspt2_gpu',
         doc='[R2/R3] FIC-CASPT2 (real/imaginary/IPEA shifts, DF or exact) on '
             'CPU and GPU (caspt2_gpu.CASPT2), ORCA-validated')
register('ailft', 'ailft',
         doc='[H14, M4] Single d or f shell ligand fields from CASSCF and NEVPT2.')
register('ailft_shells', 'ailft_shells',
         doc='[H14, M4] Two-shell ligand fields and extended active spaces.')
register('ailft_three_soc', 'ailft_three_soc',
         doc='[H14, M4] Spin-orbit spectra and fits for s, p and d shells.')
register('ailft_intensities', 'ailft_intensities',
         doc='[H14, M4] Length-gauge electric dipole and quadrupole absorption '
             'in three-shell models with optional spin-orbit coupling.')
register('ailft_orbital', 'ailft_orbital',
         doc='[H14, M4] Variational three-shell restricted state averages, '
             'orbital gradients and projected Hessians with CI response.')
register('ailft_three', 'ailft_three',
         doc='[H14, M4] Spin-free three-shell s, p and d fits and forward CI '
             'with restricted occupations and rank diagnostics.')
register('ac0', 'ac0',
         doc='[H05, M4] AC0, AC0D and NEVPTS for CASSCF or CASCI roots. '
             'CPU and GPU, with blocked determinant contractions for larger spaces.')
register('cas_srdft', 'cas_srdft',
         doc='[H11, M4] Variational long-range CASSCF with short-range DFT, '
             'state-specific and state-averaged energies and nuclear gradients.')
register('cas_srdft_response', 'cas_srdft_response',
         doc='[H11, M4] Isolated-root gradients, relaxed one-body densities and '
             'dipoles from the nonlinear or linearized energy after CAS-srDFT averaging.')
register('ct_mcpdft', 'ct_mcpdft',
         doc='[H11, M4] Complex-translated MC-PDFT energies and linearized CI energies.')
register('ct_mcpdft_grad', 'ct_mcpdft_grad',
         doc='[H11, M4] Nuclear gradients, relaxed densities and dipoles of '
             'isolated ctLDA, ctPBE, ctPBE0 and CI-ct roots on CPU or GPU, '
             'with exact or density-fitted integrals.')
register('dmrg', 'dmrg',
         doc='[H02, M4] Spin-adapted DMRG-CI and DMRG-SCF, root tracking, '
             'ordinary and transition densities. Requires an optional block2 interpreter.')
register('dmrg_density', 'dmrg_density',
         doc='[H16, M4] Spin-summed unrelaxed DMRG-NEVPT2 densities, natural orbitals, '
             'transition dipoles and Van Vleck state mixing.')
register('dmrg_csf', 'dmrg_csf',
         doc='[H02, M4] Spin-complete CSF projections of a DMRG state and SC or FIC '
             'NEVPT2. Requires the selected-ci extra and a block2 interpreter.')
register('dmrg_nevpt2', 'dmrg_nevpt2',
         doc='[H02, M4] SC, FIC and quasi-degenerate DMRG-NEVPT2 on CPU or GPU '
             'using dense four-particle densities and checked Hamiltonian action.')
register('selected_ci', 'selected_ci',
         doc='[H02, M4] Iterative configuration or determinant selection in CASCI and '
             'CASSCF, perturbative corrections and extrapolation. Requires the selected-ci extra.')
register('ormas', 'ormas',
         doc='[H01, M4] RAS or ORMAS CI and CASSCF with orbital occupation constraints')
register('frozen_core', 'frozen_core',
         doc='[H01/H07, M5] Frozen-orbital mixing diagnostics and explicit CASCI repair')
register('fic_mrci_spin_projected', 'fic_mrci_spin_projected',
         doc='[H07, H13] Nonorthogonal projected spin interactions and magnetic operators.')
register('fic_mrci_projected', 'fic_mrci_projected',
         doc='[H07, I03] Nonorthogonal FIC-CI projections and spin-orbit state interaction')
register('fic_mrci_spin', 'fic_mrci_spin',
         doc='[H07, H13] Direct FIC-MRCI and DDCI3 transition spin and orbital tensors.')
register('fic_mrci_transitions', 'fic_mrci_transitions',
         doc='[H07, I03] Transition spin densities and spin-orbit state interaction for FIC-MRCI and DDCI3')
register('fic_mrci_response', 'fic_mrci_response',
         doc='[H07] Integral derivatives of stationary FIC functionals with optional CI relaxation')
register('fic_mrci', 'fic_mrci',
         doc='[H07, M5] FIC-MRCI, DDCI3, CEPA(0), ACPF and AQCC with optional shared RI')
register('sci_nevpt2', 'sci_nevpt2',
         doc='[H01/H02, M4] SC, FIC and quasi-degenerate NEVPT2 on ORMAS or '
             'selected CI using explicit reference residuals. Requires the selected-ci extra.')
register('fic_nevpt_spin', 'fic_nevpt_spin',
         doc='[H06, H13] Direct FIC-NEVPT spin transitions from truncated wavefunctions.')
register('fic_nevpt_transitions', 'fic_nevpt_transitions',
         doc='[H06, I03] Spin-resolved transitions between normalized FIC-NEVPT wave functions')
register('fic_nevpt', 'fic_nevpt',
         doc='[H06, M5] FIC-NEVPT3, 4(SD) and higher SD orders with normalized '
             'expectations, optional common RI, static response and analytic gradients on '
             'canonical RHF and isolated CAS roots with specific or state-averaged orbitals')
register('dcdcas', 'dcdcas',
         doc='[H10, M5] Dynamic-correlation-dressed CAS(2) energies and state mixing.')
register('dcdcas_grad', 'dcdcas_grad',
         doc='[H10, M5] Analytic nuclear gradients, relaxed densities and dipoles of '
             'isolated DCD-CAS(2) roots with exact or fitted integrals on CPU or GPU.')
register('fic_nevpt2', 'fic_nevpt2_gpu',
         doc='[H02, H13, R1] FIC- (= PC-) and SC-NEVPT2 on CPU or GPU '
             '(fic_nevpt2_gpu.FICNEVPT2), ORCA-validated')
register('ms_caspt2_density', 'ms_caspt2_density',
         doc='[H04, I03] State and transition matrices of multistate CASPT2 and CASPT2-K.')
register('qd_nevpt_density', 'qd_nevpt_density',
         doc='[H16] State and transition one-body densities of mixed SC or FIC QD-NEVPT2 roots.')
register('qd_nevpt_bloch', 'qd_nevpt_bloch',
         doc='[H14] Bloch QD-NEVPT2 energies and biorthogonal eigenvectors')
register('mrpt2_multistate', 'mrpt2_multistate',
         doc='[R4] MS-/XMS-/XDW-/RMS-CASPT2, XMS-CASPT2 with the MS-MR '
             'contraction, and QD-NEVPT2 (SC or FIC on CPU or GPU) '
             '(mrpt2_multistate.MSCASPT2, QDNEVPT2)')
register('ri_rpa', 'rpa',
         doc='[D09, C06] Direct RI-RPA and sigma functionals on CPU and GPU. '
             'Energies, densities and gradients with equilibrium PCM and SMD.')
register('drop', 'drop',
         doc='[C02, M3] Smooth overlapping-sphere cavities and SvdW-DROP projection.')
register('isodensity', 'isodensity',
         doc='[C02, M3] Self-consistent isodensity surfaces with first derivatives.')
register('nonelectrostatic', 'nonelectrostatic',
         doc='[C02, M3] Accessible-area cavitation and dispersion for H, C, N and O.')
register('ceh', 'ceh',
         doc='[C03] Native CEH-v2 spin-resolved atomic charges, Jacobians and second derivatives.')
register('draco', 'draco',
         doc='[C03] Charge-dependent C-PCM, SMD and COSMO cavities, '
             'analytic EEQ and spin-resolved numerical CEH response with optional external data.')
register('isodensity_electric', 'isodensity_electric',
         doc='[C02, C05, I11, I12, I13] Static electric response and Raman tensors for moving isodensity surfaces.')
register('isodensity_hessian', 'isodensity_hessian',
         doc='[C02, C05] Analytic isodensity contour, solvent and pressure '
             'Hessians with equilibrium orbital response and IR')
register('moist_nle', 'moist_nle',
         doc='[C02] Differentiate nonlocal solvation with respect to dielectric constants, optical index and correlation length.')
register('nle_hessian', 'nle_hessian',
         doc='[C02] Mixed-source nonlocal dielectric Hessians and dipole '
             'derivatives for fixed radii and moving isodensity contours.')
register('draco_hessian', 'draco_hessian',
         doc='[C03] Equilibrium EEQ conductor Hessians, static dipole derivatives and IR.')
register('cosmors_geometry', 'cosmors_geometry',
         doc='[C01] OpenCOSMO-RS segment and coupled geometry derivatives')
register('moist_hessian', 'moist_hessian',
         doc='[C02] Equilibrium Hessian and IR with fixed-radius MOIST')
register('cosmors', 'cosmors',
         doc='[C01] Neutral openCOSMO-RS 24a surfaces, activities, derivatives, '
             'conformer equilibria and single-conformer solvation on CPU and GPU.')
register('moist_ri', 'moist_ri',
         doc='[C02] Evaluate incremental fitted surface potentials with an explicit reference density.')
register('moist_lpb', 'moist_lpb',
         doc='[C02] Differentiate LPB solvation with respect to ionic strength, screening and temperature.')
register('moist_slic', 'moist_slic',
         doc='[C02] Differentiate nonlinear SLIC energies with respect to solvent parameters.')
register('moist_radii', 'moist_radii',
         doc='[C02, C05] Select MOIST atomic radius tables and element or site overrides.')
register('moist_thermo', 'moist_thermo',
         doc='[C02] Compute RRHO and quasi-RRHO solvation corrections from separate phases.')
register('moist', 'moist',
         doc='[C02, M3] Continuum SCF energies and gradients, including LPB, '
             'nonlocal electrostatics, SLIC, area-based DPCM and GSOLV.')
register('pressure', 'pressure',
         doc='[C05, M3] Hydrostatic pV and GOSTSHYP energies, gradients and static SCF Hessians.')
register('pressure_td_hessian', 'pressure_td_hessian',
         doc='[C05, G01] TDA and full TD Hessians and mixed pressure, '
             'dielectric and static field derivatives')
register('pressure_td', 'pressure_td',
         doc='[C05, G01] TDA and full TD excitations, gradients and slopes '
             'under pV and GOSTSHYP with optional LR-C-PCM on CPU and GPU.')
register('cc2_grad', 'cc2_grad',
         doc='[E04] Analytic CC2 nuclear gradients, orbital-relaxed dipoles and '
             'AO densities for RHF and UHF on CPU and GPU.')
register('projected_grad', 'projected_grad',
         doc='[E04] Analytic CISDT, CC3, CCSDT-n, CCSDT and CCSDTQ gradients and '
             'orbital-relaxed dipoles for RHF, UHF and high-spin ROHF on CPU and GPU. '
             'Spin 1- and 2-RDMs for CISDT, CCSDT and CCSDTQ.')
register('projected_quadratic', 'projected_quadratic',
         doc='[E05] CISDT, CCSDT and CCSDTQ electric hyperpolarizabilities and '
             'complex frequency derivatives of linear and quadratic response on CPU and GPU.')
register('projected_response', 'projected_response',
         doc='[E05] CISDT, CCSDT and CCSDTQ dipoles, dense and Krylov frequency '
             'response, oscillator strengths and C6 for small molecules.')
register('rotor_distortion', 'rotor_distortion',
         doc='[I13] Quartic centrifugal distortion tensor and body-frame '
             'rotor Hamiltonian from a Hessian or harmonic force field. Watson A and S reductions.')
register('cc_polarizability', 'cc_polarizability',
         doc='[E05] CCSD and EOM-CCSD dipole polarizability at real, imaginary '
             'and damped frequencies, analytic slopes, static orbital relaxation and C6.')
register('ccsd_mcd', 'ccsd_mcd',
         doc='[E05, I10] Damped orbital CCSD magnetic circular dichroism and '
             'analytic frequency slopes at fixed HF orbitals on CPU and GPU.')
register('cc2_mcd', 'cc2_mcd',
         doc='[E05, I10] Damped CC2 orbital magnetic circular dichroism and '
             'analytic frequency slopes at fixed HF orbitals on CPU and GPU.')
register('cc2_quadratic', 'cc2_quadratic',
         doc='[E05] CC2 electric quadratic response and analytic frequency '
             'derivatives of polarizability and first hyperpolarizability on CPU and GPU.')
register('ccsd_quadratic', 'ccsd_quadratic',
         doc='[E05] Fixed-orbital CCSD electric first hyperpolarizability at real '
             'and complex inputs and analytic frequency derivatives on CPU and GPU.')
register('rotor_profile', 'rotor_profile',
         doc='[I13] Thermal line shapes and finite-bin absorption and transmission '
             'with explicit broadening parameters on CPU and GPU.')
register('rotor_lte', 'rotor_lte',
         doc='[I13] Einstein A and integrated absorption for thermal or fixed '
             'spin mixtures of rotational and isolated rovibrational lines.')
register('rotor_lines', 'rotor_lines',
         doc='[I13] Low-J electric dipole lines and polarization-summed strengths '
             'for linear and nonlinear molecules. Isolated rovibrational bands.')
register('cc2_response', 'cc2_response',
         doc='[E05, M3] CC2 dipole, static and dynamic polarizability, damped '
             'response and C6 for RHF and UHF on CPU and GPU.')
register('dh_dynamic', 'dh_dynamic',
         doc='[D04, M3] Real and imaginary frequency response of adiabatic '
             'two-step double hybrids on RKS and UKS references.')
register('cc_pcm', 'cc_pcm',
         doc='[C06] Canonical CCSD in PCM and SMD with equilibrium gradients, '
             'including PTE, PTE(S), PTES and PTED.')
register('solvent_corr', 'solvent_corr',
         doc='[C06, M3] DF-MP2 and double hybrids in a reference reaction field '
             'including SMD cavity terms and analytic gradients.')
register('rpa', 'rpa_gpu',
         doc='[P8] direct RPA correlation energy on the GPU (rpa_gpu.RPA)')
register('gw', 'gw_gpu',
         doc='[P9] G0W0-AC with the self-energy loop on the GPU (gw_gpu.GWAC)')
register('pbc_tda', 'pbc_tdscf',
         doc='[X1, X2] periodic TDA on the GPU: Gamma point (pbc_tdscf.TDA) '
             'and k-points at kshift 0 (pbc_tdscf.KTDA)')
register('pbc_stability', 'pbc_stability',
         doc='[X3] periodic RHF/RKS stability (Gamma and k-points) on the '
             'GPU (pbc_stability.stability)')
register('multipole', 'multipole',
         doc='[roadmap A13, I11, I12] Finite dipole and quadrupole fields, '
             'static and real- or imaginary-frequency multipole response, '
             'dynamic velocity gauges and static first hyperpolarizability on CPU and GPU.')
register('polar', 'polar_gpu',
         doc='[O3] static and frequency-dependent polarizability, RHF/RKS '
             'and UHF/UKS (polar_gpu.polarizability); static first '
             'hyperpolarizability with the XC kernel derivative '
             '(polar_gpu.hyperpolarizability)')
register('cubegen', 'cubegen_gpu',
         doc='[T1] density / orbital / MEP cube files on the GPU '
             '(cubegen_gpu.density, orbital, mep)')
register('ir_uks', 'ir_uks',
         doc='[O3] IR intensities for UHF/UKS (and RHF/RKS) on the GPU '
             '(ir_uks.eval_ir_freq_intensity)')
register('lo', 'lo_gpu',
         doc='[S7] orbital localisation on the GPU: Boys, Pipek-Mezey (all '
             'PySCF populations), density-fitted Edmiston-Ruedenberg, IBO '
             '(lo_gpu.Boys, PM, ER, ibo)')
register('eom', 'eom_gpu',
         absent=[('gpu4pyscf.cc.ccsd_incore', 'CCSDBase.ipccsd'),
                 ('gpu4pyscf.cc.ccsd_incore', 'CCSDBase.eaccsd'),
                 ('gpu4pyscf.cc.ccsd_incore', 'CCSDBase.eomee_ccsd_singlet')],
         doc='[P6] EOM-IP/EA (right and left) and singlet, triplet and '
             'spin-flip EOM-EE-CCSD on a GPU4PySCF CCSD, no v^4 array '
             '(eom_gpu.EOMIP, EOMEA, EOMEESinglet, EOMEETriplet, '
             'EOMEESpinFlip; CCSD.ipccsd/eaccsd/eomee_ccsd_*/eomsf_ccsd)')
register('cc_rdm', 'ccsd_rdm_gpu',
         absent=[('gpu4pyscf.cc.ccsd_incore', 'CCSDBase.make_rdm1'),
                 ('gpu4pyscf.cc.ccsd_incore', 'CCSDBase.make_rdm2')],
         doc='[P6] CCSD 1- and 2-RDMs from Lambda on the device '
             '(CCSD.make_rdm1/make_rdm2)')
register('cc_lambda', 'ccsd_lambda_gpu',
         absent=[('gpu4pyscf.cc.ccsd_incore', 'CCSDBase.solve_lambda')],
         doc='[P6] CCSD Lambda equations on the device '
             '(ccsd_lambda_gpu.kernel; CCSD.solve_lambda)')
register('adc', 'adc_gpu',
         doc='[P10, G12] ADC(2) EE/IP/EA energies, transition properties and '
             'densities on the GPU for RHF and UHF (adc_gpu.RADC, adc_gpu.UADC), '
             'with AO exchange for conventional EE moments or optional correlation fitting.')
register('uadc_tracking', 'uadc_tracking',
         doc='[G12, G15] Track UADC(2) roots and complete subspaces across '
             'geometries with spin-resolved AO transition or Dyson overlaps')
register('uadc_population', 'uadc_population',
         doc='[G15] Fixed-orbital or relaxed UADC(2) spin populations, '
             'EE transition orbitals and charged-state Dyson analysis')
register('radc_cvs', 'radc_cvs',
         doc='[G06, G12] Spin-adapted molecular RHF CVS-IP and CVS-EE ADC(2) '
             'for doublet XPS and singlet XAS on one GPU (CVSIP, CVSEE).')
register('uadc_cvs', 'uadc_cvs',
         doc='[G12] Molecular CVS-IP-UADC(2), Dyson orbitals and spin-resolved '
             'XPS for UHF references (uadc_cvs.CVSIP)')
register('uadc_xas', 'uadc_xas',
         doc='[G06, G12] CVS-EE-UADC(2) with selected core holes, transition '
             'densities and polarized XAS on UHF (uadc_xas.CVSEE)')
register('kmp2', 'kmp2_gpu',
         doc='[X4] k-point RMP2 on the GPU from the GDF cderi '
             '(kmp2_gpu.kernel)')
register('x2c_grad', 'x2c_grad',
         doc='[S5] sfX2C1e nuclear gradients (RHF/RKS/UHF/UKS) on the GPU '
             '(x2c_grad.Gradients)')
register('ghf_td', 'ghf_td_gpu',
         doc='[S6] GHF TDA and TDHF on the GPU (ghf_td_gpu.TDA, TDHF)')
register('vibrations', 'vibrations',
         doc='[roadmap I13] Harmonic IR projection, Raman in vacuum and equilibrium C-PCM, '
             'analytic GIAO VCD in vacuum on CPU and GPU, isotope substitution and iron NRVS.')
register('ccsd_f12', 'ccsd_f12',
         doc='[D06] Canonical RHF and UHF CCSD(2)F12 with C or D approximation '
             'and optional conventional triples.')
register('ucim', 'ucim',
         doc='[E06] Spin-resolved cluster-in-molecule UMP2, UCCSD and UCCSD(T) '
             'for UHF with local pair spaces and fixed-domain canonical derivatives.')
register('cim', 'cim',
         doc='[E06] Cluster-in-molecule MP2, CCSD, CCSD(T) and DLPNO energies for RHF. '
             'Analytic fixed-domain MP2, CCSD and CCSD(T) derivatives.')
register('dlpno_f12', 'dlpno_f12',
         doc='[D06, F02] C and D explicit correlation for dense RHF DLPNO-MP2 '
             'and DLPNO-CCSD(T), retaining the conventional triples energy.')
register('udlpno_f12', 'udlpno_f12',
         doc='[D06, F02] High-spin ROHF and QRO DLPNO-CCSD(2)F12 energies '
             'with C or D on dense CPU and GPU solvers.')
register('vibrational_resonance', 'vibrational_resonance',
         doc='[I13] Static properties in resonantly mixed GVPT2 states and thermal ensembles.')
register('cc_soc_zfs', 'cc_soc_zfs',
         doc='[I03] Second-order SOC splitting for an isolated triplet in complete CCSD '
             'or an explicitly constrained truncated model.')
register('vibrational_rotor', 'vibrational_rotor',
         doc='[I13] Quantum rigid-rotor averages and centrifugal displacements.')
register('vibrational_average', 'vibrational_average',
         doc='[I13] Zero-point and thermal averages of fixed-frame properties '
             'from cubic force constants and displaced electronic derivatives.')
register('oodh', 'oodh',
         doc='[D03, M3] Stationary RKS and UKS double hybrids with spin scaling, '
             'optional damping, analytic gradients and dipoles on CPU and GPU.')
register('csf_ropt2', 'csf_ropt2',
         doc='[D07, M5] Dyall perturbation energy and analytic and numerical gradients for '
             'a single spin-coupled reference on CPU and GPU.')
register('oomp2', 'oomp2',
         doc='[D03, M3] Regularized RI-MP2 for RHF, high-spin ROHF and UHF with relaxed '
             'densities, dipoles and analytic gradients for fixed and optimized orbitals.')
register('mp2_spatial_raman', 'mp2_spatial_raman',
         doc='[D04, I13, J01] Differentiate static MP2 field-induced populations on fixed and moving planes.')
register('mp2_density_motion', 'mp2_density_motion',
         doc='[D04, I11, I13, J01] Project relaxed MP2 nuclear and static electric density derivatives through third field order.')
register('mp2_hyper_raman', 'mp2_hyper_raman',
         doc='[D04, I12, I13] Compute analytic static MP2 fourth derivatives and polarized hyper-Raman spectra.')
register('mp2_ir', 'mp2_ir',
         doc='[D04, I13] MP2 energy dipole derivatives and harmonic infrared spectra')
register('mp2_hessian', 'mp2_hessian',
         doc='[D04, I13] Analytic closed-shell MP2 and RI-MP2 gradients and force constants.')
register('mp2_raman', 'mp2_raman',
         doc='[D04, I12, I13] Compute static Raman spectra and the electric first hyperpolarizability at MP2.')
register('mp2_vcd', 'mp2_vcd',
         doc='[D04, I13] Compute MP2 IR and VCD spectra with optional density fitting.')
register('mp2_magnetizability', 'mp2_magnetizability',
         doc='[D04, I04] Closed-shell MP2 orbital magnetizability')
register('mp2_ssc', 'mp2_ssc',
         doc='[D04, I07] MP2 nuclear spin coupling with spin-dipolar, contact and orbital terms')
register('mp2_efg', 'mp2_efg',
         doc='[D04, I02, I08] MP2 electric field gradients, contact densities and analytic nuclear derivatives')
register('mp2_shielding', 'mp2_shielding',
         doc='[D04, I05] Closed-shell MP2 chemical shielding and NICS in London and common gauges')
register('mp2_rotation', 'mp2_rotation',
         doc='[D04, I06] MP2 spin-rotation and rotational g with London or common-origin orbitals')
register('mp2_magnetic', 'mp2_magnetic',
         doc='[D04] RI-MP2 and double-hybrid magnetic shielding, EFG, g and '
             'hyperfine tensors for canonical orbitals on CPU and GPU.')
register('cas_ramsey', 'cas_ramsey',
         doc='[I07, M3] Fixed-orbital CAS nuclear spin couplings averaged over an isolated '
             'multiplet, including transverse response, with explicit or direct CI.')
register('casscf_ramsey', 'casscf_ramsey',
         doc='[I07, M6] Orbital-relaxed nuclear spin couplings for stable, '
             'isolated CASSCF ground singlets on CPU and GPU.')
register('cc_magnetic', 'cc_magnetic',
         doc='[E05, I01, I02, I07] CCSD GIAO shielding, g and hyperfine tensors, '
             'spin-spin ZFS, closed-shell nuclear couplings and longitudinal UHF spin response.')
register('cc_transverse', 'cc_transverse',
         doc='[I07, M6] UCCSD transverse nuclear spin response with explicit '
             'bias, magnetization constraint or zero-field spin projection.')
register('dlpno_field', 'dlpno_field',
         doc='[F03, F05] Total and fragment-pair relaxed densities and dipoles '
             'for closed and high-spin DLPNO-MP2 and CCSD on fixed domains.')
register('dlpno_hfc', 'dlpno_hfc',
         doc='[F05] High-spin DLPNO-CCSD first-order densities, HFC and EFG '
             'in ordinary PNO spaces, with QRO and ROHF references.')
register('dlpno_ump2', 'dlpno_ump2',
         doc='[D05, M5] Standalone unrestricted DLPNO-MP2 for UHF or UKS, '
             'relaxed densities and analytic gradients on CPU with optional GPU pair work.')
register('cosx', 'cosx',
         doc='[A01, M6] Molecular RIJCOSX SCF and gradients with screened exchange, '
             'range separation and variational or symmetric overlap fitting.')
register('cosx_mp2', 'cosx_mp2',
         doc='[D02, M6] RI-MP2 energy, relaxed density and nuclear gradient '
             'on a CPU RHF or UHF RIJCOSX reference. See dfmp2_grad for GPU.')
register('composite_3c_raman', 'composite_3c_raman',
         doc='[A06, I13] Static Raman tensors and mode activities for molecular 3c models')
register('eom_ops', 'eom_ops',
         doc='[G06, G08, G09] Paired EOM-EE absorption and circular dichroism from the ground or an excited state.')
register('composite_3c_hessian', 'composite_3c_hessian',
         doc='[A06, M6] Moving-grid KS-3c Hessians, dipole derivatives and IR intensities')
register('composite_3c', 'composite_3c',
         doc='[A06, M6] HF-3c, PBEh-3c, B3LYP-3c and HSE-3c with molecular basis sets, '
             'energy corrections, nuclear gradients and Hessians.')
register('mp2_dynamic', 'mp2_dynamic',
         doc='[D04, M3] Relaxed RHF and UHF RI-MP2 polarizabilities at real and '
             'imaginary frequencies on CPU or GPU.')
register('nearir_xtb', 'nearir_xtb',
         doc='[I13, M3] Near-IR overtone and combination intensities from a '
             'harmonic reference with displaced GFN2-xTB.')
register('anharmonic', 'anharmonic',
         doc='[I13, M3] Semiquartic force fields, zero-point corrections, VPT2, GVPT2 '
             'and near-IR overtones from electronic derivatives or a supplied field.')
register('rraman', 'rraman',
         doc='[roadmap G14/I13] Thermal resonance Raman from vertical gradients or '
             'two Hessians with Duschinsky mixing, linear dipoles and CUDA spectra.')
register('vibronic', 'vibronic',
         doc='[roadmap G14] Thermal absorption, fluorescence and radiative rates '
             'with Duschinsky mixing, linear dipole derivatives and CPU or GPU quadrature.')
register('phosphorescence', 'phosphorescence',
         doc='[roadmap G14] Spin-orbit mixed triplet emission, resolved sublevel '
             'spectra and thermal radiative rates with CPU or GPU quadrature.')
register('nonradiative', 'nonradiative',
         doc='[roadmap G14] Harmonic golden-rule intersystem crossing and internal '
             'conversion rates with spin-orbit or nonadiabatic couplings and optional '
             'CUDA vibrational integration, plus finite-mode vibronic dynamics.')
register('chiroptical', 'chiroptical',
         doc='[roadmap G14] Vibronic circular dichroism, circularly polarized fluorescence '
             'and phosphorescence with CPU or GPU spectral integration.')
register('asa', 'asa',
         doc='[roadmap G14] Absorption band fitting and joint absorption and resonance '
             'Raman excitation profile fitting with optional GPU quadrature.')
register('scf_raman', 'scf_raman',
         doc='[I13] Analytic static SCF Raman tensors and activities.')
register('raman_uks', 'raman_uks',
         doc='[O3] Raman activities for UHF/UKS (and RHF/RKS) on the GPU '
             '(raman_uks.eval_raman_intensity)')
register('ssc', 'ssc_gpu',
         doc='[O2] NMR spin-spin coupling (RHF/RKS) on the GPU (ssc_gpu.SSC)')
register('nbo', 'nbo',
         doc='[J02] Natural populations, bond orbitals and NLMOs, deletion energies and .47 export.')
register('ncs', 'ncs',
         doc='[J02] GIAO shielding by natural bond orbital and atom in vacuum or C-PCM.')
register('cas_pcm', 'cas_pcm',
         doc='[H03] Equilibrium CASCI and CASSCF reaction fields with optional point groups.')
register('magnetizability', 'magnetizability',
         doc='[I04, I06] Orbital magnetizability in vacuum or C-PCM with optional scalar '
             'ECP paths. All-electron spin-rotation and rotational g in vacuum or C-PCM.')
register('pnmr_relaxation', 'pnmr_relaxation',
         doc='[I01, I02, I10] Compute nuclear relaxation from paramagnetic fluctuations and diffusion.')
register('nmr', 'nmr',
         doc='[I05, I07, M3] Shielding tensors, orbital decomposition, '
             'NICS and spin couplings with conventional or fitted SCF and finite magnetic moments.')
register('pnmr', 'pnmr',
         doc='[I05, M3] Thermal spin shielding with zero-field splitting, '
             'state sums, susceptibility and point-dipole estimates.')
register('nmr_spectrum', 'nmr_spectrum',
         doc='[I05, M3] Coupled spin spectra with equivalent nuclei, '
             'isotope fractions and CPU or GPU diagonalization.')
register('nmr_uks', 'nmr_uks',
         doc='[O1] GIAO NMR shielding for UHF/UKS (nmr_uks.NMR), the GIAO '
             'two-electron term on the GPU (giao_jk)')
register('ccsd_t', 'ccsd_t',
         absent=[('gpu4pyscf.cc.ccsd_incore', 'CCSDBase.ccsd_t')],
         doc='[P1] closed-shell (T) on the device')

register('population', 'population',
         absent=[('gpu4pyscf.scf.hf', 'SCF.mulliken_pop'),
                 ('gpu4pyscf.scf.hf', 'SCF.mulliken_meta'),
                 ('gpu4pyscf.scf.hf', 'SCF.pop'),
                 ('gpu4pyscf.scf.uhf', 'UHF.mulliken_spin_pop'),
                 ('gpu4pyscf.scf.uhf', 'UHF.mulliken_meta_spin'),
                 ('gpu4pyscf.scf.rohf', 'ROHF.mulliken_pop'),
                 ('gpu4pyscf.scf.rohf', 'ROHF.mulliken_meta')],
         doc='[roadmap M1-2] Mulliken, meta-Löwdin and spin populations on '
             'the GPU (mf.mulliken_pop/mulliken_meta/pop/mulliken_spin_pop/'
             'mulliken_meta_spin), plus Löwdin populations and bond orders '
             'and Mayer bond orders/valences (population.lowdin_pop, '
             'lowdin_bond_order, mayer, analyze) and per-UNO compositions '
             '(uno_populations)')

register('frontier', 'frontier',
         doc='[J01] Resolve frontier orbitals by atom and angular momentum in shared or separate spin spaces.')
register('resp', 'resp',
         doc='[J01] Fit restrained electrostatic charges with quadratic or hyperbolic penalties.')
register('chelpg', 'chelpg',
         doc='[J01] Fit CHELPG charges from streamed electrostatic potentials with exact constraints.')

register('stockholder', 'stockholder',
         doc='[roadmap J01] Hirshfeld and MBIS populations, spin and '
             'atom-centered multipoles. CPU or GPU density and partition, '
             'host Becke grids, ORCA 7 calibrated Hirshfeld weights for '
             'H–Db and Mt–Cn, MBIS with closed-shell ECP cores. Spherical '
             'HF reference atoms require all-electron bases.')

register('atomic_response', 'atomic_response',
         doc='[roadmap I11] Common-origin atomic dipoles, quadrupoles, '
             'static and frequency-dependent electric response from fixed '
             'Hirshfeld weights and CPU or GPU CPHF/CPKS.')

register('local_spin', 'local_spin',
         doc='[roadmap J01] Clark–Davidson fragment spin correlations on '
             'CPU or GPU for determinants and spin-summed CAS density matrices.')

register('nto', 'nto_gpu',
         doc='[roadmap M1-2] natural transition orbitals (X or X+Y) and AO '
             'transition densities of RHF/RKS and UHF/UKS TDA/TDDFT states '
             'on the GPU (nto_gpu.get_nto, transition_dm, '
             'nto_transition_dm, analyze)')

register('excited_population', 'excited_population',
         doc='[roadmap G15] TDA and TDHF/TDDFT populations, transition and '
             'difference densities, attachment and detachment with Mulliken, '
             'Löwdin and Hirshfeld partitions. Optional orbital relaxation '
             'for conventional RHF/RKS and UHF/UKS on CPU or GPU.')

register('utd_hessian', 'utd_hessian',
         doc='[G01, G02] Analytic UHF and UKS TDA or full TD Hessians in '
             'vacuum and LR-C-PCM on CPU and GPU')
register('utd_response', 'utd_response',
         doc='[G01, I13] Spin-conserving open-shell excited-state multipoles, '
             'spin-dependent fields, IR, Raman and first hyperpolarizabilities')
register('xc_threshold', 'xc_threshold',
         doc='[G01, I12] Per-calculation LibXC density cutoffs for '
             'high-order spin-dependent response on CPU and GPU.')
register('utd_cpcm', 'utd_cpcm',
         doc='[G15] Spin-conserving UHF/UKS LR-C-PCM gradients and relaxed '
             'charge and spin densities for TDA and full TDHF/TDDFT')

register('td_point_potential', 'td_point_potential',
         doc='[G01, G02, G15] Opt-in point solute potentials for C-PCM SCF '
             'and restricted or unrestricted TD response on CPU and GPU')
register('scalar_point_potential', 'scalar_point_potential',
         doc='[I02, I08] Equilibrium C-PCM point solute potentials for '
             'scalar Hamiltonians, ground-state gradients and spectroscopy')
register('td_cpcm', 'td_cpcm',
         doc='[G01, G02, G15] Restricted singlet and triplet LR-C-PCM gradients '
             'and relaxed densities with TDA or full TDHF/TDDFT on CPU or GPU.')

register('td_ecp_grad', 'td_ecp_grad',
         doc='[G01, G02] Scalar ECP analytic TDA and TD excited-state gradients in vacuum.')
register('utd_window_grad', 'utd_window_grad',
         doc='[G01, G02] Canonical occupied and virtual pair windows in UHF and UKS TD gradients.')
register('td_window_grad', 'td_window_grad',
         doc='[G02, G05, G06, M3] Total gradients and relaxed densities of canonical '
             'restricted TD and TDA windows with frozen orbitals or selected pairs')
register('triplet_grad', 'triplet_grad',
         doc='[roadmap G02] Analytic triplet TDA and TDHF/TDDFT gradients '
             'from conventional molecular RHF/RKS on CPU or GPU, including '
             'moving grids, LR-C-PCM and cavity derivatives.')

register('dh_td_strength', 'dh_td_strength',
         doc='[G05, G08] RI-CIS(D) and double-hybrid absorption and ECD '
             'with energy shifts and fixed parent transition densities')
register('dh_td_grad', 'dh_td_grad',
         doc='[G05] Analytic gradients and permanent dipoles for double-hybrid '
             'TDA and TDDFT with conventional RKS or UKS parents and fitted doubles')
register('udh_td_grad', 'udh_td_grad',
         doc='[G05] Spin-resolved UKS double-hybrid TD gradients and permanent dipoles')
register('ucis_d_grad', 'ucis_d_grad',
         doc='[G05] Analytic gradients and static dipoles for spin-conserving '
             'RI-CIS(D) states on a conventional UHF reference')
register('cis_d_grad', 'cis_d_grad',
         doc='[G05] Analytic gradients and permanent dipoles for spin-scaled '
             'RI-CIS(D) states on a conventional RHF or UHF reference')
register('cis_d', 'cis_d',
         doc='[roadmap G05] Spin-resolved RI-CIS(D) excitation energies '
             'for singlet and triplet RHF and spin-conserving UHF CIS roots with optional '
             'frozen cores, orbital lists and singles pair masks on CPU or GPU. '
             'Independent SCF and doubles fits, same- and opposite-spin T and U coefficients.')

register('rohf_cis', 'rohf_cis',
         doc='[roadmap G03] Spin-scalar CIS/TDA and RPA on high-spin ROHF '
             'determinants with orbital windows and absorption on CPU or GPU.')

register('rocis', 'rocis',
         doc='[roadmap G03] Spin-adapted ROCIS for high-spin ROHF or ROKS with '
             'optional core PNOs and absorption on CPU or GPU.')

register('rocis_convergence', 'rocis_convergence',
         doc='[roadmap G03] Separate core PNO truncation from the effect of '
             'rebuilding the high-spin ROCIS Hamiltonian on rotated orbitals, '
             'and scan SOC absorption and RIXS maps over spin-free root cutoffs '
             'and RIXS maps over orbital windows.')

register('rocis_soc', 'rocis_soc',
         doc='[roadmap B03/G03] Spin-orbit state interaction, thermal absorption '
             'and explicit 2p core windows for high-spin ROCIS on CPU or GPU.')

register('rocis_rixs', 'rocis_rixs',
         doc='[roadmap G03] Resonant ROCIS scattering with two donor windows, '
             'optional SOC, core-hole widths from the character of each level '
             'and coherent intensity maps on CPU or GPU.')

register('dh_td', 'dh_td',
         doc='[roadmap G05/A05] Global and long-range corrected double-hybrid TDA and TDDFT '
             'excitation energies with RI doubles on CPU or GPU for RKS and UKS, including '
             'independent RI-J or RI-JK parents, spin-component and opposite-spin scaling, '
             'frozen cores, spin-resolved orbital lists and singles pair masks.')

register('stda', 'stda',
         doc='[G04, M6] Simplified TDA and TD-DFT absorption and ECD with '
             'vacuum or solvent-polarized orbitals, including scalar ECPs on CPU and GPU')
register('stda_grad', 'stda_grad',
         doc='[G04, M6] Analytic sTDA and sTD-DFT gradients with response '
             'of the selected pairs, perturbative energy shifts and static solvent')
register('xas', 'xas',
         doc='[roadmap G06] K-edge pre-edge absorption with orbital windows and '
             'optional Pipek-Mezey core localization. Restricted singlets or '
             'spin-conserving UHF/UKS, TDA and full TDHF/TDDFT on CPU or GPU.')

register('ops', 'ops',
         doc='[roadmap G06, G08] One-photon absorption and ECD for restricted '
             'and unrestricted references, including CIS/TDA excited-state '
             'transitions and spin-conserving full X,Y quadratic response. '
             'Multipoles and transverse plane waves on CPU or GPU.')

register('fod', 'fod',
         doc='[roadmap M1-2] FOD analysis (Grimme-Hansen; ORCA T_el rule): '
             'Fermi-smeared SCF, N_FOD, rho_FOD and its per-atom Mulliken '
             'partition on the GPU (fod.fod, fod.cube)')

register('active_space', 'active_space',
         doc='[roadmap M1-3] UHF natural (UNO), corresponding (UCO) and '
             'quasi-restricted (QRO) orbitals, AVAS on RHF/ROHF/QRO orbitals '
             'with SOMOs kept, DMET-CAS and APC-N selection, and orbital / '
             'active-space tracking across geometries and references '
             '(active_space.uno, uco, qro, avas, track)')

register('dlpno_mp2', 'dlpno_mp2',
         absent=[('gpu4pyscf.scf.hf', 'SCF.DLPNO_MP2')],
         doc='[roadmap M1-4] standalone DLPNO-MP2 (no CCSD/triples): RHF '
             'and high-spin ROHF/QRO energies and analytic gradients, including '
             'multi-level pair rules and open-shell RMP2 singles '
             '(dlpno_mp2.DLPNO_MP2, mf.DLPNO_MP2)')

register('somf', 'somf',
         doc='[B03, M2] Spin-orbit mean-field AO operators with an explicit total density')
register('cas_magnetic', 'cas_magnetic',
         doc='[H13, M5] Scalar correlated energies and effective Hamiltonians '
             'for spin-orbit state mixing and CAS magnetic observables.')
register('qdpt', 'qdpt',
         doc='[H13, I01, I03, M2] CASCI spin-orbit state interaction, diagonal SC-NEVPT2, '
             'mixed-state operators, effective g, zero-field splitting and magnetic response')
register('spin_spin', 'spin_spin',
         doc='[H13, I03, M2] Dipolar electron spin-spin coupling in the CAS basis, '
             'first-order splitting and joint spin-orbit plus spin-spin state interaction')
register('soc_td', 'soc_td',
         doc='[B03, G07, M2] Restricted SOC-TDA and SOC-TDHF/TDDFT state interaction '
             'and length-gauge absorption strengths')
register('mcd', 'mcd',
         doc='[G08, H13, I10, M3] Finite-field magnetic circular dichroism and magnetic '
             'response from restricted TD or CAS spin-orbit state interaction')

register('magrelax', 'magrelax',
         doc='[I10, M3] Projected spin–phonon coupling, population relaxation and '
             'secular dynamics, two-phonon rates and complex AC susceptibility')

register('td_hessian', 'td_hessian',
         doc='[G01, G02, M3] Analytic Hessians for isolated restricted full TDHF and '
             'TDDFT singlets and triplets in vacuum and LR-C-PCM')
register('td_response', 'td_response',
         doc='[G01, I11–I13, M3] Static response, first hyperpolarizability, IR and '
             'Raman of isolated full TDHF and TDDFT states, including LR-C-PCM')
register('tda_hessian', 'tda_hessian',
         doc='[G01, M3] Analytic singlet and triplet CIS/TDA Hessians, including '
             'range-separated hybrids, tau meta-GGAs and LR-C-PCM with '
             'Gaussian or point solute potentials')
register('tda_response', 'tda_response',
         doc='[G01, I11–I13, M3] Static electric response, first hyperpolarizability, '
             'IR and Raman of isolated restricted CIS/TDA states, including LR-C-PCM')
register('kramers', 'kramers',
         doc='[I02, M5] Kramers-doublet g and hyperfine tensors with optional '
             'two-electron gauge contributions for CAS and RAS')
register('mossbauer_dynamics', 'mossbauer_dynamics',
         doc='[I08, I10] Propagate iron nuclear coherences through stochastic changes in hyperfine fields.')
register('mossbauer', 'mossbauer',
         doc='[I08, M3/M6] Calibrated 57Fe isomer shifts, quadrupole splitting '
             'and hyperfine spectra with Cartesian and mode derivatives, '
             'including scalar DKH and X2C')

register('cas_xray', 'cas_xray',
         doc='[H15, M4] CAS and RAS core spectra with spin-orbit coupling and '
             'electric dipole and quadrupole transitions')

register('eda_channels', 'eda_channels',
         doc='[J03] Resolve NOCV subspaces into signed fragment population changes and residuals.')
register('eda_motion', 'eda_motion',
         doc='[J03, I13] Resolve Pauli and orbital charge derivatives on moving planes.')
register('eda_boundary_motion', 'eda_boundary_motion',
         doc='[J03, I13] Follow equal-density fragment boundaries under nuclear motion.')
register('eda_displacement', 'eda_displacement',
         doc='[J01, J03] Integrate Gaussian densities over oriented planes and half-spaces.')
register('adld', 'adld',
         doc='[J04/F04, M3] LED dispersion interaction densities, atom and '
             'fragment dispersion energies from LED, HFLD, VV10 and D3/D4')

register('eda_nocv', 'eda_nocv',
         doc='[J03, M3] Energy decomposition and NOCV pairs for HF, KS and '
             'double hybrids including relaxed RI-MP2 densities')

register('magnetic_pc', 'magnetic_pc',
         doc='[B02, M6] Scalar DKH, X2C and ZORA spin and nucleus-orbit '
             'magnetic operators with point or Gaussian magnetization')

register('dkh_hfc', 'dkh_hfc',
         doc='[B02/I02, M6] One-electron DKH spin-orbit hyperfine response '
             'and analytic nuclear derivatives for open-shell HF and KS in vacuum or C-PCM')

register('nuclear_isotopes', 'nuclear_isotopes',
         doc='[I02, I05, I07, I08] Magnetic mass-number selection and consistent site-resolved spin, g and Q.')
register('efg_hfc', 'efg_hfc',
         doc='[I02, M1/M3/M6] Electric field gradients, contact densities and '
             'spin hyperfine tensors with analytic HF and KS nuclear derivatives '
             'in vacuum and equilibrium PCM, including scalar DKH and X2C '
             'derivatives and ZORA spin response')

register('broken_symmetry', 'broken_symmetry',
         doc='[roadmap M1-5] broken-symmetry exchange couplings: fragment '
             'spin-flip guess, HS/BS UHF/UKS on the GPU, J1/J2/J3 '
             '(Noodleman/Bencini/Yamaguchi, H = -2J SA.SB) '
             'and collinear multicenter fits (broken_symmetry.broken_symmetry, '
             'exchange_couplings, fit_exchange, multicenter_exchange)')

register('delta_scf', 'delta_scf',
         doc='[roadmap M1-6] ΔSCF excited and ionised states with MOM/IMOM '
             'occupations on the GPU SCF, ZRB spin-purified singlets, state '
             'diagnostics and tracking across geometries '
             '(delta_scf.excite, singlet, track, mom)')

register('ecd', 'ecd',
         doc='[roadmap M1-7] ECD rotatory strengths of RHF/RKS TDA/TDDFT '
             'states, length and velocity gauge, explicit gauge origin '
             '(ecd.rotatory_strengths, spectrum); ADC(2) EE oscillator '
             'strengths and IP/EA spectroscopic factors come with the adc '
             'feature (RADC(compute_properties=True))')

register('dlpno', 'dlpno_ccsd_t',
         absent=[('gpu4pyscf.scf.hf', 'SCF.DLPNO_CCSD_T')],
         doc='[P1x] DLPNO-CCSD(T0)/(T) on the GPU, closed shell (Psi4 1.11 '
             'algorithm) and high-spin open shell (ROHF / QRO), Loose / Normal '
             '/ Tight PNO, optional RHF gross populations, independent singles and NEV doublets, '
             'multi-level energies and CCSD fragment-pair gradients via fragments and pair_levels, '
             'and local energy decomposition via led=True '
             '(dlpno_ccsd_t.DLPNO_CCSD_T, mf.DLPNO_CCSD_T)')

register('hfld', 'hfld',
         absent=[('gpu4pyscf.scf.hf', 'SCF.HFLD')],
         doc='[roadmap A10/J04] Hartree-Fock plus London dispersion from '
             'projected inter-subsystem DLPNO doubles, RHF / ROHF / UHF / QRO, '
             'optional NEV-PNO pair densities for a single SOMO '
             '(hfld.HFLD, mf.HFLD)')

__all__ = ['FEATURES', 'register', 'check_absent', 'enable', 'enable_all',
           'enabled', 'attach', 'register_gpu_module', 'cpu_fallback',
           'not_available', 'is_absent']
