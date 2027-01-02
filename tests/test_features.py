"""The interface for added features (`electrolites/features.py`).

A throw-away feature is registered and enabled to check every path a real
one (stability, CCSD(T), CASSCF, ...) will take:

* the "absent upstream" check passes on a missing or ``NotImplemented`` slot
  and refuses a filled one, in ``check_absent`` and in ``enable(strict=True)``;
* ``attach`` binds a method and refuses to shadow an existing one;
* ``register_gpu_module`` makes PySCF's ``to_gpu()`` find the GPU class;
* ``cpu_fallback`` warns and returns the PySCF object.

    python tests/test_features.py
"""
import os
import sys
import tempfile
import types
import warnings

import electrolites
from electrolites import features

from pyscf import gto, lib                                   # noqa: E402
from gpu4pyscf import scf                                    # noqa: E402

fails = []


def report(label, ok, detail=''):
    if not ok:
        fails.append(label)
    print(f'  {"ok  " if ok else "FAIL"} {label:52s} {detail}', flush=True)


# a CPU class in a fake PySCF module, so that `to_gpu` has something to map
cpu_mod = types.ModuleType('pyscf.elselftest')


class Thing(lib.StreamObject):
    to_gpu = lib.to_gpu

    def __init__(self, x=1):
        self.x = x


Thing.__module__ = 'pyscf.elselftest'
cpu_mod.Thing = Thing
sys.modules['pyscf.elselftest'] = cpu_mod

# the feature's own module: what `enable` imports.  Written to a temporary
# directory on the package path, so nothing runs until `enable` imports it
feat_src = '''
from gpu4pyscf.scf import hf
from electrolites.features import attach, register_gpu_module
import types

def selftest(self):
    return "gpu-feature"

attach(hf.RHF, "electrolites_selftest", selftest)

gpu = types.ModuleType("gpu4pyscf.elselftest")
class Thing:
    @classmethod
    def from_cpu(cls, obj):
        out = cls(); out.x = obj.x; return out
Thing.__module__ = "gpu4pyscf.elselftest"
gpu.Thing = Thing
register_gpu_module("gpu4pyscf.elselftest", gpu)
'''
tmp = tempfile.mkdtemp(prefix='elfeat_')
with open(os.path.join(tmp, '_selftest_feature.py'), 'w') as f:
    f.write(feat_src)
electrolites.__path__.append(tmp)
features.register('selftest', '_selftest_feature',
                  absent=[('gpu4pyscf.scf.hf', 'RHF.electrolites_selftest'),
                          ('gpu4pyscf.scf.hf', 'RHF.stability')],
                  gpu_modules=['gpu4pyscf.elselftest'])
features.register('clash', '_selftest_feature',
                  absent=[('gpu4pyscf.scf.hf', 'RHF.Gradients')])

res = features.check_absent(['selftest', 'clash'])
report('missing + NotImplemented slots count as absent',
       res['selftest'] is None, str(res['selftest']))
report('a filled upstream slot is reported', res['clash'] is not None)
try:
    electrolites.enable('clash')
    report('enable(strict) refuses a filled slot', False, 'did not raise')
except RuntimeError:
    report('enable(strict) refuses a filled slot', True)

electrolites.enable('selftest')
mol = gto.M(atom='H 0 0 0; H 0 0 0.74', basis='sto-3g', verbose=0)
mf = scf.RHF(mol)
report('enable() attaches the method',
       mf.electrolites_selftest() == 'gpu-feature')
report('enabled() lists it', 'selftest' in electrolites.enabled())
g = Thing(x=7).to_gpu()
report('to_gpu() finds the registered GPU module',
       type(g).__module__ == 'gpu4pyscf.elselftest' and g.x == 7)
res = features.check_absent(['selftest'])
report('our own registered module is not a clash', res['selftest'] is None,
       str(res['selftest']))
try:
    features.attach(scf.hf.RHF, 'Gradients', lambda self: None)
    report('attach() refuses to shadow', False, 'did not raise')
except RuntimeError:
    report('attach() refuses to shadow', True)

with warnings.catch_warnings(record=True) as w:
    warnings.simplefilter('always')
    cpu = features.cpu_fallback(mf.run(), 'selftest', 'no GPU path')
report('cpu_fallback warns and returns PySCF',
       type(cpu).__module__.startswith('pyscf.')
       and any('cpu_fallback' in str(x.message) for x in w))

drivers = {
    'ccsd_f12': 'CCSDF12',
    'cim': 'CIM', 'ucim': 'UCIM',
    'udlpno_f12': 'UDLPNOCCSDF12',
    'dlpno_f12': 'DLPNOF12',
    'vibrational_rotor': 'ensemble', 'ailft_three_soc': 'spectrum',
    'vibrational_average': 'average',
    'eda_channels': 'analyze',
    'eda_motion': 'kernel',
    'eda_displacement': 'analyze',
    'eda_nocv': 'eda',
    'adld': 'interaction_density',
    'oodh': 'OODH',
    'mp2_spatial_raman': 'kernel',
    'mp2_density_motion': 'kernel',
    'mp2_hyper_raman': 'kernel',
    'mp2_ir': 'kernel',
    'mp2_hessian': 'kernel',
    'scf_raman': 'raman',
    'mp2_raman': 'kernel',
    'mp2_vcd': 'kernel',
    'mp2_magnetizability': 'kernel',
    'mp2_ssc': 'kernel',
    'mp2_efg': 'kernel',
    'mp2_shielding': 'kernel',
    'mp2_rotation': 'spin_rotation',
    'mp2_magnetic': 'shielding', 'oomp2': 'MP2', 'csf_ropt2': 'gradient',
    'cas_ramsey': 'spin_spin', 'casscf_ramsey': 'spin_spin',
    'vibrational_resonance': 'Model', 'cc_soc_zfs': 'zfs',
    'dlpno_field': 'kernel', 'cc_transverse': 'spin_spin',
    'projected_quadratic': 'Quadratic',
    'cc2_grad': 'kernel', 'projected_response': 'Response',
    'projected_grad': 'make_rdm12s',
    'cc2_quadratic': 'hyperpolarizability', 'cc2_mcd': 'mcd',
    'rotor_lte': 'absorption', 'rotor_profile': 'spectrum',
    'ccsd_quadratic': 'hyperpolarizability', 'ccsd_mcd': 'mcd',
    'rotor_lines': 'spectrum',
    'rotor_distortion': 'tensor',
    'cc_polarizability': 'polarizability',
    'cc2_response': 'CC2', 'dh_dynamic': 'polarizability',
    'cc_pcm': 'CCSD',
    'cc_magnetic': 'solve',
    'dlpno_hfc': 'kernel',
    'dlpno_ump2': 'DLPNO_UMP2',
    'cosx': 'cosx',
    'cosx_mp2': 'cosx_mp2',
    'composite_3c_raman': 'raman',
    'eom_ops': 'analyze',
    'composite_3c_hessian': 'kernel',
    'composite_3c': 'composite',
    'mp2_dynamic': 'polarizability', 'nearir_xtb': 'force_field',
    'anharmonic': 'vpt2',
    'cvs_grad': 'kernel', 'eom_degenerate': 'kernel', 'tda_hessian': 'kernel',
    'tda_response': 'polarizability',
    'utd_hessian': 'kernel', 'utd_response': 'operators',
    'td_hessian': 'kernel', 'td_response': 'polarizability',
    'radc_grad': 'kernel', 'dh_td_grad': 'analyze', 'udh_td_grad': 'analyze',
    'radc_triplet': 'solve', 'adc_rixs': 'analyze', 'dh_td_strength': 'analyze',
    'adc_excited_polarizability': 'analyze',
    'adc_raman': 'run',
    'adc_second_hyperpolarizability': 'run',
    'adc_light_scattering': 'analyze',
    'adc_hyperpolarizability': 'run',
    'adc_mcd_b': 'analyze',
    'adc_tpcd': 'analyze',
    'adc_two_photon': 'analyze',
    'adc_polarizability': 'run',
    'adc_cvs_quadratic': 'kernel',
    'adc_cvs_vibration': 'Scanner',
    'adc_ion_vibration': 'Scanner', 'adc_vibration': 'Scanner', 'adc_ee': 'solve', 'uadc_count': 'audit',
    'adc_charged': 'solve',
    'adc_ion_configurations': 'analyze',
    'adc_configurations': 'analyze',
    'adc_cis_homing': 'select',
    'adc_ic': 'blocks',
    'steom': 'prepare',
    'steom_pcm': 'prepare',
    'steom_soc': 'run',
    'adc_soc_rixs': 'run',
    'adc_soc': 'run',
    'pressure_td_hessian': 'analyze',
    'adc_degenerate': 'kernel', 'radc_count': 'below', 'uadc_grad': 'kernel', 'ucis_d_grad': 'analyze',
    'cis_d': 'solve_window', 'cis_d_grad': 'kernel', 'dh_td': 'solve_window',
    'rraman': 'adiabatic_hessians', 'adc_ops': 'analyze',
    'cc_triples': 'IterativeCC', 'ccsdtq': 'CCSDTQ',
    'projected_triples': 'ProjectedTriples',
    'cc_family': 'kernel', 'pccsd': 'kernel',
    'drop': 'build', 'isodensity': 'build', 'nonelectrostatic': 'solvation',
    'ceh': 'charges',
    'draco': 'attach', 'draco_hessian': 'analyze',
    'isodensity_electric': 'analyze',
    'isodensity_hessian': 'analyze', 'nle_hessian': 'analyze',
    'nonradiative': 'ic_dynamics',
    'cosmors_geometry': 'segment_response',
    'moist_hessian': 'kernel',
    'cosmors': 'ln_gamma',
    'moist_ri': 'orca_report',
    'moist_nle': 'parameter_derivatives',
    'moist_lpb': 'parameter_derivatives',
    'moist_slic': 'parameter_derivatives',
    'moist_radii': 'RadiiSet',
    'moist_thermo': 'from_frequencies',
    'moist': 'attach', 'pressure': 'attach',
    'pressure_td': 'solve', 'xc_threshold': 'density_threshold',
    'ri_rpa': 'RPA', 'rpa': 'RPA', 'solvent_corr': 'MP2',
    'magnetic_pc': 'magnetic_operators', 'x2c_coulomb': 'solve',
    'x2c_mean_field': 'solve', 'x2c_magnetic_response': 'analyze',
    'x2c_spinor': 'solve',
    'spinor_doublet': 'project',
    'spinor_vcd': 'kernel',
    'spinor_rotation': 'kernel',
    'spinor_ssc': 'kernel',
    'spinor_london_response': 'kernel',
    'spinor_magnetic_response': 'kernel',
    'spinor_response': 'kernel',
    'spinor_quadratic': 'kernel',
    'spinor_raman': 'kernel',
    'spinor_hessian': 'kernel',
    'aniso': 'crystal_axes',
    'soc_phonon': 'frame',
    'spinor_magnetism': 'one_electron',
    'spinor_spectrum': 'one_electron',
    'spinor_velocity': 'kernel',
    'uadc_rixs_final_resolvent': 'run',
    'adc_rixs_vibronic': 'spectrum',
    'adc_rixs_final_resolvent': 'run',
    'aniso_spin_wave': 'SpinWave',
    'aniso_dipolar_lattice': 'DipolarLattice',
    'aniso_weiss': 'Weiss',
    'aniso_ins': 'Scattering',
    'aniso_tunneling': 'crossing',
    'aniso_virtual': 'downfold',
    'aniso_exchange': 'project',
    'aniso_giant_spin': 'from_pseudospin',
    'aniso_magnetocaloric': 'thermodynamics',
    'aniso_endor': 'Spectrometer',
    'aniso_hartmann_hahn': 'HartmannHahn',
    'aniso_spin_lock': 'SpinLock',
    'aniso_sequential_readout': 'SequentialReadout',
    'aniso_dd_sensing': 'Magnetometer',
    'aniso_optical_fid': 'OpticalFID',
    'aniso_optical_polarization': 'Polarizer',
    'aniso_pulsed_odmr': 'PulsedODMR',
    'aniso_odmr': 'ODMR',
    'aniso_zulf': 'ZULF',
    'aniso_cidnp': 'CIDNP',
    'aniso_cross_effect': 'CrossEffect',
    'aniso_dnp': 'SolidEffect',
    'frontier': 'kernel',
    'resp': 'kernel',
    'chelpg': 'kernel',
    'nqr': 'Nucleus',
    'aniso_musr': 'Cluster',
    'aniso_radical_pair': 'Pair',
    'aniso_nuclear_bath': 'Bath',
    'aniso_deer': 'Experiment',
    'aniso_eseem': 'hyscore',
    'aniso_hyperfine_epr': 'from_tensors',
    'aniso_cw_epr': 'spectrum',
    'aniso_local': 'Cluster',
    'spinor_efg': 'gradients',
    'displacement_motion': 'kernel',
    'spinor_spatial_raman': 'kernel',
    'spinor_displacement': 'kernel',
    'spinor_multipole': 'kernel',
    'aniso_data': 'fit',
    'aniso_zeeman': 'magnetization',
    'aniso_torque': 'rotation',
    'aniso_zeem': 'spectrum',
    'uadc_cvs_resolvent': 'run',
    'adc_cvs_resolvent': 'run',
    'moist_electric': 'analyze',
    'spinor_noci': 'solve',
    'dkh_hfc': 'analyze',
    'nuclear_isotopes': 'select',
    'efg_hfc': 'gradients', 'kramers': 'hyperfine_gauge_2e',
    'mossbauer_dynamics': 'Switching',
    'mossbauer': 'spectrum_gradient', 'multipole': 'velocity_polarizability',
    'sgsdft': 'analyze',
    'soc_response': 'moments',
    'soc_magnetism': 'MagneticMultiplets',
    'td_ecp_grad': 'kernel',
    'utd_window_grad': 'analyze',
    'td_window_grad': 'analyze',
    'symmetry': 'PetiteList', 'triplet_grad': 'analyze', 'eom_ccsd2': 'PairedRoots',
    'ailft_intensities': 'absorption', 'eom_ccsd2_grad': 'kernel',
    'eom_ccsd2_degenerate': 'kernel',
    'ailft_orbital': 'Problem',
    'ailft': 'ailft', 'ailft_shells': 'two_shell', 'ailft_three': 'three_shell',
    'ac0': 'analyze',
    'ct_mcpdft_grad': 'response', 'cas_srdft_response': 'response',
    'nbo': 'npa', 'ncs': 'ncs',
    'magnetizability': 'magnetizability', 'cas_pcm': 'SolvatedCAS',
    'pnmr_relaxation': 'ElectronicNoise',
    'nmr': 'orbital_shielding', 'pnmr': 'from_tensors',
    'nmr_spectrum': 'simulate', 'cas_magnetic': 'CASReference',
    'cas_srdft': 'CASsrDFT', 'ct_mcpdft': 'energy',
    'caspt2': 'CASPT2', 'caspt2k': 'CASPT2K',
    'multistate_pt2_spin': 'spin_tensors',
    'mrpt2_spin': 'transition',
    'mrpt2_transitions': 'transition',
    'ms_caspt2_density': 'state_densities',
    'qd_nevpt_density': 'state_densities',
    'qd_nevpt_bloch': 'diagonalize',
    'caspt2k_transitions': 'transition',
    'ormas': 'restrict', 'frozen_core': 'separate_core', 'fic_mrci': 'fic_mrci',
    'dmrg_density': 'state_densities', 'dmrg_csf': 'DMRGCSFNEVPT2',
    'dmrg': 'DMRGCI', 'dmrg_nevpt2': 'DMRGQDNEVPT2',
    'selected_ci': 'SelectedCI', 'sci_nevpt2': 'SCIQDNEVPT2',
    'fic_mrci_spin_projected': 'project',
    'fic_mrci_projected': 'project',
    'fic_mrci_spin': 'transition',
    'fic_mrci_transitions': 'transition',
    'fic_mrci_response': 'IntegralDerivatives',
    'fic_nevpt_spin': 'transition',
    'fic_nevpt_transitions': 'transition',
    'fic_nevpt': 'fic_nevpt', 'smartscf': 'kernel',
    'dcdcas': 'dcdcas2', 'dcdcas_grad': 'response',
    'atomic_response': 'analyze', 'scalar_rel': 'scaled_zora', 'adc': 'UADC',
    'uadc_population': 'solve', 'uadc_cvs': 'CVSIP', 'uadc_xas': 'CVSEE',
    'radc_cvs': 'CVSIP', 'uadc_tracking': 'UADCTracker',
    'adc_tracking': 'RADCTracker', 'adc_population': 'solve',
    'ueom_sf_spin': 'kernel',
    'dfueom': 'EOMEESpinFlip', 'ueom_sf_density': 'kernel', 'ueom_sf_relaxed': 'solve',
    'ueom_sf_tracking': 'SFTracker', 'ueom_sf_grad': 'kernel', 'ueom_sf_scanner': 'Scanner',
    'ueom_sf_degenerate': 'kernel',
    'td_point_potential': 'attach', 'scalar_point_potential': 'attach',
    'td_cpcm': 'analyze', 'utd_cpcm': 'analyze', 'stda': 'analyze', 'stda_grad': 'analyze',
}
electrolites.enable(*drivers)
for feature, driver in drivers.items():
    module = getattr(electrolites, features.FEATURES[feature]['module'], None)
    report(f'enable({feature!r}) loads {driver}',
           feature in electrolites.enabled() and callable(getattr(module, driver, None)))

print('FAILED: ' + ', '.join(fails) if fails else 'all passed')
sys.exit(1 if fails else 0)
