"""CAS-srDFT and (complex-)translated MC-PDFT against ORCA 7.0.0.

    python -m benchmarks.cas_srdft

The ORCA energies are stored in data/cas_srdft_orca7.json.
"""
import json
from pathlib import Path

import numpy as np
from pyscf import gto, mcscf, scf

from electrolites import ct_mcpdft
from electrolites.cas_srdft import CASsrDFT

DATA = json.loads(Path(__file__).with_name('data').joinpath('cas_srdft_orca7.json').read_text())


def casscf(system):
    ref = DATA['systems'][system]
    mol = gto.M(atom=ref['atom'], spin=ref['spin'], basis=DATA['basis'], verbose=0)
    mf = scf.RHF(mol).run(conv_tol=1e-12)
    s = ref['spin'] / 2
    # the default penalty of 0.2 leaves a triplet among the ethylene singlets
    mc = mcscf.CASSCF(mf, *ref['cas']).fix_spin_(ss=s * (s + 1), shift=1.)
    if ref['nroots'] > 1:
        mc = mc.state_average_([1 / ref['nroots']] * ref['nroots'])
    mc.conv_tol, mc.conv_tol_grad = 1e-11, 1e-6
    return mc


def setting(xc):
    """The conventions of ORCA: VWN5 in srLDA, spin-free exact exchange."""
    return {'correlation': 'VWN5' if xc == 'srLDA' else 'PW92', 'exchange': 'spinfree'}


def mh(energies, reference):
    return ' '.join(f'{x:10.4f}' for x in 1e3 * (np.atleast_1d(energies) - reference))


def main():
    print('CAS-srDFT: difference from ORCA, mEh')
    print('system xc     mu   functional  largest state  linearized states   with ORCA settings')
    start = {g: casscf(g).run() for g in DATA['systems']}
    for r in DATA['srdft']:
        args, mo = (r['mu'], r['xc']), start[r['system']].mo_coeff
        sr = CASsrDFT(casscf(r['system']), *args).run(mo)
        same = CASsrDFT(casscf(r['system']), *args, **setting(r['xc'])).run(mo)
        states = 1e3 * abs(sr.e_states_ss - r['states']).max()
        lin = 1e3 * abs(sr.e_states - r['states_ci_dft']).max() if 'states_ci_dft' in r else None
        print(f'{r["system"]:6s} {r["xc"]:6s} {r["mu"]:3.1f} {1e3 * (sr.e_tot - r["e_tot"]):11.4f} '
              f'{states:14.4f} ' + (f'{lin:18.4f}' if lin is not None else ' ' * 18)
              + f'{1e3 * (same.e_tot - r["e_tot"]):13.4f}', flush=True)

    print('\nneon, one determinant: difference from ORCA, mEh (VWN5 in srLDA)')
    mf = scf.RHF(gto.M(atom='Ne', basis=DATA['basis'], verbose=0)).run(conv_tol=1e-12)
    for r in DATA['neon']:
        sr = CASsrDFT(mcscf.CASSCF(mf, 5, 10), r['mu'] or 1e-6, r['xc'], **setting(r['xc'])).run()
        print(f'{r["xc"]:6s} {r["mu"]:5.1f} {1e3 * (sr.e_tot - r["e_tot"]):9.4f}', flush=True)
    pbe = [r['e_tot'] for r in DATA['neon'] if r['xc'] == 'srPBE' and r['mu'] == 0][0]
    print('ORCA srPBE(mu = 0) - ORCA RKS PBE:',
          f'{1e3 * (pbe - DATA["neon_kohn_sham"]["PBE"]):.4f}')

    print('\nMC-PDFT: difference from ORCA, mEh (PBE0 with the spin-free exchange)')
    for r in DATA['mcpdft']:
        mc = start[r['system']]
        e = ct_mcpdft.energy(mc, r['functional'], hybrid='spinfree')['e_tot']
        print(f'{r["system"]:4s} {r["functional"]:6s} CASSCF {1e3 * (mc.e_tot - r["casscf"]):8.4f} '
              f'E {1e3 * (e - r["e_tot"]):9.4f}', flush=True)

    print('\non-top functionals: difference from ORCA for every state, mEh')
    cache = {}
    for r in DATA['on_top']:
        g, name, mc = r['system'], r['functional'], start[r['system']]
        kind = name.removeprefix('CI-')
        if r['mu'] is None:
            if name != kind:
                e = ct_mcpdft.ci_energies(mc, kind, hybrid='spinfree')[0]
            else:
                e = [ct_mcpdft.energy(mc, kind, k, hybrid='spinfree')['e_tot']
                     for k in range(len(r['states']))]
        else:
            xc = 'sr' + kind.split('t', 1)[1]
            key = g, xc, r['mu']
            if key not in cache:
                cache[key] = CASsrDFT(casscf(g), r['mu'], xc, **setting(xc)).run(mc.mo_coeff)
            t = cache[key].translated('ct' in kind)
            e = t['e_states' if name != kind else 'e_states_ss']
        print(f'{g:5s} {name:12s} {r["mu"] or "":4} {mh(e, r["states"])}', flush=True)

    print('\none determinant, where sr-ct equals the parent functional: '
          'violation in ORCA, mEh')
    for r in DATA['identities']:
        print(f'{r["system"]:22s} {r["functional"]:9s} {r["mu"]:5.1f} '
              f'{1e3 * (r["translated"] - r["variational"]):9.4f}')


if __name__ == '__main__':
    main()
