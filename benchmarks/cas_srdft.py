"""CAS-srDFT and (complex-)translated MC-PDFT against ORCA 7.0.0.

    python -m benchmarks.cas_srdft

The ORCA energies are stored in data/cas_srdft_orca7.json.  ORCA's srLDA
correlation is built on VWN5, that of libxc (used here) on PW92.  In the
functional of Paziani et al. the uniform-gas energy e_c enters the
short-range part as  e_c (1 + 4 x)/(1 + x)^4  with x = (0.784949 r_s mu)^2.
The last column of the srLDA rows is the difference expected from this.
"""
import json
from pathlib import Path

import numpy as np
from pyscf import gto, mcscf, scf
from pyscf.dft import numint

from electrolites import ct_mcpdft
from electrolites.cas_srdft import CASsrDFT

DATA = json.loads(Path(__file__).with_name('data').joinpath('cas_srdft_orca7.json').read_text())


def casscf(system):
    ref = DATA['systems'][system]
    mol = gto.M(atom=ref['atom'], spin=ref['spin'], basis=DATA['basis'], verbose=0)
    mf = scf.RHF(mol).run(conv_tol=1e-12)
    s = ref['spin'] / 2
    mc = mcscf.CASSCF(mf, *ref['cas']).fix_spin_(ss=s * (s + 1))
    if ref['nroots'] > 1:
        mc = mc.state_average_([1 / ref['nroots']] * ref['nroots'])
    mc.conv_tol, mc.conv_tol_grad = 1e-11, 1e-6
    return mc


def vwn5_minus_pw92(sr):
    """First-order energy change on replacing PW92 by VWN5 (closed or open shell)."""
    ni, g = numint.NumInt(), sr.grids
    ao = ni.eval_ao(sr.base.mol, g.coords)
    d, m = (ni.eval_rho(sr.base.mol, ao, x) for x in (sr.dm, sr.spin_dm))
    ok = d > 1e-10
    d, m, w = d[ok], m[ok], g.weights[ok]
    rho = np.array([d + m, d - m]) / 2
    e = [ni.eval_xc(f',{c}', rho, spin=1, deriv=0)[0] for c in ('LDA_C_VWN', 'LDA_C_PW')]
    x = (.784949 * (3 / (4 * np.pi * d)) ** (1 / 3) * sr.mu) ** 2
    return float((w * d * (e[0] - e[1]) * (1 + 4 * x) / (1 + x) ** 4).sum())


def main():
    print('CAS-srDFT: difference from ORCA, mEh')
    print('system xc     mu   functional  largest state  linearized states  VWN5 - PW92')
    start = {g: casscf(g).run() for g in DATA['systems']}
    for r in DATA['srdft']:
        sr = CASsrDFT(casscf(r['system']), r['mu'], r['xc']).run(start[r['system']].mo_coeff)
        states = 1e3 * abs(sr.e_states_ss - r['states']).max()
        lin = 1e3 * abs(sr.e_states - r['states_ci_dft']).max() if 'states_ci_dft' in r else None
        print(f'{r["system"]:6s} {r["xc"]:6s} {r["mu"]:3.1f} {1e3 * (sr.e_tot - r["e_tot"]):11.4f} '
              f'{states:14.4f} ' + (f'{lin:18.4f}' if lin is not None else ' ' * 18)
              + (f'{-1e3 * vwn5_minus_pw92(sr):13.4f}' if r['xc'] == 'srLDA' else ''), flush=True)

    print('\nneon, one determinant: difference from ORCA, mEh')
    mf = scf.RHF(gto.M(atom='Ne', basis=DATA['basis'], verbose=0)).run(conv_tol=1e-12)
    for r in DATA['neon']:
        sr = CASsrDFT(mcscf.CASSCF(mf, 5, 10), r['mu'] or 1e-6, r['xc']).run()
        print(f'{r["xc"]:6s} {r["mu"]:5.1f} {1e3 * (sr.e_tot - r["e_tot"]):9.4f}'
              + (f'{-1e3 * vwn5_minus_pw92(sr):13.4f}' if r['xc'] == 'srLDA' else ''), flush=True)
    pbe = [r['e_tot'] for r in DATA['neon'] if r['xc'] == 'srPBE' and r['mu'] == 0][0]
    print('ORCA srPBE(mu = 0) - ORCA RKS PBE:',
          f'{1e3 * (pbe - DATA["neon_kohn_sham"]["PBE"]):.4f}')

    print('\nMC-PDFT: difference from ORCA, mEh (PBE0 with hybrid="exchange")')
    for r in DATA['mcpdft']:
        mc = start[r['system']]
        out = ct_mcpdft.energy(mc, r['functional'], hybrid='exchange')
        text = ''
        if r['functional'].endswith('PBE0') and mc.mol.spin:
            # ORCA uses the spin-free exchange -1/4 Tr K[D] D for open shells
            a, b = mc.make_rdm1s()
            e = out['e_tot'] + .25 * .25 * np.sum(mc._scf.get_k(mc.mol, a - b) * (a - b))
            text = f'   with spin-free exact exchange {1e3 * (e - r["e_tot"]):.4f}'
        print(f'{r["system"]:4s} {r["functional"]:6s} CASSCF {1e3 * (mc.e_tot - r["casscf"]):8.4f} '
              f'E {1e3 * (out["e_tot"] - r["e_tot"]):9.4f}{text}', flush=True)


if __name__ == '__main__':
    main()
