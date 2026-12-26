"""STEOM-CCSD with spin-orbit coupling and in C-PCM against stored ORCA 7 values.

python -m benchmarks.steom_env          comparison with ORCA (CPU)
python -m benchmarks.steom_env --fci    couplings of water, 6-31G, against full CI
"""
import argparse
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
from pyscf import fci, gto, mcscf, scf
from pyscf.data import nist

from benchmarks.solvent_corr import Cavity as Surface
from benchmarks.steom import reference
from electrolites import solvent_corr, somf, steom, steom_pcm, steom_soc

DATA = Path(__file__).parent / 'data' / 'steom_env_orca7.json'
CM = nist.HARTREE2WAVENUMBER


class Cavity(Surface):
    LEB = {**Surface.LEB, 6: (302, 4.905)}      # 302 points on C


Cavity.__name__ = 'PCM'         # the name selects the solvent model


def couplings(o, ns):
    """|<T_k|H_k|S>| in 1/cm, Cartesian components [triplet, singlet, xyz]."""
    q = o.soc[ns+1:, :ns+1].reshape(-1, 3, ns+1) * CM
    x, y = (q[:, 2] - q[:, 0]) / 2**.5, (q[:, 2] + q[:, 0]) / 2**.5
    return abs(np.stack([x, y, q[:, 1]], axis=-1))


def spin_orbit(case):
    c, eris = reference(case['molecule'], case['basis'], case['frozen'])
    m = steom.prepare(c, eris=eris, active=case['active'])
    n = len(case['singlets'])
    s, t = (m.solve(n, triplet=x, method=case['method']) for x in (False, True))
    print(f"\n{case['method']}: {case['name']}")
    print('  singlets - ORCA (uEh)', np.round(1e6*(s.energies - case['singlets']), 1),
          ' triplets - ORCA (uEh)', np.round(1e6*(t.energies - case['triplets']), 1))
    if case['method'] == 'ih-fsmr':
        from pyscf.cc import eom_rccsd
        eom = eom_rccsd.EOMEETriplet(c)
        print('  triplets: this work', t.energies, '\n            ORCA     ',
              np.array(case['triplets']), '\n            EOM-EE   ', eom.kernel(nroots=n, eris=eris)[0])
        return
    o = steom_soc.mix(m, s, t)
    ref = np.array(case['socme'])
    print('  |<T|H|S>|, largest', ref.max(), 'largest difference from ORCA (1/cm)',
          round(abs(couplings(o, n) - ref).max(), 4))
    print('  ground-state stabilization', round(o.energies[0]*CM, 4), 'ORCA', case['stabilization'])
    f = np.array(case['f'])
    if case['density'] == 'simple':
        same = steom_soc.mix(m, replace(s, energies=np.array(case['singlets'])),
                             replace(t, energies=np.array(case['triplets'])))
        print('  levels from the energies of ORCA, largest difference (1/cm)',
              round(abs(same.levels_cm - case['levels']).max(), 3))
        print('  strengths, largest', f.max(), 'largest difference',
              f'{abs(o.oscillator_strengths - f).max():.1e}')
    else:
        print('  largest strength', round(o.oscillator_strengths.max(), 5), 'ORCA', f.max())


def solvent(case):
    mol = gto.M(atom=case['molecule'], basis=case['basis'], verbose=0)
    cavity = Cavity(mol)
    cavity.eps = case['eps']
    mf = scf.RHF(mol).PCM(cavity)
    mf.conv_tol, mf.conv_tol_grad = 1e-12, 1e-8
    mf.run()
    print(f"\n{case['method']} in C-PCM: {case['name']}\n  E(SCF) - ORCA",
          f"{mf.e_tot - case['e_scf']:.1e}")
    for scheme in ('ptes', 'pte'):
        c = solvent_corr.CCSD(mf, scheme, frozen=case['frozen'] or None).run()
        m = steom_pcm.prepare(c, active=case['active'])
        r = m.solve(len(case['energies']), method=case['method'])
        x = steom_pcm.shifts(m, r, case['refractive_index']**2)
        print(f'  {scheme}: E(corr) - ORCA {c.e_corr - case["e_corr"]:.1e}, w0 - ORCA (uEh)',
              np.round(1e6*(r.energies - case['energies']), 1), ' shift - ORCA (uEh)',
              np.round(1e6*(x - case['shifts']), 1))
    print('  shifts (mEh): optical', np.round(1e3*x, 3), ' static',
          np.round(1e3*steom_pcm.shifts(m, r), 3))


def full_ci(data):
    """|<T|H|S>| summed over components. The operator is the same in all rows."""
    case = data['water_631g']
    c, eris = reference(case['molecule'], '6-31g', 1)
    m = steom.prepare(c, eris=eris, active=(3, 2))
    k = 5
    s, t = (m.solve(k, triplet=x) for x in (False, True))
    here = np.linalg.norm(couplings(steom_soc.mix(m, s, t), k), axis=-1)
    mf, n = c._scf, c.nmo
    cas = mcscf.CASCI(mf, n, 8)
    h1, h2 = cas.get_h1eff()[0], cas.get_h2eff()

    def roots(ne, count, ss):
        f = fci.addons.fix_spin_(fci.direct_spin1.FCI(), ss=ss, shift=.5)
        f.conv_tol, f.max_cycle, f.max_space = 1e-11, 300, 40
        return f.kernel(h1, h2, n, ne, nroots=count)
    es, vs = roots((4, 4), k+1, 0)
    et, vt = roots((5, 3), k, 2)
    mo = mf.mo_coeff[:, 1:]
    z = np.einsum('pi,xpq,qj->xij', mo, somf.somf_integrals(mf.mol, mf.make_rdm1()), mo)
    ref = np.zeros((k, k+1))
    for b, v in enumerate(vs):
        d = [fci.addons.des_b(v, n, (4, 4), q) for q in range(n)]
        for a, w in enumerate(vt):
            g = [[np.vdot(w, fci.addons.cre_a(x, n, (4, 3), p)) for x in d] for p in range(n)]
            ref[a, b] = np.linalg.norm(np.einsum('xpq,pq->x', z, g)) / 2**.5 * CM
    print('\nfull CI, singlets', es[1:] - es[0], 'triplets', et - es[0])
    rows = {'full CI': ref, 'this work': here, 'ORCA, DoSimpleDens true': case['simple'],
            'ORCA, default density': case['default']}
    for name, x in rows.items():
        x = np.array(x)
        print(f'{name}: with the ground state', np.round(x[:, 0], 1),
              ' rms difference from full CI', round(np.sqrt(np.mean((x - ref)**2)), 2))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--fci', action='store_true')
    np.set_printoptions(linewidth=150, suppress=True, precision=6)
    stored = json.loads(DATA.read_text())
    if p.parse_args().fci:
        full_ci(stored)
    else:
        for item in stored['spin_orbit']:
            spin_orbit(item)
        for item in stored['solvent']:
            solvent(item)
