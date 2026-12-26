"""Compare STEOM-CCSD and IH-FSMR-CCSD with stored ORCA 7 energies.

python -m benchmarks.steom            ORCA comparison (CPU)
python -m benchmarks.steom --ct       charge-transfer limit of He...Be
"""
import argparse
import copy
import json
from pathlib import Path

import numpy as np
from pyscf import cc, gto, scf

from electrolites import steom

densities = steom.densities
DATA = Path(__file__).parent / 'data' / 'steom_orca7.json'


def reference(atom, basis, frozen, unit='A'):
    mf = scf.RHF(gto.M(atom=atom, basis=basis, unit=unit, verbose=0))
    mf.run(conv_tol=1e-12, conv_tol_grad=1e-9)
    c = cc.CCSD(mf, frozen=frozen or None)
    c.conv_tol, c.conv_tol_normt, c.max_cycle = 1e-11, 1e-8, 200
    c.kernel()
    assert mf.converged and c.converged
    return c, c.ao2mo()


def as_orca(m, r):
    """Densities with the signs that reproduce ORCA 7 (see docs/M3_STEOM.md).

    The S(EA) doubles, both doubles in r0 and one T1 term enter with the
    opposite sign. The operator matrices of tests/test_steom.py and the doubles
    of EOM-EE-CCSD do not support these signs. For comparison only.
    """
    ea, both = copy.copy(m), copy.copy(m)
    ea._t = m._t[0], -m._t[1]
    both._t, both._s = ea._t, (m._s[0], -m._s[1])
    d = densities(ea, r, left='inverse')
    r0 = densities(both, r, left='inverse').ground_amplitude
    left, t1 = steom._left_vectors(m, r, 'inverse'), m._cc.t1
    no, base = len(t1), d.ground.copy()
    base[:no, no:] -= 2 * t1
    right = d.right + (r0 - d.ground_amplitude)[:, None, None] * base
    state = d.state.copy()
    for k, c in enumerate(r.vectors):
        right[k, :no, no:] += 2 * np.sqrt(2) * t1 @ t1.T @ c
        state[k, :no, no:] += 2 * t1 @ left[k].T @ c
        state[k] += (r0 - d.ground_amplitude)[k] * d.left[k]
    return steom.Densities(right, d.left, state, d.ground, r0)


def show_densities(c, m, r, case):
    """Strengths, r0 and state dipoles, as published and with the signs of ORCA."""
    n, ref = len(case['f']), np.array(case['dipoles'])
    for name, function in (('package', None), ('ORCA signs', as_orca)):
        try:
            if function:
                steom.densities = lambda model, result, **_: function(model, result)
            p, d = steom.properties(m, r, left='inverse'), steom.densities(m, r, left='inverse')
        finally:
            steom.densities = densities
        fr = 2/3 * r.energies * np.sum(p.right**2, axis=1)
        fl = 2/3 * r.energies * np.sum(p.left**2, axis=1)
        sign = np.sign(np.sum(p.right * p.left, axis=1))
        assert np.all((sign > 0) | (abs(p.oscillator) < 1e-6))
        print(f'   {name}: f', np.round(p.oscillator, 6))
        print('     f - ORCA: right', np.round(fr[:n] - case['f_right'], 6), 'left',
              np.round(fl[:n] - case['f_left'], 6))
        print('     |r0| - ORCA', np.round(abs(d.ground_amplitude) - np.abs(case['r0']), 6),
              ' dipoles, max |difference|: ground', f'{abs(p.ground_dipole - ref[0]).max():.6f}',
              'excited', np.round(abs(p.state_dipoles - ref[1:]).max(axis=1), 5))
    e = steom.properties(m, r)
    print('   exact left vectors: f', np.round(e.oscillator, 6))


def orca():
    data, refs = json.loads(DATA.read_text()), {}
    for case in data['cases']:
        key = case['molecule'], case['frozen']
        if key not in refs:
            refs[key] = reference(key[0], data['basis'], key[1])
        c, eris = refs[key]
        n = case.get('nroots', 5)
        m = steom.prepare(c, n, eris=eris, **case['options'])
        weight = 100 * np.r_[m.ip.singles_weight, m.ea.singles_weight]
        if len(weight) != len(case['singles_percent']):
            print('\n  different number of charged roots', weight, case['singles_percent'])
            weight = np.full(len(case['singles_percent']), np.nan)
        print(f"\n{case['method']}: {case['name']}")
        print(f"  correlation energy {c.e_corr - case['e_corr']:.1e} Eh, "
              f"IP/EA singles {abs(np.sort(weight) - np.sort(case['singles_percent'])).max():.4f} %")
        for spin in ('singlets', 'triplets'):
            if spin not in case:
                continue
            ref = np.array(case[spin])
            kw = dict(triplet=spin == 'triplets', method=case['method'])
            if 'core' in case['options']:
                print('  core IP - ORCA (uEh)',
                      np.round(1e6 * (m.ip.energies - np.sort(case['core_ip'])), 1))
                r = m.solve(n, **kw)
                print('  without valence singles, E - ORCA (uEh)',
                      np.round(1e6 * (r.energies - ref[:, 0]), 1))
                kw['valence'] = True
            r = m.solve(n if 'f' in case else 8, **kw)
            # ORCA follows CIS guesses and can skip a root: match by energy.
            k = np.argmin(abs(r.energies[:, None] - ref[:, 0]), axis=0)
            print(f'  {spin} roots {k + 1}, E - ORCA (uEh)',
                  np.round(1e6 * (r.energies[k] - ref[:, 0]), 1), '\n   active % - ORCA',
                  np.round(100 * r.active_character[k] - ref[:, 1], 3))
            for tol, e in case.get('dtol_series', {}).items() if spin == 'singlets' else ():
                print(f'   ORCA with DTol {tol}: E - ORCA (uEh)',
                      np.round(1e6 * (r.energies[k] - e), 1))
            if spin == 'singlets' and 'oscillator' in case:
                f = steom.oscillator_strengths(c, r)[k]
                print('   f', np.round(f, 5), 'ORCA', np.round(case['oscillator'], 5))
            if 'f' in case:
                show_densities(c, m, r, case)


def charge_transfer():
    """He 1s -> Be 2p energies relative to IP + EA - 1/R, against EOM-EE-CCSD."""
    from pyscf.cc import eom_rccsd
    print('R/bohr   STEOM            IH-FSMR          EOM-EE   (uEh, z and x,y components)')
    for r in (20., 50., 100., 200.):
        c, _ = reference(f'Be 0 0 0; He 0 0 {r}', '6-31g', 1, unit='B')
        m = steom.prepare(c, active=(2, 3))
        limit = m.ip.energies.max() + m.ea.energies.mean() - 1/r
        row = []
        for method in ('steom', 'ih-fsmr'):
            x = m.solve(14, method=method)
            row.append(x.energies[np.sum(x.vectors[:, 0, :3]**2, axis=1) > .9][:2])
        action, diag = eom_rccsd.EOMEESinglet(c).gen_matvec()
        w, v = np.linalg.eig(np.array(action(list(np.eye(len(diag))))).T)
        no, nv = c.t1.shape
        weight = np.sum(abs(v[:no*nv].reshape(no, nv, -1)[0, :3])**2, axis=0)
        row.append(np.sort(w[np.argsort(-weight)[:3]].real)[:2])
        print(f'{r:5.0f}', *(np.array2string(1e6 * (x - limit), precision=2, suppress_small=True)
                             for x in row))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--ct', action='store_true')
    np.set_printoptions(linewidth=150, suppress=True)
    charge_transfer() if p.parse_args().ct else orca()
