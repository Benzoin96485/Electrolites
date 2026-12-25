"""Compare STEOM-CCSD and IH-FSMR-CCSD with stored ORCA 7 energies.

python -m benchmarks.steom            ORCA comparison (CPU)
python -m benchmarks.steom --ct       charge-transfer limit of He...Be
"""
import argparse
import json
from pathlib import Path

import numpy as np
from pyscf import cc, gto, scf

from electrolites import steom

DATA = Path(__file__).parent / 'data' / 'steom_orca7.json'


def reference(atom, basis, frozen, unit='A'):
    mf = scf.RHF(gto.M(atom=atom, basis=basis, unit=unit, verbose=0))
    mf.run(conv_tol=1e-12, conv_tol_grad=1e-9)
    c = cc.CCSD(mf, frozen=frozen or None)
    c.conv_tol, c.conv_tol_normt, c.max_cycle = 1e-11, 1e-8, 200
    c.kernel()
    assert mf.converged and c.converged
    return c, c.ao2mo()


def orca():
    data, refs = json.loads(DATA.read_text()), {}
    for case in data['cases']:
        key = case['molecule'], case['frozen']
        if key not in refs:
            refs[key] = reference(key[0], data['basis'], key[1])
        c, eris = refs[key]
        m = steom.prepare(c, 5, eris=eris, **case['options'])
        weight = 100 * np.r_[m.ip.singles_weight, m.ea.singles_weight]
        print(f"\n{case['method']}: {case['name']}")
        print(f"  correlation energy {c.e_corr - case['e_corr']:.1e} Eh, "
              f"IP/EA singles {abs(weight - case['singles_percent']).max():.4f} %")
        for spin in ('singlets', 'triplets'):
            if spin not in case:
                continue
            ref = np.array(case[spin])
            kw = dict(triplet=spin == 'triplets', method=case['method'])
            r = m.solve(8, **kw)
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
