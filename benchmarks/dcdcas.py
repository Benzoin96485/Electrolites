"""DCD-CAS(2) against stored ORCA 7.0.0 results on ORCA's own orbitals.

The JSON file holds the state-averaged CASSCF orbitals of each case, so
that no orbital optimization enters the comparison.

    python benchmarks/dcdcas.py
"""
import json
from math import comb
from pathlib import Path

import numpy as np
from pyscf import ao2mo, gto, mcscf, scf
from pyscf.fci import direct_spin1

from electrolites import somf
from electrolites.dcdcas import _Active, dcdcas2

DATA = Path(__file__).with_name('data') / 'dcdcas_orca7.json'


def load():
    return json.loads(DATA.read_text())


def reference(case):
    """CASCI object and equal-weight (block, then root) active density."""
    mol = gto.M(atom=case['atom'], unit='B', basis=case['basis'], spin=case['spin'], verbose=0)
    mc = mcscf.CASCI(scf.ROHF(mol), case['ncas'], case['nelecas'])
    # restore orthonormality lost by rounding
    c, s = np.array(case['mo']), mol.intor('int1e_ovlp')
    w, u = np.linalg.eigh(c.T @ s @ c)
    mc.mo_coeff = c = c @ (u / np.sqrt(w)) @ u.T
    n = mc.ncas
    active = _Active(mc.get_h1eff(c)[0], ao2mo.restore(1, mc.get_h2eff(c), n))
    dm = 0.
    for two_s, nroot in case['roots']:
        nelec = (case['nelecas'] + two_s) // 2, (case['nelecas'] - two_s) // 2
        v = active.spin_states(nelec)[1]
        for k in range(nroot):
            ci = np.ascontiguousarray(v[:, k].reshape(comb(n, nelec[0]), -1))
            dm = dm + direct_spin1.make_rdm1(ci, n, nelec) / nroot / len(case['roots'])
    return mc, dm


def compare(case):
    """Largest differences: dressed, corrected (Eh), SOC levels (cm-1), charges."""
    mc, dm = reference(case)
    spins = [t / 2 for t, _ in case['roots']]
    out = dict(dressed=0., corrected=0., soc=0., charge=0.)
    for calc in case['calculations']:
        r = dcdcas2(mc, spins, dm_active=dm, **calc['options'])
        for (two_s, n), ref in zip(case['roots'], calc['blocks']):
            b = r.blocks[two_s / 2]
            for key, e in (('dressed', b.e_dressed), ('corrected', b.e_tot)):
                out[key] = max(out[key], abs(e[:n] - ref[key]).max())
        if 'soc_levels_cm' in calc:
            act = r.mo_coeff[:, r.ncore:r.ncore + r.ncas]
            core = r.mo_coeff[:, :r.ncore]
            z = somf.somf_integrals(r.mol, 2 * core @ core.T + act @ dm @ act.T, 'exact')
            x = r.spin_orbit(act.T @ z @ act,
                             corrected={t / 2: n for t, n in case['roots']}).levels_cm
            out['soc'] = max(out['soc'], abs(x - calc['soc_levels_cm']).max())
        for two_s, root, ref in calc.get('mulliken_atom0', []):
            q = scf.hf.mulliken_pop(r.mol, r.make_rdm1(two_s / 2, root), verbose=0)[1]
            out['charge'] = max(out['charge'], abs(q[0] - ref))
    return out


if __name__ == '__main__':
    print(f'{"case":16s} {"dressed/Eh":>11s} {"corrected/Eh":>13s} {"SOC/cm-1":>10s} {"charge":>9s}')
    for name, case in load().items():
        d = compare(case)
        print(f'{name:16s} {d["dressed"]:11.1e} {d["corrected"]:13.1e} '
              f'{d["soc"]:10.1e} {d["charge"]:9.1e}')
