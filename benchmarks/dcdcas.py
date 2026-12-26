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

from electrolites.dcdcas import _Active, dcdcas2
from electrolites.kramers import kramers_tensors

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


def _products(parts):
    """All X Y^T, free of the arbitrary rotation of the Kramers pair."""
    x = [np.array(parts[k]) for k in sorted(parts)]
    return np.array([p @ q.T for p in x for q in x])


def compare_kramers(so, ref):
    """Errors of g g^T and of A g^T / 2 (MHz), part by part, at the gauge origin of ORCA."""
    out = dict(g=0., a=0., gauge=0.)
    # effective charges of Koseki et al., which ORCA uses here
    z = so.mol.atom_charges()
    charges = np.where(z > 2, z * (.3 + .05 * z), z)
    for pair, g in enumerate(ref['g']):
        atoms = range(len(ref['hyperfine'])) if pair == 0 else ()
        k = kramers_tensors(so, 2 * pair, atoms=atoms, origin=(0, 0, 0), gauge=charges)
        out['g'] = max(out['g'], abs(_products(k.g.parts) - _products(g)).max())
        for atom in atoms:
            x = {n: np.array(v) for n, v in ref['hyperfine'][atom].items()}
            y = k.hyperfine[atom].parts
            for n in y:
                # the product with the g matrix fixes the sign and the frame
                d = y[n] @ k.g.matrix.T
                if n == 'gauge':        # ORCA exchanges the axes of this term only
                    d = d.T
                d = d - x[n] @ (np.array(g['orbital']) + g['spin']).T
                key = 'gauge' if n == 'gauge' else 'a'
                out[key] = max(out[key], abs(d).max() / 2)
    return out


def compare_triplet(res, corrected, ref):
    """Levels (cm-1), traceless D tensor (cm-1) and powder moment (mu_B)."""
    out = dict(levels=0., d=0., moment=0.)
    zero = np.zeros((3, res.ncas, res.ncas))
    so, free = (res.spin_orbit(z, corrected=corrected) for z in (None, zero))
    for r in ref:
        x = so if r['coupling'] == 'soc' else (
            so if r['coupling'] == 'both' else free).with_spin_spin()
        out['levels'] = max(out['levels'], abs(x.levels_cm[:5] - r['levels_cm']).max())
        d = np.array(r['d_raw_cm'])
        d -= np.trace(d) / 3 * np.eye(3)
        out['d'] = max(out['d'], abs(x.zfs().tensor_cm - d).max())
        for field, m in r['magnetization_4K']:
            y = x.powder_moment(4., field, order=9, origin=(0, 0, 0))
            out['moment'] = max(out['moment'], abs(y - m))
    return out


def compare(case):
    """Largest differences: dressed, corrected (Eh), SOC levels (cm-1), charges, EPR."""
    mc, dm = reference(case)
    spins = [t / 2 for t, _ in case['roots']]
    corrected = {t / 2: n for t, n in case['roots']}
    out = dict(dressed=0., corrected=0., soc=0., charge=0.)
    for calc in case['calculations']:
        r = dcdcas2(mc, spins, dm_active=dm, **calc['options'])
        for (two_s, n), ref in zip(case['roots'], calc['blocks']):
            b = r.blocks[two_s / 2]
            for key, e in (('dressed', b.e_dressed), ('corrected', b.e_tot)):
                out[key] = max(out[key], abs(e[:n] - ref[key]).max())
        if 'soc_levels_cm' in calc:
            so = r.spin_orbit(corrected=corrected)
            out['soc'] = max(out['soc'], abs(so.levels_cm - calc['soc_levels_cm']).max())
        if 'kramers' in calc:
            out['kramers'] = compare_kramers(so, calc['kramers'])
        if 'triplet' in calc:
            out['triplet'] = compare_triplet(r, corrected, calc['triplet'])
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
        for key in ('kramers', 'triplet'):
            if key in d:
                print('   ', key, ', '.join(f'{k} {v:.1e}' for k, v in d[key].items()))
