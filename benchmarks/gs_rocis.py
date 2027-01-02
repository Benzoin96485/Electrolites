"""Compare ROCIS on reference CSFs with stored ORCA 7.0.0 GS-ROCIS roots.

    python -m benchmarks.gs_rocis [name ...]

Uses the ORCA orbitals, so no SCF is repeated and ORCA is not needed.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from pyscf import ao2mo, gto, scf

from electrolites import gs_rocis
from electrolites._gs_rocis_space import _excite

DATA = json.loads((Path(__file__).parent/'data/gs_rocis_orca7.json').read_text())
RUNS = {x['name']: x for x in DATA['runs']}


def reference(key):
    """Mean field, CSF and orthonormalized ORCA orbitals in PySCF AO order."""
    x = DATA['references'][key]
    mol = gto.M(atom=x['atom'], basis=x['basis'], charge=x['charge'], spin=x['spin'], verbose=0)
    mf, c = scf.ROHF(mol), np.array(x['mo_coeff'])
    w, u = np.linalg.eigh(c.T @ mf.get_ovlp() @ c)
    return mf, x['csf'], c @ (u/np.sqrt(w)) @ u.T


def doubled_exchange(mf, c, m):
    """Diagonal sum_{u<v} (uv|uv) <E_uv E_vu> over the singly occupied orbitals of each CSF.

    ORCA has this term twice in the SOMO to virtual class. It vanishes for parallel spins.
    """
    act, n = m['active'], len(m['active'])
    eri = ao2mo.restore(1, ao2mo.kernel(mf.mol, c[:, act]), n)
    out = np.zeros(len(m['labels']))
    for k, label in enumerate(m['labels']):
        if label[0] != 'sa':
            continue
        state = {d: x for d, x in zip(m['determinants'], m['transform'][:, k]) if abs(x) > 1.e-14}
        single = [p for p, x in enumerate(m['couplings'][k]) if x in '+-']
        for i, u in enumerate(single):
            for v in single[:i]:
                new = _excite(_excite(state, v, u, n), u, v, n)
                out[k] += eri[u, v, u, v]*sum(new.get(d, 0.)*x for d, x in state.items())
    return out


def _sectors(x):
    """ORCA class switches of each spin, and the roots by multiplicity."""
    mult = DATA['references'][x['reference']]['csf']
    mult = mult.count('+')-mult.count('-')+1
    for change, tag in ((0, 'Do_'), (1, 'Do_HM_'), (-1, 'Do_LM_')):
        roots = np.array([e for m, e in x['roots'] if m == mult+2*change])
        if len(roots):
            off = [k[len(tag):] for k in x['off'] if k.startswith(tag)]
            yield change, [k for k in gs_rocis.CLASSES if k not in off], 'ss' in off, roots


def compare(name):
    x = RUNS[name]
    mf, csf, c = reference(x['reference'])
    row = dict(name=name, csf=csf, residual=x['residual'])
    ground = None
    for change, classes, drop, roots in _sectors(x):
        m = gs_rocis.matrices(mf, (csf, c), spin_change=change, orbwin=x['window'], classes=classes,
                              max_memory=32000)
        h = m['hamiltonian']
        if drop:
            keep = np.array([label[0] != 'ss' for label in m['labels']])
            h = h[np.ix_(keep, keep)]
        e = np.linalg.eigvalsh(h)
        if not change:
            ground = e[0]
            row['scf'] = m['reference_energy']-DATA['references'][x['reference']]['scf']
            row['ground'] = ground-(x['final']-x['corrected'])
        gap = roots-(e[:len(roots)]-ground)
        row[change] = dict(dimension=len(h), same_dimension=len(h) in x['dimensions'],
                           roots=len(roots), gaps=float(abs(gap).max()))
        if change:
            shift = m['reference_energy']-m['high_spin_energy']
            row[change].update(offset=float(gap.mean()), csf_minus_high_spin=shift,
                               gaps_with_offset=float(abs(gap-shift).max()))
        elif 'sa' in classes:
            e = np.linalg.eigvalsh(h+np.diag(doubled_exchange(mf, c, m)))
            row[0]['gaps_doubled_exchange'] = float(abs(roots-e[:len(roots)]+e[0]).max())
    return row


def strengths(name):
    """Errors of summed strengths of degenerate groups, without the last group."""
    x = RUNS[name]
    mf, csf, c = reference(x['reference'])
    _, classes, _, roots = next(_sectors(x))
    r = gs_rocis.analyze(mf, (csf, c), len(roots)-1, orbwin=x['window'], classes=classes,
                         max_memory=32000)
    first = np.r_[0, 1+np.flatnonzero(np.diff(roots[1:]) > 1.e-6)]
    return {k: float(abs(np.add.reduceat(r[k]-np.array(x[k]), first)[:-1]).max())
            for k in ('f_length', 'f_velocity')}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('names', nargs='*')
    for name in parser.parse_args().names or RUNS:
        row = compare(name)
        if 'f_length' in RUNS[name] and row[0]['gaps'] < 1.e-6 and row[0]['roots'] > 2:
            row.update(strengths(name))
        print(json.dumps(row), flush=True)
