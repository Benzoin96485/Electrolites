"""Check spin-orbit ROCIS against explicit spin lowering and ORCA controls."""
import argparse
from functools import lru_cache
import json
import re

import numpy as np
from pyscf import fci, gto, scf
from pyscf.data.nist import HARTREE2EV

from .rocis import peak
from .rocis_soc_orca import DATA
from electrolites import rocis, rocis_soc, somf
from electrolites.isc.soc import HARTREE2CM, SpinState, soc_matrix


def projection(mf, nroots=2, higher=1, lower=0, *, orbwin=None, lower_space='singles',
               method='exact', initial=None):
    """Compare every SOC element to explicit M-by-M CI creation and annihilation."""
    opts = dict(nroots=nroots, higher=higher, lower=lower, orbwin=orbwin, lower_space=lower_space)
    r = rocis_soc.analyze(mf, method=method, initial=initial, **opts)
    mo = r['sectors'][0]['active']
    n = len(mo)
    if n > 8:
        raise ValueError('use a small determinant space')
    c = mf.mo_coeff[:, mo]
    z = c.T @ somf.somf_integrals(mf.mol, mf.make_rdm1(), method) @ c
    occ = mf.mo_occ[mo]
    na, nb = int(sum(occ > 0)), int(sum(occ == 2))
    states = []
    for change, block in r['sectors'].items():
        m = rocis.matrices(mf, spin_change=change, orbwin=orbwin, lower_space=lower_space)
        ne = na+change, nb-change
        coeff = block['coeff']
        ci = np.zeros((len(coeff), *(fci.cistring.num_strings(n, k) for k in ne)))
        for d, row in zip(m['determinants'], m['transform'] @ coeff.T):
            a = fci.cistring.str2addr(n, ne[0], d % (1 << n))
            b = fci.cistring.str2addr(n, ne[1], d >> n)
            ci[:, a, b] = row
        states.extend(SpinState((ne[0]-ne[1])/2, vec, ne, n) for vec in ci)
    h = np.block([[soc_matrix(a, b, z)/HARTREE2CM for b in states] for a in states])
    with mf.mol.with_common_orig(r['origin']):
        pos = c.T @ mf.mol.intor_symmetric('int1e_r', comp=3) @ c
    # Independently form scalar transition densities for all allowed M pairs.
    dip = np.zeros((3, len(h), len(h)))
    for i, (a, s, m) in enumerate(r['labels']):
        for j, (b, t, k) in enumerate(r['labels']):
            if (s, m) == (t, k):
                _, x, ne = states[a].components[int(s-m)]
                _, y, _ = states[b].components[int(s-m)]
                dm = fci.direct_spin1.trans_rdm1(x, y, n, ne).T
                if i == j:
                    dm -= np.diag(occ)
                dip[:, i, j] = -np.einsum('kpq,pq->k', pos, dm)
    u = r['vectors']
    return dict(size=len(h), soc=peak(r['soc']-h),
                dipole=peak(r['dipoles']-u.conj().T @ dip @ u),
                levels=peak(r['energies']-np.linalg.eigvalsh(h+np.diag(r['spin_free']))))


@lru_cache(maxsize=32)
def _reference(body, basis):
    spec, *atoms, _ = body.splitlines()
    charge, mult = map(int, spec.split())
    mol = gto.M(atom='; '.join(atoms), basis=basis, verbose=0, charge=charge, spin=mult-1)
    return scf.ROHF(mol).run(conv_tol=1.e-12, conv_tol_grad=1.e-9, max_cycle=150)


def audit(name, row):
    """Compare sorted levels and summed strengths in near-degenerate groups."""
    deck = row['input']
    r = dict(case=name)
    if 'failure' in row:
        return dict(r, failure=row['failure'])
    mf = _reference(deck.split('* xyz ')[1], deck.split()[2])
    r['scf_error'] = abs(mf.e_tot-row['scf'])
    if not mf.converged or r['scf_error'] > 1.e-7:
        return dict(r, excluded='SCF not converged' if not mf.converged else 'different SCF')
    m = mf.mol.spin+1
    roots = row['roots']
    n, hi, lo = [sum(t == k for t, _ in roots) for k in (m, m+2, m-2)]
    method = '1e' if 'SOCFlags 1,0,0,0' in deck else 'exact'
    opt = dict(method=method, nroots=n-1, higher=hi, lower=lo,
               temperature=float(re.search(r'Temperature +([\d.]+)', deck)[1]))
    win = [int(i) for i in re.search(r'OrbWin = ([\d,]+)', deck)[1].split(',')]
    try:
        if win[1]-win[0] == 2:
            if name.startswith('core/alf-'):
                return dict(r, excluded='2s included in pilot AlF+ donor window')
            stop = -1 if win[-1] == 999 else win[-1]
            result = rocis_soc.l_edge(mf, win[:2], acceptor_stop=stop, **opt)
            r['hole_error'] = peak(result['core_hole']-result['l2_hole']-result['l3_hole'])
        else:
            result = rocis_soc.analyze(mf, **opt)
    except ValueError as exc:
        if 'degenerate multiplet' in str(exc) or 'not an isolated lowest root' in str(exc):
            return dict(r, excluded=str(exc))
        raise
    dim = [result['sectors'][k]['dimension'] for k in (0, -1, 1) if k in result['sectors']]
    e = result['energies']
    gaps = e-e[0]
    target = np.asarray(row['levels'])
    if len(gaps) != len(target):
        raise ValueError('different numbers of SOC levels')
    # Include the same final indices in each group. Keep the energy
    # comparison separate, so grouping cannot conceal a split multiplet.
    groups = np.r_[0, 1+np.flatnonzero(np.diff(target[m:]) > 1.e-6)]
    strength = result['f_length'].reshape(m, -1).sum(axis=0)
    delta = strength-row['strengths']
    scalar = np.sort([e for t, e in roots for _ in range(t)])
    free = np.sort(result['spin_free'])
    r.update(dimensions=dim, roots=len(roots), levels=len(e), groups=len(groups),
             orbital_residual=result['orbital_residual'],
             spin_free=peak(free-scalar), energy=peak(gaps-target),
             shift=peak((gaps-free)-(target-scalar)), strength=peak(np.add.reduceat(delta, groups)),
             total_f=float(strength.sum()), f_error=float(abs(delta.sum())),
             residual=max(result['root_residual']), metric=result['metric_error'])
    if lo:
        r['diagnostic'] = 'lower spin'
    if name.split('/')[1].startswith(('fe-', 'mn-')) and not lo:
        # Compare the spread of the same sorted indices in the two
        # spectra. Start from multiplets of the spherical projection.
        cuts = np.r_[0, 1+np.flatnonzero(np.diff(gaps) > 1.e-8), len(e)]
        widths = target[cuts[1:]-1]-target[cuts[:-1]]
        i = np.argmax(widths)
        start, end = map(int, cuts[i:i+2])
        r.update(widest_group=[start, end-1], projected_width=float(np.ptp(gaps[start:end])),
                 orca_width=float(widths[i]))
    if name.startswith('single/'):
        r['splitting_ev'] = float((e[-1]-e[2])*HARTREE2EV)
    return r


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('names', nargs='*', help='e.g. pilot/nh2-exact-hs core/ph2-exact-gs')
    data = json.loads(DATA.read_text())
    for name in parser.parse_args().names or data:
        print(json.dumps(audit(name, data[name]), allow_nan=False), flush=True)
