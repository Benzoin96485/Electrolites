"""Check projected ROCIS against full determinant operators and ORCA 7 outputs."""
import argparse
from functools import lru_cache
import json
import re

import numpy as np
from pyscf import ao2mo, fci, gto, scf

from .rocis_orca import DATA
from electrolites import rocis

CASES = json.loads(DATA.read_text())


def reference(name):
    deck = CASES[name]['input']
    return _solve_scf(deck.split('* xyz ')[1], deck.split()[2])


@lru_cache(maxsize=8)
def _solve_scf(body, basis):
    spec, *atoms, _ = body.splitlines()
    charge, mult = map(int, spec.split())
    mol = gto.M(atom='; '.join(atoms), basis=basis, verbose=0, charge=charge, spin=mult-1)
    return scf.ROHF(mol).run(conv_tol=1.e-13, conv_tol_grad=1.e-10, max_cycle=150)


def peak(a):
    return float(np.max(abs(a)))


def projection(mf, change=0):
    """Full-space Slater action and S² on every CSF, no frozen orbitals."""
    n = mf.mo_coeff.shape[1]
    if n > 8:
        raise ValueError('use a small determinant space')
    m = rocis.matrices(mf, spin_change=change)
    c = mf.mo_coeff[:, m['active']]
    na, nb = mf.mol.nelec
    ne = (na+change, nb-change)
    shape = tuple(fci.cistring.num_strings(n, k) for k in ne)
    h = fci.direct_spin1.absorb_h1e(c.T @ mf.get_hcore() @ c, ao2mo.kernel(mf.mol, c),
                                   n, ne, .5)
    u = np.zeros((m['dimension'], *shape))
    for det, row in zip(m['determinants'], m['transform']):
        a = fci.cistring.str2addr(n, ne[0], det % (1 << n))
        b = fci.cistring.str2addr(n, ne[1], det >> n)
        u[:, a, b] = row
    spin = (m['multiplicity']-1)/2
    ss = max(peak(fci.spin_op.contract_ss(v, n, ne)-spin*(spin+1)*v) for v in u)
    hu = np.array([fci.direct_spin1.contract_2e(h, v, n, ne) for v in u])
    hu -= (mf.e_tot-mf.energy_nuc())*u
    x = u.reshape(len(u), -1)
    projected = x @ hu.reshape(len(u), -1).T
    answer = dict(dimension=len(u), spin=ss, metric=peak(x @ x.T-np.eye(len(u))),
                  hamiltonian=peak(projected-m['hamiltonian']))
    if not change:
        result = rocis.analyze(mf)
        ground = (result['ground_coeff'] @ x).reshape(shape)
        roots = (result['coeff'] @ x).reshape((-1, *shape))
        # PySCF's density carries the annihilation index first.
        dm = np.array([fci.direct_spin1.trans_rdm1(ground, v, n, ne).T for v in roots])
        answer['transition_density'] = peak(dm-result['transition_density'])
    return answer


def _options(deck, mf):
    lo, hi, start, stop = map(int, re.search(r'OrbWin = (.*)', deck)[1].split(','))
    last = mf.mo_coeff.shape[1]-1
    win = lo, min(hi, last), start, min(stop, last)
    classes = {'is', 'sa', 'ia', 'isa', 'ista'}-set(re.findall(r'Do_(\w+) false', deck))
    # In GS-ROCIS, all couplings are in the ia class. The original code
    # removes isa if the acceptor window excludes every SOMO.
    if 'DoGenROCIS true' in deck:
        if 'ia' not in classes:
            classes.discard('isa')
    elif not np.any(mf.mo_occ[start:stop+1] == 1):
        classes.discard('isa')
    return win, tuple(sorted(classes))


def _energy(row, mult):
    return np.array([e for m, e in row['roots'] if m == mult])


def scalar_comparison(name):
    """Compare the two ORCA drivers when both span only E_ai singles."""
    from .rohf_cis import CASES as scalar, EV
    mol = name.split('/')[1].split('-')[0]
    group = 'tiny' if name.startswith('classes1/') else ('high' if 'high/'+mol in scalar else 'base')
    cis = scalar[group+'/'+mol]['tda']
    row = CASES[name]
    if (cis['scf_energy'] != row['scf'] or cis['dimension']+1 != row['dimensions'][0]
            or 'Do_isa false' not in row['input'] or 'Do_ista false' not in row['input']):
        raise ValueError('mismatched scalar controls')
    e = np.array(row['roots'])[1:, 1]
    return peak(e-np.array(cis['energy_ev'][:len(e)])/EV)


def _strength_error(e, ref, actual):
    # Compare the invariant sum in each degenerate group.
    starts = np.r_[0, 1+np.flatnonzero(np.diff(e) > 1.e-6)]
    return peak(np.add.reduceat(actual-ref, starts))


def audit(name):
    row = CASES[name]
    if 'failure' in row:
        return dict(case=name, failure=row['failure'])
    mf = reference(name)
    win, classes = _options(row['input'], mf)
    mult = mf.mol.spin+1
    orbitals = mf.mo_coeff[:, mf.mo_occ == 1]
    exchange = ao2mo.kernel(mf.mol, orbitals, compact=False).reshape((mult-1,)*4)
    shift = -.25*np.einsum('ijji', exchange)
    r = dict(case=name, scf_error=abs(mf.e_tot-row['scf']), offset=shift,
             offset_error=abs(row['corrected']-row['scf']-shift))
    if r['scf_error'] > 1.e-7:
        return dict(r, excluded='different SCF reference')
    target = _energy(row, mult)[1:]
    ground = 0.
    if len(target):
        if target[0] < 1.e-8:
            return dict(r, excluded='degenerate initial states')
        result = rocis.analyze(mf, len(target), orbwin=win, classes=classes)
        ground = result['ground_shift']
        r.update(dimension=result['dimension'], roots=len(target),
                 energy=peak(result['energy']-target), residual=max(result['root_residual']))
        for key in ('f_length', 'f_velocity'):
            if key in row:
                r[key] = _strength_error(target, row[key], result[key])
        if name.startswith(('mainset/', 'minimalset/')):
            c = mf.mo_coeff[:, result['active']]
            diag = np.einsum('ipp,kpp->ki', c.T @ mf.mol.intor('int1e_r', comp=3) @ c,
                             result['transition_density'])
            test = 2./3*result['energy']*((result['dipole']-diag)**2).sum(axis=1)
            r['omit_diagonal'] = _strength_error(target, row['f_length'], test)
    r['ground_error'] = abs(ground-(row['final']-row['corrected']))
    if name.startswith('scalarset/') or name.endswith('-scalar'):
        r['orca_driver_difference'] = scalar_comparison(name)
    for change, key in ((-1, 'lower'), (1, 'higher')):
        e = _energy(row, mult+2*change)
        if not len(e):
            continue
        m = rocis.matrices(mf, spin_change=change, orbwin=win)
        values = np.linalg.eigvalsh(m['hamiltonian'])-ground
        r[key] = dict(dimension=m['dimension'], roots=len(e), first=values[0],
                      error=peak(values[:len(e)]-e))
    return r


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('cases', nargs='*', help='e.g. mainset/ch2-hs limitsset/nh-open-gs')
    for case in parser.parse_args().cases or CASES:
        print(json.dumps(audit(case), allow_nan=False), flush=True)
