"""Independent spin projections, orbital curvatures and ORCA 7 ROHF comparisons."""
import argparse
import json

import numpy as np
from pyscf import ao2mo, fci, gto, scf
from scipy.linalg import expm

from .rohf_cis_orca import DATA
from electrolites import rohf_cis as rc


CASES = json.loads(DATA.read_text())
EV = 27.211386245988


def reference(name):
    deck = CASES[name]['tda']['input']
    body = deck.split('* xyz ')[1].splitlines()
    charge, mult = map(int, body[0].split())
    mol = gto.M(atom='; '.join(body[1:-1]), basis=deck.split()[2], verbose=0,
                spin=mult-1, charge=charge)
    return scf.ROHF(mol).run(conv_tol=1.e-13, conv_tol_grad=1.e-10, max_cycle=150)


def peak(x):
    return float(np.max(abs(x)))


def projection(mf, matrices):
    """Act with the full determinant Hamiltonian and spin-free E_ai operators."""
    c = mf.mo_coeff
    n, ne = c.shape[1], mf.mol.nelec
    if n > 8 or np.any(np.diff(mf.mo_occ) > 0):
        raise ValueError('use small systems with the occupied orbitals first')
    h = fci.direct_spin1.absorb_h1e(c.T @ mf.get_hcore() @ c, ao2mo.kernel(mf.mol, c),
                                   n, ne, .5)
    ref = np.zeros([fci.cistring.num_strings(n, k) for k in ne])
    ref[0, 0] = 1.

    def apply(i, a, vector):
        op = np.zeros((n, n))
        op[a, i] = 1./np.sqrt(abs(mf.mo_occ[i]-mf.mo_occ[a]))
        return fci.direct_nosym.contract_1e(op, vector, n, ne)

    def shifted(vector):
        hpsi = fci.direct_spin1.contract_2e(h, vector, n, ne)
        return hpsi-(mf.e_tot-mf.energy_nuc())*vector

    pairs = matrices['pairs']
    states = [apply(i, a, ref) for i, a in pairs]
    spin = mf.mol.spin/2
    ss = max(peak(fci.spin_op.contract_ss(v, n, ne)-spin*(spin+1)*v) for v in states)
    x = np.array(states).reshape(len(pairs), -1)
    a = np.array([x @ shifted(v).ravel() for v in states])
    href = shifted(ref)
    b = np.array([x @ apply(a, i, href).ravel() for i, a in pairs])
    return dict(a=peak(a-matrices['a']), b=peak(b-matrices['b']),
                spin=ss, metric=peak(x @ x.T-np.eye(len(x))))


def curvatures(mf, matrices):
    """Rebuild the determinant energy after real and imaginary unitary rotations."""
    c = mf.mo_coeff
    n = c.shape[1]
    if n > 8:
        raise ValueError('full mixed finite differences are for small bases only')
    h = c.T @ mf.get_hcore() @ c
    eri = ao2mo.kernel(mf.mol, c, compact=False).reshape((n,)*4)
    occ = mf.mo_occ
    i, a = matrices['pairs'].T

    def energy(z):
        gen = np.zeros((n, n), complex)
        gen[a, i] = z/np.sqrt(occ[i]-occ[a])
        u = expm(gen-gen.conj().T)
        d = [u[:, mask] @ u[:, mask].conj().T for mask in (occ > 0, occ == 2)]
        total = sum(d)
        j = np.einsum('ijkl,lk->ij', eri, total)
        e = np.trace((h+.5*j) @ total)
        for density in d:
            k = np.einsum('ikjl,kl->ij', eri, density)
            e -= .5*np.trace(k @ density)
        return e.real

    e0 = energy(0)

    def quadratic(vector):
        def central(step):
            delta = step*vector
            return ((energy(delta)-e0)+(energy(-delta)-e0))/(2*step**2)
        return (4*central(.004)-central(.008))/3

    def mixed(phase):
        basis = phase*np.eye(len(i))
        diag = np.array([quadratic(x) for x in basis])
        out = np.diag(diag)
        for r, s in zip(*np.tril_indices(len(i), -1)):
            out[r, s] = out[s, r] = .5*(quadratic(basis[r]+basis[s])-diag[r]-diag[s])
        return out

    plus, minus = mixed(1.), mixed(1j)
    a, b = matrices['a'], matrices['b']
    alt_a, alt_b = interchange(matrices)
    return dict(real=peak(plus-(a+b)), imaginary=peak(minus-(a-b)),
                imaginary_interchanged=peak(minus-(alt_a-alt_b)))


def shared(pairs):
    i, a = pairs.T
    return (i[:, None] == a) | (a[:, None] == i)


def interchange(matrices):
    """ORCA diagnostic only. Exchange the D -> S, S -> V cross entries."""
    mask = shared(matrices['pairs'])
    a, b = matrices['a'], matrices['b']
    return np.where(mask, b, a), np.where(mask, a, b)


def reconstruct(row):
    """Independent inversion of complete printed vectors, states along rows."""
    vectors = row['vectors']
    diag = np.diag(np.array(row['energy_ev'])/EV)
    if 'x' in vectors:
        x = np.array(vectors['x'])
        return dict(a=x.T @ diag @ x)
    p, q = np.array(vectors['plus']), np.array(vectors['minus'])
    plus, minus = q.T @ diag @ q, p.T @ diag @ p
    return dict(a=.5*(plus+minus), b=.5*(plus-minus))


def differences(result, row, first):
    e = np.array(row['energy_ev'][first:])/EV
    errors = dict(energy=peak(result['energy']-e))
    # Gauge strengths are basis-dependent within a degenerate eigenspace.
    starts = np.r_[0, 1+np.flatnonzero(np.diff(e) > 1.e-6)]
    for key in ('f_length', 'f_velocity'):
        errors[key] = peak(np.add.reduceat(result[key]-row[key][first:], starts))
    return errors


def compare(mf, matrices, row, tda):
    answer = dict(scf_delta=float(mf.e_tot-row['scf_energy']))
    nopen, electrons = row['orbital_electron_counts'][1]
    if nopen != electrons:
        return dict(answer, excluded='fractional occupations')
    if len(matrices['a']) != row['dimension'] or abs(answer['scf_delta']) > 1.e-7:
        raise ValueError('different reference or response space')
    if 'failure' in row:
        return dict(answer, excluded=row['failure'])
    # Align the OH null rotation only after confirming that the solver
    # independently found a null space. Keep the ORCA line in the fixture.
    first = int(not tda and abs(row['energy_ev'][0]) < .0001)
    count = len(row['energy_ev'])-first
    physical = rc.analyze(mf, nroots=count, tda=tda)
    if physical['skipped_modes'] != first:
        raise ValueError('unmatched null space')
    a, b = interchange(matrices)
    e, x, y, checks = rc._solve(a, None if tda else b, count, 1.e-7)
    if checks['skipped_modes'] != first:
        raise ValueError('unmatched diagnostic null space')
    other = rc._sticks(mf.mol, mf.mo_coeff, matrices, e, x, y, physical['origin'], False, False, 110)
    answer.update(roots=count, null=first,
                  projected=differences(physical, row, first),
                  interchanged=differences(other, row, first))
    if 'vectors' in row:
        if row['vectors']['pairs'] != matrices['pairs'].tolist():
            raise ValueError('inconsistent vector axes')
        # Matrix-element magnitudes remove arbitrary MO signs between programs.
        mask = shared(matrices['pairs'])
        for key, mat in reconstruct(row).items():
            delta = abs(mat)-abs(matrices[key])
            alt = a if key == 'a' else b
            answer[key] = dict(shared=peak(delta[mask]), elsewhere=peak(delta[~mask]),
                               interchanged=peak(abs(mat)-abs(alt)),
                               reconstructed=abs(mat[mask]).tolist(),
                               projected=abs(matrices[key][mask]).tolist())
    return answer


def audit(name):
    mf = reference(name)
    matrices = rc.matrices(mf)
    a, b = matrices['a'], matrices['b']
    result = dict(case=name, dimension=len(a), orbital_residual=matrices['orbital_residual'],
                  min_plus=float(np.linalg.eigvalsh(a+b)[0]),
                  min_minus=float(np.linalg.eigvalsh(a-b)[0]))
    for mode, row in CASES[name].items():
        result[mode] = compare(mf, matrices, row, mode == 'tda')
    if name.startswith('tiny/'):
        result.update(projection=projection(mf, matrices), curvature=curvatures(mf, matrices))
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('names', nargs='*', help='case names, e.g. tiny/h3 base/nh2 high/oh')
    for name in parser.parse_args().names or CASES:
        print(json.dumps(audit(name), allow_nan=False), flush=True)
