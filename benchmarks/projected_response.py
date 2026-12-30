"""Independent spectra and finite-field checks of projected response.

The reference acts in the complete spin sector. Its CC calculation
builds all substitution operators and both exponentials explicitly.
The production implementation only uses the truncated ket.
"""
import argparse
from time import perf_counter

import numpy as np
from pyscf import gto, scf
from pyscf.fci import direct_uhf
from scipy import sparse

from benchmarks.ccsdtq_orca import CASES, molecule, reference
from benchmarks.ccsdtq_reference import Reference
from electrolites.ccsdtq import CCSDTQ
from electrolites.projected_response import Response, estimate
from electrolites.projected_triples import ProjectedTriples


def system(name):
    if name == 'h3':
        m = gto.M(atom='H 0 0 0; H .04 .72 0; H .08 .31 1.48',
                  spin=1, basis='sto-3g', verbose=0)
        return scf.UHF(m).run(conv_tol=1.e-13, conv_tol_grad=1.e-9), 0
    if name.endswith('_rohf'):
        name = name.removesuffix('_rohf')
        m = molecule(name)
        return scf.ROHF(m).run(conv_tol=1.e-13, conv_tol_grad=1.e-9), CASES[name][3]
    return reference(name), CASES[name][3]


def solver(mf, nf, method, fit=None, device='cpu'):
    opts = dict(frozen=nf, auxbasis=fit, device=device)
    calc = CCSDTQ(mf, **opts) if method == 'ccsdtq' else ProjectedTriples(mf, method, **opts)
    return calc


def solve(mf, nf, method, fit=None, device='cpu'):
    calc = solver(mf, nf, method, fit, device)
    calc.conv_tol = 1.e-13
    calc.conv_tol_residual = 1.e-11
    calc.run()
    if not calc.converged:
        raise RuntimeError('amplitudes did not converge')
    return calc


class Full:
    """Independent full determinant matrices for fixed-orbital perturbations."""

    def __init__(self, mf, nf=0, fit=None):
        ref = self.ref = Reference(mf, nf, auxbasis=fit)
        n = len(ref.ref)
        if n > 800:
            raise ValueError('use at most 800 determinants for this reference')
        eye = np.eye(n)
        self.h = np.stack([ref.action(col) for col in eye], axis=1)+eye*ref.ecore
        self.x = []
        c = (mf if mf.istype('UHF') else mf.to_uhf()).mo_coeff
        nuclear = mf.mol.atom_charges() @ mf.mol.atom_coords()
        for i, op in enumerate(mf.mol.intor('int1e_r')):
            y = c.transpose(0, 2, 1) @ op @ c
            shift = np.trace(y[:, :nf, :nf], axis1=1, axis2=2).sum()-nuclear[i]
            a = y[:, nf:, nf:]
            m = np.stack([direct_uhf.contract_1e(a, v, ref.n, ref.nelec).ravel()
                          for v in eye], axis=1)
            self.x.append(m+shift*eye)
        self.x = np.stack(self.x)

    def spectrum(self, rank=None):
        """Exact eigenvalue problem in full CI or the requested CI truncation."""
        h, x = self.h, self.x
        if rank is not None:
            use = self.ref.rank <= rank
            h, x = h[use][:, use], x[:, use][:, :, use]
        e, c = np.linalg.eigh(h)
        m = c.T @ x @ c[:, 0]
        return e[0], -m[:, 0], e[1:]-e[0], m[:, 1:]

    def spectral(self, freqs, rank=None):
        e, mu, w, d = self.spectrum(rank)
        a = [(d*(2*w/(w*w-z*z))) @ d.T for z in freqs]
        return e, mu, np.stack(a)

    def _cluster_data(self, order):
        ref = self.ref
        idx = ref.indices[ref.rank[ref.indices] <= order][1:]
        rows, cols, amp, sign = [], [], [], []
        a, b = ref.ops
        for k, (i, j) in enumerate(zip(*np.unravel_index(idx, ref.shape))):
            tau = sparse.kron(a[i], b[j], format='coo')
            rows.append(tau.row)
            cols.append(tau.col)
            amp.append(np.full(tau.nnz, k))
            sign.append(tau.data)
        return idx, tuple(map(np.concatenate, (rows, cols, amp, sign)))

    def fields(self, method, step=1.5e-3):
        """Nine independent solves in an oblique field, centered before differencing."""
        u = np.array([.6, -.48, .64])
        a = np.einsum('i,ijk->jk', u, self.x)
        # Remove large constant terms analytically. Dividing a ~75 Eh
        # total energy by h^2 otherwise costs most of the last eight
        # decimal places on water at h=1.e-3.
        e0, slope = self.h[0, 0], a[0, 0]
        h0 = self.h-e0*np.eye(len(a))
        x = a-slope*np.eye(len(a))
        fields = [h0+t*step*x for t in (0, -1, 1, -2, 2, -3, 3, -4, 4)]
        if method == 'cisdt':
            use = self.ref.rank <= 3
            values = [np.linalg.eigvalsh(h[use][:, use])[0] for h in fields]
            e, rest = values[0], values[1:]
        else:
            order = 4 if method == 'ccsdtq' else 3
            idx, (r, c, k, sign) = self._cluster_data(order)
            eye = np.eye(len(a))

            def solve_field(h, guess):
                t = guess.copy()
                for _ in range(30):
                    op = sparse.csr_matrix((t[k]*sign, (r, c)), shape=h.shape)
                    # Nilpotence terminates the matrix exponentials exactly.
                    em, ep, term = eye.copy(), eye.copy(), eye
                    for j in range(1, int(self.ref.rank.max())+1):
                        term = (op @ term)/j
                        ep += term
                        em += (-1)**j*term
                    bar = em @ h @ ep
                    f = bar[:, 0]
                    if np.max(abs(f[idx])) < 1.e-13:
                        return t, f[0]
                    products = np.zeros((len(f), len(t)))
                    products[r, k] = sign*f[c]
                    j = bar[np.ix_(idx, idx)]-products[idx]
                    t -= np.linalg.solve(j, f[idx])
                raise RuntimeError('full-space Newton iteration failed')

            t, e = solve_field(fields[0], np.zeros(len(idx)))
            rest = [solve_field(h, t)[1] for h in fields[1:]]
        minus, plus = (np.array(rest)-e).reshape(-1, 2).T
        mu = -slope-np.dot([4/5, -1/5, 4/105, -1/280], plus-minus)/step
        alpha = -np.dot([8/5, -1/5, 8/315, -1/560], plus+minus)/step**2
        return e+e0, u, mu, alpha


def reconstruct(spectrum, z):
    e = spectrum['energy']
    w = 2*e/(e*e-z*z)
    return np.einsum('n,nab->ab', w, spectrum['residue'])


def check(name, method, device='cpu', fit=None, finite=False, poles=False):
    mf, nf = system(name)
    calc = solve(mf, nf, method, fit, device)
    start = perf_counter()
    q = Response(calc)
    freq = (0., .04, .04j, .06+.02j)
    data = q.polarizability(freq)
    print(name, method, fit, device, len(q.j), 's', round(perf_counter()-start, 3),
          'E', q.e_tot, 'dipole', q.dipole, 'isotropic', data['isotropic'],
          'residual', data['residual'], flush=True)
    if finite or method == 'cisdt' or name == 'h3' or (name == 'h4' and method == 'ccsdtq'):
        exact = Full(mf, nf, fit)
        if finite:
            e, u, d, a = exact.fields(method)
            residual = q.e_tot-e, q.dipole @ u-d, u @ data['alpha'][0].real @ u-a
            print('  finite E, dipole, alpha', *residual, flush=True)
            if not np.all(abs(np.asarray(residual)) < [1.e-10, 1.e-8, 1.e-7]):
                raise AssertionError(name)
        if method == 'cisdt' or name == 'h3' or (name == 'h4' and method == 'ccsdtq'):
            e, d, a = exact.spectral(freq, rank=3 if method == 'cisdt' else None)
            print('  spectral E, dipole, alpha', q.e_tot-e, abs(q.dipole-d).max(),
                  abs(data['alpha']-a).max(), flush=True)
            if not (abs(q.e_tot-e) < 1.e-10 and abs(q.dipole-d).max() < 1.e-9
                    and abs(data['alpha']-a).max() < 1.e-7):
                raise AssertionError(name)
    if poles:
        p = q.poles()
        d = np.array([reconstruct(p, z) for z in freq])-data['alpha']
        print('  eigenbasis condition, #groups, max multiplicity, reconstruction',
              p['eigenvector_condition'], len(p['energy']), max(p['multiplicity']),
              abs(d).max(), flush=True)
        if abs(d).max() >= 1.e-8:
            raise AssertionError('inconsistent pole expansion')
    return q


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gpu', action='store_true')
    parser.add_argument('--poles', action='store_true')
    parser.add_argument('--plan', action='store_true', help='print dense storage estimates only')
    parser.add_argument('--finite', action='store_true')
    parser.add_argument('--cases', nargs='+', default=['h3', 'h4', 'h6', 'nh2', 'ch2', 'water'])
    parser.add_argument('--methods', nargs='+', default=['cisdt', 'ccsdt', 'ccsdtq'])
    parser.add_argument('--auxbasis')
    args = parser.parse_args()
    for name in args.cases:
        for method in args.methods:
            device = 'cuda' if args.gpu else 'cpu'
            if args.plan:
                calc = solver(*system(name), method, args.auxbasis, device)
                print(name, method, device, estimate(calc))
            else:
                check(name, method, device, args.auxbasis, args.finite, args.poles)
