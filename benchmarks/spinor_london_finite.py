"""Finite-field Dirac-Coulomb check on independent primitive Gaussian expansions.

Only s functions enter the variational basis. Expand the London phase
through second order and solve a separate full spinor SCF at each field.
The integral basis includes every Cartesian monomial through f.
"""
import argparse
import itertools
import json

import numpy as np
import scipy.linalg as la
from pyscf import gto

from electrolites import spinor_london_response as sl, x2c_spinor as sp
from electrolites._population import host
from .spinor_doublet import _dots


def system(label):
    if label == 'HeH':
        atom, charge = 'He .1 -.2 .3; H .31 .11 1.18', 1
    elif label == 'HHeH':
        atom, charge = 'H .17 -.32 -1.; He -.14 .23 .09; H .4 .12 1.04', 0
    else:
        raise ValueError(label)
    return gto.M(atom=atom, basis={'H': [[0, [.55, 1.]]], 'He': [[0, [1.68, 1.]]]},
                 charge=charge, verbose=0)


def _reference(mol, speed, gauge, balance, origin, exponent, anchor):
    # A single primitive per site makes the Taylor coefficients elementary.
    if mol.nao != mol.natm or mol.nbas != mol.natm or any(mol.bas_angular(k)
            or mol.bas_nprim(k) != 1 for k in range(mol.nbas)) or mol.natm > 3:
        raise ValueError('need at most three primitive s functions')
    n = mol.nao
    atoms = mol.atom_coords()
    centers = atoms-np.average(atoms, axis=0, weights=mol.atom_charges())
    basis = {mol.atom_symbol(i): [[ell, [mol.bas_exp(i)[0], 1.]] for ell in range(4)]
             for i in range(n)}
    aux = gto.M(atom=mol.atom, unit=mol.unit, basis=basis, charge=mol.charge,
                cart=True, verbose=0)
    overlap = aux.intor('int1e_ovlp')
    potential = aux.intor('int1e_nuc')
    eri = aux.intor('int2e', aosym='s4')
    nuclear = []
    for k in range(n):
        with aux.with_rinv_origin(atoms[k]), aux.with_rinv_zeta(exponent):
            f = aux.intor('int1e_iprinv')
        nuclear.append((f+f.swapaxes(1, 2))/speed)
    # Each matrix maps an AO to coefficients of its Cartesian monomials.
    keys = {}
    for k in range(n):
        coeff0 = mol._libcint_ctr_coeff(k)[0, 0]/np.sqrt(4*np.pi)
        for ell in range(4):
            shell = 4*k+ell
            coeff = aux._libcint_ctr_coeff(shell)[0, 0]
            if ell < 2:
                coeff *= np.sqrt((2*ell+1)/(4*np.pi))
            first = aux.ao_loc_nr()[shell]
            for i, powers in enumerate(itertools.combinations_with_replacement(range(3), ell)):
                keys[k, powers] = (first+i, coeff0/coeff)

    def functions(field):
        large, kinetic, small = np.zeros((3, 2, aux.nao, 2*n), dtype=complex)
        for k in range(n):
            q = (.5*np.cross(field, centers[k]-anchor) if gauge == 'london' else np.zeros(3))
            # A constant phase per center leaves the energy invariant.
            b = centers[k]-anchor if gauge == 'london' else atoms[k]-origin
            a = .5*np.cross(field, b)-q
            mom = 2j*mol.bas_exp(k)[0]*np.eye(3)
            covariant = mom+.5*np.cross(field, np.eye(3))
            rows = [k, k+n]

            def insert(where, indices, value):
                i, c = keys[k, tuple(sorted(indices))]
                where[:, i, :][:, rows] += c*value

            for degree in range(3):
                for powers in itertools.product(range(3), repeat=degree):
                    phase = np.prod([-1j*q[i] for i in powers])/(2 if degree == 2 else 1)
                    insert(large, powers, phase*np.eye(2))
                    insert(kinetic, powers, phase*_dots(a))
                    if balance == 'rmb':
                        insert(small, powers, phase*_dots(a))
                    for i in range(3):
                        insert(kinetic, powers+(i,), phase*_dots(covariant[i]))
                        v = covariant[i] if balance == 'rmb' else mom[i]
                        insert(small, powers+(i,), phase*_dots(v))
        return large, kinetic, small

    def contracted(x, v, y):
        return sum(a.conj().T @ v @ b for a, b in zip(x, y, strict=True))

    def products(x):
        p = np.einsum('spi,sqj->pqij', x.conj(), x)
        i, j = np.tril_indices(aux.nao)
        a = p[i, j].copy()
        a[i != j] += p[j[i != j], i[i != j]]
        return a.reshape(len(i), -1)

    def solve(field):
        large, kinetic, small = functions(field)
        ll = contracted(large, overlap, large)
        ss = contracted(small, overlap, small)
        ls = speed*contracted(kinetic, overlap, small)
        hd = contracted(large, potential, large)
        hv = contracted(small, potential, small)-2*speed**2*ss
        h = np.block([[hd, ls], [ls.conj().T, hv]])
        s = la.block_diag(ll, ss)
        rho = np.hstack([products(large), products(small)])
        w = rho.T @ (eri @ rho)
        g = np.zeros((4*n,)*4, dtype=complex)
        for x, y in itertools.product(range(2), repeat=2):
            a = slice(2*n*x, 2*n*(x+1))
            b = slice(2*n*y, 2*n*(y+1))
            g[a, a, b, b] = w.reshape(2, 2*n, 2*n, 2, 2*n, 2*n)[x, :, :, y]
        g -= g.transpose(0, 3, 2, 1).copy()
        d = np.zeros_like(h)
        history = []
        for cycle in range(200):
            v = np.einsum('ijkl,lk->ij', g, d)
            _, all_c = la.eigh(h+v, s)
            # Re-diagonalize only the electronic branch. At physical c
            # diagonalization on the full rest-energy scale can leave
            # O(eps*c²/gap) noise in the occupied projector.
            positive = all_c[:, 2*n:]
            bra = positive.conj().T
            _, u = la.eigh(bra @ (h+v) @ positive, bra @ s @ positive)
            o = positive @ u[:, :mol.nelectron]
            updated = o @ o.conj().T
            if np.max(abs(updated-d)) < 5.e-13:
                break
            history.append((updated, (updated-d).reshape(-1)))
            history = history[-9:]
            if len(history) < 3:
                d = .25*d+.75*updated
            else:
                # Minimize the fixed-point residual with coefficients summing to one.
                y = np.ascontiguousarray([v for _, v in history]).view(float).T
                w = np.linalg.lstsq(y[:, :-1]-y[:, -1:], -y[:, -1], rcond=1.e-10)[0]
                d = updated+sum(a*(v-updated) for a, (v, _) in zip(w, history[:-1], strict=True))
        else:
            raise ArithmeticError('independent spinor SCF did not converge')
        e = np.einsum('ij,ji->', updated, h+.5*v).real+mol.energy_nuc()
        slopes = []
        for f in nuclear:
            for axis in np.eye(3):
                op = _dots(np.cross(axis, f.transpose(1, 2, 0)))
                vertex = np.einsum('spi,pqst,tqj->ij', large.conj(), op, small, optimize=True)
                slopes.append(2*np.einsum('ij,ji->', vertex, updated[2*n:, :2*n]).real)
        if gauge == 'london':
            # Remove center-dependent constant phases when comparing coefficients.
            q = -.5*np.cross(field, anchor)
            u = np.tile(np.exp(1j*(centers @ q)), 4)
            updated = u[:, None]*updated*u.conj()
        return e, np.reshape(slopes, (n, 3)), updated
    return solve


def check(label='HeH', *, gauge='london', balance='rmb', speed=12., exponent=4.7,
          anchor=(0., 0., 0.), step=.003, gpu=False, full=False):
    m = system(label)
    state = sp.solve(m, light_speed=speed, conv_tol=1.e-13, conv_tol_grad=1.e-10, gpu=gpu)
    origin = np.array([.1, .2, -.4]) if gauge == 'common' else None
    result = sl.kernel(state, gauge=gauge, balance=balance, origin=origin, density=True,
                       magnetization=exponent or 'point')
    solve = _reference(m, speed, gauge, balance, origin, exponent, np.array(anchor))
    e0, _, d0 = solve(np.zeros(3))
    errors = []
    directions = np.vstack([np.eye(3), [[1., 1., 0.], [1., 0., 1.], [0., 1., 1.]]])
    if not full:
        directions = np.array([[.72, -.48, .31]])
    for v in directions:
        def diff(h):
            e1, s1, d1 = solve(v*h)
            e2, s2, d2 = solve(-v*h)
            return ((2*e0-e1-e2)/h**2, (s1-s2)/(2*h), (d1-d2)/(2*h))

        targets = [v @ host(result.magnetizability) @ v, v @ host(result.shielding),
                   np.einsum('a,apq->pq', v, host(result.rkb_density))]
        a, b = diff(2*step), diff(step)
        errors.append([np.max(abs(t-(4*y-x)/3)) for t, x, y in zip(targets, a, b, strict=True)])
    return dict(label=label, gpu=gpu, speed=speed, exponent=exponent, gauge=gauge,
                balance=balance, anchor=list(anchor), full=full, step=step,
                energy=abs(e0-state.e_tot), density=float(np.max(abs(d0-host(state.rkb_density)))),
                errors=np.max(errors, axis=0).tolist(), reciprocity=result.reciprocity_error)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--label', choices=['HeH', 'HHeH'], default='HeH')
    p.add_argument('--gpu', action='store_true')
    p.add_argument('--full', action='store_true')
    p.add_argument('--point', action='store_true')
    p.add_argument('--shift', action='store_true')
    args = p.parse_args()
    for gauge in ('common', 'london'):
        for balance in ('rkb', 'rmb'):
            print(json.dumps(check(args.label, gauge=gauge, balance=balance, gpu=args.gpu,
                                   full=args.full, exponent=0. if args.point else 4.7,
                                   anchor=(.3, -.8, .9) if args.shift else (0., 0., 0.))))
