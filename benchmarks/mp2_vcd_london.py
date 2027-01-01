"""Complex MP2 determinant loops in a moving London basis.

The analytic calculation is compared against reoptimized complex orbitals,
explicit determinant coefficients and a cross-geometry London overlap. Only
the terms linear in B are required for the zero-field derivative.
"""
import argparse
import json
from types import SimpleNamespace

import numpy as np
from pyscf import gto
from scipy.linalg import eigh

from benchmarks.mp2_vcd import MASS, PEROXIDE, STICKS, WATER, determinants, overlap, reference, solve
from electrolites import mp2_vcd


def _spin_density(rows, weights, n):
    """One-electron density by literal removal and reinsertion in each string."""
    dm = np.zeros((n, n), dtype=weights.dtype)
    path = {}
    for idx, row in enumerate(rows):
        for pos, p in enumerate(row):
            rest = np.delete(row, pos)
            parity = pos+sum(np.count_nonzero(rest[:i] > x) for i, x in enumerate(rest))
            key = tuple(np.sort(rest))
            path.setdefault(key, []).append((p, (-1)**parity, idx))
    spin = weights @ weights.conj().T
    for strings in path.values():
        for p, s, i in strings:
            for q, t, j in strings:
                dm[p, q] += s*t*spin[i, j]
    return dm


def dipole(wave):
    m, c, rows, w = wave
    d = _spin_density(rows, w, len(c))+_spin_density(rows, w.T, len(c))
    d = c @ d @ c.conj().T
    mom = np.einsum('apq,qp->a', m.intor('int1e_r', 3), d)
    if np.max(abs(mom.imag)) > 2.e-12:
        raise AssertionError('non-real dipole moment')
    return m.atom_charges() @ m.atom_coords()-mom.real


def _complex(mf, field):
    """Iterate a direct complex Roothaan equation in the perturbed AO metric."""
    m = mf.mol

    def term(key):
        return 1j*np.tensordot(field, m.intor(key, comp=3), axes=1)

    h = mf.get_hcore() - .5*term('int1e_giao_irjxp')
    h -= term('int1e_ignuc')+term('int1e_igkin')
    s = mf.get_ovlp()-term('int1e_igovlp')
    u = -term('int2e_ig1')
    eri = m.intor('int2e')+u+u.transpose(2, 3, 0, 1)
    dm = mf.make_rdm1().astype(complex)
    for _ in range(400):
        f = (h + np.einsum('pqrs,sr->pq', eri, dm)
             - .5*np.einsum('pqrs,qr->ps', eri, dm))
        e, c = eigh(f, s)
        o = c[:, :m.nelectron//2]
        d = 2*(o @ o.conj().T)
        if np.max(abs(d-dm)) < 5.e-14:
            return SimpleNamespace(mol=m, mo_coeff=c, mo_energy=e), eri
        dm += .70*(d-dm)
    raise RuntimeError('complex London RHF failed to converge')


def finite(mf, direction, point, step, frozen=0, seed=3128):
    """Three independent magnetic directions and the expectation dipole."""
    m = mf.mol
    rng = np.random.default_rng(seed)
    centers = np.array([m.atom_coord(k[0]) for k in m.ao_labels(fmt=False)])-point

    def wave(state, eri=None):
        phase = rng.normal(size=m.nao)
        return determinants(state, frozen, phase=phase, eri=eri)

    def metric(left, b):
        s = gto.intor_cross('int1e_ovlp', left[0], m)
        r = gto.intor_cross('int1e_r', left[0], m, comp=3)
        return s-.5j*np.einsum('pk,kqp->qp', np.cross(b, centers), r)

    zero = wave(mf)
    xyz, z = m.atom_coords(), m.atom_charges()
    displaced = [wave(solve(m.set_geom_(xyz+d*step*direction, unit='Bohr', inplace=False)))
                 for d in (-1, 1)]
    moments = [dipole(x) for x in displaced]
    apt = (moments[1]-moments[0])/(2*step)
    anchor = [overlap(zero, x) for x in displaced]
    aat = []
    for b in step*np.eye(3):
        # Field reversal gives the complex conjugate of the whole loop.
        psi = wave(*_complex(mf, b))
        fixed = overlap(psi, zero, metric=metric(zero, b).conj().T)
        lo, hi = [a*overlap(x, psi, metric=metric(x, b))*fixed
                  for a, x in zip(anchor, displaced)]
        aat.append((hi-lo).imag/(2*step**2))
    axial = aat + .25*z @ np.cross(xyz-point, direction)
    return np.r_[axial, apt]


def check(mf, point, frozen, step, *, gpu=False):
    direction = np.random.default_rng(19).normal(size=(mf.mol.natm, 3))
    direction /= np.linalg.norm(direction)
    zero = determinants(mf, frozen)
    result = mp2_vcd.tensors(mf.to_gpu() if gpu else mf, origin=point, frozen=frozen,
                             gauge='london')
    moment = np.max(abs(dipole(zero)-result['dipole_expectation']))
    actual = np.einsum('aiy,ai->y', np.concatenate(
        [result['aat'], result['apt_expectation']], axis=2), direction)
    coarse, half = [finite(mf, direction, point, h, frozen, seed=s)
                    for h, s in ((step, 82), (step/2, 619))]
    error = abs(actual-(4*half-coarse)/3)
    return dict(moment=float(moment), coarse=float(abs(actual-coarse).max()),
                refined=float(abs(actual-half).max()), aat=float(error[:3].max()),
                apt=float(error[3:].max()), frozen=frozen, origin=list(point), gpu=gpu)


def spectrum(gpu=False):
    """Compare origin shifts for three dipole definitions with the same modes."""
    ref = reference(basis='cc-pvdz', gpu=gpu)
    h = mp2_vcd.kernel(ref)['hessian']
    point = np.array([1.2, -1.5, .8])
    for basis in STICKS:
        if basis == 'cc-pvdz':
            mf = ref
        else:
            m = gto.M(atom=PEROXIDE, unit='Bohr', basis=basis, cart=basis == '6-31g*',
                      verbose=0)
            mf = solve(m)
            if gpu:
                mf = mf.to_gpu()
        old, new = [mp2_vcd.kernel(mf, h, frozen=2, mass=MASS, origin=p, gauge='london')
                    for p in (np.zeros(3), point)]
        residual = new['aat']-old['aat']+.25*np.cross(point, old['apt_expectation'])
        shifts = {key: float(np.max(abs(
            new[key]['rotatory_strength']-old[key]['rotatory_strength'])))
            for key in ('expectation', 'length', 'velocity')}
        matched = old['expectation']
        print(json.dumps(dict(basis=basis, gpu=gpu, aat=float(np.max(abs(residual))),
                              shifts=shifts, strengths=matched['rotatory_strength'].tolist(),
                              ir=matched['ir_intensity'].tolist())), flush=True)
        if np.max(abs(residual)) > 2.e-8 or shifts['expectation'] > 1.e-5:
            raise AssertionError('origin-shift law failed')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gpu', action='store_true')
    parser.add_argument('--full', action='store_true')
    args = parser.parse_args()
    for case, geometry, core in [('water', WATER, 1), ('peroxide', PEROXIDE, 2)]:
        mf = reference(geometry)
        for frozen in (0, core):
            for point in ([0., 0., 0.], [1.2, -1.5, .8]):
                values = check(mf, point, frozen, .0016, gpu=args.gpu)
                print(json.dumps(dict(case=case, **values)), flush=True)
                if (values['moment'] > 2.e-11 or values['aat'] > 5.e-7
                        or values['apt'] > 5.e-8):
                    raise AssertionError('determinant derivative outside tolerance')
    if args.full:
        spectrum(args.gpu)


if __name__ == '__main__':
    main()
