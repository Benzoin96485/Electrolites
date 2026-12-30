"""Crossing and degeneracy controls for UADC transition tracking.

    python -m benchmarks.uadc_tracking --cpu-only
    python -m benchmarks.uadc_tracking
    python -m benchmarks.uadc_tracking --windows
"""
import argparse
from copy import copy
import json

import numpy as np
import pyscf
from pyscf import gto, scf
from scipy.linalg import orthogonal_procrustes, polar, subspace_angles

from electrolites._population import host
from electrolites.uadc_tracking import UADCTracker
from .uadc import cpu, reference
from .uadc_cvs import spin_orbital
from .uadc_population import control
from .uadc_xas import determinants


# Initial indices, subsequent indices and independent reflection characters
# for NH2. A charged character also gives the Dyson spin channel.
BEND = {
    'ee': ((2, 3), (3, 2), ('+-', '++')),
    'ip': ((1, 2), (2, 1), ('a-+', 'a++')),
    'ea': ((2, 3), (3, 2), ('a+-', 'b++')),
    'cvs-ip': ((0, 1), (0, 1), ('b++', 'a++')),
    'cvs-ee': ((1, 2), (1, 2), ('++', '+-')),
}
MULTIPLET = {'ee': (4, 5), 'ip': (2, 3, 4, 5), 'ea': (2, 3, 4, 5),
             'cvs-ip': (0, 1), 'cvs-ee': (4, 5)}


def nh2(degrees):
    a = np.deg2rad(degrees/2)
    y, z = 1.03*np.sin(a), 1.03*np.cos(a)
    return reference([('N', (0., 0., 0.)), ('H', (0., y, z)), ('H', (0., -y, z))])


def nh3(dx):
    phi = np.arange(3) * 2*np.pi/3
    h = [('H', (.94*np.cos(t) + (dx if i == 0 else 0.), .94*np.sin(t), -.38))
         for i, t in enumerate(phi)]
    mol = gto.M(atom=[('N', (0., 0., 0.)), *h], basis='sto-3g', verbose=0)
    return scf.RHF(mol).run(conv_tol=1.e-13).to_uhf()


def _solve(mf, kind, count, gpu):
    if not gpu:
        if kind == 'cvs-ee':
            raise ValueError('CVS-EE requires the GPU solver')
        return control(mf, 'cvs' if kind == 'cvs-ip' else kind, nroots=count)
    from electrolites.uadc_cvs import CVSIP
    from electrolites.uadc_gpu import UADC
    from electrolites.uadc_xas import CVSEE

    if kind.startswith('cvs-'):
        solver = (CVSEE if kind == 'cvs-ee' else CVSIP)(mf, ncvs=1)
    else:
        solver = UADC(mf, method_type=kind, compute_properties=True)
    solver.kernel(nroots=count)
    return solver


def _independent(mf, kind, count):
    """Explicit determinants for EE, antisymmetrized spin integrals for IP/EA."""
    cores = ([0], [0]) if kind.startswith('cvs-') else tuple(
        np.flatnonzero(n) for n in mf.mo_occ)
    if kind.endswith('ee'):
        # With every occupied orbital selected, retaining double-core
        # configurations and correlating the core gives the full EE space.
        full = kind == 'ee'
        ref = determinants(mf, cores, nroots=count, correlate_core=full, include_double_core=full)
        return ref.energy, ref.transition.transpose(1, 0, 2, 3)
    if kind == 'ea':
        # Particle-hole conjugation of the normal-ordered real Hamiltonian.
        # The diagonal Fock term changes sign, g[pqrs] = g[rspq] stays fixed.
        mf = copy(mf)
        mf.mo_occ = 1 - mf.mo_occ
        mf.mo_energy = -mf.mo_energy
        cores = tuple(np.flatnonzero(n) for n in mf.mo_occ)
    ref = spin_orbital(mf, cores)
    e, u = np.linalg.eigh(ref.matrix)
    coeff = [c[:, np.argsort(-n, kind='stable')]
             for c, n in zip(mf.mo_coeff, mf.mo_occ, strict=True)]
    dyson = [(c @ t @ u[:, :count]).T for c, t in zip(coeff, ref.transition, strict=True)]
    return e[:count], np.stack(dyson, axis=1)


def _point(mf, kind, count, gpu):
    e, ao = _independent(mf, kind, count)
    adc = _solve(mf, kind, count, gpu)
    es = adc._adc_es
    expected = np.stack([host(c) @ host(x).swapaxes(1, 2) @ host(c).T
                         if kind.endswith('ee') else host(x).T @ host(c).T
                         for c, x in zip(es.mo_coeff, es.X, strict=True)], axis=1)
    # Align the independent results within exact degeneracies only.
    # A common sign or rotation acts on both spin blocks.
    for ix in np.split(np.arange(count), np.flatnonzero(np.diff(e) > 1.e-8)+1):
        block = ao[ix].reshape(len(ix), -1)
        target = expected[ix].reshape(len(ix), -1)
        rotation = orthogonal_procrustes(block.T, target.T)[0]
        ao[ix] = (rotation.T @ block).reshape(ao[ix].shape)
    errors = {'energy': float(abs(e-host(es.E)).max()),
              'moments': float(abs(ao-expected).max())}
    return adc, ao, errors


def _parity(a):
    """Exact x and y reflections for the NH2/STO-3G AO basis."""
    x, y = np.eye(7), np.eye(7)
    x[2, 2] = y[3, 3] = -1.
    y[5:] = y[[6, 5]]
    label = ''
    if a.ndim == 2:
        label = 'ab'[np.argmax(np.linalg.norm(a, axis=1))]
    for r in (x, y):
        reflected = r @ a @ r if a.ndim == 3 else a @ r
        sign = np.sign(np.vdot(a, reflected))
        if np.linalg.norm(a-sign*reflected) > 1.e-8:
            raise ArithmeticError('reflection symmetry lost')
        label += '+' if sign > 0 else '-'
    return label


def _contract(a, s, b):
    if a.ndim == 4:
        return np.einsum('ispq,pr,qt,jsrt->ij', a, s, s, b)
    return np.einsum('isp,pq,jsq->ij', a, s, b)


def _combine(first, second):
    return {key: max(first[key], second[key]) for key in first}


def crossing(kind, gpu=False):
    """Check both travel directions, all candidates and transported phases."""
    initial, moved, labels = BEND[kind]
    n = 3 if kind == 'cvs-ip' else 5
    a, x, err_a = _point(nh2(98), kind, n, gpu)
    b, y, err_b = _point(nh2(104), kind, n, gpu)
    error = _combine(err_a, err_b)
    tracker = UADCTracker(initial)
    first = tracker.update(a)
    second = tracker.update(b)
    last = tracker.update(a)
    if (not all(c.accepted for c in (first, second, last)) or second.indices != moved
            or last.indices != initial):
        raise ArithmeticError('failed NH2 bend or reverse scan')
    for ao, indices in ((x, initial), (y, moved)):
        if tuple(_parity(ao[i]) for i in indices) != labels:
            raise ArithmeticError('unexpected spin or reflection parity')

    wx = _contract(x, a.mol.intor_symmetric('int1e_ovlp'), x).diagonal()
    wy = _contract(y, b.mol.intor_symmetric('int1e_ovlp'), y).diagonal()
    g = _contract(x, gto.intor_cross('int1e_ovlp', a.mol, b.mol), y)
    usable = (wx[:, None] >= tracker.min_weight) & (wy >= tracker.min_weight)
    g = np.divide(g, np.sqrt(wx[:, None]*wy), out=np.zeros_like(g), where=usable)
    phase = np.diag(np.sign(g[initial, moved]))
    error.update(weights=float(max(abs(wx-first.weights).max(), abs(wy-second.weights).max())),
                 overlap=float(max(abs(g[list(initial)]-second.overlaps).max(),
                                   abs(phase @ g.T[list(moved)]-last.overlaps).max())),
                 rotation=float(max(abs(phase-second.rotation).max(),
                                    abs(last.rotation-np.eye(len(initial))).max())))
    return dict(kind=kind, system='NH2', indices=[c.indices for c in (first, second, last)],
                labels=labels, scores=abs(g[initial, moved]).tolist(),
                core=second.core_overlap, error=error)


def _embed(a, b, x, y):
    """Factor the combined AO basis once, including common null directions."""
    s = gto.intor_cross('int1e_ovlp', a, b)
    g = np.block([[a.intor_symmetric('int1e_ovlp'), s],
                  [s.T, b.intor_symmetric('int1e_ovlp')]])
    w, v = np.linalg.eigh(g)
    basis = (v * np.sqrt(w.clip(min=0.))).T

    def columns(c, z):
        expanded = c @ z @ c.T if z.ndim == 4 else z @ c.T
        return expanded.reshape(len(z), -1).T

    return columns(basis[:, :a.nao], x), columns(basis[:, a.nao:], y)


def multiplet(kind, gpu=False):
    """Check NH3 split and recombination against direct common-space SVDs."""
    ix = MULTIPLET[kind]
    dx, moved = (.08, (4, 6)) if kind == 'ee' else (.04, ix)
    n = 6 if kind == 'cvs-ip' else 8
    a, x, err_a = _point(nh3(0.), kind, n, gpu)
    b, y, err_b = _point(nh3(dx), kind, n, gpu)
    if kind == 'ee':
        # The split bright pair straddles a dark triplet, independently
        # identified by the relative sign of the two transition blocks.
        for i, sign in ((4, 1), (5, -1), (6, 1)):
            if np.linalg.norm(y[i, 0]-sign*y[i, 1]) > 1.e-8:
                raise ArithmeticError('unexpected transition spin symmetry')
    error = _combine(err_a, err_b)
    tracker = UADCTracker(ix, subspace=True)
    path = [tracker.update(solver) for solver in (a, b, a)]
    if not all(c.accepted for c in path) or [c.indices for c in path] != [ix, moved, ix]:
        raise ArithmeticError('failed NH3 multiplet tracking')

    p, q = _embed(a.mol, b.mol, x[list(ix)], y[list(moved)])
    cosines = np.cos(subspace_angles(p, q))[::-1]
    rotation = orthogonal_procrustes(polar(q)[0], polar(p)[0])[0]
    error.update(cosines=float(max(abs(c.principal_cosines-cosines).max() for c in path[1:])),
                 rotation=float(max(abs(path[1].rotation-rotation).max(),
                                    abs(path[2].rotation-np.eye(len(ix))).max())))
    return dict(kind=kind, system='NH3', indices=[ix, moved, ix], cosines=cosines.tolist(),
                core=path[1].core_overlap, error=error)


def root_windows(gpu):
    """Compare returned roots against determinant energies before tracking."""
    for angle in (98, 104):
        mf = nh2(angle)
        target, _ = _independent(mf, 'ee', 12)
        for n in range(1, 9):
            if gpu:
                model = _solve(mf, 'ee', n, True)
                e, residual = model.E, model.residual
            else:
                model = cpu(mf, 'ee', None)
                model.conv_tol, model.tol_residual = 1.e-11, 1.e-6
                e, u, _, _ = model.kernel(nroots=n)
                es = model._adc_es
                sigma, _ = es.gen_matvec(eris=es.transform_integrals())
                residual = np.array([np.linalg.norm(sigma(x.copy())-w*x)
                                     for w, x in zip(e, u.T, strict=True)])
            roots = np.argmin(abs(target[:, None]-e), axis=0)
            error = float(max(abs(target[roots]-e)))
            print('GPU' if gpu else 'CPU', json.dumps(dict(
                angle=angle, nroots=n, roots=roots.tolist(), max_residual=float(max(residual)),
                matched_energy_error=error, prefix_error=float(max(abs(target[:n]-e))))),
                flush=True)
            if (not np.isfinite(residual).all() or max(residual) > model.tol_residual
                    or not np.isfinite(error) or error > 1.e-8 or len(set(roots)) != n):
                raise ArithmeticError('inaccurate or duplicate UADC eigenpair')
            if gpu and not np.array_equal(roots, np.arange(n)):
                raise ArithmeticError('missing Electrolites root')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cpu-only', action='store_true')
    parser.add_argument('--windows', action='store_true',
                        help='only compare root windows for the NH2 bend')
    args = parser.parse_args()
    print('PySCF', pyscf.__version__)
    if not args.cpu_only:
        import cupy
        import gpu4pyscf
        print('GPU4PySCF', gpu4pyscf.__version__, 'CuPy', cupy.__version__,
              cupy.cuda.runtime.getDeviceProperties(0)['name'])
    for gpu in ([False] if args.cpu_only else [False, True]):
        if args.windows:
            root_windows(gpu)
            continue
        for case in (crossing, multiplet):
            for kind in BEND:
                if not gpu and kind == 'cvs-ee':
                    continue
                result = case(kind, gpu)
                print('GPU' if gpu else 'CPU', json.dumps(result), flush=True)
                errors = list(result['error'].values())
                if not np.isfinite(errors).all() or max(errors) > 1.e-8:
                    raise ArithmeticError('UADC tracking control failed')


if __name__ == '__main__':
    main()
