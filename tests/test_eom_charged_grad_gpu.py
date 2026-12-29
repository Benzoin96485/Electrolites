"""Device charged-state checks against independent PySCF energy derivatives.

From the checkout use the following to separate the CPU and GPU allocations.

    PYTHONPATH=. python tests/test_eom_charged_grad_gpu.py --prepare /tmp/ip-ea.json --jobs 4 --full
    PYTHONPATH=. python tests/test_eom_charged_grad_gpu.py --reference /tmp/ip-ea.json

With no options, generate the CPU reference and check one coordinate and
one field component in a single run. --full covers all 9 + 3 directions.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np
from numpy.testing import assert_allclose
from pyscf import cc, gto, scf

from electrolites import eom_charged_grad as grad


METHODS = ('RHF', 'UHF', 'ROHF')
AUX = 'cc-pvdz-ri'
SHIFTS = (-2, -1, 1, 2)


def _states(method):
    spins = (None,) if method == 'RHF' else ('alpha', 'beta')
    return [(s, p, int(method == 'RHF')) for s in ('IP', 'EA') for p in spins]


def _reference(method, axis=None, step=0.0):
    u = int(method != 'RHF')
    mol = gto.M(
        atom='O 0 0 0; H .01 .71 -.60; H .05 -.77 -.58', basis='sto-3g', spin=u, charge=u, verbose=0
    )
    if axis is not None and axis < 9:
        xyz = mol.atom_coords()
        xyz.flat[axis] += step
        mol.set_geom_(xyz, unit='Bohr')
    mf = getattr(scf, method)(mol)
    if method == 'ROHF':
        mf = mf.density_fit(auxbasis='cc-pvdz-jkfit')
    dm0 = None
    if axis is not None and axis >= 9:
        dm0 = _reference(method)[0].make_rdm1()
        h = mf.get_hcore() + step * mol.intor_symmetric('int1e_r', comp=3)[axis - 9]
        mf.get_hcore = lambda *args, **kwargs: h
    mf.conv_tol, mf.conv_tol_grad, mf.max_cycle = 1e-13, 1e-9 if dm0 is not None else 1e-10, 180
    mf.kernel(dm0=dm0)
    if not mf.converged:
        opt = mf.newton()
        opt.conv_tol, opt.conv_tol_grad = 1e-13, 1e-10
        opt.kernel(mf.mo_coeff, mf.mo_occ)
        assert opt.converged
        mf.mo_coeff, mf.mo_occ, mf.mo_energy = opt.mo_coeff, opt.mo_occ, opt.mo_energy
        mf.e_tot, mf.converged = opt.e_tot, True
    return mf, 0 if method == 'UHF' else 1


def _energies(task):
    method, axis, step = task
    mf, nf = _reference(method, axis, step)
    # The ROHF orbitals need no semicanonicalization. The unprojected
    # UCCSD equations are invariant within each active orbital space.
    if method == 'ROHF':
        u = mf.to_uhf()
        u.get_hcore = mf.get_hcore
        mf = u
    mc = cc.CCSD(mf, frozen=nf).density_fit(auxbasis=AUX)
    mc.conv_tol, mc.conv_tol_normt, mc.max_cycle = 1e-12, 5e-11, 180
    if axis is not None and axis >= 9:
        # Near symmetry, DIIS stalled above the amplitude tolerance for
        # some tiny fields. Ordinary fixed-point iterations converge.
        mc.diis = False
        mc.max_cycle = 300
    eris = mc.ao2mo()
    mc.kernel(eris=eris)
    assert mf.converged and mc.converged, (task, mf.converged, mc.converged, mc.e_tot)
    out = []
    for sector in ('IP', 'EA'):
        obj = mc.EOMIP() if sector == 'IP' else mc.EOMEA()
        imds = obj.make_imds(eris=eris)
        cols = [obj.matvec(v, imds=imds) for v in np.eye(obj.vector_size())]
        w, r = np.linalg.eig(np.column_stack(cols))
        for s, spin, i in _states(method):
            if s != sector:
                continue
            vals = []
            for j in np.argsort(w.real):
                if abs(w[j].imag) > 1e-9:
                    continue
                if spin:
                    a, b = obj.vector_to_amplitudes(r[:, j])[0]
                    if ('alpha' if np.linalg.norm(a) > np.linalg.norm(b) else 'beta') != spin:
                        continue
                vals.append(w[j].real)
            assert min(abs(np.delete(vals, i) - vals[i])) > 1e-4
            out.append([mc.e_tot + vals[i], vals[i]])
    return out


def _step(axis):
    return 0.001 if axis < 9 else 0.0001


def _prepare(full, jobs):
    axes = list(range(12)) if full else [5, 11]
    tasks = [(m, None, 0.0) for m in METHODS] + [
        (m, a, n * _step(a)) for m in METHODS for a in axes for n in SHIFTS
    ]
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        values = dict(zip(tasks, pool.map(_energies, tasks)))
    data = {'axes': axes}
    for method in METHODS:
        rows = []
        for a in axes:
            h = _step(a)
            ys = [values[(method, a, n * h)] for n in SHIFTS]
            rows.append((np.einsum('ijk,i->jk', ys, [1.0, -8.0, 8.0, -1.0]) / (12 * h)).tolist())
        data[method] = dict(center=values[(method, None, 0.0)], derivatives=rows)
    return data


def _field(mc, dm):
    c = mc.mo_coeff
    d = sum(x @ a @ x.T for x, a in zip(c, dm)) if isinstance(dm, tuple) else c @ dm @ c.T
    return np.einsum('xij,ji->x', mc.mol.intor_symmetric('int1e_r', comp=3), d)


def _check(method, data):
    from electrolites.dfccsd import DFCCSD
    from electrolites.dfuccsd import DFUCCSD

    mf, nf = _reference(method)
    mc = (DFCCSD if method == 'RHF' else DFUCCSD)(mf, frozen=nf, auxbasis=AUX)
    mc.conv_tol, mc.conv_tol_normt, mc.max_cycle = 1e-12, 5e-11, 180
    mc.kernel()
    assert mc.converged
    before = mc.l1, mc.l2, getattr(mc, '_grad_ecorr', None)
    if method != 'RHF':
        cached_ovov = mc.ao2mo().ovov
    axes = np.asarray(data['axes'])
    for j, (sector, spin, index) in enumerate(_states(method)):
        tracker = grad.ChargedTracker(index)
        fn = mc.ipccsd_grad if sector == 'IP' else mc.eaccsd_grad
        state = fn(nroots=2, tracker=tracker, spin=spin, z_tol=1e-10)
        assert tracker.index == index
        assert (mc.l1, mc.l2, getattr(mc, '_grad_ecorr', None)) == before
        if method != 'RHF':
            assert mc.ao2mo().ovov is cached_ovov
        assert state.selection.scores is None
        energy = np.array([state.energy, state.omega])
        total = np.r_[state.gradient.ravel(), _field(mc, state.dm1)]
        rel = np.r_[state.relative_gradient.ravel(), _field(mc, state.difference_dm1)]
        table = np.column_stack((total, rel))[axes]
        ref = data[method]
        diff = table - np.asarray(ref['derivatives'])[:, j, :]
        err = abs(energy - ref['center'][j]).max()
        print(
            method,
            sector,
            spin,
            index,
            'energy',
            err,
            'gradient',
            abs(diff[axes < 9]).max(),
            'field',
            abs(diff[axes >= 9]).max(),
            'density',
            state.density_error,
            'residuals',
            state.left_residual,
            state.right_residual,
            flush=True,
        )
        assert err < 5e-8
        assert abs(state.density_error) < 2e-8
        assert max(state.left_residual, state.right_residual) < 2e-8
        assert_allclose(diff[axes < 9], 0.0, atol=5e-7)
        assert_allclose(diff[axes >= 9], 0.0, atol=2e-6)
        assert_allclose(state.gradient.sum(0), 0.0, atol=1e-8)
        assert_allclose(np.cross(mc.mol.atom_coords(), state.gradient).sum(0), 0.0, atol=1e-8)
        if method == 'RHF':
            repeat = fn(nroots=2, tracker=tracker, z_tol=1e-10, relative=False)
            assert repeat.selection.scores[index] > 0.999999
            assert_allclose(repeat.gradient, state.gradient, atol=1e-10, rtol=0)


def _switch():
    def mol(x):
        return gto.M(atom=f'H 0 0 0; H 0 0 {x}; H 8 0 0; H 8 0 .78', basis='sto-3g', verbose=0)

    for sector in ('IP', 'EA'):
        mf = scf.RHF(mol(0.775)).to_gpu().set(conv_tol=1e-12)
        scan = grad.Scanner(mf, sector, nroots=2, auxbasis=AUX, relative=False)
        for index, x in enumerate((0.775, 0.785)):
            scan(mol(x))
            assert scan.converged and scan.result.index == index
        print('GPU scanner', sector, scan.result.selection, flush=True)
        assert scan.result.selection.scores[1] > 0.999


def main():
    p = argparse.ArgumentParser(description=__doc__)
    g = p.add_mutually_exclusive_group()
    g.add_argument('--prepare', type=Path)
    g.add_argument('--reference', type=Path)
    p.add_argument('--jobs', type=int, default=1)
    p.add_argument('--full', action='store_true')
    args = p.parse_args()
    data = (
        json.loads(args.reference.read_text()) if args.reference else _prepare(args.full, args.jobs)
    )
    if args.prepare:
        args.prepare.write_text(json.dumps(data, indent=2) + '\n')
        return
    for method in METHODS:
        _check(method, data)
    _switch()


if __name__ == '__main__':
    main()
