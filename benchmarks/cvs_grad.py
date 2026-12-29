"""Independent PySCF energy and finite-field controls for CVS gradients.

Generate dense, right-only energy tables with
    python -m benchmarks.cvs_grad --generate DIR --jobs 4
Then check either backend with
    python -m benchmarks.cvs_grad [--gpu] [--archive DIR]
The default archive is benchmarks/data/cvs_grad. See docs/M3_CVS_GRAD.md.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from pyscf import cc, gto, lib, scf
from pyscf.cc import eom_rccsd, eom_uccsd


DATA = Path(__file__).with_name('data') / 'cvs_grad'
AUX = 'cc-pvdz-ri'
WATER = 'O 0 0 0; H .03 .8 .62; H 0 -.82 .59'
AMIDOGEN = 'N 0 0 0; H .03 .8 .62; H 0 -.82 .59'
FORMALDEHYDE = 'C 0 0 0; O .02 0 1.21; H 0 .94 -.59; H .04 -.95 -.58'
FORMYL = 'C 0 0 0; O .02 0 1.18; H .04 .94 -.55'
# HF method, geometry in Angstrom, frozen count, fit the correlation integrals.
CASES = {
    'water': ('RHF', WATER, 0, False),
    'nh2': ('UHF', AMIDOGEN, 0, False),
    'water_df': ('RHF', WATER, 0, True),
    'nh2_df': ('UHF', AMIDOGEN, 0, True),
    'nh2_ro': ('ROHF', AMIDOGEN, 0, True),
    'h2co_df': ('RHF', FORMALDEHYDE, 1, True),
    'hco_ro': ('ROHF', FORMYL, 1, True),
}
SHIFTS = (-2, -1, 1, 2)


def states(name):
    method, _, k, _ = CASES[name]
    cases = [('EE', k, None, 0), ('IP', k, None, 0)]
    if method == 'RHF' and not k:
        cases += [('EE', k, None, 1)]
    if method != 'RHF' and not k:
        cases += [('IP', {s: k}, s, 0) for s in ('alpha', 'beta')]
        cases += [('EE', {'alpha': k}, None, 0)]
    return cases


def _hf(name, axis=-1, delta=0., basis='sto-3g'):
    method, atom, _, _ = CASES[name]
    mol = gto.M(atom=atom, basis=basis, spin=int(method != 'RHF'), verbose=0)
    ndim = 3 * mol.natm
    if 0 <= axis < ndim:
        coords = mol.atom_coords()
        coords.flat[axis] += delta
        mol.set_geom_(coords, unit='Bohr')
    mf = getattr(scf, method)(mol)
    if method == 'ROHF':
        mf = mf.density_fit(auxbasis='cc-pvdz-jkfit')
    dm0 = None
    if axis >= ndim:
        # H(lambda) = H + lambda r, with no nuclear contribution.
        dm0 = _hf(name, basis=basis).make_rdm1()
        h = mf.get_hcore() + delta * mol.intor_symmetric('int1e_r', comp=3)[axis-ndim]
        mf.get_hcore = lambda *args, **kwargs: h
    mf.conv_tol, mf.conv_tol_grad, mf.max_cycle = 1e-13, 1e-9 if dm0 is not None else 1e-10, 180
    mf.kernel(dm0=dm0)
    if not mf.converged:
        opt = mf.newton().run(mf.mo_coeff, mf.mo_occ, conv_tol=1e-13,
                              conv_tol_grad=mf.conv_tol_grad)
        if not opt.converged:
            raise RuntimeError(f'HF failed for {name} {axis} {delta}')
        mf.mo_coeff, mf.mo_occ, mf.mo_energy = opt.mo_coeff, opt.mo_occ, opt.mo_energy
        mf.e_tot, mf.converged = opt.e_tot, True
    return mf


def _semicanonical(mf, nf):
    """Build independent spin blocks of the ROHF reference for CPU energies."""
    fock = mf.get_fock(dm=mf.make_rdm1())
    c = mf.mo_coeff[:, np.argsort(-mf.mo_occ, kind='stable')]
    u = mf.to_uhf()
    u.get_hcore = mf.get_hcore
    for s, (f, n) in enumerate(zip((fock.focka, fock.fockb), mf.mol.nelec)):
        for a, b in ((0, nf), (nf, n), (n, c.shape[1])):
            v = c[:, a:b]
            e, r = np.linalg.eigh(v.T @ f @ v)
            u.mo_coeff[s, :, a:b] = v @ r
            u.mo_energy[s, a:b] = e
        u.mo_occ[s] = np.arange(c.shape[1]) < n
    return u


def reference(name, axis=-1, delta=0., gpu=False, basis='sto-3g'):
    method, _, nf, fit = CASES[name]
    mf = _hf(name, axis, delta, basis)
    if gpu:
        from electrolites.dfccsd import DFCCSD
        from electrolites.dfuccsd import DFUCCSD

        if not fit:
            raise ValueError('use a fitted case for the GPU comparison')
        cls = DFCCSD if method == 'RHF' else DFUCCSD
        mc = cls(mf, frozen=nf, auxbasis=AUX)
    else:
        if method == 'ROHF':
            mf = _semicanonical(mf, nf)
        mc = cc.CCSD(mf, frozen=nf)
        if fit:
            mc = mc.density_fit(auxbasis=AUX)
    mc.max_cycle, mc.conv_tol, mc.conv_tol_normt = 200, 1e-13, 2e-11
    eris = None if gpu else mc.ao2mo()
    mc.kernel(eris=eris)
    if not gpu and not mc.converged:
        # Near-symmetry DIIS may stall at very small field increments.
        mc.diis, mc.max_cycle = False, 400
        mc.kernel(mc.t1, mc.t2, eris=eris)
    if not mc.converged:
        raise RuntimeError(f'CCSD failed for {name} {axis} {delta}')
    return mc, eris


def _indices(obj, sector, core, spin, nf):
    """Project unpacked PySCF amplitudes, independent of the packed CVS masks."""
    a, b = obj.vector_to_amplitudes(np.ones(obj.vector_size()))
    if np.isscalar(obj.nocc):
        holes = np.arange(obj.nocc) + nf == core
        a[~holes] = 0
        b[~(holes[:, None] | holes)] = 0
    else:
        order = ('alpha', 'beta')
        sel = core if isinstance(core, dict) else {s: core for s in order}
        h = [np.arange(n) + nf == sel.get(s, -1) for s, n in zip(order, obj.nocc)]
        for s, x, keep in zip(order, a, h):
            x[~keep] = 0
            if spin and spin != s:
                x[:] = 0
        pairs = ((0, 0), (0, 1), (1, 1)) if sector == 'EE' else ((0, 0), (1, 0), (0, 1), (1, 1))
        for x, (s, t) in zip(b, pairs):
            x[~(h[s][:, None] | h[t])] = 0
            if spin and spin != order[s]:
                x[:] = 0
    return np.flatnonzero(obj.amplitudes_to_vector(a, b))


def _energies(task):
    """Differentiate only total energies and eigenvalues of right actions."""
    name, axis, delta = task
    method, _, nf, _ = CASES[name]
    mc, eris = reference(name, axis, delta)
    result = np.empty((len(states(name)), 2))
    for sector in ('EE', 'IP'):
        if sector == 'EE':
            cls = eom_rccsd.EOMEESinglet if method == 'RHF' else eom_uccsd.EOMEESpinKeep
            obj = cls(mc)
        else:
            obj = mc.EOMIP()
        h = obj.make_imds(eris=eris)
        selects = [(i, _indices(obj, sec, core, spin, nf), k)
                   for i, (sec, core, spin, k) in enumerate(states(name)) if sec == sector]
        columns = np.unique(np.concatenate([ix for _, ix, _ in selects]))
        full = np.zeros(obj.vector_size())
        mat = np.empty((len(columns), len(columns)))
        for j, col in enumerate(columns):
            full[col] = 1.
            mat[:, j] = obj.matvec(full, imds=h)[columns]
            full[col] = 0.
        for i, ix, k in selects:
            p = np.searchsorted(columns, ix)
            vals = np.linalg.eigvals(mat[np.ix_(p, p)])
            w = vals[np.argsort(vals.real)[k]]
            if abs(w.imag) > 1e-10 or np.count_nonzero(abs(vals - w) < 1e-5) != 1:
                raise ValueError(f'complex or non-isolated reference {task} {i}')
            result[i] = (mc.e_tot + w.real, w.real)
    return result


def _run(task):
    try:
        return _energies(task)
    except Exception as exc:
        raise RuntimeError(f'failed energy point {task}') from exc


def generate(folder, names, jobs):
    folder.mkdir(exist_ok=True, parents=True)
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        for name in names:
            ndim = 3 * len(CASES[name][1].split(';'))
            steps = np.array([.001] * ndim + [.0002] * 3)
            tasks = [(name, -1, 0.)] + [(name, i, h*k) for i, h in enumerate(steps)
                                          for k in SHIFTS]
            values = list(pool.map(_run, tasks))
            points = np.asarray(values[1:]).reshape(len(steps), 4, len(states(name)), 2)
            np.savez_compressed(folder / f'{name}.npz', center=values[0], steps=steps,
                                points=points)
            print(name, 'independent energy calculations', len(tasks), flush=True)


def _field(mc, dm):
    c = mc.mo_coeff
    d = sum(x @ a @ x.T for x, a in zip(c, dm)) if isinstance(dm, tuple) else c @ dm @ c.T
    return np.einsum('xij,ji->x', mc.mol.intor_symmetric('int1e_r', comp=3), d)


def _extended_point(task):
    """Larger EE spaces, independent one-sided Davidson on unpacked masks."""
    name, shift = task
    mc, eris = reference(name, 4, shift * .001, basis='cc-pvdz')
    u = not np.isscalar(mc.nocc)
    obj = eom_uccsd.EOMEESpinKeep(mc) if u else eom_rccsd.EOMEESinglet(mc)
    h = obj.make_imds(eris=eris)
    k = _indices(obj, 'EE', 0, None, 0)
    d = (eom_uccsd if u else eom_rccsd).eeccsd_diag(obj, h)[0][k]

    def apply(v):
        full = np.zeros(obj.vector_size())
        full[k] = v
        return obj.matvec(full, imds=h)[k]

    x = np.zeros((8, len(k)))
    x[np.arange(8), np.argsort(d)[:8]] = 1.
    conv, w, v = lib.davidson_nosym1(
        lambda rows: [apply(a) for a in rows], list(x), d, nroots=1, tol=1e-12,
        tol_residual=1e-10, max_cycle=180, max_space=48, lindep=1e-26,
    )
    if not all(conv) or np.linalg.norm(apply(v[0])-w[0]*v[0]) > 1e-9:
        raise RuntimeError(f'cc-pVDZ EE reference failed at {task}')
    return [mc.e_tot + w[0], w[0]]


def extended(folder, jobs, gpu, prepare):
    from electrolites import cvs_grad

    path = folder / 'ee_ccpvdz.npz'
    if prepare:
        folder.mkdir(exist_ok=True, parents=True)
        rows = {}
        with ProcessPoolExecutor(max_workers=jobs) as pool:
            for name in ('water', 'nh2', 'water_df', 'nh2_df'):
                tasks = [(name, k) for k in (0, *SHIFTS)]
                rows[name] = np.asarray(list(pool.map(_extended_point, tasks)))
                print(name, rows[name][0], flush=True)
        np.savez_compressed(path, **rows)
        return
    with np.load(path) as data:
        for name in data.files:
            if gpu != CASES[name][-1]:
                continue
            mc, _ = reference(name, gpu=gpu, basis='cc-pvdz')
            r = cvs_grad.kernel(mc, 0, 'EE', z_tol=1e-10)
            rows = data[name]
            g = np.array([r.gradient[1, 1], r.relative_gradient[1, 1]])
            coarse, fine = (rows[4]-rows[1])/.004, (rows[3]-rows[2])/.002
            limit = (4*fine-coarse)/3
            print(name, 'cc-pVDZ EE total/relative gradient errors',
                  coarse-g, fine-g, limit-g, flush=True)
            np.testing.assert_allclose([r.energy, r.omega], rows[0], atol=5e-8, rtol=0)
            np.testing.assert_allclose(g, limit, atol=5e-7, rtol=0)


def check(name, folder=DATA, gpu=False):
    from electrolites import cvs_grad

    mc, _ = reference(name, gpu=gpu)
    with np.load(folder / f'{name}.npz') as data:
        center = data['center']
        pts, h = data['points'], data['steps'][:, None, None]
    coarse = (pts[:, 3] - pts[:, 0]) / (4*h)
    fine = (pts[:, 2] - pts[:, 1]) / (2*h)
    limit = (4*fine - coarse) / 3
    assert len(center) == len(states(name))
    for i, (sector, core, spin, k) in enumerate(states(name)):
        if gpu:
            fn = mc.eomee_grad if sector == 'EE' else mc.ipccsd_grad
            r = fn(index=k, core=core, spin=spin, z_tol=1e-10)
        else:
            r = cvs_grad.kernel(mc, core, sector, index=k, spin=spin, z_tol=1e-10)
        calc = np.column_stack((np.r_[r.gradient.ravel(), _field(mc, r.dm1)],
                                np.r_[r.relative_gradient.ravel(), _field(mc, r.difference_dm1)]))
        errors = [abs(calc - x[:, i]).max(axis=1) for x in (coarse, fine, limit)]
        dw = abs(np.array([r.energy, r.omega]) - center[i]).max()
        print(name, sector, core, spin, k, 'energy', dw,
              'nuclear (2h, h, extrapolated)', *(d[:-3].max() for d in errors),
              'field', errors[-1][-3:].max(), 'density', r.density_error, 'residuals',
              r.right_residual, r.left_residual, 'outside', r.outside_norm, flush=True)
        assert dw < 5e-8 and abs(r.density_error) < 2e-8
        assert max(r.right_residual, r.left_residual) < 2e-8
        assert errors[-1][:-3].max() < 5e-7
        assert errors[-1][-3:].max() < 2e-6
        np.testing.assert_allclose(r.gradient.sum(0), 0., atol=1e-8)
        np.testing.assert_allclose(np.cross(mc.mol.atom_coords(), r.gradient).sum(0), 0., atol=1e-8)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--generate', type=Path)
    p.add_argument('--jobs', type=int, default=1)
    p.add_argument('--archive', type=Path, default=DATA)
    p.add_argument('--gpu', action='store_true')
    p.add_argument('--extended', action='store_true', help='cc-pVDZ EE displacement controls')
    p.add_argument('names', nargs='*')
    args = p.parse_args()
    if args.extended:
        extended(args.generate or args.archive, args.jobs, args.gpu, bool(args.generate))
    elif args.generate:
        generate(args.generate, args.names or list(CASES), args.jobs)
    else:
        for label in args.names or list(CASES):
            method, _, _, fit = CASES[label]
            if (args.gpu and fit) or (not args.gpu and method != 'ROHF'):
                check(label, args.archive, args.gpu)
