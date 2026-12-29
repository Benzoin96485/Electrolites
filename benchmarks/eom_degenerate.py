"""Independent right-only EOM controls for isolated degenerate subspaces.

Generate symmetric and distorted energies on the CPU with --generate DIR.
Use --gpu to check the A100 implementation against the same fitted Hamiltonian.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from pyscf import cc, gto, lib, scf
from pyscf.cc import eom_rccsd, eom_uccsd

from benchmarks.cvs_grad import AUX, SHIFTS, _indices, _semicanonical


DATA = Path(__file__).with_name('data') / 'eom_degenerate'
STEP = .001
# (sector, first root, multiplicity, net spin, CVS hole)
NH3 = [('IP', 1, 2, None, None), ('EA', 1, 2, None, None), ('EE', 1, 2, None, None),
       ('IP', 2, 2, None, 0), ('EE', 1, 2, None, 0)]
CH4 = [('IP', 0, 3, None, None), ('EA', 0, 3, None, None)]
CH3 = [('IP', 0, 2, 'beta', None), ('EA', 1, 2, 'alpha', None), ('EE', 0, 2, None, None)]
CASES = dict(nh3=NH3, nh3_df=NH3, ch4=CH4, ch4_df=CH4, ch3=CH3, ch3_df=CH3,
             ch3_ro=CH3, nh3_dz=NH3[:2], nh3_dz_df=NH3[:2])


def geometry(name):
    if name.startswith('ch4'):
        h = np.array([[1., 1., 1.], [1., -1., -1.], [-1., 1., -1.], [-1., -1., 1.]])
        h *= 1.09 / np.sqrt(3)
    else:
        phi = np.arange(3) * 2 * np.pi/3
        r, z = (.94, -.38) if name.startswith('nh3') else (1.08, 0.)
        h = np.array([r*np.cos(phi), r*np.sin(phi), np.full(3, z)]).T
    atoms = [(name[0].upper(), (0, 0, 0))] + [('H', x) for x in h]
    basis = 'cc-pvdz' if '_dz' in name else 'sto-3g'
    return gto.M(atom=atoms, basis=basis, spin=int(name.startswith('ch3')), verbose=0)


def directions(name):
    d = np.zeros((2, geometry(name).natm, 3))
    d[0, 1, 0] = 1.
    d[1, 1] = (.3, -.6, .2)
    d[1, 2] = (.4, .1, -.3)
    d[1, 3] = (.1, .4, .2)
    d[1] /= np.linalg.norm(d[1])
    return d


def reference(name, step=None, *, gpu=False, field=None):
    mol = geometry(name)
    if step is not None:
        mol.set_geom_(mol.atom_coords() + step, unit='Bohr')
    rohf = name.endswith('_ro')
    fit = rohf or name.endswith('_df')
    frozen = int('_dz' in name)
    if rohf:
        mf = scf.ROHF(mol).density_fit(auxbasis='cc-pvdz-jkfit')
    else:
        mf = (scf.UHF if mol.spin else scf.RHF)(mol)
    if field is not None:
        h = mf.get_hcore() + np.einsum('x,xij->ij', field, mol.intor_symmetric('int1e_r', comp=3))
        mf.get_hcore = lambda *args, **kwargs: h
    mf.run(conv_tol=1e-13, conv_tol_grad=1e-10, max_cycle=180)
    if not mf.converged:
        raise RuntimeError('HF failed in ' + name)
    if gpu:
        from electrolites.dfccsd import DFCCSD
        from electrolites.dfuccsd import DFUCCSD

        if not fit:
            raise ValueError('use a fitted case for the device calculation')
        mc = (DFUCCSD if mol.spin else DFCCSD)(mf, auxbasis=AUX, frozen=frozen)
    else:
        mc = cc.CCSD(_semicanonical(mf, frozen) if rohf else mf, frozen=frozen)
        if fit:
            mc = mc.density_fit(auxbasis=AUX)
    mc.conv_tol, mc.conv_tol_normt, mc.max_cycle = 1e-13, 2e-11, 200
    mc.kernel()
    if not mc.converged:
        raise RuntimeError('CCSD failed in ' + name)
    return mc


def action(mc, sector, spin, core):
    """Use independent PySCF right actions with masks on unpacked tensors."""
    u = not np.isscalar(mc.nocc)
    if sector == 'EE':
        obj = eom_uccsd.EOMEESpinKeep(mc) if u else eom_rccsd.EOMEESinglet(mc)
    else:
        obj = mc.EOMIP() if sector == 'IP' else mc.EOMEA()
    imds = obj.make_imds()
    n = obj.vector_size()
    if core is not None:
        k = _indices(obj, sector, core, spin, 0)
    elif spin:
        a, b = obj.vector_to_amplitudes(np.ones(n))
        drop = int(spin == 'alpha')
        a[drop][:] = 0
        for x in b[drop::2]:
            x[:] = 0
        k = np.flatnonzero(obj.amplitudes_to_vector(a, b))
    else:
        k = np.arange(n)
    return obj, k, lambda x: obj.matvec(x, imds=imds)


def energies(mc, state):
    sector, first, count, spin, core = state
    obj, k, apply = action(mc, sector, spin, core)
    if mc.frozen:
        # cc-pVDZ controls are independent one-sided Davidson calculations.
        assert spin is None and core is None
        d = obj.get_diag()
        x = np.zeros((10, len(d)))
        x[np.arange(10), np.argsort(d)[:10]] = 1.
        conv, w, vectors = lib.davidson_nosym1(
            lambda rows: [apply(v) for v in rows], list(x), d, nroots=4,
            tol=1e-13, tol_residual=1e-11, max_cycle=180, max_space=60, lindep=1e-26,
        )
        if not all(conv) or max(np.linalg.norm(apply(v)-e*v)
                                for v, e in zip(vectors, w)) > 1e-10:
            raise RuntimeError(f'Davidson control failed for {state}')
    else:
        a = np.empty((len(k), len(k)))
        v = np.zeros(obj.vector_size())
        for col, i in enumerate(k):
            v[i] = 1.
            a[:, col] = apply(v)[k]
            v[i] = 0.
        w = np.linalg.eigvals(a)
    order = np.argsort(w.real)
    selected = w[order[first:first+count]]
    other = np.delete(w, order[first:first+count])
    if max(abs(selected.imag)) > 1e-10 or min(abs(other - selected.mean())) < 1e-4:
        raise RuntimeError(f'nonreal or unresolved EOM control {state}')
    return np.r_[mc.e_tot, selected.real]


def _points(task):
    name, shift = task
    mc = reference(name, shift)
    return [energies(mc, s) for s in CASES[name]]


def generate(folder, names, jobs):
    folder.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        for name in names:
            d = directions(name)
            tasks = [(name, None)] + [(name, STEP*m*x) for x in d for m in SHIFTS]
            rows = np.asarray(list(pool.map(_points, tasks)))
            print(name, rows[0], flush=True)
            if np.ptp(rows[0, :, 1:], axis=1).max() > 1e-9:
                raise RuntimeError(f'nondegenerate control in {name}')
            pts = rows[1:].reshape(len(d), 4, *rows.shape[1:])
            np.savez_compressed(folder / f'{name}.npz', center=rows[0], points=pts,
                                directions=d, step=STEP)


def calculate(mc, state, *, basis=None):
    from electrolites import eom_degenerate

    sector, first, count, spin, core = state
    return eom_degenerate.kernel(mc, range(first, first+count), sector, spin=spin, core=core,
                                 basis=basis)


def limits(pts, step):
    """Opposite sides have opposite energy order at a linear splitting."""
    w = pts[..., 1:]
    total = w + pts[..., :1]
    vals = np.stack((total, w))
    coarse = (vals[:, :, 3] - vals[:, :, 0, ::-1])/(4*step)
    fine = (vals[:, :, 2] - vals[:, :, 1, ::-1])/(2*step)
    return coarse, fine, (4*fine - coarse)/3


def check(name, folder=DATA, *, gpu=False):
    mc = reference(name, gpu=gpu)
    with np.load(folder / f'{name}.npz') as data:
        center, pts = data['center'], data['points']
        directions, step = data['directions'], data['step']
    for k, state in enumerate(CASES[name]):
        r = calculate(mc, state)
        exact = limits(pts[:, :, k], step)
        calc = np.array([[r.slopes(v, relative=b) for v in directions] for b in (False, True)])
        errs = [abs(calc - a).max() for a in exact]
        m = state[2]
        print(name, state, 'omega', r.omega, 'gap', r.gap, 'spread', r.spread,
              'condition', r.condition, 'errors 2h h extrapolated', *errs, 'density',
              abs(r.density_error).max(), 'residual', max(*r.right_residual, *r.left_residual),
              'splitting', np.ptp(calc[0], axis=1), flush=True)
        np.testing.assert_allclose(r.omega, center[k, 1:], atol=1e-8, rtol=0)
        np.testing.assert_allclose(r.reference_energy, center[k, 0], atol=1e-8, rtol=0)
        np.testing.assert_allclose(r.left @ r.right.T, np.eye(m), atol=1e-10, rtol=0)
        np.testing.assert_allclose(r.gradient_matrix.sum(axis=2), 0., atol=1e-8)
        torque = np.cross(mc.mol.atom_coords(), r.gradient_matrix).sum(axis=2)
        np.testing.assert_allclose(torque, 0., atol=1e-8)
        mean = np.einsum('kax,ax->k', directions, r.mean_gradient)
        np.testing.assert_allclose(mean, calc[0].mean(axis=-1), atol=1e-10, rtol=0)
        assert errs[2] < 5e-8 and np.max(abs(r.density_error)) < 2e-8


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--generate', type=Path)
    p.add_argument('--jobs', type=int, default=1)
    p.add_argument('--archive', type=Path, default=DATA)
    p.add_argument('--gpu', action='store_true')
    p.add_argument('names', nargs='*')
    args = p.parse_args()
    if args.generate:
        generate(args.generate, args.names or list(CASES), args.jobs)
    else:
        for label in args.names or list(CASES):
            if args.names or args.gpu == label.endswith(('_df', '_ro')):
                check(label, args.archive, gpu=args.gpu)
