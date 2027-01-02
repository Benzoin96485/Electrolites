"""HF-3c force constants against native gradients and independent SCFs."""
import argparse
import json

import numpy as np

from electrolites._population import host

from .minix_ecp import solve
from .minix_ecp_fd import PROBES
from .minix_ecp_hessian_orca import DATA
from .spinor_hessian import _diff
from .spinor_raman import maximum


def native(key, atom, step=.004):
    """Whole Cartesian Hessian row from four displaced EnGrad calculations."""
    table = json.loads(DATA.read_text())['rows'][key]
    return _diff(lambda t: (np.array(table[f'z{atom}_{t:.3f}']['gradient']),), step)[0]


def reference(key, gpu=False):
    mode, name = key.split('_')
    mf = solve(name, mode, gpu)
    mf.conv_tol_cpscf = 1.e-11
    return mf


def invariance(mf, h):
    """An infinitesimal rotation rotates the force, even off equilibrium."""
    xyz = mf.mol.atom_coords()
    g = host(mf.nuc_grad_method().kernel())
    rotations = []
    for w in np.eye(3):
        hx = np.einsum('ijab,jb->ia', h, np.cross(w, xyz))
        rotations.append(maximum(hx-np.cross(w, g)))
    return dict(exchange=maximum(h-h.transpose(1, 0, 3, 2)),
                translation=maximum(h.sum(axis=0)), rotation=max(rotations))


def displaced(key, h, step=.0015):
    """Calculate a mixed, off-axis product using four fresh CPU SCFs."""
    mf = reference(key)
    xyz = mf.mol.atom_coords()
    v = np.random.default_rng(5924).normal(size=xyz.shape)
    v /= np.linalg.norm(v)

    def sample(t):
        mol = mf.mol.set_geom_(xyz+t*v, unit='Bohr', inplace=False)
        work = mf.copy().reset(mol)
        work.chkfile = None
        work.conv_tol = 1.e-11
        work.conv_tol_grad = 1.e-10
        work.max_cycle = 150
        work.kernel(dm0=mf.make_rdm1())
        if not work.converged:
            raise RuntimeError(f'unconverged displaced {key} at {t}')
        return (work.nuc_grad_method().kernel(),)

    return maximum(np.einsum('ijab,jb->ia', h, v)-_diff(sample, step)[0])


def gcp_rows(mol, atom, step=.002):
    """Isolate the two gCP rows of a Rn–He Hessian at one displacement."""
    from electrolites.composite_3c import corrections

    v = np.zeros_like(mol.atom_coords())
    v[atom, 2] = 1.

    def sample(t):
        m = mol.set_geom_(mol.atom_coords()+t*v, unit='Bohr', inplace=False)
        return (corrections(m, 'HF-3c', grad=True)['gcp'][1],)

    return _diff(sample, step)[0]


def original_core(mf):
    """Keep first derivatives, CPHF and 3c terms fixed. Restore only Hcore''."""
    driver = mf.Hessian()
    driver.hcore_generator = mf.undo_3c().Hessian().hcore_generator
    return driver.kernel()


def device_diagnostic(key):
    """Compare unmodified GPU4PySCF derivatives on the same CPU density."""
    from copy import copy
    import cupy as cp
    from gpu4pyscf.grad.rhf import get_grad_hcore
    from gpu4pyscf.hessian.rhf import _hcore_energy
    from electrolites._scalar_ecp import _contract_second, _without_ecp

    mf = reference(key)
    m, dm = mf.mol, mf.make_rdm1()
    if dm.ndim == 3:
        dm = dm.sum(axis=0)
    gradient = mf.nuc_grad_method().hcore_generator()
    hessian = mf.Hessian().hcore_generator()
    exact = np.array([[np.einsum('xyij,ji->xy', hessian(i, j), dm)
                       for j in range(m.natm)] for i in range(m.natm)])
    device = mf.undo_3c().to_gpu()
    grad = device.nuc_grad_method()
    error = 0.
    c, w = device.mo_coeff, device.mo_occ
    for co, occ in ([(c, w)] if w.ndim == 1 else zip(c, w)):
        a = host(co)
        o = a[:, host(occ) > 0]
        projected = np.array([a.T @ gradient(k) @ o for k in range(m.natm)])
        error = max(error, maximum(host(get_grad_hcore(grad, co, occ))-projected))
    driver = device.Hessian()
    plain = copy(driver)
    plain.mol = _without_ecp(m)
    density = cp.asarray(dm)
    # Zero the energy-weighted density in both calls to remove overlap terms.
    full, bare = [host(_hcore_energy(h, density, cp.zeros_like(density)))
                  for h in (driver, plain)]
    delta = full-bare-_contract_second(m, dm)
    return dict(first_mo=error, full=maximum(full-exact), ecp=maximum(delta),
                full_zz=float((full-exact)[1, 1, 2, 2]),
                ecp_zz=float(delta[1, 1, 2, 2]), remainder=maximum(full-exact-delta))


def compare(key, *, gpu=False, check=False):
    mf = reference(key, gpu)
    h = host(mf.Hessian().kernel())
    errors = invariance(mf, h)
    if check:
        errors['gradient_fd'] = displaced(key, h)
    if check and not gpu and key == 'orca7_xef2':
        before = original_core(mf)
        print('XeF2 change from original second derivative', maximum(before-h),
              'original translation error', maximum(before.sum(axis=0)), flush=True)
    print(key, errors, flush=True)
    for atom in PROBES[key]:
        row = h[atom, :, 2]
        a, b = native(key, atom), native(key, atom, .002)
        if key == 'orca7_rnhe':
            gcp = gcp_rows(mf.mol, atom)
            print('Rn gCP contribution', gcp[0], 'change after restoring it',
                  maximum(row[0]-a[0]-gcp[0]), flush=True)
        print('atom', atom, 'Hzz', row[atom, 2], 'vs .004', maximum(row-a),
              'vs .002', maximum(row-b), 'step change', maximum(a-b),
              'native sum', a.sum(axis=0), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--gpu', action='store_true')
    p.add_argument('--check', action='store_true')
    p.add_argument('--isolate-device', action='store_true')
    p.add_argument('keys', nargs='*')
    args = p.parse_args()
    for key in args.keys or PROBES:
        if args.isolate_device:
            print(key, device_diagnostic(key), flush=True)
        else:
            compare(key, gpu=args.gpu, check=args.check)
