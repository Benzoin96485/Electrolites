"""Skala dipole slopes from the reciprocal response to three electric fields.

Run --device cpu first.  The scratch NPZ file transfers a common reference
density and response directions to CUDA, without modifying either SCF.
"""
import argparse
from importlib.metadata import version
import json
from pathlib import Path

import numpy as np
from pyscf import gto

from benchmarks.skala_check import MOLECULES
from electrolites import skala
from electrolites._nuclear_response import _nuclear, _origin
from electrolites._polar_response import _orbitals, static_response
from electrolites._skala_moving_grid import explicit_xc
from electrolites.skala_hessian import _core_j, _fixed_dipole


def _xc(mf, dm):
    grad, _, mixed = explicit_xc(mf, dm)
    return grad, mixed[:, :, None] if dm.ndim == 2 else mixed


def _electric(mf, tol):
    """Differentiate the variational gradient with respect to an electric field."""
    mol = mf.mol
    dm = mf.make_rdm1()
    r = mol.intor_symmetric('int1e_r', comp=3)
    field = static_response(mf, r, np, tol, 80)
    dp = np.stack(field['dms'])
    energy, occ = np.atleast_2d(mf.mo_energy), np.atleast_2d(mf.mo_occ)
    w = np.zeros_like(dp[0])
    for e, n, o, v, u, v1 in zip(energy, occ, field['co'], field['cv'], field['us'], field['v1']):
        dc = v @ u
        e1 = o.T @ (r+v1) @ o
        dcw = (dc*e[n > 0]) @ o.T
        w += (dcw+dcw.swapaxes(-1, -2)+o @ e1 @ o.T)*field['occ_fac']

    xc_grad, mixed = _xc(mf, dm)
    apt = _fixed_dipole(mol, dm)
    apt -= np.einsum('axsij,syij->axy', _core_j(mf, dm)[:, :, None]+mixed, dp)
    ds = -mol.intor('int1e_ipovlp', comp=3)
    for i, (p, q) in enumerate(mol.aoslice_by_atom()[:, 2:]):
        apt[i] += 2*np.einsum('xij,yij->xy', ds[:, p:q], w[:, p:q])
    result = dict(energy=float(mf.e_tot), residual=field['residual'], apt=apt.tolist(),
                  charge_error=float(abs(apt.sum(0)).max()))
    return result, dict(dm=dm, dp=dp, mixed=mixed, xc_grad=xc_grad,
                        vxc=np.stack(field['v1'])-mf.get_j(mol, dp.sum(axis=0)))


def _density_slopes(mf, current):
    """AO density derivatives for the first-order sensitivity contractions."""
    orbitals = _orbitals(mf, np)
    co, _, _, restricted, occupation = orbitals
    coeff = np.asarray(mf.mo_coeff)
    energy, occ = np.atleast_2d(mf.mo_energy), np.atleast_2d(mf.mo_occ)
    if restricted:
        coeff = coeff[None]
    eps = [e[n > 0] for e, n in zip(energy, occ)]
    first = np.moveaxis(current['mixed'], 2, 0) + _core_j(mf, current['dm'])
    ds = -mf.mol.intor('int1e_ipovlp', comp=3)
    dc, _, residual = _nuclear(mf, orbitals, coeff, occ, eps, ds, first, np, 1.e-7, 80)
    one_sided = occupation*np.stack([d @ o.T for d, o in zip(dc, co)])
    return one_sided+one_sided.swapaxes(-1, -2), residual


def _difference(mf, current, cpu):
    """Separate common-density changes from moving the density expansion point."""
    grad, mixed = _xc(mf, cpu['dm'])
    p, dp = cpu['dm'], cpu['dp']
    dr, residual = _density_slopes(mf, current)

    def sensitivity(base, explicit):
        induced = (mf.xc_response(base, dp[0])[None] if p.ndim == 2 else mf.xc_response(base, dp))
        delta = induced-cpu['vxc']
        # First-order variation from the mixed and orbital Hessian blocks
        # at fixed orbitals.  This is a diagnostic, not an energy correction.
        direct = -np.einsum('axsij,syij->axy', explicit-cpu['mixed'], dp)
        kernel = -np.einsum('saxij,syij->axy', dr, delta)
        return dict(mixed_max=float(abs(explicit-cpu['mixed']).max()),
                    induced_max=float(abs(delta).max()),
                    direct_apt=direct.tolist(), kernel_apt=kernel.tolist())

    return dict(dm_max=float(abs(current['dm']-p).max()),
                xc_gradient_max=float(abs(grad-cpu['xc_grad']).max()),
                nuclear_residual=residual, common=sensitivity(p, mixed),
                separate=sensitivity(current['dm'], current['mixed']))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', choices=('cpu', 'cuda'), required=True)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--cache', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    opts = parser.parse_args()
    packages = ('torch', 'pyscf')
    data = dict(versions={p: version(p) for p in packages}, device=opts.device, basis='def2-svp',
                level=1, tol=1.e-8, cases={})
    opts.cache.mkdir(parents=True, exist_ok=True)
    for name, atom, spin in MOLECULES:
        mol = gto.M(atom=atom, spin=spin, basis=data['basis'], verbose=0)
        mf = skala.ks(mol, opts.checkpoint, device=opts.device, level=data['level'])
        mf.conv_tol_grad = 1.e-7
        mf.kernel()
        if not mf.converged:
            raise RuntimeError(f'Skala SCF failed for {name}')
        with _origin(mol):
            row, controls = _electric(mf, data['tol'])
            cache = opts.cache/f'{name}.npz'
            if opts.device == 'cpu':
                np.savez(cache, **controls)
            else:
                with np.load(cache, allow_pickle=False) as cpu:
                    row['sensitivity'] = _difference(mf, controls, cpu)
        print(name, row, flush=True)
        data['cases'][name] = row
        opts.out.write_text(json.dumps(data, indent=2, allow_nan=False)+'\n')


if __name__ == '__main__':
    main()
