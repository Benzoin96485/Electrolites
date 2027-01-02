"""Moving PCM VCD controls from displaced SCF, fields and determinant overlaps."""
import argparse
import json

import numpy as np
from pyscf import dft, scf

from electrolites import _vcd
from .efg_hfc_grad import TightDIIS
from .magnetic_pcm import FIT, METHODS
from .nmr_ri import _density, _reaction
from .vcd_ri_scf import (DIRECTION, FIELD, _basis, _coeff, _det, _molecule,
                         _occupied, london)


CASES = {f'{model}-{fit}': dict(model=model, fit=fit, label='water' if i == j else 'nh2')
         for i, model in enumerate(METHODS) for j, fit in enumerate(FIT)}
CASES.update({
    'pbe': dict(model='COSMO', label='nh2', fit='ri-j', xc='pbe', moving=True),
    'tpssh': dict(model='SS(V)PE', label='water', fit='ri-jk', xc='tpssh', moving=True),
    'cam': dict(model='IEF-PCM', label='nh2', fit='direct', xc='camb3lyp', surface='SWIG'),
})


def solve(m, model, fit, *, xc=None, surface='ISWIG', grid=None, seed=None, gpu=False):
    if xc:
        base = (dft.UKS if m.spin else dft.RKS)(m, xc=xc)
        base.grids.atom_grid, base.grids.prune = (25, 74), None
        base.small_rho_cutoff = 0.
    else:
        base = (scf.UHF if m.spin else scf.RHF)(m)
    if gpu:
        from electrolites import fastdfj  # noqa: F401
        base = base.to_gpu()
    if fit != 'direct':
        base = base.density_fit(auxbasis='weigend', only_dfj=FIT[fit])
    mf = base.PCM()
    mf.with_solvent.set(method=model, eps=5., lebedev_order=11,
                        surface_discretization_method=surface)
    if grid is not None:
        mf.grids.coords, mf.grids.weights = grid
    if not gpu:
        mf.DIIS = TightDIIS
    mf.chkfile = None
    mf.run(dm0=seed, conv_tol=1.e-12, conv_tol_grad=1.e-8 if gpu else 1.e-12,
           conv_check=gpu, max_cycle=120)
    if not mf.converged:
        raise RuntimeError('unconverged SCF')
    return mf


def _field(mf, field):
    """Use ordinary Cartesian orbitals and reoptimize the surface charges."""
    m = mf.mol
    aug = _basis(m)
    coeff = np.vstack(_coeff(m, aug, field))
    reaction = _reaction(mf, aug, 'gaussian')(coeff)
    dm = mf.make_rdm1()
    if dm.ndim == 2:
        dm = np.stack([.5*dm]*2)

    def optimize(mf, h, overlap, j, k, g, frozen):
        relaxed = _density(m, dm.astype(complex), h, overlap, j, k, reaction, tol=5.e-14)
        return [coeff @ np.linalg.eigh(d)[1][:, -n:] for d, n in zip(relaxed, m.nelec)]

    fit = getattr(mf, 'with_df', None)
    return aug, london(mf, fit.auxbasis if fit else None, 0, evaluate=optimize)(field)


def check(model, fit, label, *, xc=None, moving=False, surface='ISWIG', step=.0004):
    m = _molecule(label)
    options = dict(model=model, fit=fit, xc=xc, surface=surface)
    mf = solve(m, **options)
    grid = None if moving or not xc else (mf.grids.coords, mf.grids.weights)
    direct, h = _vcd.response(mf, True, 1.e-11, 100, grid_response=moving)
    adjoint, _ = _vcd.response(mf, False, 1.e-11, 100, grid_response=moving)
    row = dict(label=label, moving=moving, step=step, **options)
    row['adjoint'] = float(max(abs(direct[k]-adjoint[k]).max() for k in ('apt', 'aat')))
    row['symmetry'] = float(abs(h-h.transpose(1, 0, 3, 2)).max())
    if not xc:
        mag = _field(mf, step*FIELD)
        ref = _det(mf, *mag)
    mu, grad, s, energies = [], [], [], []
    for sign in (1., -1.):
        moved = m.set_geom_(m.atom_coords()+sign*step*DIRECTION, unit='bohr', inplace=False)
        left = solve(moved, **options, grid=grid, seed=mf.make_rdm1())
        mu.append(scf.hf.dip_moment(moved, left.make_rdm1(), unit='AU', verbose=0))
        method = left.nuc_grad_method()
        if xc:
            method.grid_response = moving
        grad.append(method.kernel())
        energies.append(left.e_tot)
        if not xc:
            s.append(_det(left, *mag)/ref/_det(left, m, _occupied(mf)))
    if not xc:
        el = np.imag(s[0]-s[1])/(2*step**2)
        nuc = .25*m.atom_charges() @ np.cross(m.atom_coords(), DIRECTION) @ FIELD
        row['aat'] = float(abs(np.einsum('axy,ax,y', direct['aat'], DIRECTION, FIELD)-el-nuc))
    row['apt'] = float(abs(np.einsum('axy,ax->y', direct['apt'], DIRECTION)
                           -(mu[0]-mu[1])/(2*step)).max())
    dh = np.einsum('abxy,by->ax', h, DIRECTION)
    row['hessian'] = float(abs(dh-(grad[0]-grad[1])/(2*step)).max())
    row['energy'] = float(abs(np.vdot(dh, DIRECTION)-(sum(energies)-2*mf.e_tot)/step**2))
    return row


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--case', choices=CASES)
    cli.add_argument('--step', type=float, default=.0004)
    args = cli.parse_args()
    for name in ([args.case] if args.case else CASES):
        print(json.dumps(check(step=args.step, **CASES[name]), allow_nan=False), flush=True)
