"""Fitted VCD versus displaced determinants, dipoles and energy gradients."""
import argparse
import json

import numpy as np
from pyscf import dft, gto, scf
from scipy.linalg import eigh

from electrolites import _vcd
from .magnetizability_ri import NH2, TRIANGLE, WATER
from .mp2_london_magnetizability import _basis, _coeff, london
from .ump2_ri_shielding import orbitals

DIRECTION = np.array([[.14, -.71, .33], [.43, -.18, -.56], [-.47, -.26, .21]])
FIELD = np.array([.79, -.57, -.24])


def solve(m, only, xc=None, *, grid=None, seed=None):
    if xc:
        mf = (dft.UKS if m.spin else dft.RKS)(m, xc=xc)
        mf.grids.atom_grid, mf.grids.prune = (35, 86), None
        mf.small_rho_cutoff = 0.
        if grid is not None:
            mf.grids.coords, mf.grids.weights = grid
    else:
        mf = (scf.UHF if m.spin else scf.RHF)(m)
    mf = mf.density_fit(auxbasis='weigend', only_dfj=only)
    mf.chkfile = None
    mf.run(dm0=seed, conv_tol=1.e-13, conv_tol_grad=1.e-10, max_cycle=150)
    if not mf.converged:
        raise RuntimeError('SCF failed to converge')
    return mf


def _occupied(mf):
    if mf.mo_occ.ndim == 1:
        return [mf.mo_coeff[:, mf.mo_occ > 0]]*2
    return [c[:, w > 0] for c, w in zip(mf.mo_coeff, mf.mo_occ)]


def _field(mf, field):
    """Optimize the determinant in a Cartesian expansion of the London AOs."""
    m = mf.mol
    uhf = mf.to_uhf() if not m.spin else mf

    def optimize(mf, h, overlap, j, k, g, frozen):
        if m.nelectron == 1:
            c = eigh(h, overlap)[1]
            return [c[:, :1], c[:, :0]]
        return [c[:, :n] for (_, c), n in zip(orbitals(uhf, h, overlap, j, k)[1], m.nelec)]

    c = london(mf, mf.with_df.auxbasis, 0, evaluate=optimize)(field)
    aug = _basis(m)
    coeff = np.vstack(_coeff(m, aug, field))
    return aug, [coeff @ o for o in c]


def _det(mf, basis, ket):
    overlap = gto.intor_cross('int1e_ovlp', mf.mol, basis)
    return np.prod([np.linalg.det(a.T @ overlap @ b) for a, b in zip(_occupied(mf), ket)])


def _molecule(label):
    if label == 'h3':
        return gto.M(atom=TRIANGLE, basis='6-31g*', spin=1, charge=2, verbose=0)
    return gto.M(atom=NH2 if label == 'nh2' else WATER, basis='sto-3g', unit='bohr',
                 spin=int(label == 'nh2'), verbose=0)


def check(only=False, label='water', *, xc=None, moving=False, step=.0002, gpu=False,
          diagnostic=False):
    """Errors of directional projections. Complex determinant check is HF only."""
    m = _molecule(label)
    cpu = solve(m, only, xc)
    grid = None if not xc or moving else (cpu.grids.coords, cpu.grids.weights)
    if gpu:
        from electrolites import fastdfj, xc_omega  # noqa: F401
        xc_omega.apply()
        mf = cpu.to_gpu()
    else:
        mf = cpu
    direct, h = _vcd.response(mf, True, 1.e-11, 80, grid_response=moving)
    adjoint, _ = _vcd.response(mf, False, 1.e-11, 80, grid_response=moving)
    row = dict(only_dfj=only, label=label, xc=xc, moving=moving, step=step, gpu=gpu)
    row['adjoint'] = float(max(abs(direct[k]-adjoint[k]).max() for k in ('apt', 'aat')))
    if not xc:
        mag = _field(cpu, step*FIELD)
        ref = _det(cpu, *mag)
    mu, grad, s, energies, wrapped = [], [], [], [], []
    for sign in (1., -1.):
        moved = m.set_geom_(m.atom_coords()+sign*step*DIRECTION, unit='bohr', inplace=False)
        left = solve(moved, only, xc, grid=grid, seed=cpu.make_rdm1())
        mu.append(left.dip_moment(unit='AU', verbose=0))
        method = left.nuc_grad_method()
        if m.nelectron == 1 and not xc:
            # HF1e diagonalizes the bare core even for RI-J, for which
            # the generic DF UHF gradient retains a J-K self interaction.
            wrapped.append(method.kernel())
            method = left.undo_df().nuc_grad_method()
        if xc:
            method.grid_response = moving
        grad.append(method.kernel())
        energies.append(left.e_tot)
        if not xc:
            # Divide out arbitrary rotations of either occupied space.
            s.append(_det(left, *mag)/ref/_det(left, m, _occupied(cpu)))
    if not xc:
        el = np.imag(s[0]-s[1])/(2*step**2)
        nuc = .25*m.atom_charges() @ np.cross(m.atom_coords(), DIRECTION) @ FIELD
        row['aat'] = float(abs(np.einsum('axy,ax,y', direct['aat'], DIRECTION, FIELD)-el-nuc))
    row['apt'] = float(abs(np.einsum('axy,ax->y', direct['apt'], DIRECTION)
                           -(mu[0]-mu[1])/(2*step)).max())
    dh = np.einsum('abxy,by->ax', h, DIRECTION)
    row['hessian'] = float(abs(dh-(grad[0]-grad[1])/(2*step)).max())
    if diagnostic and not wrapped:
        if moving or xc:
            raise ValueError('use HF for the raw PySCF control')
        raw = cpu.Hessian().kernel()
        row['pyscf_hessian'] = float(abs(np.einsum('abxy,by->ax', raw, DIRECTION)
                                         -(grad[0]-grad[1])/(2*step)).max())
    if wrapped:
        row['wrapped_gradient'] = float(abs(dh-(wrapped[0]-wrapped[1])/(2*step)).max())
    row['energy'] = float(abs(np.vdot(dh, DIRECTION)-(sum(energies)-2*cpu.e_tot)/step**2))
    return row


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--only', action='store_true')
    parser.add_argument('--label', choices=('water', 'nh2', 'h3'), default='water')
    parser.add_argument('--xc')
    parser.add_argument('--moving', action='store_true')
    parser.add_argument('--step', type=float, default=.0002)
    parser.add_argument('--gpu', action='store_true')
    parser.add_argument('--diagnostic', action='store_true')
    print(json.dumps(check(**vars(parser.parse_args())), allow_nan=False))
