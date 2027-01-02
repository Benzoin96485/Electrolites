"""Isolate the virtual Fock mismatch at the one-orbital meta-GGA boundary."""
import argparse
import json
from unittest.mock import patch

import numpy as np
from pyscf import dft, gto, scf

from electrolites import _vcd, vibrations as vib
from electrolites._population import array_module
from electrolites.magnetizability import _solvent_reference
from .efg_hfc_grad import TightDIIS
from .raman_pcm import DIRECTION


CASES = dict(
    na=('Na', 'tpssh', 'C-PCM', None),
    h3=('H', 'tpssh', 'C-PCM', None),
    vacuum=('Na', 'tpssh', None, None),
    j=('H', 'tpssh', None, True),
    jk=('H', 'tpssh', 'IEF-PCM', False),
    correlation=('Na', 'mgga_c_tpss', 'C-PCM', None),
    exchange=('Na', 'mgga_x_tpss', 'C-PCM', None),
    scan=('Na', 'r2scan', 'C-PCM', None),
    pbe=('Na', 'pbe0', 'C-PCM', None),
    four=('Na', 'tpssh', 'C-PCM', None),
)


def solve(name, *, mol=None, gpu=False, seed=None, atom_grid=(25, 74)):
    atom, xc, solvent, only = CASES[name]
    if mol is None:
        mol = gto.M(atom=f'{atom} .14 -.19 .11; H -.3 .12 2; H .4 -.2 2.1',
                    basis={'Na': 'lanl2dz', 'default': '6-31g'} if atom == 'Na' else '6-31g',
                    ecp={'Na': 'lanl2dz'} if atom == 'Na' else {},
                    charge=-1 if name == 'four' else 1, verbose=0)
    mf = dft.RKS(mol, xc=xc)
    mf.grids.atom_grid, mf.grids.prune = atom_grid, None
    mf.small_rho_cutoff = 0.
    if gpu:
        if only:
            from electrolites import fastdfj  # noqa: F401
        mf = mf.to_gpu()
    if only is not None:
        mf = mf.density_fit(auxbasis='weigend', only_dfj=only)
    if solvent:
        mf = mf.PCM()
        mf.with_solvent.set(method=solvent, eps=5., lebedev_order=11,
                            surface_discretization_method='ISWIG')
    if not gpu:
        mf.DIIS = TightDIIS
    mf.chkfile = None
    mf.run(dm0=seed, conv_tol=1.e-12, conv_tol_grad=1.e-9 if gpu else 1.e-12,
           conv_check=gpu, max_cycle=120)
    if not mf.converged:
        raise RuntimeError('unconverged SCF')
    return mf


def displaced(name, mf, direction, h=.002):
    """Extrapolate displaced dipoles and total energies independently of CPHF."""
    mol = mf.mol
    values = {}
    for k in (1., .5, -.5, -1.):
        other = mol.set_geom_(mol.atom_coords()+k*h*direction, unit='bohr', inplace=False)
        ref = solve(name, mol=other, seed=mf.make_rdm1(), atom_grid=mf.grids.atom_grid)
        mu = scf.hf.dip_moment(other, ref.make_rdm1(), unit='AU', verbose=0)
        values[k] = np.r_[mu, ref.e_tot-mf.e_tot]
    p = (8*(values[.5]-values[-.5])-values[1.]+values[-1.])/(6*h)
    c = (16*(values[.5]+values[-.5])-values[1.]-values[-1.])/(3*h*h)
    return p[:3], c[3]


def check(name, *, gpu=False, h=.002, axes=False, dense=False):
    grid = (60, 302) if dense else (25, 74)
    cpu = solve(name, atom_grid=grid)
    mf = solve(name, gpu=True, atom_grid=grid, seed=cpu.make_rdm1()) if gpu else cpu
    bare, pcm = _solvent_reference(mf)
    delta = _vcd._pair_virtuals(bare.copy(), bare._numint._xc_type(bare.xc),
                                array_module(mf.mo_coeff), pcm)
    dirs = np.eye(9).reshape(9, 3, 3) if axes else DIRECTION[None]
    p, curvature = map(np.asarray, zip(*(displaced(name, cpu, d, h) for d in dirs)))

    def errors():
        data = vib.ir(mf)
        a = np.einsum('qax,axy->qy', dirs, data['apt'])-p
        c = np.einsum('qax,abxy,qby->q', dirs, data['hessian'], dirs)-curvature
        return dict(apt=a.tolist(), max_apt=float(abs(a).max()),
                    max_curvature=float(abs(c).max()))

    # Reproduce the old response on the same determinant, only in this control.
    with patch.object(_vcd, '_pair_virtuals', return_value=None):
        old = errors()
    return dict(name=name, gpu=gpu, grid=grid, h=h, delta=delta,
                original=old, current=errors())


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--case', choices=CASES)
    cli.add_argument('--step', type=float, default=.002)
    cli.add_argument('--axes', action='store_true')
    cli.add_argument('--gpu', action='store_true')
    cli.add_argument('--dense', action='store_true')
    args = cli.parse_args()
    for case in ([args.case] if args.case else CASES):
        print(json.dumps(check(case, gpu=args.gpu, h=args.step, axes=args.axes, dense=args.dense),
                         allow_nan=False), flush=True)
