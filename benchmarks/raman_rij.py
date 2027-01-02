"""Raman field derivatives and moving-grid Hessians from displaced references."""
import argparse
import json

import numpy as np
from pyscf import dft, scf

from electrolites import _vcd, vibrations as vib
from electrolites._polar_response import susceptibility
from .efg_hfc_grad import TightDIIS
from .raman_pcm import DIRECTION
from .vcd_ri_scf import _molecule

CASES = {'water': ('water', None, None), 'water-pcm': ('water', None, 'C-PCM'),
         'nh2': ('nh2', None, None), 'nh2-pcm': ('nh2', None, 'C-PCM'),
         'pbe0': ('water', 'pbe0', None), 'cam': ('nh2', 'camb3lyp', 'C-PCM'),
         'pbe': ('nh2', 'pbe', None), 'tpssh': ('water', 'tpssh', 'C-PCM'),
         'core': ('core', None, None), 'uhf1': ('uhf1', None, None)}


def solve(name, *, m=None, seed=None, gpu=False, only=True, grid=None, atom_grid=(25, 74)):
    label, xc, model = CASES[name]
    if m is None:
        m = _molecule('h3' if label in ('core', 'uhf1') else label)
    if xc:
        mf = (dft.UKS if m.spin else dft.RKS)(m, xc=xc)
        mf.grids.atom_grid, mf.grids.prune = atom_grid, None
        mf.small_rho_cutoff = 0.
        if grid is not None:
            mf.grids.coords, mf.grids.weights = grid
    elif label == 'uhf1':
        mf = scf.uhf.UHF(m)
    else:
        mf = (scf.UHF if m.spin else scf.RHF)(m)
    if gpu:
        from electrolites import fastdfj, xc_omega  # noqa: F401
        xc_omega.apply()
        mf = mf.to_gpu()
    if only is not None:
        mf = mf.density_fit(auxbasis='weigend', only_dfj=only)
    if model:
        mf = mf.PCM()
        mf.with_solvent.set(method=model, eps=5., lebedev_order=11,
                            surface_discretization_method='ISWIG')
    if not gpu:
        mf.DIIS = TightDIIS
    mf.chkfile = None
    mf.run(dm0=seed, conv_tol=1.e-12, conv_tol_grad=1.e-8 if gpu else 1.e-12,
           conv_check=gpu, max_cycle=120)
    if not mf.converged:
        raise RuntimeError('unconverged SCF')
    return mf


def displaced(name, mf, h=.001, *, grid=None, only=True):
    """Return d(alpha)/dR, H·D and D·H·D from separately rebuilt geometries."""
    m = mf.mol
    alpha, gradient, energy = {}, {}, {}
    for k in (1., -1., .5, -.5):
        moved = m.set_geom_(m.atom_coords()+k*h*DIRECTION, unit='bohr', inplace=False)
        obj = solve(name, m=moved, seed=mf.make_rdm1(), only=only, grid=grid,
                    atom_grid=mf.grids.atom_grid if hasattr(mf, 'grids') else None)
        energy[k] = obj.e_tot
        if getattr(obj, 'with_solvent', None) is not None:
            obj.with_solvent.equilibrium_solvation = True
        # HF1e solves the bare core. Eliminate any fitted self-interaction
        # from this independent force and polarizability reference.
        if name == 'core' and getattr(obj, 'with_df', None) is not None:
            obj = obj.undo_df()
        g = obj.Gradients()
        if hasattr(g, 'grid_response'):
            g.grid_response = grid is None
        gradient[k] = g.kernel()
        r = moved.intor_symmetric('int1e_r', comp=3)
        if name == 'core':
            from scipy.linalg import eigh
            e, c = eigh(obj.get_hcore(), obj.get_ovlp())
            d = c[:, 0] @ r @ c[:, 1:]
            alpha[k] = 2*(d/(e[1:]-e[0])) @ d.T
        else:
            alpha[k] = susceptibility(obj, r, np, 1.e-11, 100)[0]

    def first(data):
        return (8*(data[.5]-data[-.5])-data[1.]+data[-1.])/(6*h)

    curvature = (energy[1.]+energy[-1.]-2*mf.e_tot)/h**2
    return first(alpha), first(gradient), curvature


def check(name, *, step=.004, gpu=False, diagnostic=False, dense=False, only=True):
    atom_grid = (75, 302) if dense else (25, 74)
    cpu = solve(name, atom_grid=atom_grid, only=only)
    alpha, grad, energy = displaced(name, cpu, only=only)
    ref = solve(name, gpu=True, atom_grid=atom_grid, only=only) if gpu else cpu
    row = dict(case=name, step=step, gpu=gpu, only_dfj=only)
    if CASES[name][1]:
        row['grid'] = atom_grid

    def compare(h):
        return np.einsum('abxy,by->ax', h, DIRECTION)

    h = _vcd.nuclear_hessian(ref)
    da = vib.raman_derivative(ref, step=step)
    row['alpha'] = float(abs(np.einsum('ax,axij->ij', DIRECTION, da)-alpha).max())
    row['hessian'] = float(abs(compare(h)-grad).max())
    row['energy'] = float(abs(np.vdot(compare(h), DIRECTION)-energy))
    if diagnostic:
        if CASES[name][1]:
            grid = (cpu.grids.coords.copy(), cpu.grids.weights.copy())
            # A fixed grid resolves a sharp gradient near each moving
            # nucleus, particularly for meta-GGAs. Use a shorter stencil.
            fixed_alpha, fixed, _ = displaced(name, cpu, h=.000125, grid=grid, only=only)
            row['alpha_motion'] = float(abs(alpha-fixed_alpha).max())
            _, h_fixed = _vcd.response(cpu, True, 1.e-10, 80, grid_response=False)
            row['fixed_grid'] = float(abs(compare(h_fixed)-fixed).max())
            row['motion'] = float(abs(grad-fixed).max())
            row['motion_error'] = float(abs(compare(h-h_fixed)-(grad-fixed)).max())
        try:
            raw = cpu.Hessian().kernel()
        except (UnboundLocalError, ValueError) as exc:
            row['backend_error'] = str(exc)
        else:
            row['backend_hessian'] = float(abs(compare(raw)-grad).max())
            if CASES[name][1]:
                row['backend_fixed_grid'] = float(abs(compare(raw)-fixed).max())
    return row


def metric_scan():
    """Isolated CPU diagnostic of the fixed auxiliary cutoff in PySCF 2.13.

    Only for a standalone process. The patch is temporary and applies to
    the partial Hessian, leaving the SCF and reference gradient untouched.
    """
    from unittest.mock import patch
    from pyscf import df
    from pyscf.df.hessian import rhf, uhf

    mf = solve('cam', only=False)
    grad = displaced('cam', mf, only=False)[1]
    aux = df.addons.make_auxmol(mf.mol, mf.with_df.auxbasis)
    omega = mf._numint.rsh_and_hybrid_coeff(mf.xc, spin=mf.mol.spin)[0]
    with aux.with_range_coulomb(omega):
        spectrum = np.linalg.eigvalsh(aux.intor('int2c2e'))
    for cutoff in (1.e-6, 1.e-7, 1.e-8, 1.e-10, 1.e-12):
        with (patch.object(uhf, 'LINEAR_DEP_THRESHOLD', cutoff),
              patch.object(rhf, 'LINEAR_DEP_THRESHOLD', cutoff)):
            h = _vcd.nuclear_hessian(mf)
        diff = np.einsum('abxy,by->ax', h, DIRECTION)-grad
        yield dict(cutoff=cutoff, dropped=int((spectrum <= cutoff).sum()),
                   omega=omega, error=float(abs(diff).max()))


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--case', choices=CASES)
    cli.add_argument('--step', type=float, default=.004)
    cli.add_argument('--gpu', action='store_true')
    cli.add_argument('--diagnostic', action='store_true')
    cli.add_argument('--dense', action='store_true')
    cli.add_argument('--fit', choices=('j', 'jk', 'direct'), default='j')
    cli.add_argument('--metric-scan', action='store_true',
                     help='run only the standalone NH2/RI-JK CAM-B3LYP CPU diagnostic')
    args = cli.parse_args()
    if args.metric_scan:
        for row in metric_scan():
            print(json.dumps(row, allow_nan=False), flush=True)
        cli.exit()
    for name in [args.case] if args.case else CASES:
        if args.gpu and name in ('core', 'uhf1'):
            if args.case:
                cli.error('use the CPU for one-electron diagnostics')
            continue
        print(json.dumps(check(name, step=args.step, gpu=args.gpu,
                               diagnostic=args.diagnostic, dense=args.dense,
                               only={'j': True, 'jk': False, 'direct': None}[args.fit]),
                         allow_nan=False), flush=True)
