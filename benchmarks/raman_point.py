"""Static point-solute C-PCM Raman from displaced finite-field dipoles."""
import argparse
import json
import re

import numpy as np
from pyscf import dft, scf

from electrolites import td_point_potential as point, vibrations as vib
from . import vibrations as spectra
from .efg_hfc_grad import TightDIIS
from .raman_pcm import DIRECTION
from .vcd_ri_scf import _molecule


def orca(name, *, backend='jpcb2005', gpu=False, native=False, level=3):
    """Compare on the same molecule and SCF grid, changing only the surface model."""
    row = json.loads(spectra.DATA.read_text())['cases'][name]
    mol, supplied, mass = spectra.inputs(row)
    if backend == 'gaussian':
        obj = spectra.scf_driver(row, mol, gpu=gpu, level=level)
    else:
        method = row['input'].split()[1].lower()
        if method in ('rhf', 'uhf'):
            base = (scf.UHF if mol.spin else scf.RHF)(mol)
        else:
            base = (dft.UKS if mol.spin else dft.RKS)(mol, xc=method)
            base.grids.level, base.small_rho_cutoff = level, 0.
        eps = float(re.search(r'epsilon (\S+)', row['input'])[1])
        obj = point.attach(base.to_gpu() if gpu else base, eps=eps, width_table=backend,
                           switch_cutoff=1.e-7 if backend == 'jpcb2005' else None,
                           surface_discretization_method='ISWIG', lebedev_order=29)
        obj.run(conv_tol=1.e-12, conv_tol_grad=1.e-8, max_cycle=180)
    result = vib.raman(obj, hessian=None if native else supplied, mass=mass)
    da = result['derivative']-spectra.cartesian(row)
    err = {k: spectra.maxdiff(result[k], row[k]) for k in ('activity', 'depolarization')}
    if native:
        same = vib.raman_modes(mol, supplied, result['derivative'], mass=mass)
        err['supplied_activity'] = spectra.maxdiff(same['activity'], row['activity'])
        err['supplied_depolarization'] = spectra.maxdiff(same['depolarization'], row['depolarization'])
    return dict(name=name, model=backend, level=level, gpu=gpu, native=native,
                energy=float(obj.e_tot-row['energy']), derivative=float(abs(da).max()),
                frequency=spectra.maxdiff(result['frequency'],
                                          row['frequency'][-len(result['frequency']):]),
                **err)


CASES = {
    'rhf': ('water', None, 'ISWIG', 'jcp2005'),
    'uhf': ('nh2', None, 'SWIG', 'jcp2005'),
    'pbe': ('nh2', 'pbe', 'ISWIG', 'jcp2005'),
    'pbe0': ('water', 'pbe0', 'ISWIG', 'jpcb2005'),
    'cam': ('nh2', 'camb3lyp', 'SWIG', 'jpcb2005'),
    'tpssh': ('water', 'tpssh', 'SWIG', 'jcp2005'),
}


def solve(name, *, mol=None, seed=None, gpu=False):
    label, xc, surface, table = CASES[name]
    if mol is None:
        mol = _molecule(label)
    if xc:
        base = (dft.UKS if mol.spin else dft.RKS)(mol, xc=xc)
        base.grids.atom_grid, base.grids.prune = (25, 74), None
        base.small_rho_cutoff = 0.
    else:
        base = (scf.UHF if mol.spin else scf.RHF)(mol)
    if gpu:
        from electrolites import xc_omega
        xc_omega.apply()
        base = base.to_gpu()
    obj = point.attach(base, eps=5., lebedev_order=11,
                       surface_discretization_method=surface, width_table=table,
                       switch_cutoff=1.e-7 if table == 'jpcb2005' else None)
    if not gpu:
        obj.DIIS = TightDIIS
    obj.run(dm0=seed, conv_tol=1.e-12, conv_tol_grad=1.e-8 if gpu else 5.e-13,
            max_cycle=160, conv_check=gpu)
    if not obj.converged:
        raise RuntimeError('reference did not converge')
    return obj


def _first(fn, h):
    return (8*(fn(.5*h)-fn(-.5*h))-fn(h)+fn(-h))/(6*h)


def finite(mf, field):
    """Recompute at 12 fields with native point-solute integral calls."""
    m = mf.mol
    r = m.intor_symmetric('int1e_r', comp=3)
    core = mf.get_hcore()
    d0 = mf.make_rdm1()

    def dipole(f):
        obj = mf.copy()
        obj.get_hcore = lambda *args, **kwargs: core + np.einsum('x,xij->ij', f, r)
        obj.kernel(dm0=d0)
        if not obj.converged:
            raise RuntimeError('dipole SCF did not converge')
        d = obj.make_rdm1()
        return -np.einsum('xij,ij->x', r, d if d.ndim == 2 else d.sum(0))

    return np.column_stack([_first(lambda t: dipole(t*e), field) for e in np.eye(3)])


def check(name, *, gpu=False, step=.004, h=.002, field=.002):
    ref = solve(name)
    m = ref.mol
    mf = solve(name, gpu=True) if gpu else ref
    da = vib.raman_derivative(mf, step=step)

    def alpha(t):
        moved = m.set_geom_(m.atom_coords()+t*DIRECTION, unit='Bohr', inplace=False)
        return finite(solve(name, mol=moved, seed=ref.make_rdm1()), field)

    target = _first(alpha, h)
    return dict(name=name, gpu=gpu, step=step, displacement=h, field=field,
                derivative=float(abs(np.einsum('ax,axij->ij', DIRECTION, da)-target).max()),
                translation=float(abs(da.sum(0)).max()),
                finite_asymmetry=float(abs(target-target.T).max()))


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--case', choices=CASES)
    cli.add_argument('--gpu', action='store_true')
    cli.add_argument('--orca', help='name of a C-PCM case in vibrations_orca7.json, or all')
    cli.add_argument('--level', type=int, default=3)
    cli.add_argument('--backend', choices=('gaussian', 'jcp2005', 'jpcb2005'), default='jpcb2005')
    cli.add_argument('--native', action='store_true')
    args = cli.parse_args()
    if args.orca:
        cases = json.loads(spectra.DATA.read_text())['cases']
        solvent = [n for n, row in cases.items() if 'activity' in row and 'epsilon' in row['input']]
        if args.orca not in solvent + ['all']:
            cli.error('use a C-PCM Raman fixture or all')
        for name in solvent if args.orca == 'all' else [args.orca]:
            print(json.dumps(orca(name, backend=args.backend, gpu=args.gpu, native=args.native,
                                  level=args.level), allow_nan=False), flush=True)
    else:
        for name in [args.case] if args.case else CASES:
            print(json.dumps(check(name, gpu=args.gpu), allow_nan=False), flush=True)
