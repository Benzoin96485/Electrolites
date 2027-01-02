"""SCF infrared from displaced dipoles, gradients and archived ORCA 7 data."""
import argparse
import json

import numpy as np
from pyscf import scf

from electrolites import td_point_potential as point, vibrations as vib
from . import raman_pcm, raman_point, raman_rij
from . import vibrations as spectra
from .raman_pcm import DIRECTION


CASES = {
    'water': ('water', None), 'nh2': ('nh2', None),
    'water-j': ('water', True), 'nh2-jk': ('nh2', False),
    'core': ('core', True), 'uhf1': ('uhf1', True),
    'pbe0-j': ('pbe0', True), 'pbe-jk': ('pbe', False),
    'cpcm-j': ('nh2-pcm', True), 'cam-cpcm': ('cam', False),
    'cosmo': ('COSMO-ri-j', 'pcm'), 'ief': ('IEF-PCM-ri-jk', 'pcm'),
    'ss': ('SS(V)PE-direct', 'pcm'), 'tpssh': ('tpssh', 'pcm'),
    'point': ('rhf', 'point'), 'point-cam': ('cam', 'point'),
}


def solve(name, *, mol=None, seed=None, gpu=False):
    label, kind = CASES[name]
    if kind == 'point':
        return raman_point.solve(label, mol=mol, seed=seed, gpu=gpu)
    if kind == 'pcm':
        return raman_pcm.solve(label, m=mol, seed=seed, gpu=gpu)
    return raman_rij.solve(label, m=mol, seed=seed, gpu=gpu, only=kind)


def displaced(mf, solve_at, h=.001):
    """Use no polar or axial response function in the independent reference."""
    m = mf.mol
    values = {}
    for k in (1., -1., .5, -.5):
        moved = m.set_geom_(m.atom_coords()+k*h*DIRECTION, unit='Bohr', inplace=False)
        obj = solve_at(moved)
        dipole = scf.hf.dip_moment(moved, obj.make_rdm1(), unit='AU', verbose=0)
        if hasattr(obj, '_point_model'):
            g = point.scf_gradient(obj)
        else:
            drv = obj.Gradients()
            if hasattr(drv, 'grid_response'):
                drv.grid_response = True
            g = drv.kernel()
        values[k] = np.r_[dipole, g.ravel()]
    y = (8*(values[.5]-values[-.5])-values[1.]+values[-1.])/(6*h)
    return y[:3], y[3:].reshape(m.natm, 3)


def check(name, *, gpu=False):
    cpu = solve(name)
    mf = solve(name, gpu=True) if gpu else cpu

    def solve_at(mol):
        obj = solve(name, mol=mol, seed=cpu.make_rdm1())
        return obj.undo_df() if name == 'core' else obj

    dmu, g = displaced(cpu, solve_at)
    result = vib.ir(mf, atom_pairs=True)
    h = result['hessian']
    external = vib.ir(mf, hessian=h)
    ref = scf.hf.dip_moment(cpu.mol, cpu.make_rdm1(), unit='AU', verbose=0)
    return dict(case=name, gpu=gpu,
                dipole=float(abs(result['dipole']-ref).max()),
                apt=float(abs(np.einsum('ax,axy->y', DIRECTION, result['apt'])-dmu).max()),
                hessian=float(abs(np.einsum('abxy,by->ax', h, DIRECTION)-g).max()),
                adjoint=float(abs(result['apt']-external['apt']).max()),
                intensity=float(abs(result['ir_intensity']-external['ir_intensity']).max(initial=0.)),
                translation=result['translation_error'], rotation=result['rotation_error'])


def orca(name, *, gpu=False, native=False, level=5):
    cases = json.loads(spectra.VCD_DATA.read_text())['cases']
    cases.update(json.loads(spectra.VCD_DATA.with_name('vcd_response_orca7.json').read_text())['cases'])
    row = cases[name]
    mol, h, mass = spectra.inputs(row)
    mf = spectra.scf_driver(row, mol, gpu=gpu, level=level)
    result = vib.ir(mf, hessian=None if native else h, mass=mass)
    if not np.array_equal(result['mode_index']+6, row['indices']):
        raise ValueError('positive modes do not match the archive')
    return dict(name=name, native=native, level=level, gpu=gpu,
                frequency=spectra.maxdiff(result['all_frequencies'], row['frequency'][6:]),
                apt=spectra.maxdiff(result['apt'].reshape(-1, 3), row['apt']),
                intensity=spectra.maxdiff(result['ir_intensity'], row['ir_intensity']))


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--case', choices=CASES)
    cli.add_argument('--gpu', action='store_true')
    cli.add_argument('--orca', nargs='+', help='names of archived VCD cases')
    cli.add_argument('--level', type=int, default=5)
    cli.add_argument('--native', action='store_true')
    args = cli.parse_args()
    for label in (args.orca or ([args.case] if args.case else CASES)):
        if args.orca:
            row = orca(label, gpu=args.gpu, native=args.native, level=args.level)
        elif args.gpu and label in ('core', 'uhf1'):
            if args.case:
                cli.error('use the CPU for one-electron checks')
            continue
        else:
            row = check(label, gpu=args.gpu)
        print(json.dumps(row, allow_nan=False), flush=True)
