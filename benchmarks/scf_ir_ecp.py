"""Validate valence IR tensors with energy and dipole displacements and ORCA."""
import argparse
import json

import numpy as np
from pyscf import gto, scf
from pyscf.data import elements

from electrolites import vibrations as vib
from . import raman_rij, vcd_ecp
from .raman_pcm import DIRECTION


CASES = {
    'rhf': ('water', 0), 'uhf': ('nh2', 1), 'local': ('water', 0),
    'rhf-pcm': ('water-pcm', 0), 'uhf-pcm': ('nh2-pcm', 1),
    'pbe0': ('pbe0', 0), 'pbe': ('pbe', 1), 'cam-pcm': ('cam', 1),
    'tpssh-pcm': ('tpssh', 0),
}


def solve(name, *, m=None, gpu=False, seed=None):
    label, spin = CASES[name]
    if m is None:
        ecp = gto.basis.load_ecp('lanl2dz', 'Na')
        if name == 'local':
            ecp = [ecp[0], [ch for ch in ecp[1] if ch[0] == -1]]
        ligand = 'F' if name == 'tpssh-pcm' else 'H'
        m = gto.M(atom=f'Na .14 -.19 .11; {ligand} -.3 .12 2; H .4 -.2 2.1',
                  basis={'Na': 'lanl2dz', 'default': '6-31g'}, ecp={'Na': ecp},
                  charge=1-spin, spin=spin, verbose=0)
        if m.atom_nelec_core(0) != 10:
            raise ValueError('missing 10-electron core')
    return raman_rij.solve(label, m=m, only=None, gpu=gpu, seed=seed)


def displaced(mf, name, h=.002):
    """Independent derivatives from SCF energies and dipoles only."""
    mol = mf.mol
    dm = mf.make_rdm1()
    energies, dipoles = {}, {}
    for k in (1., .5, -.5, -1.):
        m = mol.set_geom_(mol.atom_coords()+h*k*DIRECTION, unit='Bohr', inplace=False)
        other = solve(name, m=m, seed=dm)
        energies[k] = other.e_tot-mf.e_tot
        dipoles[k] = scf.hf.dip_moment(m, other.make_rdm1(), unit='AU', verbose=0)
    dmu = (8*(dipoles[.5]-dipoles[-.5])-dipoles[1.]+dipoles[-1.])/(6*h)
    curvature = (16*(energies[.5]+energies[-.5])-energies[1.]-energies[-1.])/(3*h*h)
    return dmu, curvature


def check(name, *, gpu=False, h=.002):
    cpu = solve(name)
    mf = solve(name, gpu=True, seed=cpu.make_rdm1()) if gpu else cpu
    data = vib.ir(mf, atom_pairs=True)
    ext = vib.ir(mf, data['hessian'])
    p, d2 = displaced(cpu, name, h)
    ref = scf.hf.dip_moment(cpu.mol, cpu.make_rdm1(), unit='AU', verbose=0)
    return dict(name=name, gpu=gpu, dipole=float(abs(data['dipole']-ref).max()),
                apt=float(abs(np.einsum('ax,axy->y', DIRECTION, data['apt'])-p).max()),
                curvature=float(abs(np.einsum('ax,abxy,by', DIRECTION, data['hessian'],
                                              DIRECTION)-d2)),
                adjoint=float(abs(data['apt']-ext['apt']).max()),
                intensity=float(abs(data['ir_intensity']-ext['ir_intensity']).max(initial=0.)),
                translation=data['translation_error'], rotation=data['rotation_error'])


def orca(name, *, gpu=False):
    row = json.loads(vcd_ecp.DATA.read_text())['cases'][name]
    mf, h, mass = vcd_ecp.reference(row, gpu)
    out = {}
    for kind, force in [('external', h), ('native', None)]:
        data = vib.ir(mf, hessian=force, mass=mass)
        if not np.array_equal(data['mode_index']+6, row['indices']):
            raise ValueError('inconsistent mode selection')
        out[kind] = dict(
            apt=float(abs(data['apt'].reshape(-1, 3)-row['apt']).max()),
            frequency=float(abs(data['all_frequencies']-row['frequency'][6:]).max()),
            intensity=float(abs(data['ir_intensity']-row['ir_intensity']).max()))
    return dict(name=name, gpu=gpu, **out)


def isotope():
    mf = solve('rhf')
    m = mf.mol
    m.nucprop = {2: {'mass': 2.0141}}
    result = vib.ir(mf)
    mass = m.atom_mass_list(isotope_avg=True)
    true = np.array([elements.MASSES[11], 2.0141, elements.MASSES[1]])
    controls = [vib.ir_modes(m, result['hessian'], result['apt'], mass=v) for v in (mass, true)]

    def mismatch(key):
        return [float(abs(result[key]-other[key]).max()) for other in controls]

    return dict(table_mass=mass.tolist(), expected_mass=true.tolist(),
                frequency=mismatch('all_frequencies'), intensity=mismatch('ir_intensity'))


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--case', choices=CASES)
    cli.add_argument('--gpu', action='store_true')
    cli.add_argument('--orca', nargs='+', choices=vcd_ecp.CASES)
    cli.add_argument('--step', type=float, default=.002)
    args = cli.parse_args()
    if not args.orca and not args.gpu:
        print(json.dumps(isotope(), allow_nan=False), flush=True)
    for name in args.orca or ([args.case] if args.case else CASES):
        row = orca(name, gpu=args.gpu) if args.orca else check(name, gpu=args.gpu, h=args.step)
        print(json.dumps(row, allow_nan=False), flush=True)
