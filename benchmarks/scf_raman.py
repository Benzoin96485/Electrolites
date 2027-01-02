"""Analytic static HF/KS Raman tests against displaced response and ORCA 7."""
import argparse
from functools import partial
import json

import numpy as np

from electrolites import multipole, scf_raman, vibrations
from electrolites._polar_response import static_response, susceptibility
from . import raman_ecp, raman_pcm, raman_rij, scf_ir_ecp, vcd_ecp
from . import vibrations as archive
from .raman_pcm import DIRECTION
from .raman_point import _first, finite

SOLVE = dict(direct=partial(raman_rij.solve, only=None),
             rij=partial(raman_rij.solve, only=True),
             rijk=partial(raman_rij.solve, only=False),
             ecp=scf_ir_ecp.solve, pcm=raman_pcm.solve)


def displaced(cpu, solve, *, h=.001, field=None):
    """Rebuild SCF, grid, auxiliary basis and optional cavity at four geometries."""
    m, dm = cpu.mol, cpu.make_rdm1()

    def alpha(t):
        moved = m.set_geom_(m.atom_coords()+t*DIRECTION, unit='Bohr', inplace=False)
        other = solve(m=moved, seed=dm)
        if field is not None:
            return finite(other, field)
        if getattr(other, 'with_solvent', None) is not None:
            other.with_solvent.equilibrium_solvation = True
        r = moved.intor_symmetric('int1e_r', comp=3)
        return susceptibility(other, r, np, 1.e-11, 100)[0]

    return _first(alpha, h)


def cubic(cpu):
    """First-order-only 2n+1 control of the second-density hyperpolarizability."""
    other = cpu.copy()
    if getattr(other, 'with_solvent', None) is not None:
        from copy import copy
        other.with_solvent = copy(cpu.with_solvent)
        other.with_solvent.equilibrium_solvation = True
    r = other.mol.intor_symmetric('int1e_r', comp=3)
    field = static_response(other, r, np, 1.e-11, 100)
    return -multipole._third(other, field, multipole._cubic_kind(other, 512), np, 512)


def device(group, name, cpu):
    """Resolve the unusually soft radical before comparing CPU and GPU tensors."""
    import cupy as cp
    from electrolites._raman import _polish

    obj = SOLVE[group](name, gpu=True, seed=cp.asarray(cpu.make_rdm1()))
    if (group, name) == ('ecp', 'cam-pcm'):
        _polish(obj, cp, obj.get_hcore(), obj.get_ovlp(), 5.e-13)
        obj.e_tot = obj.energy_tot(dm=obj.make_rdm1())
    return obj


def check(group, name, *, gpu=False, h=.001, field=None):
    solve = partial(SOLVE[group], name)
    ref = solve()
    mf = device(group, name, ref) if gpu else ref
    data = scf_raman.raman_response(mf)
    target = displaced(ref, solve, h=h, field=field)
    proj = np.einsum('ax,axij->ij', DIRECTION, data['derivative'])
    return dict(group=group, name=name, gpu=gpu, h=h, field=field,
                derivative=float(abs(proj-target).max()), scale=float(abs(target).max()),
                beta=float(abs(data['hyperpolarizability']-cubic(ref)).max()),
                **{k: data[k] for k in ('field_residual', 'second_residual', 'translation',
                                        'beta_symmetry', 'stencil_evaluations')})


def orca(name, *, gpu=False):
    """Separate electronic and force-constant effects with a fixed mass vector."""
    if name in raman_ecp.NATIVE:
        row = json.loads(raman_ecp.DATA.read_text())['cases'][name]
        mf, h, mass = vcd_ecp.reference(row, gpu)
    else:
        row = json.loads(archive.DATA.read_text())['cases'][name]
        m, h, mass = archive.inputs(row)
        mf = archive.scf_driver(row, m, gpu=gpu)
    out = scf_raman.raman(mf, mass=mass)
    fixed = vibrations.raman_modes(mf.mol, h, out['derivative'], mass=mass)
    return dict(name=name, gpu=gpu, energy=abs(float(mf.e_tot)-row['energy']),
                frequency=archive.maxdiff(out['frequency'], row['frequency'][-len(out['frequency']):]),
                derivative=archive.maxdiff(out['derivative'], archive.cartesian(row)),
                activity=archive.maxdiff(out['activity'], row['activity']),
                fixed_activity=archive.maxdiff(fixed['activity'], row['activity']),
                translation=out['translation'], beta_symmetry=out['beta_symmetry'])


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('group', choices=tuple(SOLVE)+('orca',))
    cli.add_argument('cases', nargs='+')
    cli.add_argument('--gpu', action='store_true')
    cli.add_argument('--h', type=float, default=.001)
    cli.add_argument('--field', type=float, help='replace static response by 12 finite fields')
    args = cli.parse_args()
    for name in args.cases:
        if args.group == 'orca':
            row = orca(name, gpu=args.gpu)
        else:
            row = check(args.group, name, gpu=args.gpu, h=args.h, field=args.field)
        print(json.dumps(row, allow_nan=False), flush=True)
