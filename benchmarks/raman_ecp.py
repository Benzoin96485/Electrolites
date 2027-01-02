"""Static scalar ECP Raman response, field displacements and ORCA 7."""
import argparse
import json
from pathlib import Path

import numpy as np

from electrolites import vibrations as vib
from electrolites._polar_response import susceptibility
from . import scf_ir_ecp, vcd_ecp
from . import vibrations as archive
from .minix_ecp_fd import run
from .raman_pcm import DIRECTION
from .raman_point import _first, finite

DATA = Path(__file__).with_name('data')/'raman_ecp_orca7.json'
NATIVE = ('teoh', 'ion', 'iooh')


def tasks():
    row = json.loads(archive.DATA.read_text())['cases']['h2o-rhf-cpcm']
    head = row['input'].split('%cpcm')[0].replace(' CPCM ', ' ')
    for name in NATIVE:
        geom, spin = vcd_ecp.CASES[name]
        prefix = head.replace('RHF', 'UHF') if spin else head
        yield 'raman', name, prefix+'%method\n Z_Tol 1e-10\nend\n'+f'* xyz {spin} {spin+1}\n{geom}\n*\n'


def collect(root):
    data = archive.extract(root/'raman')
    if set(data['cases']) != set(NATIVE):
        raise ValueError('missing or unexpected ORCA Raman input')
    for key, name, text in tasks():
        row = data['cases'][name]
        log = (root/key/name/'calc.out').read_text()
        if (row['input'] != text or 'SCF CONVERGED AFTER' not in log or 'not fully converged' in log
                or 'ECP Hessian' not in log or 'replacing 28 core electrons' not in log):
            raise ValueError(f'incomplete ORCA reference for {name}')
    return data


def orca(name, *, gpu=False, native=False, step=.004):
    row = json.loads(DATA.read_text())['cases'][name]
    mf, h, mass = vcd_ecp.reference(row, gpu)
    data = vib.raman(mf, None if native else h, mass=mass, step=step)
    archived = vib.raman_modes(mf.mol, h, data['derivative'], mass=mass)
    return dict(name=name, gpu=gpu, native=native, step=step,
                archived_activity=archive.maxdiff(archived['activity'], row['activity']),
                archived_frequency=archive.maxdiff(archived['frequency'], row['frequency'][6:]),
                energy=abs(float(mf.e_tot)-row['energy']),
                frequency=archive.maxdiff(data['frequency'], row['frequency'][6:]),
                activity=archive.maxdiff(data['activity'], row['activity']),
                depolarization=archive.maxdiff(data['depolarization'], row['depolarization']),
                derivative=archive.maxdiff(data['derivative'], archive.cartesian(row)),
                translation=float(abs(data['derivative'].sum(axis=0)).max()))


def check(name, *, gpu=False, step=.004, h=.002, field=None):
    cpu = scf_ir_ecp.solve(name)
    m = cpu.mol
    mf = scf_ir_ecp.solve(name, gpu=True, seed=cpu.make_rdm1()) if gpu else cpu
    data = vib.raman(mf, step=step)
    da = data['derivative']

    def polarizability(t):
        moved = m.set_geom_(m.atom_coords()+t*DIRECTION, unit='bohr', inplace=False)
        other = scf_ir_ecp.solve(name, m=moved, seed=cpu.make_rdm1())
        if field is not None:
            return finite(other, field)
        if getattr(other, 'with_solvent', None) is not None:
            other.with_solvent.equilibrium_solvation = True
        r = moved.intor_symmetric('int1e_r', comp=3)
        return susceptibility(other, r, np, 1.e-11, 100)[0]

    ref = _first(polarizability, h)
    return dict(name=name, gpu=gpu, step=step, displacement=h, field=field,
                scale=float(abs(ref).max()),
                derivative=float(abs(np.einsum('ax,axij->ij', DIRECTION, da)-ref).max()),
                translation=float(abs(da.sum(axis=0)).max()),
                asymmetry=float(abs(ref-ref.T).max()),
                residual=data['residual'], cycles=sum(data['cycles']))


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--case', choices=scf_ir_ecp.CASES)
    cli.add_argument('--gpu', action='store_true')
    cli.add_argument('--step', type=float, default=.004)
    cli.add_argument('--field', type=float, help='independent finite fields at displaced geometries')
    cli.add_argument('--displacement', type=float, default=.002)
    cli.add_argument('--archive', nargs='+', choices=NATIVE)
    cli.add_argument('--native', action='store_true')
    cli.add_argument('--run', type=Path)
    cli.add_argument('--collect', type=Path)
    cli.add_argument('--orca', type=Path)
    cli.add_argument('--jobs', type=int, default=1)
    cli.add_argument('--data', type=Path, default=DATA)
    args = cli.parse_args()
    if args.run:
        if not args.orca or args.collect:
            cli.error('use --run with --orca and without --collect')
        run(args.run, args.orca, args.jobs, tasks=tasks())
    if args.run or args.collect:
        data = collect(args.run or args.collect)
        args.data.write_text(json.dumps(data, indent=2, allow_nan=False)+'\n')
    else:
        for name in args.archive or ([args.case] if args.case else scf_ir_ecp.CASES):
            if args.archive:
                result = orca(name, gpu=args.gpu, native=args.native, step=args.step)
            else:
                result = check(name, gpu=args.gpu, step=args.step,
                               h=args.displacement, field=args.field)
            print(json.dumps(result, allow_nan=False), flush=True)
