"""Check the common magnetic origin reported by ORCA 7.0.0.

    python -m benchmarks.cc_magnetic_origins --write ROOT
    # In each case directory run ORCA on calc.inp, saving calc.out there.
    python -m benchmarks.cc_magnetic_origins --extract ROOT
    python -m benchmarks.cc_magnetic_origins --verify

The SCF controls isolate the origin shared by UHF and AUTOCI. Only this
diagnostic uses absolute values of AO spin-density matrix elements.
"""
import argparse
import json
from pathlib import Path
import re

import numpy as np
from pyscf import gto, scf

from benchmarks.cc_magnetic import MOLECULES
from electrolites import epr_response as epr

DATA = Path(__file__).with_name('data')/'cc_magnetic_origins_orca7.json'
SYSTEMS = {'nh2': (MOLECULES['nh2'][0], 'cc-pVDZ'),
           'cn': (MOLECULES['cn'][0], 'cc-pVDZ'),
           'sym': ('N 0 0 0\nH 0 1.52 1.18\nH 0 -1.52 1.18', 'def2-SVP')}
ORIGINS = {'electron': 'CenterOfElCharge', 'nuclear': 'CenterOfNucCharge'}
ROTATIONS = {
    'rotated': np.eye(3)[:, [1, 2, 0]],
    'general': np.array([[-20, 4, 22], [20, -10, 20], [10, 28, 4]])/30,
    'mirror': np.diag([1., -1., 1.]),
    'halfturn': np.diag([1., -1., -1.]),
}
CASES = ('spin', *ROTATIONS, 'reordered', 'translated', 'fine', *ORIGINS)


def geometry(molecule, case):
    geom, basis = SYSTEMS[molecule]
    labels, *xyz = zip(*(s.split() for s in geom.splitlines()))
    r = ROTATIONS.get(case, np.eye(3))
    shift = np.array([3., -2., 5.]) if case == 'translated' else np.zeros(3)
    xyz = np.array(xyz, float).T @ r+shift
    order = list(range(len(labels)))
    if case == 'reordered':
        order[-2:] = order[-2:][::-1]
    atom = '\n'.join(labels[i]+' '+' '.join(f'{x:.10f}' for x in xyz[i]) for i in order)
    return atom, basis, r, shift


def deck(molecule, case):
    geom, basis, *_ = geometry(molecule, case)
    grid = 'DEFGRID3' if case == 'fine' else ''
    origin = ORIGINS.get(case, 'CenterOfSpinDens')
    return f"""! UHF {basis} VeryTightSCF NoRI NoCOSX NoSym NoAutoStart Bohrs {grid}
%maxcore 1200
%scf TolE 1e-12 TolG 1e-8 TolX 1e-8 ConvForced true end
%rel
 SOCType 3
 SOCFlags 1,0,0,0
end
* xyz 0 2
{geom}
*
%eprnmr
 Tol 1e-10
 Ori {origin}
 gtensor true
 gtensor_1el2el true
end
"""


def extract(path, expected):
    out = (path/'calc.out').read_text()
    if ((path/'calc.inp').read_text().split() != expected.split() or
            'ORCA TERMINATED NORMALLY' not in out or 'Program Version 7.0.0' not in out):
        raise ValueError(f'wrong input or incomplete ORCA 7.0.0 run in {path}')
    x = re.findall(r'Position of magnetic origin +\.\.\. +([-\d. ]+)\n', out)[-1]
    origin = list(map(float, x.split()))
    if len(origin) != 3:
        raise ValueError(f'bad origin in {path}')
    return dict(energy=float(re.findall(r'FINAL SINGLE POINT ENERGY\s+(\S+)', out)[-1]),
                origin=origin)


def compare(data, verify=False):
    print('case, |ΔE| (Eh), max abs differences in bohr (physical vs printed, '
          'AO modulus vs printed, physical covariance, printed covariance)')
    for molecule in SYSTEMS:
        for case in CASES:
            name = f'{molecule}-{case}'
            ref = data[name]
            geom, basis, r, shift = geometry(molecule, case)
            mol = gto.M(atom=geom, unit='bohr', basis=basis, spin=1, verbose=0)
            mf = scf.UHF(mol).run(conv_tol=1e-12, conv_tol_grad=1e-8)
            if not mf.converged:
                raise RuntimeError(f'UHF failed for {name}')
            dm, dms = epr._densities(mf)
            kind = {'electron': 'charge', 'nuclear': 'nuclear'}.get(case, 'spin')
            physical = epr._origin(mol, dm, dms, kind)
            reported = np.array(ref['origin'])
            ae = abs(mf.e_tot-ref['energy'])
            print(f'{name:17} {ae:.1e} {abs(physical-reported).max():.7f}', end='')
            if verify:
                np.testing.assert_allclose(mf.e_tot, ref['energy'], rtol=0, atol=2e-8)
            if kind != 'spin':
                if verify:
                    np.testing.assert_allclose(physical, reported, rtol=0, atol=1e-6)
                print()
                continue
            ao_abs = epr._origin(mol, dm, np.abs(dms), 'spin')
            if case == 'spin':
                initial, printed = physical, reported
            if verify:
                np.testing.assert_allclose(initial @ r+shift, physical, rtol=0, atol=1e-7)
                np.testing.assert_allclose(ao_abs, reported, rtol=0, atol=1e-6)
            print(f' {abs(ao_abs-reported).max():.1e} {abs(initial @ r+shift-physical).max():.1e}'
                  f' {abs(printed @ r+shift-reported).max():.7f}', flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    args = p.add_mutually_exclusive_group()
    args.add_argument('--write', type=Path)
    args.add_argument('--extract', type=Path)
    args.add_argument('--verify', action='store_true')
    p.add_argument('--data', type=Path, default=DATA)
    opt = p.parse_args()
    if opt.write or opt.extract:
        data = {}
        for molecule in SYSTEMS:
            for case in CASES:
                name = f'{molecule}-{case}'
                inp = deck(molecule, case)
                if opt.write:
                    (opt.write/name).mkdir(parents=True)
                    (opt.write/name/'calc.inp').write_text(inp)
                else:
                    data[name] = extract(opt.extract/name, inp)
        if opt.extract:
            opt.data.write_text(json.dumps(data, indent=1)+'\n')
    else:
        compare(json.loads(opt.data.read_text()), verify=opt.verify)
