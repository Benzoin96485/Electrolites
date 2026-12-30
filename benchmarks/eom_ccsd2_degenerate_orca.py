"""Independent ORCA 7 CCSD(2) energies around the NH3 degeneracies."""
import argparse
import json
from pathlib import Path
import re

import numpy as np
from numpy.testing import assert_allclose

from .eom_degenerate import SHIFTS, directions, geometry
from .eom_ccsd2_h4 import SECTORS

STEP = .002
DATA = Path(__file__).with_name('data') / 'eom_ccsd2_degenerate_orca7.json'


def cases(folder):
    xyz = geometry('nh3').atom_coords()
    for k in SHIFTS:
        positions = xyz+k*STEP*directions('nh3')[1]
        coords = '\n'.join(f'{a} {x:.15f} {y:.15f} {z:.15f}'
                           for a, (x, y, z) in zip('NHHH', positions))
        for sector in SECTORS:
            for root in (2, 3):
                name = f'{sector}_{k}_{root}'
                inp = f"""! RHF {sector}-EOM-CCSD STO-3G Bohrs VeryTightSCF NoSOSCF NoTRAH NoAutoStart NoSym FrozenCore
%scf
 TolE 1e-12 TolMaxP 1e-10 TolRMSP 1e-11
 TolErr 1e-10 TolG 1e-10 TolX 1e-10
 ConvCheckMode 0 MaxIter 250
end
%mdci
 NRoots 6
 IROOT {root}
 CCSD2 true
 DTol 1e-8
 CheckEachRoot false
 MaxIter 150
end
* xyz 0 1
{coords}
*
"""
                yield folder/name, inp, root


def inputs(folder):
    for path, inp, _ in cases(folder):
        path.mkdir(parents=True, exist_ok=False)
        (path/'calc.inp').write_text(inp)


def extract(folder):
    out = {}
    for path, inp, root in cases(folder):
        text = (path/'control.out').read_text()
        echo = re.findall(r'^\|\s+\d+> (.*)$', text, re.MULTILINE)
        if (path/'calc.inp').read_text() != inp or echo[:len(inp.splitlines())] != inp.splitlines():
            raise ValueError(f'input mismatch in {path}')
        flags = ('Program Version 7.0.0', 'RHF CCSD(2)  is done', 'chemical core (2 el)',
                 'based on maximum residual', 'All-Criteria',
                 'The EOM iterations have converged', 'ORCA TERMINATED NORMALLY')
        if not all(flag in text for flag in flags) or 'error termination' in text:
            raise ValueError(f'expected a converged ORCA 7 CCSD(2) solve in {path}')
        w = re.findall(r'^IROOT=\s+(\d+):\s+([-\d.]+) au', text, re.MULTILINE)
        count = int(re.search(r'Number of roots to be optimized\s+\.+\s+(\d+)', text)[1])
        if count < 3 or [int(i) for i, x in w[:count]] != list(range(1, count+1)):
            raise ValueError(f'missing roots in {path}')
        ref = float(re.search(r'E\(TOT\)\s+\.\.\.\s+(-[\d.]+)', text)[1])
        energy = float(re.search(r'FINAL SINGLE POINT ENERGY\s+(-[\d.]+)', text)[1])
        if abs(energy-ref-float(w[root-1][1])) > 5.01e-7:
            raise ValueError(f'wrong final state in {path}')
        out[path.name] = dict(energy=energy, reference=ref, nroots=count,
                              rhs=[float(x) for _, x in w[:count]])
    return out


def compare(rows, backend):
    from .eom_ccsd2_grad import spectrum
    from .eom_ccsd2_degenerate import solve
    from pyscf import scf

    _, results = solve('nh3', False, backend)
    d = directions('nh3')[1]
    displaced = []
    for k in SHIFTS:
        mol = geometry('nh3')
        mol.set_geom_(mol.atom_coords()+k*STEP*d, unit='Bohr')
        mf = scf.RHF(mol).run(conv_tol=1.e-12, conv_tol_grad=1.e-11, max_cycle=150)
        if not mf.converged:
            raise RuntimeError('unconverged displaced RHF')
        displaced.append(spectrum(mf, False, 1))
    for r in results:
        values, dense = [], []
        for k, (ref, op) in zip(SHIFTS, displaced):
            pair = [rows[f'{r.sector}_{k}_{root}'] for root in (2, 3)]
            e = np.sort([item['energy'] for item in pair])
            if np.ptp(e) < 1.e-5 or pair[0]['reference'] != pair[1]['reference']:
                raise ValueError('unresolved roots or inconsistent reference')
            w = np.linalg.eigvals(op[r.sector])
            two = w[np.argsort(w.real)[1:3]]
            if np.max(abs(two.imag)) > 1.e-10:
                raise ValueError('non-real displaced roots')
            dense.append(ref+(two.real if k > 0 else two.real[::-1]))
            values.append(e if k > 0 else e[::-1])
        coarse = (values[3]-values[0])/(4*STEP)
        fine = (values[2]-values[1])/(2*STEP)
        target = r.slopes(d)
        error = (4*fine-coarse)/3-target
        offsets = np.array(values)-dense
        part = (8*(offsets[2]-offsets[1])-(offsets[3]-offsets[0]))/(12*STEP)
        print(r.sector, 'analytic', target, 'errors', coarse-target, fine-target, error)
        print('ORCA minus dense energies', offsets, 'extrapolated derivative', part)
        assert_allclose(error, 0., atol=1.e-6)
        assert_allclose(error-part, 0., atol=2.e-9)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    opts = parser.add_mutually_exclusive_group()
    opts.add_argument('--inputs', type=Path)
    opts.add_argument('--extract', type=Path)
    opts.add_argument('--gpu', action='store_true')
    args = parser.parse_args()
    if args.inputs:
        inputs(args.inputs)
    elif args.extract:
        rows = extract(args.extract)
        print('{\n' + ',\n'.join(f'  "{key}": ' + json.dumps(row)
                                  for key, row in rows.items()) + '\n}')
    else:
        compare(json.loads(DATA.read_text()), 'gpu' if args.gpu else 'cpu')
