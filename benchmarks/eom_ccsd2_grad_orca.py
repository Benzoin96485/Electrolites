"""Generate, extract or compare the water EOM-CCSD(2) displacement controls."""
import argparse
import json
from pathlib import Path
import re

import numpy as np

DATA = Path(__file__).with_name('data') / 'eom_ccsd2_grad_orca7.json'
STEPS = (.02, .01, .005)
SECTORS = ('EE', 'IP', 'EA')
MODES = ('orca', 'tol', 'tight', 'dtol', 'opt', 'n6', 'collective', 'both')


def water(h):
    """H1 z displacement h is in bohr, while ORCA xyz is in angstrom."""
    return f"""O 0 0 0
H 0 .757 {.587+h*.529177210903:.14f}
H .015 -.757 .587"""


def cases(folder, mode):
    for h in (0., *STEPS, *(-step for step in STEPS)):
        if mode == 'opt' and h:
            continue
        for sector in SECTORS:
            path = folder/mode/f'{sector}{h:+.5f}'
            inp = f"""! RHF {sector}-EOM-CCSD cc-pVDZ VeryTightSCF NoAutoStart NoSym NoFrozenCore
%mdci
 NRoots 3
 CCSD2 true
 DTol 1e-8
 MaxIter 150
end
* xyz 0 1
{water(h)}
*
"""
            if mode == 'tol':
                inp = inp.replace('%mdci', '%scf TolE 1e-13 end\n%mdci')
            elif mode != 'orca':
                inp = inp.replace('VeryTightSCF', 'VeryTightSCF NoSOSCF NoTRAH')
                inp = inp.replace('%mdci', """%scf
 TolE 1e-12 TolMaxP 1e-10 TolRMSP 1e-11
 TolErr 1e-10 TolG 1e-10 TolX 1e-10
 ConvCheckMode 0 MaxIter 250
end
%mdci""")
            if mode == 'dtol':
                inp = inp.replace('DTol 1e-8', 'DTol 1e-14')
            elif mode == 'opt':
                inp = inp.replace('DTol 1e-8', 'DTol 1e-8\n UseEOMOptD false')
            if mode in ('n6', 'both'):
                inp = inp.replace('NRoots 3', 'NRoots 6')
            if mode in ('collective', 'both'):
                inp = inp.replace('DTol 1e-8', 'DTol 1e-8\n CheckEachRoot false')
            yield sector, h, path, inp


def inputs(folder):
    for mode in MODES:
        for _, _, path, inp in cases(folder, mode):
            path.mkdir(parents=True, exist_ok=False)
            (path/'calc.inp').write_text(inp)


def extract(folder, mode):
    """Recover the first state to 12 decimals from the final energy.

    The printed IROOT has only six decimals. Verify the sum identity
    for every geometry before using the higher precision total.
    """
    rows = {}
    for sector, h, path, inp in cases(folder, mode):
        text = (path/'control.out').read_text()
        echo = re.findall(r'^\|\s+\d+> (.*)$', text, re.MULTILINE)
        if (path/'calc.inp').read_text() != inp or echo[:len(inp.splitlines())] != inp.splitlines():
            raise ValueError(f'input mismatch in {path}')
        flags = ('Program Version 7.0.0', 'RHF CCSD(2)  is done', 'NO frozen core',
                 'The EOM iterations have converged', 'ORCA TERMINATED NORMALLY')
        if not all(flag in text for flag in flags) or 'error termination' in text:
            raise ValueError(f'expected a converged ORCA 7 CCSD(2) solve in {path}')
        w = re.findall(r'^IROOT=\s+(\d+):\s+([-\d.]+) au', text, re.MULTILINE)
        count = int(re.search(r'Number of roots to be optimized\s+\.+\s+(\d+)', text)[1])
        if count < 3 or [int(i) for i, x in w[:count]] != list(range(1, count+1)):
            raise ValueError(f'missing roots in {path}')
        ref = float(re.search(r'E\(TOT\)\s+\.\.\.\s+(-[\d.]+)', text)[1])
        energy = float(re.search(r'FINAL SINGLE POINT ENERGY\s+(-[\d.]+)', text)[1])
        if abs(energy-ref-float(w[0][1])) > 5.01e-7:
            raise ValueError(f'wrong final state in {path}')
        criterion = 'Total+1el-Energy' if mode in ('orca', 'tol') else 'All-Criteria'
        if not re.search(r'ConvCheckMode\s+\.+\s+' + re.escape(criterion), text):
            raise ValueError(f'SCF convergence check differs in {path}')
        check = ('based on maximum residual' if mode in ('collective', 'both')
                 else 'for each root separately')
        if not re.search(r'Convergence check\s+\.+\s+'+check, text):
            raise ValueError(f'EOM convergence check differs in {path}')
        if not re.search(r'Convergence threshold\s+\.+\s+1\.00E-08', text):
            raise ValueError(f'EOM threshold differs in {path}')
        if mode == 'dtol' and 'Setting RTol=1e-8' not in text:
            raise ValueError(f'missing threshold override in {path}')
        delta = float(re.search(r'Last MAX-Density change\s+\.\.\.\s+([-\d.e+]+)', text)[1])
        row = rows.setdefault(h, dict(h=h, mp2=ref, max_delta_density=delta))
        if row['mp2'] != ref or row['max_delta_density'] != delta:
            raise ValueError(f'inconsistent ground-state energy in {path}')
        row[sector] = dict(energy=energy, nroots=count, rhs=[float(x) for _, x in w[:count]])
    return [rows[h] for h in sorted(rows)]


def differences(rows, sector):
    by_h = {row['h']: row for row in rows}

    def energies(h):
        entry = by_h[h]
        return np.array([entry[sector]['energy'], entry['mp2']])

    d = np.array([(energies(h)-energies(-h))/(2*h) for h in STEPS])
    return d, (4*d[1:]-d[:-1])/3


def compare():
    from pyscf import gto, scf
    from electrolites import eom_ccsd2_grad as grad

    history = json.loads(DATA.read_text())
    mol = gto.M(atom=water(0.), basis='cc-pvdz', verbose=0)
    mf = scf.RHF(mol).run(conv_tol=1.e-13, conv_tol_grad=1.e-9)
    for sector in SECTORS:
        result = grad.kernel(mf, sector)
        predicted = np.array([result.gradient[1, 2], result.reference_gradient[1, 2]])
        print(sector, 'analytic state and reference', predicted)
        for mode in MODES:
            rows = history[mode]
            center = next(row for row in rows if not row['h'])
            print(mode, 'energy error', center[sector]['energy']-result.energy)
            if mode == 'opt':
                continue
            d, extrap = differences(rows, sector)
            print('central errors', d-predicted, 'Richardson errors', extrap-predicted)
            if mode == 'both':
                np.testing.assert_allclose(result.energy, center[sector]['energy'],
                                           atol=1.e-7, rtol=0.)
                np.testing.assert_allclose(extrap[-1], predicted, atol=2.e-7, rtol=0.)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    opts = parser.add_mutually_exclusive_group()
    opts.add_argument('--inputs', type=Path)
    opts.add_argument('--extract', type=Path)
    args = parser.parse_args()
    if args.inputs:
        inputs(args.inputs)
    elif args.extract:
        blocks = {m: extract(args.extract, m) for m in MODES}
        print('{\n' + ',\n'.join(
            f'  "{name}": [\n    ' + ',\n    '.join(map(json.dumps, rows)) + '\n  ]'
            for name, rows in blocks.items()) + '\n}')
    else:
        compare()
