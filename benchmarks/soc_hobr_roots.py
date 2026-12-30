"""Check completeness of the HOBr TDHF singlet roots before SOC.

python -m benchmarks.soc_hobr_roots [--extract /path/to/outputs]
The optional directory contains root{3,4,5,6,8,12}/calc.out.
"""
import argparse
import json
from pathlib import Path
import re

import numpy as np

from .soc_response import PATH, reference, soc_td

NAME = 'hobr-hf-rpa-exact'
SIZES = (3, 4, 5, 6, 8, 12)
DATA = PATH.with_name('soc_hobr_roots.json')


def extract(path, deck, n):
    text = path.read_text()
    head, singlets = text.split('RPA EXCITED STATES (SINGLETS)')
    inp = re.findall(r'^\| *\d+> (.*)$', head.split('****END OF INPUT****')[0], re.M)
    if ('Program Version 7.0.0' not in head or text.count('ORCA TERMINATED NORMALLY') != 1
            or text.count('Storing the converged CI vectors') != 2
            or '\n'.join(inp).strip() != deck.replace('NRoots 4', f'NRoots {n}').strip()):
        raise ValueError(f'unexpected input or incomplete job at {path}')
    rows = re.findall(r'^ +E\[ *(\d+)\] = +([-\d.]+)', head, re.M)[-n:]
    e = [float(x) for _, x in rows]
    printed = re.findall(r'^STATE +\d+: +E= +([-\d.]+) au', singlets, re.M)[:n]
    if ([int(i) for i, _ in rows] != list(range(n)) or len(printed) != n or
            max(abs(x-float(y)) for x, y in zip(e, printed)) > 5.01e-7):
        raise ValueError(f'incomplete singlet spectrum at {path}')
    scf = float(re.search(r'Total Energy +: +([-\d.]+) Eh', head)[1])
    res = float(re.findall(r'Maximum residual norm +: +([\d.]+)', head)[-1])
    return dict(scf=scf, residual=res, singlets=e)


def check(deck, table):
    mf = reference(NAME, deck)
    if not mf.converged:
        raise ArithmeticError('unconverged reference')
    td = mf.TDHF()
    o = mf.mol.nelectron//2
    # Build the entire spin-adapted A,B from MO integrals. Independently
    # apply the AO direct response operator to all returned X,Y pairs.
    soc_td._dense(td, o, mf.mol.nao-o, False, max(SIZES), np, 1.e-9)
    xy = np.asarray(td.xy).reshape(len(td.e), -1)
    residuals = np.linalg.norm(td.gen_vind()[0](xy)-td.e[:, None]*xy, axis=1)
    print('Dense TDHF', td.e, 'maximum residual', residuals.max())
    if not np.all(residuals < 1.e-8):
        raise ArithmeticError('AO and MO response operators disagree')
    for n in SIZES:
        row = table[str(n)]
        e = np.asarray(row['singlets'])
        if (e.shape != (n,) or not np.isfinite(e).all() or
                not abs(mf.e_tot-row['scf']) < 1.e-6 or not 0 <= row['residual'] < 1.e-7):
            raise ValueError(f'inconsistent reference for {n} roots')
        err = abs(e[:, None]-td.e)
        match = err.argmin(axis=1)
        print(f'NRoots {n:2d} ORCA residual {row["residual"]:.2e} '
              f'dense indices {match+1} max |difference| {err.min(axis=1).max():.2e}')
        if len(set(match)) != n or err.min(axis=1).max() > 1.e-7:
            raise ArithmeticError(f'unmatched state for {n} roots')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--extract', type=Path)
    args = parser.parse_args()
    deck = json.loads(PATH.read_text())[NAME]['input']
    if args.extract:
        table = {str(n): extract(args.extract/f'root{n}'/'calc.out', deck, n) for n in SIZES}
        DATA.write_text(json.dumps(table, indent=2)+'\n')
    else:
        check(deck, json.loads(DATA.read_text()))
