"""ORCA PolarAtom probe of the sign of distant pro-atom fractions."""
import argparse
import json
from pathlib import Path
import re

import numpy as np

from benchmarks import hirshfeld_heavy_probes as probes
from benchmarks._orca_property import read_array
from benchmarks.velocity_response import run_orca

DATA = probes.DATA.with_name('atomic_response_tails_orca7.json')
RADII = (7.08, 8.74, 9.86)
WIDTHS = (80, 320, 1280)


def inputs():
    for x, z in (('I', 53), ('Te', 52)):
        for a in WIDTHS:
            lines = ['! RHF def2-SVP NoRI NoCOSX HCore NoAutoStart VeryTightSCF Hirshfeld Bohrs',
                     '%method AngularGrid 3 IntAcc 5.0 Z_Solver DIIS Z_Tol 1e-10 end',
                     '%elprop Polar true PolarAtom true Tol 1e-11 Origin 0.0,0.0,0.0 end',
                     f'* xyz {1+6*(z-28)} 1',
                     f'H 0 0 0 NewGTO S 1 1 {a} 1.0 P 1 1 {a} 1.0 end']
            points = [('H', [0, 0, 1.5])] + [(x, v) for v in np.diag(RADII)]
            for symbol, xyz in points:
                for sign in (1, -1):
                    coords = ' '.join(f'{sign*t:g}' for t in xyz)
                    lines.append(f'{symbol} {coords} NewGTO S 1 1 {a*20} 1.0 end')
            yield f'{x}-{a}', '\n'.join(lines+['*', ''])


def collect(root):
    data = {}
    for key, deck in inputs():
        path = root/key
        out = (path/'s.out').read_text()
        match = re.search(r'\|\|err\|\|_max\s*=\s*(\S+)\s*\(.*?\s3/\s*3 done\)', out)
        if ((path/'s.inp').read_text() != deck or not all(
                s in out for s in ('Program Version 7.0.0', 'SCF CONVERGED AFTER',
                                   'replacing 28 core electrons', 'DIIS EQUATION SOLVER',
                                   'ORCA TERMINATED NORMALLY'))
                or not re.search(r'Number of basis functions\s+\.\.\.\s+12\b', out)
                or not re.search(r'Number of Electrons\s+NEL\s+\.\.\.\.\s+2\b', out)
                or match is None or float(match[1]) > 1.e-10):
            raise ValueError(f'check input, dimensions or convergence at {key}')
        prop = (path/'s.property.txt').read_text()
        data[key] = dict(input=deck, residual=float(match[1]),
                         analytic=read_array(prop, 'rawCartesian', 3, 3).tolist(),
                         atomic=read_array(prop, 'atomicPolarIso', 9, 1).tolist())
    return data


def density(key):
    """Independent 12-AO calculation to check the sign of the response density."""
    from pyscf import gto, scf
    from electrolites._polar_response import density_response

    x, tag = key.split('-')
    a = int(tag)
    charge = 1 + 6*(gto.charge(x)-28)
    atoms = [('H0', [0., 0., 0.])]
    for symbol, pos in [('H', [0., 0., 1.5])] + [(x, v) for v in np.diag(RADII)]:
        atoms.extend((symbol, sign*np.asarray(pos)) for sign in (1., -1.))
    tight = [[0, [20*a, 1.]]]
    mol = gto.M(atom=atoms, unit='bohr', charge=charge, verbose=0, ecp={x: 'def2-svp'},
                basis={'H0': [[0, [a, 1.]], [1, [a, 1.]]], 'H': tight, x: tight})
    mf = scf.RHF(mol).run(init_guess='1e', conv_tol=1.e-13)
    if mol.nao != 12 or mol.nelectron != 2 or not mf.converged:
        raise ValueError('check scalar probe reference')
    r = mol.intor_symmetric('int1e_r', comp=3)
    dm, _ = density_response(mf, r, np, 1.e-14, 80)
    alpha = -np.einsum('ipq,jpq->ij', r, dm)
    # Axis i connects only s and p_i. The two symmetric AO entries are
    # negative. Multiplication by -r_i gives a positive local response.
    pos = np.arange(3)
    coeff = dm[pos, 0, 1+pos].copy()
    dm[pos, 0, 1+pos] = dm[pos, 1+pos, 0] = 0.
    return alpha, coeff, float(abs(dm).max())


def ratios(row):
    pairs = np.asarray(row['atomic'][1:]).reshape(-1, 2).sum(1)
    return pairs[1:]/pairs[0]


def compare(data):
    sample = json.loads(probes.DATA.read_text())
    for symbol, z in (('I', 53), ('Te', 52)):
        values = [ratios(data[f'{symbol}-{a}']) for a in WIDTHS]
        # The sharpest probe loses small terms in the native property table.
        extrapolated = (4*values[1]-values[0])/3
        ref = np.array([sample[str(z)]['ratios'][list(probes.RADII).index(r)] for r in RADII])
        yield symbol, values, extrapolated, ref


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-orca', type=Path)
    parser.add_argument('--collect', type=Path)
    parser.add_argument('--write', type=Path)
    args = parser.parse_args()
    if args.run_orca:
        run_orca(args.run_orca, {k: dict(input=d) for k, d in inputs()})
    root = args.collect or args.run_orca
    data = collect(root) if root else json.loads(DATA.read_text())
    if args.write:
        args.write.write_text(json.dumps(data, indent=2, allow_nan=False)+'\n')
        return
    for key, row in data.items():
        alpha, coeff, other = density(key)
        print(key, 'alpha error', abs(alpha-row['analytic']).max(), 'coeff', coeff, 'other', other)
        print(key, 'relative sum error', sum(row['atomic'])*3/np.trace(row['analytic'])-1.)
    for symbol, values, extrapolated, ref in compare(data):
        print(symbol, values)
        print(symbol, 'extrapolated', extrapolated, 'spin', ref, 'error', abs(extrapolated-ref))


if __name__ == '__main__':
    main()
