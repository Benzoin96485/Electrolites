"""Independent ORCA 7 KS-3c force constants and dipole derivatives.

    python -m benchmarks.composite_3c_hessian_orca --run DIR --orca /path/to/orca --jobs 2
    python -m benchmarks.composite_3c_hessian_orca --collect DIR --data OUTPUT.json
    python -m benchmarks.composite_3c_hessian_orca --grid 100 434
"""
import argparse
import json
from pathlib import Path
import re

import numpy as np
from pyscf import gto
from pyscf.data.nist import BOHR

from benchmarks.composite_3c import deck, parse
from benchmarks.composite_3c_gradient import read
from benchmarks.composite_3c_hessian import MOLECULES, solve
from benchmarks.minix_ecp_fd import run, TIGHT
from benchmarks.vibrations import hessian_data
from electrolites import composite_3c_hessian as hess
from electrolites.composite_3c import corrections

DATA = Path(__file__).with_name('data')/'composite_3c_hessian_orca7.json'
METHODS = dict(water='B3LYP-3c', nh2='PBEh-3c', agh='B3LYP-3c')
STEPS = (-4, -2, -1, 1, 2, 4)


def tasks():
    for name, method in METHODS.items():
        atoms, spin = MOLECULES[name]
        pre = re.sub(r'%scf .*?end', TIGHT, deck(method, atoms, 0, spin))
        pre = pre.replace('! ', '! NoAutoStart NoSOSCF ')
        yield name, 'freq', pre.replace('! ', '! Freq ', 1)
        coords = gto.format_atom(atoms, unit='Angstrom')
        for m in STEPS:
            rows = []
            for i, (sym, (x, y, z)) in enumerate(coords):
                if i == len(coords)-1:
                    z += m*.001
                rows.append(f'{sym} {x*BOHR:.14f} {y*BOHR:.14f} {z*BOHR:.14f}')
            txt = pre.split('* xyz')[0]+f'* xyz 0 {spin+1}\n'+'\n'.join(rows)+'\n*\n'
            yield name, f'{m:+d}', txt.replace('! ', '! EnGrad ', 1)


def components(output, inp, name):
    """Keep native SCF and gCP printouts separate from the smooth model control."""
    geometry = '; '.join(inp.split('* xyz')[1].splitlines()[1:-1])
    mol = gto.M(atom=geometry, basis={'default': [[0, [1., 1.]]]},
                spin=MOLECULES[name][1], verbose=0)
    model = corrections(mol, METHODS[name])
    return dict(scf=float(re.findall(r'Total Energy\s*:\s*(-?[\d.]+) Eh', output)[-1]),
                gcp=float(re.findall(r'Egcp:\s+(-?[\d.]+)', output)[-1]),
                model_gcp=model['gcp'], model_d3=model['d3'])


def collect(root):
    data = {}
    for name, tag, inp in tasks():
        folder = root/name/tag
        if (folder/'calc.inp').read_text() != inp:
            raise ValueError(f'input mismatch in {folder}')
        output = (folder/'calc.out').read_text()
        parts = components(output, inp, name)
        if tag == 'freq':
            if not re.search(r'Program Version\s+7\.0\.0\b', output) or 'GCP-Hessian' not in output:
                raise ValueError(f'unexpected Hessian calculation in {folder}')
            path = folder/'calc.hess'
            text = path.read_text()

            def rows(section):
                return text.split('$'+section+'\n')[1].split('\n\n')[0].splitlines()[1:]

            row = data[name] = hessian_data(path, inp, rows)
            xyz = gto.format_atom(MOLECULES[name][0])
            expected = np.array([r for sym, r in xyz])
            actual = np.array(row['bohr'])
            # The native Hessian file may translate to the center of mass.
            if row['atoms'] != [sym for sym, r in xyz]:
                raise ValueError(f'atom mismatch in {folder}')
            np.testing.assert_allclose(actual-actual[0], expected-expected[0], atol=1.e-7, rtol=0)
            row.update(energy=parse(folder/'calc.out')['total'], **parts,
                       dipole=[list(map(float, line.split())) for line in rows('dipole_derivatives')],
                       intensity=[float(line.split()[2]) for line in rows('ir_spectrum')], scans={})
        else:
            geometry = '; '.join(inp.split('* xyz')[1].splitlines()[1:-1])
            point = read(folder, METHODS[name], (geometry, None, None))
            data[name]['scans'][tag] = dict(energy=point['total'], gradient=point['gradient'], **parts)
    return dict(program='ORCA 7.0.0', units='Eh, bohr, e, amu, cm^-1, km/mol', rows=data)


def native(row):
    n = len(row['atoms'])
    upper = [v for values in row['hessian_upper'] for v in values]
    h = np.zeros((3*n, 3*n))
    h[np.triu_indices(len(h))] = upper
    h = h+h.T-np.diag(h.diagonal())
    return h.reshape(n, 3, n, 3).transpose(0, 2, 1, 3)


def checks(row, h):
    """Differentiate all native gradient components and the total energy."""
    e = {int(k): r['energy']-row['energy'] for k, r in row['scans'].items()}
    g = {int(k): np.asarray(r['gradient']) for k, r in row['scans'].items()}
    for m in (2, 1):
        step = m*.001
        first = (8*(g[m]-g[-m])-(g[2*m]-g[-2*m]))/(12*step)
        second = (16*(e[m]+e[-m])-(e[2*m]+e[-2*m]))/(12*step**2)
        yield dict(step=step, gradient=float(abs(h[-1, :, 2]-first).max()),
                   energy=float(abs(h[-1, -1, 2, 2]-second)))


def precision(row):
    """Replace just the printed ten-place gCP contribution in a diagnostic."""
    samples = {0: row, **{int(k): v for k, v in row['scans'].items()}}
    rest = [v['energy']-v['scf']-v['gcp']-v['model_d3'] for v in samples.values()]
    target = float(native(row)[-1, -1, 2, 2])
    differences = []
    for m in (2, 1):
        def second(key):
            def diff(i):
                return samples[i][key]-row[key]
            return (16*(diff(m)+diff(-m))-(diff(2*m)+diff(-2*m)))/(12*(m*.001)**2)
        raw = second('energy')-target
        correction = second('model_gcp')-second('gcp')
        differences.append(dict(step=m*.001, raw=raw, correction=correction, smooth=raw+correction))
    return dict(remainder_span=float(np.ptp(rest)), differences=differences)


def compare(name, row, grid):
    mf = solve(name, METHODS[name], level=grid)
    ref = native(row)
    r = hess.vibrational(mf, mass=row['mass'])
    m, h = r['modes'], r['hessian']
    n = len(m['frequency'])
    return dict(energy=float(mf.e_tot-row['energy']), hessian=float(abs(h-ref).max()),
                dipole=float(abs(r['dipole_derivative'].reshape(-1, 3)-row['dipole']).max()),
                freq=float(abs(m['frequency']-row['frequency'][-n:]).max()),
                ir=float(abs(m['ir_intensity']-row['intensity'][-n:]).max()),
                analytic=list(checks(row, ref)), moving=list(checks(row, h)))


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    source = cli.add_mutually_exclusive_group()
    source.add_argument('--run', type=Path)
    source.add_argument('--collect', type=Path)
    source.add_argument('--precision', action='store_true')
    cli.add_argument('--orca', type=Path)
    cli.add_argument('--jobs', type=int, default=1)
    cli.add_argument('--data', type=Path, default=DATA)
    cli.add_argument('--grid', type=int, nargs=2, default=(100, 434))
    opts = cli.parse_args()
    if opts.run:
        if opts.orca is None:
            cli.error('--run requires --orca')
        run(opts.run, opts.orca, opts.jobs, tasks=tasks())
    if opts.run or opts.collect:
        data = collect(opts.run or opts.collect)
        opts.data.write_text(json.dumps(data, allow_nan=False, indent=1)+'\n')
    else:
        for key, row in json.loads(opts.data.read_text())['rows'].items():
            print(key, precision(row) if opts.precision else compare(key, row, tuple(opts.grid)),
                  flush=True)
