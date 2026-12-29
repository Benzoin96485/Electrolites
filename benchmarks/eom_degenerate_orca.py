"""ORCA 7.0.0 isolated branches on either side of a C3v NH3 degeneracy."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import re
import subprocess

import numpy as np

from benchmarks.eom_degenerate import NH3, SHIFTS, calculate, directions, energies, geometry, reference


DATA = Path(__file__).with_name('data') / 'eom_degenerate_orca7.json'
STEP = .002


def jobs():
    for sector in ('EE', 'IP', 'EA'):
        for k in SHIFTS:
            for root in (2, 3):
                yield sector, k, root


def _input(sector, k, root):
    xyz = geometry('nh3').atom_coords() + STEP*k*directions('nh3')[1]
    coords = '\n'.join(f'{a} {x:.15f} {y:.15f} {z:.15f}' for a, (x, y, z) in zip('NHHH', xyz))
    if sector == 'EE':
        method = 'AUTOCI-EOM-CCSD EnGrad'
        block = f"""%autoci
 STol = 1e-10
 NRoots = 3
 IRoot = {root}
 EOMCC_RTol = 1e-9
 MaxIter = 120
end
%method Z_Tol = 1e-9 end"""
    else:
        method = sector + '-EOM-CCSD'
        block = f'%mdci NRoots 3 IROOT {root} STol 1e-11 DTol 1e-9 CheckEachRoot true end'
    return f"""! RHF STO-3G {method} Bohrs VeryTightSCF NoSOSCF NoTRAH NoRI NoAutoStart NoSym NoFrozenCore
%maxcore 1600
%scf
  TolE 1e-12 TolMaxP 1e-10 TolRMSP 1e-11
  TolErr 1e-10 TolG 1e-10 TolX 1e-10
  ConvCheckMode 0 MaxIter 250
end
{block}
* xyz 0 1
{coords}
*
"""


def _key(job):
    return '_'.join(map(str, job))


def generate(folder, orca, workers):
    folder.mkdir(exist_ok=True, parents=True)

    def one(job):
        d = folder / _key(job)
        inp = _input(*job)
        if d.exists():
            if (d / 'calc.inp').read_text() != inp or 'ORCA TERMINATED NORMALLY' not in (
                    d / 'calc.out').read_text():
                raise RuntimeError(f'check incomplete or changed job {d}')
            return
        d.mkdir()
        (d / 'calc.inp').write_text(inp)
        with (d / 'calc.out').open('w') as f:
            p = subprocess.run([str(orca.resolve()), 'calc.inp'], cwd=d, stdout=f,
                               stderr=subprocess.STDOUT, check=False)
        print(_key(job), p.returncode, flush=True)
        return p.returncode

    with ThreadPoolExecutor(max_workers=workers) as pool:
        codes = list(pool.map(one, jobs()))
    if any(codes):
        raise RuntimeError('one or more ORCA calculations failed')


def _read(text, sector, root):
    if ('Program Version 7.0.0' not in text or 'ORCA TERMINATED NORMALLY' not in text
            or re.search(r'\bnan\b', text, re.I)):
        raise ValueError('expected a finite ORCA 7.0.0 result')
    final = float(re.search(r'FINAL SINGLE POINT ENERGY\s+([-\d.]+)', text)[1])
    if sector != 'EE':
        if 'EOM iterations have converged' not in text:
            raise ValueError('unconverged charged control')
        w = np.array(re.findall(r'^IROOT=\s+\d+:\s+([-\d.]+) au', text, re.M), float)
        base = float(re.search(r'^E\(TOT\)\s+\.\.\.\s+([-\d.]+)', text, re.M)[1])
        if w.size != 3 or abs(final - base - w[root-1]) > 5.1e-7:
            raise ValueError('wrong charged state')
        return dict(energy=final, omega=final-base)

    needed = ('EOM-CCSD converged', 'EOM-CCSD LHS converged', 'Z-vector equation converged',
              'CARTESIAN GRADIENT (ANALYTIC)')
    current = int(re.search(r'Current IROOT is\s*\.\.\.\s*(\d+)', text)[1])
    if current != root or not all(t in text for t in needed):
        raise ValueError('incorrect EE root or incomplete gradient')
    pairs = np.array(re.findall(
        r'Total energy:\s*([-\d.]+) au\s+Excitation energy:\s*([-\d.]+) au', text), float)
    if pairs.shape != (6, 2) or abs(pairs[:3]-pairs[3:]).max() > 1e-7:
        raise ValueError('inconsistent EE roots')
    lines = text.split('CARTESIAN GRADIENT (ANALYTIC)')[1].splitlines()
    g = np.array([line.split()[1:] for line in lines[2:6]], dtype=float)
    if g.shape != (4, 3) or not np.isfinite(g).all():
        raise ValueError('unexpected gradient shape')
    # The footer can show the first state even when a different IRoot
    # was differentiated. Keep both reported values to make this auditable.
    return dict(energy=pairs[root-1, 0], omega=pairs[root-1, 1], gradient=g.tolist(),
                current=current, first=pairs[0, 0], final=final)


def extract(folder):
    rows = {}
    for job in jobs():
        name = _key(job)
        d = folder / name
        if (d / 'calc.inp').read_text() != _input(*job):
            raise ValueError(f'changed ORCA input {name}')
        try:
            row = _read((d / 'calc.out').read_text(), job[0], job[2])
            if job[0] == 'EE':
                raw = (d / 'calc.engrad').read_text().splitlines()
                vals = [float(y) for x in raw if not x.lstrip().startswith('#')
                        for y in x.split()]
                if vals[0] != 4:
                    raise ValueError('unexpected .engrad atom count')
                g = np.reshape(vals[2:14], (4, 3))
                np.testing.assert_allclose(g, row['gradient'], atol=5.1e-10, rtol=0)
                prop = (d / 'calc.property.txt').read_text()
                value = re.search(r'&FinalEnergy\s+\[.*?\]\s+([-.0-9eE+]+)', prop)[1]
                row.update(engrad_energy=vals[1], engrad_gradient=g.tolist(),
                           property_final=float(value))
            rows[name] = row
        except Exception as exc:
            raise ValueError(f'bad output {name}') from exc
    return dict(program='ORCA 7.0.0', step_bohr=STEP, direction=directions('nh3')[1].tolist(),
                rows=rows)


def check(data):
    a = reference('nh3')
    d = np.array(data['direction'])
    h = data['step_bohr']
    for state in NH3[:3]:
        sector = state[0]
        r = calculate(a, state)
        points = []
        for k in SHIFTS:
            rows = [data['rows'][_key((sector, k, i))] for i in (2, 3)]
            rows.sort(key=lambda e: e['energy'], reverse=k < 0)
            if abs(rows[1]['energy'] - rows[0]['energy']) < 1e-5:
                raise ValueError('the displaced ORCA roots are not resolved')
            points.append(rows)
        pred = np.array([r.slopes(d), r.slopes(d, relative=True)])
        y = np.array([[[q[key] for q in rows] for rows in points] for key in ('energy', 'omega')])
        coarse, fine = (y[:, 3]-y[:, 0])/(4*h), (y[:, 2]-y[:, 1])/(2*h)
        ext = (4*fine-coarse)/3
        print(sector, 'slope errors 2h h extrapolated',
              *(np.max(abs(t-pred)) for t in (coarse, fine, ext)), flush=True)
        np.testing.assert_allclose(ext, pred, atol=5e-7, rtol=0)
        if sector == 'EE':
            g = np.array([[q['engrad_gradient'] for q in rows] for rows in points])
            coarse, fine = (g[0]+g[3])/2, (g[1]+g[2])/2
            ext = (4*fine-coarse)/3
            pred = r.branch_gradients(d)
            print(sector, 'branch gradient errors 2h h extrapolated',
                  *(np.max(abs(t-pred)) for t in (coarse, fine, ext)), flush=True)
            np.testing.assert_allclose(ext, pred, atol=5e-8, rtol=0)
            # Independent state-1 energies identify the energy field in
            # the ORCA .engrad files, regardless of the gradient label.
            stencil = np.array([1, -8, 8, -1])/(12*h)
            totals = [[q['engrad_energy'] for q in rows] for rows in points]
            slope = stencil @ totals
            root = ('EE', 0, 1, None, None)
            first = [energies(reference('nh3', step=h*k*d), root).sum() for k in SHIFTS]
            print(sector, '.engrad energy slopes', slope, 'independent root 1',
                  stencil @ first, 'gradient limits', np.einsum('kax,ax->k', ext, d), flush=True)
            np.testing.assert_allclose(slope, stencil @ first, atol=5e-8, rtol=0)
            assert min(abs(slope - r.slopes(d))) > .09


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument('--generate', type=Path)
    mode.add_argument('--extract', type=Path)
    p.add_argument('--orca', type=Path)
    p.add_argument('--jobs', type=int, default=1)
    args = p.parse_args()
    if args.generate:
        if not args.orca or not args.orca.is_file():
            p.error('--generate requires an ORCA executable via --orca')
        generate(args.generate, args.orca, args.jobs)
    elif args.extract:
        print(json.dumps(extract(args.extract), indent=2))
    else:
        check(json.loads(DATA.read_text()))
