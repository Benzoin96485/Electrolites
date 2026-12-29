"""Run, archive and replay independent ORCA 7 DCD-CAS(2) bond scans.

See docs/M5_DCDCAS_GRADIENTS.md. No ORCA installation is needed for replay.
"""
import argparse
import json
from pathlib import Path
import re
import shutil
import subprocess

import numpy as np

DATA = Path(__file__).with_name('data') / 'dcdcas_gradient_orca7.json'
CASES = {'single': (1, True), 'average': (2, True), 'average_full': (2, False)}
CENTER, STEP = 4.4, .01


def deck(nroots, dedicated, radius):
    return f"""! 6-31G VeryTightSCF DCD-CAS(2) NoFrozenCore Bohrs NoRI
%casscf
  nel 2
  norb 2
  mult 1
  nroots {nroots}
  MaxIter 300
  ETol 1e-14
  GTol 1e-9
  CorrOrder 2
  DiffDed {str(dedicated).lower()}
end
* xyz 0 1
 Li 0 0 0
 H 0 0 {radius:.9f}
*
"""


def points():
    for label, (nroots, dedicated) in CASES.items():
        for k in (-2, -1, 0, 1, 2):
            yield label, k, deck(nroots, dedicated, CENTER + k * STEP)


def run(where):
    orca = shutil.which('orca')
    if not orca:
        raise RuntimeError('put orca on PATH for --run')
    where.mkdir()
    for label, k, text in points():
        work = where / f'{label}_{k}'
        work.mkdir()
        (work / 'job.inp').write_text(text)
        with (work / 'job.out').open('w') as out:
            subprocess.run([orca, 'job.inp'], cwd=work, stdout=out, stderr=subprocess.STDOUT,
                           check=True)
        print(work, flush=True)


def extract(path, nroots, dedicated):
    text = path.read_text()
    flag = re.search(r'Difference-dedicated DCD-CAS\(2\)\s+\.{3}\s+(\w+)', text)
    if ('ORCA TERMINATED NORMALLY' not in text or 'Program Version 7.0.0 ' not in text
            or 'THE CAS-SCF GRADIENT HAS CONVERGED' not in text or not flag
            or flag[1] != ('on' if dedicated else 'off')):
        raise ValueError(f'unexpected ORCA version, termination or method in {path}')
    g = float(re.findall(r'\|\|g\|\|\s*=\s*(\S+)', text)[-1])
    if not 0. <= g <= 1.e-8:
        raise ValueError(f'insufficient orbital convergence in {path}')
    root = text.split('DCD-CAS(2) STATES in terms of CASCI states')[1]
    dressed = re.findall(r'ROOT\s+\d+:\s+E=\s+(-[\d.]+)\s+Eh', root)
    if len(dressed) != nroots:
        raise ValueError(f'unexpected number of dressed roots in {path}')
    rows = [list(map(float, dressed))]
    for order in (1, 2):
        section = text.split(f'BIAS-CORRECTED (ORDER {order})')[1].split('\n\n')[0]
        rows.append([float(e) for e in re.findall(r'^\s*\d+:\s+(-[\d.]+)', section, re.M)])
    final = float(re.findall(r'FINAL SINGLE POINT ENERGY\s+(\S+)', text)[-1])
    if any(len(x) != nroots for x in rows) or not abs(np.mean(rows[0]) - final) <= 1.e-9:
        raise ValueError(f'unexpected DCD energy tables in {path}')
    return dict(orbital_norm=g, final=final, energies=rows)


def collect(where):
    scans = {}
    for label, k, text in points():
        path = where / f'{label}_{k}'
        if (path / 'job.inp').read_text() != text:
            raise ValueError(f'unexpected input in {path}')
        if k == -2:
            scans[label] = dict(center_input=deck(*CASES[label], CENTER), points=[])
        scans[label]['points'].append(extract(path / 'job.out', *CASES[label]))
    data = dict(version='7.0.0', r_bohr=CENTER, step_bohr=STEP, scans=scans)
    DATA.write_text(json.dumps(data, indent=2) + '\n')


def load():
    data = json.loads(DATA.read_text())
    if data['version'] != '7.0.0' or data['r_bohr'] != CENTER or data['step_bohr'] != STEP:
        raise ValueError('unexpected ORCA scan metadata')
    return data['scans']


def differences(label, scan):
    if scan['center_input'] != deck(*CASES[label], CENTER):
        raise ValueError('unexpected ORCA input')
    e = np.array([p['energies'] for p in scan['points']])
    if (e.shape != (5, 3, CASES[label][0]) or not np.isfinite(e).all()
            or any(not 0. <= p['orbital_norm'] <= 1.e-8
                   or not abs(np.mean(p['energies'][0]) - p['final']) <= 1.e-9
                   for p in scan['points'])):
        raise ValueError(f'inconsistent ORCA {label} scan')
    e = e[:, :, 0]
    coarse = (e[4] - e[0]) / (4 * STEP)
    fine = (e[3] - e[1]) / (2 * STEP)
    return e[2], coarse, fine, (4*fine - coarse) / 3


def compare(device='cpu'):
    from benchmarks.dcdcas_gradient import reference
    from electrolites.dcdcas_grad import response

    for label, scan in load().items():
        states, dedicated = CASES[label]
        mc = reference(f'Li 0 0 0; H 0 0 {CENTER}', '6-31g', 2, 2, nroots=states)
        energies, coarse, fine, extra = differences(label, scan)
        for order in (0, 1, 2):
            r = response(mc, order=order, difference_dedicated=dedicated, device=device)
            g = r.gradient()[1, 2]
            yield (label, order, r.e_tot - energies[order], g,
                   g - coarse[order], g - fine[order], g - extra[order])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    task = parser.add_mutually_exclusive_group()
    task.add_argument('--run', type=Path, metavar='NEW_DIR')
    task.add_argument('--collect', type=Path, metavar='DIR')
    task.add_argument('--gpu', action='store_true')
    args = parser.parse_args()
    if args.run:
        run(args.run)
    elif args.collect:
        collect(args.collect)
    else:
        print('case order dE analytic dG(0.02) dG(0.01) dG(Richardson)')
        for label, order, *values in compare('gpu' if args.gpu else 'cpu'):
            print(label, order, *(f'{x: .10e}' for x in values))
