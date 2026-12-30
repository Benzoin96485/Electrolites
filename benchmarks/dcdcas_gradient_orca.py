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
THREE_DATA = DATA.with_name('dcdcas_three_orca7.json')
RI_DATA = DATA.with_name('dcdcas_df_orca7.json')
CASES = {'single': (1, True), 'average': (2, True), 'average_full': (2, False)}
THREE = {'three': (3, True), 'three_full': (3, False)}
RI = {'ri': (2, True), 'ri_full': (2, False)}
SPECS = {**CASES, **THREE, **RI}
CENTER, STEP = 4.4, .01


def archive(three=False, ri=False):
    if three and ri:
        raise ValueError('the RI scans average two singlets')
    if ri:
        return RI_DATA, RI
    return (THREE_DATA, THREE) if three else (DATA, CASES)


def deck(nroots, dedicated, radius, ri=False):
    method = 'RIJK def2/JK' if ri else 'NoRI'
    aux = '%basis\n AuxC "def2/JK"\nend\n' if ri else ''
    trafo = '\n  TrafoStep RI\n  DCD_RITrafo true' if ri else ''
    return f"""! 6-31G VeryTightSCF DCD-CAS(2) NoFrozenCore Bohrs {method}
{aux}%casscf{trafo}
  nel 2
  norb 2
  mult 1
  nroots {nroots}
  MaxIter 300
  ETol {'1e-18' if ri else '1e-14'}
  GTol 1e-9
  CorrOrder 2
  DiffDed {str(dedicated).lower()}
end
* xyz 0 1
 Li 0 0 0
 H 0 0 {radius:.9f}
*
"""


def points(three=False, ri=False):
    for label, (nroots, dedicated) in archive(three, ri)[1].items():
        for k in (-2, -1, 0, 1, 2):
            yield label, k, deck(nroots, dedicated, CENTER + k * STEP, ri)


def run(where, three=False, ri=False):
    orca = shutil.which('orca')
    if not orca:
        raise RuntimeError('put orca on PATH for --run')
    where.mkdir()
    for label, k, text in points(three, ri):
        work = where / f'{label}_{k}'
        work.mkdir()
        (work / 'job.inp').write_text(text)
        with (work / 'job.out').open('w') as out:
            subprocess.run([orca, 'job.inp'], cwd=work, stdout=out, stderr=subprocess.STDOUT,
                           check=True)
        print(work, flush=True)


def extract(path, nroots, dedicated, ri=False):
    text = path.read_text()
    flag = re.search(r'Difference-dedicated DCD-CAS\(2\)\s+\.{3}\s+(\w+)', text)
    if ('ORCA TERMINATED NORMALLY' not in text or 'Program Version 7.0.0 ' not in text
            or 'THE CAS-SCF GRADIENT HAS CONVERGED' not in text or not flag
            or flag[1] != ('on' if dedicated else 'off')):
        raise ValueError(f'unexpected ORCA version, termination or method in {path}')
    g = float(re.findall(r'\|\|g\|\|\s*=\s*(\S+)', text)[-1])
    if not 0. <= g <= 1.e-8:
        raise ValueError(f'insufficient orbital convergence in {path}')
    if ri:
        checks = (r'RI-JK approximation\s+\.{3}\s+on', r'RI approximation\s+\.{3}\s+on',
                  r'SHARK RI integral transformation done', r'Aux-JK\s+\.{3}\s+69\b',
                  r'Aux-C\s+\.{3}\s+69\b')
        if any(not re.search(pattern, text) for pattern in checks):
            raise ValueError(f'unexpected fitting options in {path}')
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


def collect(where, three=False, ri=False):
    scans = {}
    for label, k, text in points(three, ri):
        path = where / f'{label}_{k}'
        if (path / 'job.inp').read_text() != text:
            raise ValueError(f'unexpected input in {path}')
        if k == -2:
            scans[label] = dict(center_input=deck(*SPECS[label], CENTER, ri), points=[])
        scans[label]['points'].append(extract(path / 'job.out', *SPECS[label], ri))
    data = dict(version='7.0.0', r_bohr=CENTER, step_bohr=STEP, scans=scans)
    archive(three, ri)[0].write_text(json.dumps(data, indent=2) + '\n')


def load(three=False, ri=False):
    path, specs = archive(three, ri)
    data = json.loads(path.read_text())
    if data['version'] != '7.0.0' or data['r_bohr'] != CENTER or data['step_bohr'] != STEP:
        raise ValueError('unexpected ORCA scan metadata')
    if data['scans'].keys() != specs.keys():
        raise ValueError('unexpected or incomplete set of ORCA scans')
    return data['scans']


def differences(label, scan, root=0):
    if scan['center_input'] != deck(*SPECS[label], CENTER, label in RI):
        raise ValueError('unexpected ORCA input')
    e = np.array([p['energies'] for p in scan['points']])
    if (e.shape != (5, 3, SPECS[label][0]) or not np.isfinite(e).all()
            or any(not 0. <= p['orbital_norm'] <= 1.e-8
                   or not abs(np.mean(p['energies'][0]) - p['final']) <= 1.e-9
                   for p in scan['points'])):
        raise ValueError(f'inconsistent ORCA {label} scan')
    if not 0 <= root < e.shape[-1]:
        raise ValueError('root not printed in this scan')
    e = e[:, :, root]
    coarse = (e[4] - e[0]) / (4 * STEP)
    fine = (e[3] - e[1]) / (2 * STEP)
    return e[2], coarse, fine, (4*fine - coarse) / 3


def compare(device='cpu', root=0, three=False, ri=False):
    from benchmarks.dcdcas_gradient import reference
    from electrolites.dcdcas_grad import response

    if not 0 <= root < (3 if three else 2):
        raise ValueError('root not present in the requested archive')
    for label, scan in load(three, ri).items():
        states, dedicated = SPECS[label]
        if root >= states:
            continue
        mc = reference(f'Li 0 0 0; H 0 0 {CENTER}', '6-31g', 2, 2, nroots=states,
                       auxbasis='def2-universal-jkfit' if ri else None, refine=ri)
        energies, coarse, fine, extra = differences(label, scan, root)
        for order in (0, 1, 2):
            r = response(mc, root=root, order=order, difference_dedicated=dedicated,
                         density_fit=mc.with_df if ri else None, device=device)
            g = r.gradient()[1, 2]
            yield (label, order, r.e_tot - energies[order], g,
                   g - coarse[order], g - fine[order], g - extra[order])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    task = parser.add_mutually_exclusive_group()
    task.add_argument('--run', type=Path, metavar='NEW_DIR')
    task.add_argument('--collect', type=Path, metavar='DIR')
    task.add_argument('--gpu', action='store_true')
    series = parser.add_mutually_exclusive_group()
    series.add_argument('--three', action='store_true', help='use three equally weighted roots')
    series.add_argument('--ri', action='store_true', help='fit with def2/JK for two roots')
    parser.add_argument('--root', type=int, default=0, help='zero-based dressed root for replay')
    args = parser.parse_args()
    if args.run:
        run(args.run, args.three, args.ri)
    elif args.collect:
        collect(args.collect, args.three, args.ri)
    else:
        print('case order dE analytic dG(0.02) dG(0.01) dG(Richardson)')
        for label, order, *values in compare('gpu' if args.gpu else 'cpu', args.root,
                                              args.three, args.ri):
            print(label, order, *(f'{x: .10e}' for x in values))
