"""Track both CAS-srDFT state energies in ORCA 7.0.0 at five bond lengths."""
import argparse
import json
from pathlib import Path
import re

import numpy as np
from pyscf.dft import libxc
from pyscf.lib.parameters import BOHR

from benchmarks.cas_srdft_roots import energies, response, solve
from benchmarks.ct_mcpdft_ri_orca import execute

DATA = Path(__file__).with_name('data') / 'cas_srdft_roots_orca7.json'
METHODS = ('srLDA', 'srPBE', 'srPBE0', 'CI-srLDA', 'CI-srPBE', 'CI-srPBE0')
STEP = .01


def deck(name, k):
    return f"""! TRAH NoRI 6-31G VeryTightSCF {name} NoAutoStart NoFrozenCore RefGrid Bohrs
%basis
 AuxJ "def2/JK"
 AuxJK "def2/JK"
 AuxC "def2/JK"
end
%method
 RangeSepMu 0.4
end
%casscf
 nel 2
 norb 2
 mult 1
 nroots 2
 etol 1e-16
 gtol 1e-9
 maxiter 300
end
* xyz 0 1
 Li 0 0 0
 H 0 0 {3.0+k*STEP:.9f}
*
"""


def run(path, name, k):
    execute(path / f'{name}_{k}', deck(name, k))


def extract(path, name, k):
    folder = path / f'{name}_{k}'
    return extract_point(folder, name, deck(name, k), 'EXACT')


def extract_point(folder, name, expected, algorithm):
    raw = (folder/'job.out').read_text()
    text = re.sub(r' +', ' ', raw)
    key = name.removeprefix('CI-')
    linear = name != key
    hf = 25 if key.endswith('0') else 0
    xc = key.removesuffix('0')
    checks = [
        'Program Version 7.0.0 ', 'ORCA TERMINATED NORMALLY',
        'CASSCF CONVERGED AFTER', 'Algorithm ... '+algorithm, 'Algorithm ... TRAH',
        'AngularGrid ... 7 ', 'final CI ... lr-CAS / sr-DFT',
        'Range separation parameter mu (erf(mu*r12)/r12) ... 0.400000',
        'solve Eqs. variationally ... on', 'final energy evaluation with OTPD ... off',
        'ROOT=0 WEIGHT= 0.500000', 'ROOT=1 WEIGHT= 0.500000',
        f'exchange DFT functional ... {xc}', f'correlation DFT functional ... {xc}',
        f'percentage of HF exchange ... {hf:.5f}',
        f'percentage of exchange functional ... {100-hf:.5f}',
        'percentage of correlation functional ... 100.00000',
        'CI states using the linearized model ... ' + ('on' if linear else 'off'),
    ]
    if ((folder/'job.inp').read_text() != expected
            or any(c not in text for c in checks)
            or ('Solve final CI-DFT eigenvalue equations' in text) != linear):
        raise ValueError(f'failed or different ORCA calculation at {folder}')
    section = text.split('lr-CAS / sr-DFT STATES FOR BLOCK 0 MULT= 1 NROOTS= 2')[1]
    roots = re.findall(r'ROOT (\d+): E= (-[\d.]+) Eh', section)
    if [k for k, _ in roots] != ['0', '1']:
        raise ValueError(f'missing or ambiguous state table at {folder}')
    total = float(re.findall(r'FINAL SINGLE POINT ENERGY (-[\d.]+)', text)[-1])
    energy, residual = re.findall(r'(-\d+\.\d+) ([\d.e+-]+) .*?\([^)]*MAcro\)', text)[-1]
    if not (abs(float(energy)-total) < 1.e-9 and 0. <= float(residual) < 1.e-8):
        raise ValueError(f'nonstationary or inconsistent energy at {folder}')
    return dict(average=total, orbital_residual=float(residual),
                roots=[float(v) for _, v in roots])


def load():
    data = json.loads(DATA.read_text())
    if data['version'] != '7.0.0' or data['step_bohr'] != STEP or set(data['probes']) != set(METHODS):
        raise ValueError('unexpected archive metadata')
    for name, record in data['probes'].items():
        pts = record['points']
        if (record['center'] != deck(name, 0) or len(pts) != 5
                or any(len(p['roots']) != 2 or not 0. <= p['orbital_residual'] < 1.e-8
                       or not np.isfinite([*p['roots'], p['average']]).all() for p in pts)):
            raise ValueError(f'inconsistent CAS-srDFT archive for {name}')
        if name.startswith('CI-'):
            for point, ss in zip(pts, data['probes'][name[3:]]['points']):
                if (abs(point['average']-ss['average']) > 1.e-9
                        or abs(np.mean(point['roots'])-point['average']) > 1.e-9):
                    raise ValueError('inconsistent weighted linearized energies')
    return data['probes']


def printed_exchange(sr):
    """Change the GWS exchange coefficient for this benchmark fit only."""
    key = 'GGA_X_PBE_ERF_GWS'
    name = f'ROOT_TEST_{key}_{sr.mu!r}'
    if name not in libxc._CUSTOM_FUNC_R:
        libxc.register_custom_functional_(
            name, key, ext_params={libxc.XC_CODES[key]: (.804, .21951, 19., sr.mu)})
    sr.functional.codes[0] = name


def reference(xc, level=4, rounded=False, auxbasis=None):
    shift = np.zeros((2, 3))
    shift[1, 2] = 3.-1.55/BOHR
    return solve('lih', xc, (.5, .5), exchange='spinfree', delta=shift, auxbasis=auxbasis,
                 correlation='VWN5' if xc == 'srLDA' else 'PW92', level=level,
                 configure=printed_exchange if rounded else None)


def slopes(points):
    v = np.array([p['roots'] for p in points])
    coarse, fine = (v[4]-v[0])/(4*STEP), (v[3]-v[1])/(2*STEP)
    return np.array([coarse, fine, (4*fine-coarse)/3.])


def compare(xc, level=4, rounded=False):
    archive = load()
    sr = reference(xc, level, rounded)
    for k, (method, kind) in enumerate([(xc, 'ss'), ('CI-'+xc, 'linearized')]):
        points = archive[method]['points']
        g = np.array([response(sr, i, kind=kind).gradient([1])[0, 2] for i in (0, 1)])
        yield (method, sr.e_tot-points[2]['average'], energies(sr)[k]-points[2]['roots'],
               g, g-slopes(points))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    tasks = p.add_mutually_exclusive_group()
    tasks.add_argument('--run', type=Path)
    tasks.add_argument('--collect', type=Path)
    p.add_argument('--level', type=int, default=4)
    p.add_argument('--rounded', action='store_true')
    options = p.parse_args()
    if options.run:
        options.run.mkdir()
        for label in METHODS:
            for i in range(-2, 3):
                run(options.run, label, i)
    elif options.collect:
        records = {m: dict(center=deck(m, 0), points=[extract(options.collect, m, i)
                                                       for i in range(-2, 3)]) for m in METHODS}
        DATA.write_text(json.dumps(dict(version='7.0.0', step_bohr=STEP, probes=records),
                                   indent=2)+'\n')
        load()
    else:
        for label in METHODS[:3]:
            if options.rounded and label == 'srLDA':
                continue
            for row in compare(label, options.level, options.rounded):
                print(*row, flush=True)
