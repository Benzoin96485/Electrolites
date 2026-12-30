"""Rebuild the small ORCA 7 property benchmarks, including the NH2 g-origin control.

python -m benchmarks.vibrational_average_orca --run /scratch/new-directory
python -m benchmarks.vibrational_average_orca --extract /scratch/new-directory > data.json
python -m benchmarks.vibrational_average_orca --verify
"""
import argparse
import json
import os
from pathlib import Path
import re
import shutil
import subprocess

import numpy as np
from pyscf import gto, scf

from benchmarks._orca_property import read_array
from benchmarks.epr_response import screened_gauge
from electrolites import epr_response as epr

DATA = Path(__file__).with_name('data')/'vibrational_average_orca7.json'
GEOMETRY = {
    'h2o': """O 0.00000000000000 0.06256176106279 0.06256176106280
H 0.00000000000000 -0.06185639479702 0.99929463373422
H 0.00000000000000 0.99929463373424 -0.06185639479703""",
    'nh2': """N 0.00312611577632 0.00395297373474 0.00000000000000
H 1.01930353842041 0.00049997276783 0.00000000000000
H -0.23400058507735 0.99208221922117 0.00000000000000""",
}
STEPS = (.05, .025)
G_STEPS = (.1, .05, .025, .0125)
ORIGINS = ('CenterOfSpinDens', 'CenterOfNucCharge')


def deck(name, step, prop='ff', *, strict=False, origin=None, omit=False):
    """Two manual geometries in angstrom. All g scans reuse the same force field."""
    uhf = name == 'nh2'
    method = 'UHF' if uhf else 'RHF'
    opts = ' NMR' if not uhf and prop != 'ff' else ''
    if strict and prop == 'Atensor':
        opts += ' NoSOSCF'
    text = f'! {method} def2-SVP ExtremeSCF{opts}\n%method Z_Tol 1e-12 end\n%maxcore 1800\n'
    if strict and prop == 'Atensor':
        text += ('%scf ConvCheckMode 0 TolE 1e-11 TolG 1e-11 TolX 1e-11 TolMaxP 1e-10 '
                 'TolRMSP 1e-11 TolErr 1e-11 MaxIter 200 end\n')
    if prop != 'ff':
        text += '%geom inhess read inhessname "ff.hess" end\n'
    field_step = .05 if origin else step
    avg = '' if prop == 'ff' else f'AvgProp {prop}'
    text += (f'%vpt2 VPT2 On AnharmDisp {field_step} PropDisp {step} '
             f'HessianCutoff 1e-14 {avg} end\n* xyz 0 {1+int(uhf)}\n{GEOMETRY[name]}\n*\n')
    if prop == 'Atensor':
        text += '%eprnmr\n Nuclei = all N { aiso, adip }\n Nuclei = all H { aiso, adip }\nend\n'
    elif prop == 'JCOUPLING':
        text += '%eprnmr\n Tol 1e-10\n Nuclei = all H {ssfc}\nend\n'
    elif prop == 'NMR' and strict:
        text += '%eprnmr tol 1e-11 end\n'
    elif prop == 'Gtensor' and not omit:
        controls = f'tol 1e-11 Ori {origin} ' if origin else ''
        text += f'%eprnmr {controls}gtensor true end\n'
    return text


def _steps():
    for step in STEPS:
        for name, prop in (('h2o', 'NMR'), ('nh2', 'Atensor')):
            base = f'{name}-{step}'
            other = 'Gtensor' if name == 'nh2' else 'JCOUPLING'
            for k in ('ff', prop, other):
                yield base, None, name, step, k, {}
            yield f'strict-{prop}-{step}', base, name, step, prop, dict(strict=True)
    for step in G_STEPS:
        for origin in ORIGINS:
            yield f'g-{origin}-{step}', 'nh2-0.05', 'nh2', step, 'Gtensor', dict(origin=origin)


def run(root):
    exe = Path(os.environ['ORCA_PATH'])/'orca'
    root.mkdir(parents=True, exist_ok=False)
    for label, base, name, step, prop, kw in _steps():
        path = root/label
        path.mkdir(exist_ok=True)
        if base:
            for f in ('ff.hess', 'ff.vpt2'):
                shutil.copy2(root/base/f, path/f)
        (path/(prop+'.inp')).write_text(deck(name, step, prop, **kw))
        with (path/(prop+'.out')).open('w') as f:
            subprocess.run([exe, prop+'.inp'], cwd=path, stdout=f, stderr=subprocess.STDOUT,
                           check=True)
    # Manual control. Run separately to avoid terminating a full benchmark.
    (root/'nh2-0.05'/'omit.inp').write_text(deck('nh2', .05, 'Gtensor', omit=True))


def _points(folder, prop):
    out = (folder/(prop+'.out')).read_text()
    points = [(folder/f'{prop}_D{i:03}_eprnmr.property.txt').read_text() for i in range(7)]
    if ('ORCA TERMINATED NORMALLY' not in out or
            any('ORCA 7.0.0' not in s or 'NORMAL TERMINATION' not in s for s in points)):
        raise ValueError(f'incomplete ORCA 7.0.0 calculation in {folder}')
    return out, points


def _scalar(folder, prop):
    out, points = _points(folder, prop)
    if prop == 'JCOUPLING':
        samples = [read_array(s, 'pairsTotalSSCIso', 1, 1).tolist() for s in points]
    else:
        key = 'AIso' if prop == 'Atensor' else 'siso'
        samples = [[float(v) for v in re.findall('&'+key+r' \[.*?\]\s+(\S+)', s)] for s in points]
    corrections = re.findall(r'zpv correction .+?[:=]\s+([-\d.]+)', out)
    modes = re.findall(r'^ +[012] +(-?\d+\.\d+) +(\d+\.\d+) +[-\d.]+ +[-\d.]+ *$',
                       out.split('<q>')[1].split('---\n \n')[0], re.M)
    # Only the first scalar's mode table is needed.
    n = 1 if prop == 'JCOUPLING' else 3
    if len(corrections) != n or np.shape(samples) != (7, n) or len(modes) < 3:
        raise ValueError(f'unexpected {prop} panel in {folder}')
    return dict(samples=samples, moments=np.array(modes[:3], float).tolist(),
                correction=list(map(float, corrections)))


def _g(folder):
    out, points = _points(folder, 'Gtensor')
    coords = []
    for s in points:
        rows = s.split('&CartesianCoordinates')[1].splitlines()[1:4]
        if [row.split()[0] for row in rows] != ['N', 'H', 'H']:
            raise ValueError('unexpected atom order')
        coords.append([list(map(float, row.split()[1:])) for row in rows])
    g = [read_array(s, 'g_matrix', 3, 3).tolist() for s in points]
    raw = out.split('G-tensor correction:')[1].strip().splitlines()[1:4]
    correction = [list(map(float, row.split()[1:])) for row in raw]
    modes = re.findall(r'Mode:\s+\d+ <q>=\s+([-\d.]+) <q2>=\s+([-\d.]+)', out)
    if np.shape(modes) != (3, 2) or np.shape(correction) != (3, 3):
        raise ValueError('unexpected g tensor panel')
    return coords, dict(samples=g, moments=np.array(modes, float).tolist(), correction=correction)


def extract(root):
    scalar, scan = {}, {}
    for label, _, _, step, prop, kw in _steps():
        if prop not in ('ff', 'Gtensor'):
            row = _scalar(root/label, prop)
            scalar[f"{prop}-{step}"+('-strict' if kw else '')] = row
        elif 'origin' in kw:
            coords, row = _g(root/label)
            group = scan.setdefault(str(step), dict(bohr=coords))
            np.testing.assert_allclose(coords, group['bohr'], rtol=0, atol=1e-10)
            group[kw['origin']] = row
    return dict(scalar=scalar, g=scan)


def replay(row, h):
    """Contract the raw ORCA point values with the *printed* mass-weighted moments."""
    p = np.asarray(row['samples'])
    mean, square = np.array(row['moments']).T
    # Q (sqrt(amu) bohr) = sqrt(2<Q²>) q for the ground state.
    weight = mean/(2*h*np.sqrt(2*square))
    return (np.einsum('i,i...->...', weight, p[1::2]-p[2::2])
            + (p[1::2]+p[2::2]-2*p[0]).sum(axis=0)/(4*h*h))


def _diagnostic_g(mf, origin):
    """Previous ORCA controls for light atoms. No change to the electronic backend."""
    r = epr.g_tensor(mf, origin=origin, conv_tol=1e-11)
    gauge = r.contributions['gauge_1e']
    screened = gauge+screened_gauge(mf, r.origin)
    return r.g+1e-6*(screened.T-gauge-r.contributions['gauge_2e'])


def origin_control(group, h):
    """Check the antisymmetric NH2 displacement and the origin, in bohr and ppm."""
    rows = []
    for i, xyz in enumerate(group['bohr']):
        mol = gto.M(atom=list(zip('NHH', xyz)), unit='Bohr', spin=1, basis='def2-svp', verbose=0)
        mf = scf.UHF(mol).run(conv_tol=1e-11, conv_tol_grad=1e-9, direct_scf_tol=1e-15,
                              max_cycle=150)
        if not mf.converged:
            raise RuntimeError('unconverged g control')
        dm, spin = epr._densities(mf)
        proxy = epr._origin(mol, dm, np.abs(spin), 'spin')
        physical = epr._origin(mol, dm, spin, 'spin')
        refs = [group[ori]['samples'][i] for ori in ORIGINS]
        values = [_diagnostic_g(mf, o) for o in (proxy, 'nuclear', 'spin')]
        a = np.asarray(refs+values)*1e6
        rows.append([proxy[0], physical[0], *a[:, 1, 0], abs(a[:2]-a[2:4]).max()])
    x = np.array(rows)
    delta = x[5]+x[6]-2*x[0]
    corrections = replay(dict(samples=x[:, 2:7], moments=group[ORIGINS[0]]['moments']), h)
    return dict(x_per_h=delta[:2]/h, antisymmetric=delta[2:7]/(4*h*h),
                correction=corrections, max_point_error=x[:, -1].max())


def verify(data):
    for name, row in data['scalar'].items():
        h = float(name.split('-')[1])
        print(name, 'ZPVC', row['correction'], 'replay error', replay(row, h)-row['correction'])
    for step, group in data['g'].items():
        h = float(step)
        print('g', h, origin_control(group, h), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument('--run', type=Path)
    action.add_argument('--extract', type=Path)
    action.add_argument('--verify', action='store_true')
    args = parser.parse_args()
    if args.run:
        run(args.run)
    elif args.extract:
        print(json.dumps(extract(args.extract), indent=2, allow_nan=False))
    else:
        verify(json.loads(DATA.read_text()))
