"""Weiss field checks for ORCA 7.0.0 and analytic spin models."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import shutil
import subprocess

import numpy as np

from benchmarks import aniso_xfie as xfie
from benchmarks.aniso import model, numbers
from electrolites import aniso, aniso_weiss as aw

DATA = xfie.DATA.with_name('aniso_weiss_orca7.json')
DRIVERS = DATA.with_name('aniso_weiss_drivers_orca7.json')
DIRS = ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1),
        (1, 2, 3), (-1, -2, -3), (-1, 2, 3), (1, -2, -3))


def cases():
    for key, zj in (('zero', 0.), ('pos', .14), ('neg', -.14)):
        yield f'poly_{key}', 'poly', zj, (1, 1)
        yield f'oct_{key}', 'poly', zj, (3, 1)
        yield f'dense_{key}', 'poly', zj, (1, 3)
        yield f'single_{key}', 'single', zj, (1, 1)
    for key, zj in (('pos', 1.4), ('neg', -1.4)):
        yield f'strong_{key}', 'poly', zj, (1, 1)


def deck(kind, zj, grid):
    if kind == 'poly':
        header = """&POLY_ANISO
NNEQ
 2 F
 1 1
 2 2
 B B
 2.0 2.0 2.0 0.0 0.0
 2.0 2.0 2.0 0.0 0.0
PAIR
 1
 1 2 0.0
TINT
 0.50 2.00 7
HINT
 0.05 1.00 3
TMAG
 3 0.50 1.00 1.50
"""
    else:
        header = """&SINGLE_ANISO
DATA
 co.CASSCF.anisofile
MLTP
 1
 8
NCUT
 40
TINT
 5.0 20.0 3
HINT
 0.1 3.1 3
TMAG
 2 5.0 15.0
"""
    dirs = '\n'.join(' %d %d %d' % v for v in DIRS)
    return header+f"""ZJPR
 {zj:.2f}
MAVE
 {grid[0]} {grid[1]}
MVEC
 {len(DIRS)}
{dirs}
PRLV
 3
End of Input
"""


def parse(kind, settings, text):
    if f'{kind.upper()}_ANISO ENDED  OK' not in text:
        raise ValueError('missing ANISO completion marker')
    lines = text.splitlines()
    lo, hi, n = re.search(r'^HINT\s+(.+)', settings, re.M)[1].split()
    fields = np.linspace(float(lo), float(hi), int(n))
    temps = [float(t) for t in re.search(r'^TMAG\s+(.+)', settings, re.M)[1].split()[1:]]
    out = dict(input=settings, fields=fields.tolist(), temperatures=temps)
    starts = [i for i, line in enumerate(lines) if 'Magnetization Vector' in line]
    mvec = []
    for j, i in enumerate(starts):
        t, d = divmod(j, len(DIRS))
        v = np.array(DIRS[d])
        np.testing.assert_allclose(numbers(' '.join(lines[i-5:i-2])), v/np.linalg.norm(v), atol=1.e-11)
        np.testing.assert_allclose(numbers(lines[i-2])[0], temps[t])
        table = np.array([numbers(line) for line in lines[i+2:i+2+len(fields)]])
        np.testing.assert_allclose(table[:, 0], fields)
        mvec.append(table[:, -1])
    out['longitudinal'] = np.array(mvec).reshape(len(temps), len(DIRS), len(fields)).tolist()
    i, = [i for i, line in enumerate(lines) if 'H(T)' in line and 'STATISTICAL SUM' in line]
    powder = np.array([numbers(line) for line in lines[i+2:i+2+len(fields)]])
    np.testing.assert_allclose(powder[:, 0], fields)
    out['powder'] = powder[:, 2:].T.tolist()
    bad = [i for i, line in enumerate(lines) if 'did NOT converge' in line]
    out['nonconverged'] = len(bad)
    if bad:
        out['first_warning'] = lines[bad[0]:bad[0]+7]
    if kind == 'poly':
        k, = [j for j, line in enumerate(lines) if 'Nr.' in line and 'weight' in line]
        grid = []
        for line in lines[k+1:]:
            if '-----' in line:
                break
            grid.append(list(map(float, line.split()[1:])))
        np.testing.assert_allclose(np.linalg.norm(np.asarray(grid)[:, :3], axis=1), 1., atol=1.e-10)
        np.testing.assert_allclose(np.sum(np.array(grid)[:, -1]), 1., atol=1.e-10)
        out['grid'] = grid
        # The compact temperature table can overflow. Use all three
        # diagonal elements of the higher precision tensor table instead.
        rows = [numbers(line.split('|')[2]) for line in lines
                if re.search(r'\| [xyz] \|.*\| +[XYZ]:', line)]
        tensor = np.array(rows).reshape(7, 3, 3)
        np.testing.assert_allclose(tensor, np.eye(3)*tensor[:, :1, :1])
        out['chi_t'] = tensor[:, 0, 0].tolist()
        out['overflow'] = sum('*' in line for line in lines if re.match(r'^\s+\|\s+\d+\.\d+ \|', line))
    return out


def driver(zj):
    src = json.loads(xfie.DATA.read_text())['co']['input']
    xyz = ''.join('  MVEC_'+a+' '+', '.join(f'{x:.1f}' for x in col)+'\n'
                  for a, col in zip('xyz', zip(*DIRS), strict=True))
    text = src.replace('  HINT 0., 1., 3\n  TMAG 5.\n  XFIE 3.\n',
                       f'  HINT 0.1, 3.1, 3\n  TMAG 5., 15.\n  NCUT 40\n  ZJPR {zj:.2f}\n'+xyz)

    if text == src:
        raise ValueError('unexpected reference input')
    return text


def native(root, co):
    executables = {kind: Path(os.environ['ORCA_PATH'])/f'otool_{kind}_aniso'
                   for kind in ('single', 'poly')}
    archive = dict(sha256={k: sha256(v.read_bytes()).hexdigest() for k, v in executables.items()},
                   cases={})
    if co is not None:
        digest = sha256(co.read_bytes()).hexdigest()
        archive['electronic_sha256'] = digest
        if digest != json.loads(xfie.DATA.read_text())['co']['sha256']:
            raise ValueError('expected the archived CoH2 electronic data')
    for name, kind, zj, grid in cases():
        if co is None and kind == 'single':
            continue
        d = root/name
        d.mkdir(parents=True)
        inp = deck(kind, zj, grid)
        if kind == 'single':
            shutil.copyfile(co, d/'co.CASSCF.anisofile')
        (d/'aniso.in').write_text(inp)
        with (d/'aniso.in').open() as stdin:
            run = subprocess.run([str(executables[kind])], cwd=d, stdin=stdin,
                                 capture_output=True, text=True)
        (d/'aniso.out').write_text(run.stdout)
        (d/'aniso.err').write_text(run.stderr)
        (d/'aniso.status').write_text(str(run.returncode)+'\n')
        run.check_returncode()
        print(name, run.returncode)
        row = parse(kind, inp, run.stdout)
        archive['cases'][name] = dict(status=run.returncode, **row)
    (root/DATA.name).write_text(json.dumps(archive)+'\n')


def drivers(root):
    """Three independent main-program calculations on CoH2."""
    exe = Path(os.environ['ORCA_PATH'])/'orca'
    archive = dict(sha256=sha256(exe.read_bytes()).hexdigest(), cases={})
    for name, kind, zj, grid in cases():
        if kind != 'single':
            continue
        d = root/name
        d.mkdir(parents=True)
        src = driver(zj)
        (d/'co.inp').write_text(src)
        run = subprocess.run([str(exe), 'co.inp'], cwd=d, capture_output=True, text=True)
        (d/'co.out').write_text(run.stdout)
        (d/'co.err').write_text(run.stderr)
        (d/'co.status').write_text(str(run.returncode)+'\n')
        run.check_returncode()
        if 'ORCA TERMINATED NORMALLY' not in run.stdout:
            raise ValueError('missing driver completion marker')
        settings = (d/'co.anisoinp').read_text()
        data = parse(kind, settings, run.stdout)
        digest = sha256((d/'co.CASSCF.anisofile').read_bytes()).hexdigest()
        archive['cases'][name] = dict(status=run.returncode, electronic_sha256=digest,
                                       driver=src, **data)
    (root/DRIVERS.name).write_text(json.dumps(archive)+'\n')


def simple_model():
    """Total-spin operator of two noninteracting isotropic doublets."""
    s = aniso._spin(.5)
    pair = np.kron(s, np.eye(2)) + np.kron(np.eye(2), s)
    return aniso.SpinOrbitModel(np.zeros(4), pair, (2.-aniso.GE)*pair)


def read():
    archive = json.loads(DATA.read_text())
    co = json.loads(xfie.DATA.read_text())['co']
    main = json.loads(DRIVERS.read_text())['cases']
    if archive['electronic_sha256'] != co['sha256']:
        raise ValueError('different CoH2 electronic data')
    for name, kind, zj, grid in cases():
        row = archive['cases'][name]
        if row['input'] != deck(kind, zj, grid) or row['status']:
            raise ValueError('unexpected utility input or status')
        if kind == 'single':
            run = main[name]
            if (run['status'] or run['driver'] != driver(zj)
                    or run['electronic_sha256'] != co['sha256'] or run['nonconverged']
                    or run['longitudinal'] != row['longitudinal']):
                raise ValueError('driver or electronic data mismatch')
    return archive['cases'], model(co)


def compare():
    """Replay converged data with physical and direction-dependent fields."""
    data, co = read()
    pair = simple_model()
    for name, kind, zj, grid in cases():
        row = data[name]
        if row['nonconverged']:
            continue
        m = pair if kind == 'poly' else co
        fields = row['fields']
        ts = row['temperatures']
        ref = np.asarray(row['longitudinal'])
        n = np.asarray(DIRS, float)
        n /= np.linalg.norm(n, axis=1, keepdims=True)
        # The SINGLE grid with MAVE 1 1 uses five directions. POLY
        # prints the corresponding nodes and weights explicitly.
        nodes = np.asarray(row.get('grid', data['poly_zero']['grid']))
        axes = np.concatenate((n, nodes[:, :3]), axis=0)
        std = aw.Weiss(m, zj)
        obs = np.empty((len(ts), len(axes), len(fields)))
        physical = np.empty_like(obs)
        for k, axis in enumerate(axes):
            diagnostic = aw.Weiss(m, zj*axis)
            for i, t in enumerate(ts):
                for j, b in enumerate(fields):
                    field = b*axis
                    obs[i, k, j] = axis @ diagnostic.stationary(t, field).moment_mu_b
                    physical[i, k, j] = axis @ std.stationary(t, field).moment_mu_b
        powder = np.einsum('tij,i->tj', obs[:, len(n):], nodes[:, 3])
        yield (name, abs(ref-physical[:, :len(n)]).max(), abs(ref-obs[:, :len(n)]).max(),
               abs(row['powder']-powder).max())


def fluoride():
    """Axial two-sublattice model of MnF2 from HE = 54 T and HA = 0.8 T."""
    s = aniso._spin(2.5)
    m = aniso.SpinOrbitModel(np.zeros(6), s, (2.-aniso.GE)*s)
    unit = 2*aniso.MUB_CM/2.5
    axial = [0., 0., unit*.8]
    return aw.Weiss.from_pairs([m, m], [(0, 0, axial), (1, 1, axial), (0, 1, -54*unit)])


def spin_flop(t=2.):
    """Cross two branches in free energy. Allow either to become unstable."""
    from scipy.optimize import brentq

    w = fluoride()

    def delta(b):
        field = [0., 0., b]
        collinear = w.stationary(t, field, spin=[[0., 0., 2.5], [0., 0., -2.5]])
        canted = w.stationary(t, field, spin=[[2.5, 0., -.2], [-2.5, 0., -.2]])
        if abs(canted.spin[0, 0]) < 1. or abs(collinear.spin[0, 2]) < 1.:
            raise RuntimeError('failed to follow both ordered branches')
        return collinear.free_energy_cm-canted.free_energy_cm

    return brentq(delta, 8., 11.)


def report():
    data, _ = read()
    for row in compare():
        print(*row)
    for tag in ('strong_pos', 'strong_neg'):
        row = data[tag]
        print(tag, 'warnings', row['nonconverged'], 'overflow', row['overflow'],
              'powder', row['powder'][0][0], 'chiT', row['chi_t'])
    print("MnF2 zero-spin instability K", fluoride().critical_temperature(20., 120.).temperature)
    print("MnF2 spin flop T", spin_flop())
    j = 1.4
    ferro = aw.Weiss(simple_model(), j)
    print('Two doublets, Tc', ferro.critical_temperature(.1, 10.))
    for t in (.5, 1., 1.5):
        for sign in (-1, 1):
            w = aw.Weiss(simple_model(), sign*j)
            r = w.search(t, [0., 0., .05]).lowest
            print('Two doublets, zJ, T, M', sign*j, t, r.moment_mu_b[2])


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--native', type=Path)
    ap.add_argument('--drivers', type=Path)
    ap.add_argument('--co', type=Path)
    args = ap.parse_args()
    if args.drivers:
        drivers(args.drivers)
    elif args.native:
        native(args.native, args.co)
    else:
        report()
