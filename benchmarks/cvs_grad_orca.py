"""Conventional ORCA 7 CVS-IP displacement controls and rejected probes.

Use --generate DIR --orca /path/to/orca --jobs 4, --extract DIR, or no
options to compare the checked-in displacement data on the CPU.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import re
import subprocess

import numpy as np
from pyscf import cc, gto, lib, scf

from benchmarks import eom_charged_orca as ref
from electrolites import cvs_grad


DATA = Path(__file__).with_name('data') / 'cvs_grad_orca7.json'
WATER = DATA.parent / 'cvs_grad' / 'water_ccpvdz.npz'
SYSTEMS = (*ref.SYSTEMS, 'water_full')


def _input(name, axis=-1, shift=0, *, tol=None):
    """Use all electrons in the ground state. Column zero is the 1s orbital."""
    if name == 'water_full':
        return (_input('water', axis, shift, tol=tol)
                .replace('DoCVS true', 'DoCVS false').replace('CVSEP true', 'CVSEP false'))
    spin = ref.SYSTEMS[name][1]
    text = ref._input(name, 'IP', axis, shift, control='all')
    cvs = '''NRoots 1
  DoCore true
  CoreOrb[0]=0,0
  FollowCIS true
  DoCVS true
  CVSEP true'''
    if spin:
        cvs += '\n  CoreOrb[1]=0,0'
    return text.replace('NRoots 3', cvs).replace('DTol 1e-8', 'DTol ' + (
        tol or ('1e-7' if spin else '1e-8')))


def _points():
    points = {}
    for name in SYSTEMS:
        points[name] = _input(name)
        for axis in range(9):
            for m in ref.SHIFTS:
                points[f'{name}_{axis}_{m}'] = _input(name, axis, m)
    points.update(_sensitivity())
    return points


def _sensitivity():
    text = _input('water')
    return {
        'three_roots': text.replace('NRoots 1', 'NRoots 3'),
        'each_root': text.replace('CheckEachRoot false', 'CheckEachRoot true'),
        'no_follow': text.replace('FollowCIS true', 'FollowCIS false'),
        'cvsorb': text.replace('CVSEP true', 'CVSEP true\n  CVSOrb 0,0'),
        'tight': _input('water', tol='1e-12').replace('STol 1e-11', 'STol 1e-12'),
        'full_tight': _input('water_full', tol='1e-10'),
    }


def _probes():
    inp = _input('water')
    return {
        'ip_engrad': inp.replace('! RHF', '! EnGrad RHF'),
        'ee': inp.replace('IP-EOM-CCSD', 'EOM-CCSD'),
        'ip_uhf_tight': _input('nh2_alpha', tol='1e-8'),
    }


def _probe(root, orca):
    for name, text in _probes().items():
        d = root / name
        if d.exists():
            if (d / 'calc.inp').read_text() != text:
                raise ValueError(f'unexpected probe input in {d}')
            continue
        d.mkdir()
        (d / 'calc.inp').write_text(text)
        with (d / 'calc.out').open('w') as f:
            p = subprocess.run([str(orca.resolve()), 'calc.inp'], cwd=d, stdout=f,
                               stderr=subprocess.STDOUT, check=False)
        (d / 'exit_code').write_text(str(p.returncode) + '\n')
        print(name, 'exit', p.returncode, flush=True)


def _extract(root):
    values = {}
    for key, inp in _points().items():
        if (root / key / 'calc.inp').read_text() != inp:
            raise ValueError(f'changed input in {key}')
        out = (root / key / 'calc.out').read_text()
        base, total = ref._read(out)
        if not 14 < total - base < 21 or re.search(r'\bnan\b', out, re.I):
            raise ValueError(f'invalid core root in {key}')
        values[key] = base, total
    rows = {}
    for key in SYSTEMS:
        points = [[values[f'{key}_{i}_{m}'] for m in ref.SHIFTS] for i in range(9)]
        rows[key] = dict(center=values[key], energies=points)
    probes = {}
    for key, inp in _probes().items():
        if (root / key / 'calc.inp').read_text() != inp:
            raise ValueError(f'changed probe input in {key}')
        out = (root / key / 'calc.out').read_text()
        if 'Program Version 7.0.0' not in out:
            raise ValueError('unexpected ORCA version')
        probes[key] = dict(
            exit_code=int((root / key / 'exit_code').read_text()),
            normal='ORCA TERMINATED NORMALLY' in out,
            roots=re.findall(r'^IROOT=\s+\d+:\s+([-\d.]+) au', out, re.M),
            nonfinite=len(re.findall(r'\bnan\b', out, re.I)),
            diagnostic=next((s.strip() for s in out.splitlines()
                             if 'Error (ORCA/Gradient)' in s or 'ERROR (ORCA_MDCI)' in s), None),
        )
    return dict(program='ORCA 7.0.0', step_bohr=ref.STEP, displacements=list(ref.SHIFTS),
                energy_columns=['CCSD', 'charged'], cases=rows, probes=probes,
                sensitivity={k: values[k] for k in _sensitivity()})


def _water_right(task):
    """Independent all-electron RHF IP matrix, including alternative masks."""
    axis, shift = task
    xyz = ref.XYZ.copy()
    xyz.flat[axis] += ref.STEP * shift * lib.param.BOHR
    mol = gto.M(atom=list(zip('OHH', xyz)), basis='cc-pvdz', verbose=0)
    mf = scf.RHF(mol).run(conv_tol=1e-13, conv_tol_grad=1e-9, max_cycle=180)
    mc = cc.CCSD(mf).run(conv_tol=1e-12, conv_tol_normt=5e-11, max_cycle=150)
    if not (mf.converged and mc.converged):
        raise RuntimeError(f'water reference failed at {task}')
    obj = mc.EOMIP()
    h = obj.make_imds()
    eye = np.eye(obj.vector_size())
    matrix = np.column_stack([obj.matvec(x, imds=h) for x in eye])
    # Construct all masks from unpacked amplitudes, without cvs.space.
    r, t = obj.vector_to_amplitudes(np.ones(len(eye)))
    r[1:] = 0
    t[1:, 1:] = 0
    masks = [obj.amplitudes_to_vector(r, t)]
    masks.append(obj.amplitudes_to_vector(np.ones_like(r), t))
    t[0, 0] = 0
    masks.append(obj.amplitudes_to_vector(r, t))
    masks.append(np.ones_like(masks[0]))
    result = [mc.e_tot]
    for mask in masks:
        k = np.flatnonzero(mask)
        w, v = np.linalg.eig(matrix[np.ix_(k, k)])
        # Select the pole dominated by removal from column zero even when
        # the 1h block also contains the valence roots.
        i = np.argmax(abs(v[0]))
        if abs(w[i].imag) > 1e-9 or abs(v[0, i]) < .8:
            raise RuntimeError(f'ambiguous O 1s pole at {task}')
        result.append(mc.e_tot + w[i].real)
    return result


def _water_archive(path, jobs):
    tasks = [(0, 0)] + [(i, k) for i in range(9) for k in ref.SHIFTS]
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        rows = np.array(list(pool.map(_water_right, tasks)))
    np.savez_compressed(path, center=rows[0], points=rows[1:].reshape(9, 4, 5))


def water_diagnostic(path, data, r):
    """Differentiate three masks and the full matrix independently of the response."""
    with np.load(path) as a:
        w = a['center'][1:] - a['center'][0]
        rows = a['points']
    g = (rows[:, 2] - rows[:, 1]) / (2*ref.STEP)
    g2 = (rows[:, 3] - rows[:, 0]) / (4*ref.STEP)
    extrapolated = (4*g - g2) / 3
    base, total = data['cases']['water']['center']
    target = ref.gradients(data, 'water')[0].ravel()
    print('RHF (at least one core hole, all singles, exactly one core hole)',
          'omega errors vs ORCA', w[:-1] - (total-base), 'max grad errors vs ORCA',
          abs(extrapolated[:, 1:-1] - target[:, None]).max(axis=0), flush=True)
    full = ref.gradients(data, 'water_full')[0].ravel()
    a, b = data['cases']['water_full']['center']
    print('RHF without CVS, omega error vs ORCA', w[-1]-(b-a),
          'max grad error vs ORCA', abs(extrapolated[:, -1]-full).max(), flush=True)
    print('RHF analytic vs right matrix (2h, h, extrapolated)',
          *(abs(y[:, 1] - r.gradient.ravel()).max() for y in (g2, g, extrapolated)), flush=True)
    np.testing.assert_allclose(w[-1], b-a, atol=5e-7, rtol=0)
    np.testing.assert_allclose(extrapolated[:, -1], full, atol=1e-6, rtol=0)
    np.testing.assert_allclose(w[0], r.omega, atol=2e-9, rtol=0)
    np.testing.assert_allclose(extrapolated[:, 1], r.gradient.ravel(), atol=1e-8, rtol=0)


def compare(data, gpu=False, fit=None):
    """Compare matching projectors and the alternative spectator-core model."""
    if gpu and fit is None:
        fit = 'cc-pv5z-ri'
    report = {}
    for name, (_, spin) in ref.SYSTEMS.items():
        mc = ref._reference(name, gpu, fit, frozen=0)
        base, total = data['cases'][name]['center']
        target, diff = ref.gradients(data, name)
        controls = [({spin: 0}, 'direct'), (0, 'both')] if spin else [(0, 'both')]
        for core, key in controls:
            r = cvs_grad.kernel(mc, core, 'IP', spin=spin, z_tol=1e-10)
            dw = r.omega - (total - base)
            gerr = np.max(abs(r.gradient - target))
            werr = np.max(abs(r.relative_gradient - diff))
            print(name, key, 'omega', r.omega, 'error', dw, 'gradient', gerr, 'relative',
                  werr, 'density', r.density_error, flush=True)
            report[name, key] = r
    r, u = report['water', 'both'], report['water_uhf', 'both']
    np.testing.assert_allclose(r.gradient, u.gradient, atol=2e-8, rtol=0)
    np.testing.assert_allclose(r.omega, u.omega, atol=2e-9, rtol=0)
    if fit is None:
        water_diagnostic(WATER, data, r)
    return report


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument('--generate', type=Path)
    mode.add_argument('--extract', type=Path)
    mode.add_argument('--water-reference', type=Path)
    p.add_argument('--orca', type=Path)
    p.add_argument('--jobs', type=int, default=1)
    p.add_argument('--gpu', action='store_true')
    p.add_argument('--fit', help='correlation fitting basis (GPU default cc-pV5Z-RI)')
    args = p.parse_args()
    if args.generate:
        if not args.orca:
            p.error('--generate needs --orca')
        args.generate.mkdir(parents=True, exist_ok=True)
        _probe(args.generate, args.orca)
        ref._run(args.generate, args.orca, args.jobs, points=_points())
    elif args.extract:
        print(json.dumps(_extract(args.extract), indent=2))
    elif args.water_reference:
        _water_archive(args.water_reference, args.jobs)
    else:
        compare(json.loads(DATA.read_text()), args.gpu, args.fit)
