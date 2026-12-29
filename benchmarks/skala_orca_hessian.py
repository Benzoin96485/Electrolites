"""Run and archive ORCA 7 Skala Freq and NumFreq controls on two grids."""
import argparse
import json
import os
from pathlib import Path
import re
import struct
import subprocess
import time

import numpy as np

from benchmarks.skala_orca import SYSTEMS
from benchmarks.vibrations import hessian_data, inputs
from electrolites.skala_hessian import _project

PROFILES = {'Freq': (2, .005), 'NumFreq2': (2, .002), 'NumFreq3': (3, .002), 'All2': (2, .002)}
CAPTURE = ('NumFreq2', 'All2')
WARNING = 'Analytical Hessian is not available for the Skala DFT functional!'


def deck(profile, name, displacement=None):
    mult, symbol, xyz = SYSTEMS[name]
    geom = ''.join(f'{a} {x} {y} {z}\n' for a, (x, y, z) in zip(symbol+'HH', xyz))
    level, step = PROFILES[profile]
    request = 'Freq' if profile == 'Freq' else f'NumFreq\n%freq Increment {step} end'
    if displacement is not None:
        xyz = np.array(xyz, dtype=float)
        xyz[1, 0] += displacement*.529177210903
        geom = ''.join(f'{a} {x:.15f} {y:.15f} {z:.15f}\n' for a, (x, y, z) in zip(symbol+'HH', xyz))
        request = 'EnGrad NoSym'
    else:
        request = 'NoSym '+request
    mode = '%scf ConvCheckMode 0 end\n' if profile == 'All2' else ''
    return (f'! Skala def2-SVP DefGrid{level} TightSCF NoRI {request}\n'
            f'%method NThreads_Skala 3 WeightCut 0.0 end\n{mode}* xyz 0 {mult}\n{geom}*\n')


def _run(path, text, executable, capture=False):
    """Save transient results from the two H(1)x displacements before cleanup."""
    path.mkdir()
    (path/'job.inp').write_text(text)
    raw = path/'raw'
    if capture:
        raw.mkdir()
    with (path/'job.log').open('w') as out:
        with subprocess.Popen([executable.resolve(), 'job.inp'], cwd=path, stdout=out,
                              stderr=subprocess.STDOUT, env=dict(os.environ, OMP_NUM_THREADS='1')) as job:
            if capture:
                stamps = {}
                while job.poll() is None:
                    for index in (6, 7):
                        for suffix in ('lastscf', 'property.txt', 'res.Dipoles'):
                            src = path/f'job_D{index:05d}.{suffix}'
                            try:
                                info = src.stat()
                                stamp = info.st_mtime_ns, info.st_size
                                if info.st_size and stamps.get(src) != stamp:
                                    (raw/src.name).write_bytes(src.read_bytes())
                                    stamps[src] = stamp
                            except FileNotFoundError:
                                continue
                    time.sleep(.1)
    (path/'status').write_text(str(job.returncode))
    if job.returncode:
        raise RuntimeError(f'ORCA failed in {path}')


def _read_shift(path, profile, name, sign, internal):
    """Require matching coordinates, convergence settings and complete derivatives."""
    displacement = sign*PROFILES[profile][1]
    if internal:
        index = 6 if sign == 1 else 7
        prefix = path/'raw'/f'job_D{index:05d}'
        log = prefix.with_suffix('.lastscf').read_text(errors='replace')
        # ORCA 7.0.0 serial x86_64 transient result record. Validate its
        # index here and its numerical derivative against job.hess below.
        number, *dipole = struct.unpack('<i3d', prefix.with_suffix('.res.Dipoles').read_bytes())
        if number != index:
            raise ValueError('displacement indices do not match')
    else:
        prefix = path/'job'
        log = prefix.with_suffix('.log').read_text(errors='replace')
        text = deck(profile, name, displacement)
        if ((path/'job.inp').read_text() != text or 'ORCA TERMINATED NORMALLY' not in log
                or 'Program Version 7.0.0 ' not in log or 'Call to otool_skala did not succeed' in log):
            raise ValueError(f'incomplete independent EnGrad in {path}')
    data = prefix.with_suffix('.property.txt').read_text()
    coords = data.split('&CartesianCoordinates ', 1)[1].splitlines()[1:4]
    xyz = np.asarray([line.split()[1:] for line in coords], dtype=float)
    # ORCA 7 uses 0.5291772083 Angstrom per bohr. The standalone
    # EnGrad decks follow the earlier benchmark's 0.529177210903.
    expected = np.asarray(SYSTEMS[name][2])/.5291772083
    delta = displacement if internal else displacement*.529177210903/.5291772083
    expected[1, 0] += delta
    np.testing.assert_allclose(xyz, expected, rtol=0, atol=2.e-12)

    def vector(key, size):
        lines = data.split('&'+key+' ', 1)[1].splitlines()[3:3+size]
        return [float(line.split()[1]) for line in lines]

    gradient = vector('grad', 9)
    energy = float(data.split('&FinalEnergy ', 1)[1].splitlines()[0].split()[2])
    cycles = int(data.split('&NSCFIterations ', 1)[1].splitlines()[0].split()[2])
    if not internal:
        dipole = vector('dipoleTotal', 3)
        lines = [line for line in (path/'job.engrad').read_text().splitlines()
                 if line.strip() and not line.strip().startswith('#')]
        np.testing.assert_allclose(np.asarray(lines[1:11], dtype=float),
                                   [energy, *gradient], rtol=0, atol=1.e-10)
    mode, = re.findall(r'ConvCheckMode\s+\.+\s+(\S+)', log)
    guess, = re.findall(r'INITIAL GUESS: (.+)', log)
    n, = re.findall(r'SCF CONVERGED AFTER\s+(\d+) CYCLES', log)
    if (int(n) != cycles or 'not fully converged' in log or '&Converged [&Type "Boolean"] true' not in data
            or mode != ('All-Criteria' if profile == 'All2' else 'Total+1el-Energy')
            or guess.strip() != ('MOREAD' if internal else 'MODEL POTENTIAL')):
        raise ValueError(f'unexpected displaced SCF in {path}')

    def last(label):
        match, = re.findall(r'Last '+label+r'\s+\.+\s+(\S+)\s+Tolerance\s+:\s+(\S+)', log)
        return list(map(float, match))

    result = dict(shift=delta, xyz_bohr=xyz.tolist(), energy=energy, gradient=gradient,
                  dipole=dipole, cycles=cycles, guess=guess.strip(), mode=mode,
                  consecutive='Energy convergence in two consecutive cycles' in log,
                  max_dp=last('MAX-Density change'), rms_dp=last('RMS-Density change'),
                  orbital_gradient=last('Orbital Gradient'))
    if not internal:
        result['input'] = text
    return result


def slopes(pair):
    """Return the H(1)x diagonal curvature and the entire dipole slope."""
    a, b = pair
    scale = b['shift']-a['shift']
    return np.subtract(b['gradient'][3], a['gradient'][3])/scale, np.subtract(b['dipole'], a['dipole'])/scale


def _controls(opts, path, profile, name, row):
    """Check a displaced component computed both inside and outside NumFreq."""
    if profile in CAPTURE:
        inside = [_read_shift(path, profile, name, sign, True) for sign in (-1, 1)]
        hxx, apt = slopes(inside)
        np.testing.assert_allclose(hxx, inputs(row)[1][3, 3], rtol=0, atol=5.e-10)
        np.testing.assert_allclose(apt, row['apt'][3], rtol=0, atol=5.e-10)
        row['inside'] = inside
    outside = []
    for sign in (-1, 1):
        job = opts.work/f'grad-{profile}-{name}-{sign:+d}'
        if opts.orca:
            _run(job, deck(profile, name, sign*row['step']), opts.orca)
        outside.append(_read_shift(job, profile, name, sign, False))
    row['outside'] = outside


def _collect(path, profile, name):
    text = deck(profile, name)
    log = (path/'job.log').read_text(errors='replace')
    if (int((path/'status').read_text()) != 0 or (path/'job.inp').read_text() != text
            or 'Program Version 7.0.0 ' not in log or 'ORCA TERMINATED NORMALLY' not in log
            or 'ORCA NUMERICAL FREQUENCIES' not in log or 'SCF CONVERGED AFTER' not in log
            or 'not fully converged' in log or 'Call to otool_skala did not succeed' in log):
        raise ValueError(f'incomplete Skala frequency run in {path}')
    fallback = WARNING in log and 'Switching to Numerical Frequencies!' in log
    if fallback != (profile == 'Freq'):
        raise ValueError(f'unexpected analytic Hessian status in {path}')
    step, = re.findall(r'Numerical increment\s+\.+\s+(\S+) bohr', log)
    ngrid, = re.findall(r'Total number of grid points\s+\.+\s+(\d+)', log)
    cutoff, = re.findall(r'Integration weight cutoff\s+WCut\s+\.+\s+(\S+)', log)
    energy, = re.findall(r'FINAL SINGLE POINT ENERGY\s+(-?\d+\.\d+)', log)
    indices = re.findall(r'Calculating gradient on displaced geometry\s+(\d+)', log)
    if (float(step) != PROFILES[profile][1] or float(cutoff) != 0.
            or not re.search(r'Central differences\s+\.+\s+used', log)
            or not re.search(r'Translation invariance\s+\.+\s+used', log)
            or list(map(int, indices)) != list(range(1, 13))):
        raise ValueError(f'wrong step or incomplete numerical displacements in {path}')
    hess = (path/'job.hess').read_text()

    def rows(section):
        return hess.split('$'+section+'\n')[1].split('\n\n')[0].splitlines()[1:]

    result = hessian_data(path, text, rows)
    apt = [list(map(float, line.split())) for line in rows('dipole_derivatives')]
    ir = [list(map(float, line.split())) for line in rows('ir_spectrum')]
    if len(apt) != 9 or len(ir) != 9 or np.any(np.asarray(result['frequency'][:6])):
        raise ValueError(f'unexpected number of degrees of freedom in {path}')
    np.testing.assert_allclose(result['frequency'], np.array(ir)[:, 0], atol=.0051, rtol=0)
    result.update(energy=float(energy), fallback=WARNING if fallback else None,
                  step=float(step), ngrid=int(ngrid), displacements=len(indices),
                  apt=apt, ir_intensity=[row[2] for row in ir[6:]])
    return result


def replay(row):
    """Isolate normal-mode projection and intensity units from the SCF and its grid."""
    mol, h, mass = inputs(row)
    result = _project(mol, h, np.array(row['apt']).reshape(-1, 3, 3), mass)
    return result['frequency']-row['frequency'][6:], result['ir_intensity']-row['ir_intensity']


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--orca', type=Path)
    mode.add_argument('--collect', action='store_true')
    parser.add_argument('--work', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--profiles', nargs='+', choices=list(PROFILES), default=list(PROFILES))
    opts = parser.parse_args()
    opts.work.mkdir(parents=True, exist_ok=True)
    data = dict(orca='7.0.0', basis='def2-svp', weight_cut=0., cases={})
    for profile in opts.profiles:
        for name in SYSTEMS:
            key = f'{profile}-{name}'
            path = opts.work/f'probe{key}'
            if opts.orca:
                _run(path, deck(profile, name), opts.orca, capture=profile in CAPTURE)
            row = _collect(path, profile, name)
            if profile != 'Freq':
                _controls(opts, path, profile, name, row)
            print(key, row['frequency'][6:], row['ir_intensity'], replay(row), flush=True)
            data['cases'][key] = row
            opts.out.write_text(json.dumps(data, indent=2, allow_nan=False)+'\n')


if __name__ == '__main__':
    main()
