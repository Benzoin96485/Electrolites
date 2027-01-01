"""Compare with fresh ORCA 7.0.0 isodensity energies, gradients and numerical frequencies.

Use --orca /path/to/orca with an empty local directory, then omit --orca
to replay the same inputs and outputs. All jobs are serial ORCA jobs.
--numfreq requests the analytical frequency control and all 18 displaced
gradients. --reduced also runs ORCA with translational reconstruction.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import re
import subprocess

import numpy as np
from pyscf import gto, scf

from benchmarks.draco_hessian import _values
from benchmarks.draco_hessian_orca import _read
from benchmarks.draco_orca import run
from benchmarks.moist import model
from benchmarks.moist_dft import AMIDOGEN, WATER
from electrolites import isodensity_hessian as iso, moist, pressure


KEYWORDS = {'cpcm': 'CPCM(water)', 'iefpcm': 'IEFPCM(water)', 'cosmo': 'COSMO(water)',
            'ssvpe': 'SSVPE(water)', 'dpcm': 'DPCM(water)', 'lpb': 'LPB(water)',
            'slic': 'SLIC(water)', 'nle': 'NONLOCAL(water)', 'nh2': 'CPCM(water)',
            'nlelocal': 'NONLOCAL(water)',
            'pv': 'PV(10GPa)', 'gost': 'GOSTSHYP(10GPa)',
            'mix': 'CPCM(water) GOSTSHYP(10GPa) PV(2GPa)'}
OPTIONS = {'lpb': ' %lpb\n  Kappa 0.5\n end\n',
           'nle': ' %nonlocal\n  Lambda 20.0\n  Eps_Inf 1.776356\n end\n',
           'nlelocal': ' %nonlocal\n  Lambda 20.0\n  Eps_Inf 78.355\n end\n',
           'slic': ' %slic\n  Alpha 0.5\n  Beta -17.1\n  Gamma -0.5\n end\n'}
STEP = .002
OFFSETS = (0, -4, -2, -1, 1, 2, 4)


def _geometry(key):
    return gto.M(atom=AMIDOGEN if key == 'nh2' else WATER, spin=int(key == 'nh2'),
                 basis='def2-svp', verbose=0)


def _direction():
    d = np.random.default_rng(2026).normal(size=(3, 3))
    return d/np.linalg.norm(d)


def deck(key, offset=0, job='EnGrad', increment=.005, tight=True, full=False, *,
         cavity='ISODENSITY', point=True, points=170):
    mol = _geometry(key)
    coords = mol.atom_coords()+offset*STEP*_direction()
    xyz = '\n'.join(symbol+' '+' '.join(f'{x:.15g}' for x in row)
                    for symbol, row in zip(mol.elements, coords))
    flags = ' NumHessTransInvar false' if full else ''
    freq = (f'%freq CentralDiff true Increment {increment} TransInvar false{flags} end\n'
            if job == 'NumFreq' else '')
    scf_opts = ' TolRMSP 1e-10 TolMaxP 1e-9 DirectResetFreq 1' if tight else ''
    esp = '' if point else ' ESP gaussian\n'
    grid = '' if cavity == 'ISWIG' else ' %drop\n  WLeb_Prune 0\n end\n'
    return (f'! HF Bohrs def2-SVP VeryTightSCF NoSOSCF {job} NoAutoStart {KEYWORDS[key]} {cavity}\n'
            f'%maxcore 1700\n%moist\n Num_Leb {points}\n{esp}{OPTIONS.get(key, "")}'
            f'{grid}end\n{freq}'
            '%scf ConvCheckMode 0 Thresh 1e-14 TCut 1e-15 TolE 1e-12 TolG 1e-9 TolX 1e-9 '
            f'TolErr 1e-10 MaxIter 250{scf_opts} end\n* xyz 0 {mol.spin+1}\n{xyz}\n*\n')


def _prepare(path, inp, exe):
    if exe:
        try:
            run(exe, path, inp)
        except subprocess.CalledProcessError:
            if 'AnFreq' not in inp:
                raise
    if (path/'case.inp').read_text() != inp:
        raise ValueError(f'changed ORCA input at {path}')
    out = (path/'case.out').read_text()
    if 'AnFreq' in inp:
        if 'analytical frequencies are not available with moist' not in out.lower():
            raise ValueError('unexpected ORCA analytical frequency support')
    elif ('ORCA TERMINATED NORMALLY' not in out or 'Program Version 7.0.0' not in out
          or 'SCF CONVERGED AFTER' not in out or 'SCF NOT CONVERGED' in out):
        raise ValueError(f'incomplete ORCA job at {path}')
    return out


def _direct(task):
    key, k, directory, exe, tight = task
    path = directory/key/f'point{k:+d}'
    out = _prepare(path, deck(key, k, tight=tight), exe)
    if 'ISODENSITY-DROP CAVITY' not in out:
        raise ValueError(f'missing ORCA isodensity surface at {path}')
    raw = [s for s in (path/'case.engrad').read_text().splitlines()
           if s.strip() and not s.lstrip().startswith('#')]
    final = float(re.findall(r'FINAL SINGLE POINT ENERGY +([-0-9.]+)', out)[-1])
    if int(raw[0]) != 3 or abs(float(raw[1])-final) > 1.e-9:
        raise ValueError(f'inconsistent ORCA energy at {path}')
    values = np.array(raw[1:11], float)
    orbital = float(re.findall(r'Last Orbital Gradient\s+\.\.\.\s+(\S+)', out)[-1])
    count = int(re.findall(r'Grid points\s+\.\.\.\s+(\d+)', out)[-1])
    return values, orbital, count


def _reference(key, gpu, mol=None, nle_source=None):
    mol = _geometry(key) if mol is None else mol
    name, eps, kw, load = model(dict(keywords=KEYWORDS[key]))
    if key in ('nle', 'nlelocal'):
        kw['nle_source'] = nle_source
    if key == 'nlelocal':
        kw['eps_inf'] = eps
    mf = scf.UHF(mol) if mol.spin else scf.RHF(mol)
    if gpu:
        mf = mf.to_gpu()
        mf.direct_scf = False
    grid = dict(lebedev_order=21, scheme='ORCA7')
    if name:
        mf = moist.attach(mf, name, eps, cavity='ISODENSITY', point_potential=True, **grid, **kw)
    if load:
        opts = {} if name else dict(surface_discretization_method='ISODENSITY', **grid)
        mf = pressure.attach(mf, **load, **opts)
    mf.run(conv_tol=1.e-12, conv_tol_grad=1.e-8, max_cycle=200)
    if not mf.converged:
        raise RuntimeError('unconverged isodensity SCF')
    return mf


def pressure_scan(key, mf, h, gpu, axis, *, reference=_reference,
                  steps=(.005, .0025, .00125, .000625, .0003125)):
    """Second differences from gradients across the upper GOSTSHYP area switch."""
    if not hasattr(mf, 'with_pressure') or not mf.with_pressure.gostshyp:
        raise ValueError('--axis is for cases with GOSTSHYP')
    center = mf.with_pressure.surface
    upper = float(pressure.AREA_WINDOW[1])
    near = np.argmin(abs(center['area']-upper))
    anchor = int(center['anchor'][near])
    out = dict(axis=axis, anchor=anchor, upper=upper, area=float(center['area'][near]))
    for step in steps:
        values = []
        areas = []
        changes = []
        for sign in (1., -1.):
            x = mf.mol.atom_coords()
            x.flat[axis] += sign*step
            mol = mf.mol.set_geom_(x, unit='Bohr', inplace=False)
            other = reference(key, gpu, mol)
            values.append(_values(other)[1:10])
            surface = other.with_pressure.surface
            changes.append(iso._change(center, surface))
            ids = np.flatnonzero(surface['anchor'] == anchor)
            areas.append(float(surface['area'][ids[0]]) if len(ids) == 1 else None)
        column = (values[0]-values[1])/(2.*step)
        out[str(step)] = dict(areas=areas, changes=changes, diagonal=column[axis]-h[axis, axis],
                              maximum=abs(column-h[axis]).max())
    return out


def field_probe(mf):
    """Fixed-density energy changes for two alternative NLE source traces.

    The Laplace contribution may use the potential-based trace while
    the difference of the screened and Laplace layers uses the solute
    normal derivative. This control leaves the reference SCF untouched.
    """
    src, dm = mf.with_solvent, mf.make_rdm1()
    probe = type(src)(mf.mol, **src.settings())
    if probe.follows_density:
        probe._follow(dm)
    else:
        probe.build()
    op = probe.model
    op.normal = True  # request normal derivative integrals on this private surface
    v, vn = probe._solute(dm)
    delta = probe.surface['area']*vn-op._z(v)

    def energy(layer):
        dq = -op.g*op.solve(layer @ delta)
        return .5*float(v @ dq)

    return dict(yukawa=energy(op.y), difference=energy(op.y-op.s))


def compare(key, rows, gpu, axis=None, nle_source=None):
    mf = _reference(key, gpu, nle_source=nle_source)
    analysis = iso.analyze(mf)
    h = analysis['hessian'].transpose(0, 2, 1, 3).reshape(9, 9)
    g = analysis['gradient'].ravel()
    direct = {k: value[0] for k, value in zip(OFFSETS, rows)}
    row = dict(case=key, gpu=gpu, de=float(mf.e_tot)-direct[0][0],
               gradient=abs(g-direct[0][1:]).max(), points=analysis['points'],
               orca_points=sorted({r[2] for r in rows}), residual=max(r[1] for r in rows))
    v = _direction().ravel()
    for k in (2, 1):
        f = {i: (direct[i]-direct[0]) for i in OFFSETS}
        p, m, pp, mm = (f[k*i] for i in (1, -1, 2, -2))
        step = STEP*k
        first = (8.*(p-m)-pp+mm)/(12.*step)
        second = (16.*(p+m)-pp-mm)/(12.*step**2)
        row[str(step)] = dict(slope=g @ v-first[0], curvature=v @ h @ v-second[0],
                              gradient_derivative=abs(h @ v-first[1:]).max())
    if key in ('nle', 'nlelocal'):
        row['nle_source'] = mf.with_solvent.nle_source
        if row['nle_source'] == 'potential':
            row['fixed_field_change'] = field_probe(mf)
    if axis is not None:
        row['scan'] = pressure_scan(key, mf, h, gpu, axis)
    return row, h, analysis['dipole_derivative'].reshape(9, 3)


def frequencies(folder, key, tight, exe, full, target, fine=False):
    samples = {}
    name = 'full' if full else 'num'
    result = {}
    steps = (.005, .0025, .00125) if full else (.005, .0025)
    if fine:
        steps += (.000625, .0003125)
    for step in steps:
        path = folder/key/f'{name}{step}'
        inp = deck(key, job='NumFreq', increment=step, tight=tight, full=full)
        out = _prepare(path, inp, exe)
        count = out.count('Calculating gradient on displaced geometry')
        if count != (18 if full else 12):
            raise ValueError(f'wrong number of ORCA displacements at {path}')
        _, h, apt = _read(path, inp)
        current = samples[step] = (h, apt)
        if target is not None:
            def errors(pair):
                return dict(hessian=abs(pair[0]-target[0]).max(),
                            dipole_derivative=abs(pair[1]-target[1]).max())
            data = result[f'{name}{step}'] = dict(errors(current), displacements=count)
            if 2.*step in samples:
                data['extrapolated'] = errors([(4.*x-y)/3. for x, y in
                                               zip(current, samples[2.*step])])
    return result


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('folder', type=Path)
    cli.add_argument('--orca', type=Path)
    cli.add_argument('--workers', type=int, default=1)
    cli.add_argument('--gpu', action='store_true')
    cli.add_argument('--nle-source', choices=('potential', 'mixed'))
    cli.add_argument('--original-thresholds', action='store_true')
    cli.add_argument('--orca-only', action='store_true', help='run and check ORCA only')
    cli.add_argument('--numfreq', action='store_true')
    cli.add_argument('--axis', type=int, choices=range(9), help='GOSTSHYP area scan, 0-based')
    cli.add_argument('--fine', action='store_true', help='two further NumFreq halvings')
    cli.add_argument('--reduced', action='store_true')
    cli.add_argument('--select', choices=KEYWORDS, nargs='+')
    args = cli.parse_args()
    if args.fine and not args.numfreq:
        cli.error('--fine requires --numfreq')
    exe = args.orca.resolve() if args.orca else None
    tight = not args.original_thresholds
    for key in args.select or KEYWORDS:
        tasks = [(key, k, args.folder, exe, tight) for k in OFFSETS]
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            rows = list(pool.map(_direct, tasks))
        row = dict(case=key, n=len(rows), residual=max(r[1] for r in rows))
        target = None
        if not args.orca_only:
            row, h, apt = compare(key, rows, args.gpu, args.axis, args.nle_source)
            target = h, apt
        if args.numfreq:
            _prepare(args.folder/key/'analytic', deck(key, job='AnFreq', tight=tight), exe)
            row.update(frequencies(args.folder, key, tight, exe, True, target, args.fine))
        if args.reduced:
            row.update(frequencies(args.folder, key, tight, exe, False, target))
        print(json.dumps(row), flush=True)


if __name__ == '__main__':
    main()
