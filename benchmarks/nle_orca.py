"""Paired NLE sources against independent ORCA 7.0.0 calculations.

Run with --orca /path/to/orca and a new local directory, then omit
--orca to replay. --numfreq requests 18 displacements at each step.
--pbe0 compares paired vacuum and solution EnGrad calculations.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
import json
from pathlib import Path
import re

import numpy as np
from pyscf import gto

from benchmarks.draco_hessian_orca import _read
from benchmarks.isodensity_orca import OFFSETS, STEP, _direction, _prepare
from benchmarks.moist import BOHR, EPS_INF
from benchmarks.moist_dft import AMIDOGEN, WATER
from benchmarks.nle_source import build
from electrolites import nle_hessian
from electrolites._population import host


@dataclass(frozen=True)
class Case:
    cavity: str = 'DROP'
    point: bool = False
    spin: int = 0
    length: float = 20.  # ORCA uses angstrom
    high: float = EPS_INF
    points: int = 110
    tighter: bool = False
    tolerance: float = 1.e-8
    pbe0: bool = False
    gas: bool = False

    def mol(self):
        return gto.M(atom=AMIDOGEN if self.spin else WATER, spin=self.spin,
                     basis='def2-svp', verbose=0)

    def deck(self, k=0, step=None):
        mol = self.mol()
        geometry = '\n'.join(el+' '+' '.join(f'{v:.15g}' for v in x)
                             for el, x in zip(mol.elements, mol.atom_coords()+k*STEP*_direction()))
        grid = '' if self.cavity == 'ISWIG' else ' %drop\n  WLeb_Prune 0\n end\n'
        esp = '' if self.point else ' ESP gaussian\n'
        tag = {'DROP': 'SVDW-DROP', 'ISWIG': 'ISWIG', 'ISODENSITY': 'ISODENSITY'}[self.cavity]
        job = 'NumFreq' if step else 'EnGrad'
        freq = (f'%freq CentralDiff true Increment {step} TransInvar false '
                'NumHessTransInvar false end\n' if step else '')
        gx, err = ('1e-11', '1e-12') if self.tighter else ('1e-9', '1e-10')
        method = 'HF'
        if self.pbe0:
            method = ('UKS' if self.spin else 'RKS')+' PBE0 NOCOSX NORI DEFGRID3'
        phase = '' if self.gas else f' NONLOCAL(water) {tag}'
        solvent = '' if self.gas else (
            f'%moist\n Num_Leb {self.points}\n{esp} %nonlocal\n'
            f'  Lambda {self.length}\n  Eps_Inf {self.high}\n end\n{grid}end\n')
        return (f'! {method} Bohrs def2-SVP VeryTightSCF NoSOSCF {job} NoAutoStart{phase}\n'
                f'%maxcore 1700\n{solvent}{freq}'
                f'%scf ConvCheckMode 0 Thresh 1e-14 TCut 1e-15 TolE 1e-12 TolG {gx} TolX {gx} '
                f'TolErr {err} MaxIter 250 TolRMSP {err} TolMaxP {gx} DirectResetFreq 1 end\n'
                f'* xyz 0 {self.spin+1}\n{geometry}\n*\n')

    def scf(self, gpu):
        # Keep the same electronic response path in vacuum, with both
        # dielectric constants one. All solvent derivatives then vanish.
        eps, high = (1., 1.) if self.gas else (78.355, self.high)
        return build(self.mol(), cavity=self.cavity, point=self.point, eps=eps, high=high,
                     order={110: 17, 170: 21}[self.points], gpu=gpu,
                     scheme=None if self.cavity == 'ISWIG' else 'ORCA7',
                     xc='pbe0' if self.pbe0 else None, grid=(99, 590),
                     length=self.length/BOHR, tolerance=self.tolerance)


CASES = {'drop': Case(), 'iswig': Case('ISWIG'), 'small': Case(length=2.),
         'large': Case(point=True, length=60., high=4.),
         'local': Case(high=78.355), 'radical': Case(spin=1),
         'iso': Case('ISODENSITY', point=True, points=170),
         'iso-radical': Case('ISODENSITY', spin=1, point=True)}
STEPS = (.005, .0025, .00125)


def _output(case, path, inp, exe):
    out = _prepare(path, inp, exe)
    echo = re.findall(r'^\| *\d+> (.*)$', out, flags=re.M)
    if echo[:-1] != inp.splitlines():
        raise ValueError(f'unexpected ORCA input echo at {path}')
    name = {'DROP': 'SvdW-DROP', 'ISWIG': 'iSwiG', 'ISODENSITY': 'Isodensity-DROP'}[case.cavity]
    if not case.gas and name.lower()+' cavity' not in out.lower():
        raise ValueError(f'unexpected ORCA cavity at {path}')

    def field(label):
        found = re.findall(re.escape(label)+r'\s+\.\.\.\s+(\S+)', out)
        if not found or not np.isfinite(float(found[-1])):
            raise ValueError(f'missing or nonfinite ORCA {label} at {path}')
        return float(found[-1])

    if case.gas:
        if 'correlation length' in out.lower():
            raise ValueError(f'unexpected nonlocal dielectric in vacuum at {path}')
    elif (abs(field('Epsilon')-78.355) > 6.e-7
          or abs(field('Epsilon (high-frequency)')-case.high) > 6.e-7
          or abs(field('Correlation length')-case.length/BOHR) > 2.e-6):
        raise ValueError(f'unexpected NLE settings at {path}')
    return out, field('Last Orbital Gradient')


def _sample(case, directory, k, exe):
    path = directory/f'point{k:+d}'
    out, orbital = _output(case, path, case.deck(k), exe)
    raw = [s for s in (path/'case.engrad').read_text().splitlines()
           if s.strip() and not s.lstrip().startswith('#')]
    final = float(re.findall(r'FINAL SINGLE POINT ENERGY +([-0-9.]+)', out)[-1])
    if len(raw) != 14 or int(raw[0]) != 3 or abs(float(raw[1])-final) > 1.e-9:
        raise ValueError(f'inconsistent ORCA energy at {path}')
    mol = case.mol()
    atoms = np.array([row.split() for row in raw[11:]], float)
    geom = np.column_stack((mol.atom_charges(), mol.atom_coords()+k*STEP*_direction()))
    if atoms.shape != geom.shape or not np.allclose(atoms, geom, atol=1.e-7, rtol=0.):
        raise ValueError(f'unexpected geometry at {path}')
    values = np.array(raw[1:11], float)
    if not np.isfinite(values).all():
        raise ValueError(f'nonfinite ORCA gradient or energy at {path}')
    return values, orbital


def _frequency(case, directory, step, exe):
    path = directory/f'full{step}'
    inp = case.deck(step=step)
    out, _ = _output(case, path, inp, exe)
    if out.count('Calculating gradient on displaced geometry') != 18:
        raise ValueError(f'incomplete ORCA NumFreq at {path}')
    hess, dipole = _read(path, inp)[1:]
    if not np.isfinite(hess).all() or not np.isfinite(dipole).all():
        raise ValueError(f'nonfinite ORCA NumFreq at {path}')
    return hess, dipole


def trace_control(mf):
    """Change the source and trace equations independently at one fixed density.

    Solve the two right hand sides at once with each discrete boundary
    operator. No geometry derivatives or reoptimization in this diagnostic.
    """
    src = mf.with_solvent
    solvent = type(src)(mf.mol, **src.settings())
    energy, _ = solvent.kernel(mf.make_rdm1())
    model = solvent.model
    v, vn = map(host, solvent._fields)
    s, w, y, outer = map(host, (model.s, model.w, model.y, model.outer))
    area, c, g = host(model.area), model.c, model.g
    eye = 2.*np.pi*np.eye(len(v))
    plus, minus = w+eye, w-eye
    z = np.linalg.solve(s, minus @ v)
    source = np.column_stack((y @ z, minus @ v+(y-s) @ (area*vn)))
    source = -(1.-c)*(outer @ v)[:, None]-g*source

    def values(inner, flux):
        left = s-c*np.linalg.solve(minus, flux)
        charges = np.linalg.solve(outer @ left+g*y @ inner, source)
        return .5*v @ charges

    transpose = values(plus.T, s @ plus.T)
    b = plus @ s
    direct = values(np.linalg.solve(s, b), b)
    if abs(direct[1]-float(energy)) > 1.e-10:
        raise RuntimeError('three-field energy and diagnostic disagree')
    return dict(transpose_potential=transpose[0], transpose_mixed=transpose[1],
                direct_potential=direct[0], direct_mixed=direct[1],
                trace_defect=abs(b-s @ plus.T).max())


def compare(case, rows, matrices, gpu):
    mf = case.scf(gpu)
    result = nle_hessian.analyze(mf)
    h = result['hessian'].transpose(0, 2, 1, 3).reshape(9, 9)
    apt = result['dipole_derivative'].reshape(9, 3)
    g = result['gradient'].ravel()
    direct = {k: row[0] for k, row in rows.items()}
    out = dict(energy=float(mf.e_tot)-direct[0][0], gradient=abs(g-direct[0][1:]).max(),
               points=result['points'], response=result['response_residual'])
    out['traces'] = trace_control(mf)
    v = _direction().ravel()
    for k in (2, 1):
        p, m, pp, mm = (direct[i*k]-direct[0] for i in (1, -1, 2, -2))
        step = STEP*k
        first = (8.*(p-m)-pp+mm)/(12.*step)
        second = (16.*(p+m)-pp-mm)/(12.*step**2)
        out[str(step)] = dict(gradient_derivative=abs(h @ v-first[1:]).max(),
                              curvature=v @ h @ v-second[0], slope=g @ v-first[0])

    def diffs(a, b):
        return dict(hessian=abs(a-h).max(), dipole=abs(b-apt).max())

    for step, (a, b) in matrices.items():
        row = out[f'full{step}'] = diffs(a, b)
        if 2.*step in matrices:
            x, y = matrices[2.*step]
            row['extrapolated'] = diffs((4.*a-x)/3., (4.*b-y)/3.)
    return out


def _paired(case, directory, args, exe):
    """Compare solvent increments after independently relaxing both phases."""
    record, errors = {}, {}
    for phase in ('gas', 'solution'):
        model = replace(case, gas=phase == 'gas', pbe0=True)
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            refs = {k: pool.submit(_sample, model, directory/phase, k, exe) for k in OFFSETS}
            rows = {k: job.result() for k, job in refs.items()}
        record[phase] = dict(orbital=max(z[1] for z in rows.values()))
        if args.orca_only:
            continue
        mf = model.scf(args.gpu)
        result = nle_hessian.analyze(mf)
        hu = result['hessian'].transpose(0, 2, 1, 3).reshape(9, 9) @ _direction().ravel()
        error = errors[phase] = dict(energy=float(mf.e_tot)-rows[0][0][0],
                                     gradient=result['gradient'].ravel()-rows[0][0][1:])
        for k in (2, 1):
            p, m, pp, mm = (rows[i*k][0][1:] for i in (1, -1, 2, -2))
            error[str(STEP*k)] = hu-(8.*(p-m)-pp+mm)/(12.*STEP*k)
    if errors:
        errors['increment'] = {k: z-errors['gas'][k] for k, z in errors['solution'].items()}
        for phase, row in errors.items():
            values = {k: np.max(abs(z)) if k != 'energy' else z for k, z in row.items()}
            record.setdefault(phase, {}).update(values)
    return record


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('folder', type=Path)
    cli.add_argument('--orca', type=Path)
    cli.add_argument('--workers', type=int, default=1)
    cli.add_argument('--gpu', action='store_true')
    cli.add_argument('--numfreq', action='store_true')
    cli.add_argument('--pbe0', action='store_true', help='paired vacuum and solution gradients')
    cli.add_argument('--tighter', action='store_true', help='tighten ORCA density and orbital targets')
    cli.add_argument('--tolerance', type=float, default=1.e-8, help='local SCF gradient threshold')
    cli.add_argument('--orca-only', action='store_true')
    cli.add_argument('--select', nargs='+', choices=CASES)
    args = cli.parse_args()
    exe = args.orca.resolve() if args.orca else None
    if args.pbe0 and args.numfreq:
        cli.error('--pbe0 is a paired EnGrad check. Omit --numfreq.')
    for key in args.select or (('iso', 'radical') if args.pbe0 else CASES):
        case = replace(CASES[key], tighter=args.tighter, tolerance=args.tolerance)
        directory = args.folder/key
        if args.pbe0:
            out = _paired(case, directory, args, exe)
            print(json.dumps(dict(case=key, gpu=args.gpu, tighter=args.tighter,
                                  tolerance=args.tolerance, **out)), flush=True)
            continue
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            refs = {k: pool.submit(_sample, case, directory, k, exe) for k in OFFSETS}
            freq = {t: pool.submit(_frequency, case, directory, t, exe)
                    for t in STEPS if args.numfreq}
            rows = {k: job.result() for k, job in refs.items()}
            matrices = {k: job.result() for k, job in freq.items()}
        record = dict(case=key, gpu=args.gpu, tighter=args.tighter, tolerance=args.tolerance,
                      orbital=max(z[1] for z in rows.values()))
        if not args.orca_only:
            record.update(compare(case, rows, matrices, args.gpu))
        print(json.dumps(record), flush=True)


if __name__ == '__main__':
    main()
