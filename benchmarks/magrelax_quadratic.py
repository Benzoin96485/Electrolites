"""Independent two-oscillator calculation and molecular curvature checks.

See docs/M3_MAGRELAX_QUADRATIC.md. The electron-phonon product matrices
below are constructed independently of the integrator's vertex contraction.
"""
import argparse
from dataclasses import replace
from hashlib import sha256
import json
import os
from pathlib import Path
import re

import numpy as np
from scipy.constants import c
from scipy.integrate import quad_vec

from benchmarks.magrelax import FIELD, molecule
from benchmarks import magrelax_orca as native
from electrolites import aniso, magrelax as mr

TERMS = ('linear', 'quadratic', 'incoherent', 'coherent')


ARCHIVE = native.ARCHIVE.with_name('magrelax_quadratic_orca7.json')
FE = ARCHIVE.with_name('magrelax_quadratic_fe.npz')
SCALES = ((1., 1.), (.5, .5), (2., 2.), (2., 1.), (1., 2.), (-1., 1.), (1., 0.), (0., 1.))


def native_case(a, b):
    v = np.zeros((3, 2, 2))
    v[0, 0, 1] = v[0, 1, 0] = a*.01
    v[1, 1, 1] = b*.2
    return [0., 15.], [10., 25., 40.], v


def native_scaling(root):
    """Check which vertices create the standalone Raman-I-only column."""
    root = root.resolve()
    source = root/'nh2'
    source.mkdir(parents=True)
    (source/'freq.inp').write_text(native.decks('nh2')[0])
    text = native._run(source, 'orca', 'freq.inp', 'freq')
    if 'ORCA TERMINATED NORMALLY' not in text:
        raise ValueError('incomplete frequency calculation')
    version = re.search(r'Program Version +([0-9.]+)', text)[1]
    exe = Path(os.environ['ORCA_PATH'])/'orca_magrelax'
    data = dict(version=version, driver_sha256=sha256(exe.read_bytes()).hexdigest(), runs=[])
    for k, (a, b) in enumerate(SCALES):
        text = native._synthetic(root, f'scale_{k}', *native_case(a, b), intervals=400)
        if 'ORCA MAGRELAX TERMINATED' not in text:
            raise ValueError('incomplete MAGRELAX control')
        keys = next(line.split()[2:] for line in text.splitlines() if 'Orbach-only' in line)
        table = native._table(text, 'Orbach-only', 5)
        data['runs'].append(dict(a=a, b=b, status=0, header=keys, rates=table))
    (root/ARCHIVE.name).write_text(json.dumps(data, indent=2)+'\n')


def example(gap):
    rng = np.random.default_rng(548)
    n = 3

    def hermitian(*axes):
        shape = (*axes, n, n)
        z = rng.normal(size=shape) + 1j*rng.normal(size=shape)
        return z+z.swapaxes(-2, -1).conj()

    w = .0004*hermitian(2, 2)
    return mr.SpinPhononModel([0., gap, 53.], [9., 17.], .07*hermitian(2),
                              quadratic_cm=w+w.swapaxes(0, 1))


def product_space(model):
    """Three number states per oscillator suffice for one quantum per leg."""
    v, w = model.coupling_cm, model.quadratic_cm
    lower = np.diag(np.sqrt([1., 2.]), 1)
    pos = lower + lower.T
    x = (np.kron(pos, np.eye(3)), np.kron(np.eye(3), pos))
    first = sum(np.kron(term, q) for term, q in zip(v, x))
    second = sum(.5*np.kron(w[a, b], u @ z)
                 for a, u in enumerate(x) for b, z in enumerate(x))
    return first, second


def independent(model, t, grid, gamma, *, reverse=False):
    """Adaptive integral over the complete signed energy of mode 0.

    Mode 1 is fixed by energy conservation. The occupation numbers below
    are 0 -> 1 or 1 -> 0, so that the ladder matrix element is unity.
    The thermal factors arise separately from averaging over occupations.
    """
    e = model.energies_cm
    v, w = product_space(model)
    lo, hi = grid.lower_cm, grid.upper_cm
    nu = model.frequency_cm
    i, f = (0, 1) if reverse else (1, 0)
    gap = e[i]-e[f]
    idx, a, b = np.indices((len(e), 3, 3)).reshape(3, -1)

    def leg(u, k):
        bose = (u > 0) + 1./np.expm1(abs(u)/(aniso.KB_CM*t))
        half = gamma[k]/2
        return bose*half/np.pi/((abs(u)-nu[k])**2+half**2)

    def density(x):
        y = gap-x
        if not lo <= abs(y) <= hi:
            return np.zeros(4)
        initial = 9*i+3*int(x < 0)+int(y < 0)
        final = 9*f+3*int(x > 0)+int(y > 0)
        h0 = e[idx] + a*abs(x) + b*abs(y)
        denom = h0[initial]-h0
        pv = denom/(denom**2 + grid.width**2)
        linear = (v[final]*pv) @ v[:, initial]
        direct = w[final, initial]
        sl, sd = abs(linear)**2, abs(direct)**2
        return leg(x, 0)*leg(y, 1)*np.array([sl, sd, sl+sd, abs(linear+direct)**2])

    cuts = [gap+k for k in (-hi, -lo, lo, hi)]
    g = 4*np.pi**2*c*100
    return g*sum(quad_vec(density, left, right, points=cuts, epsrel=5.e-12, epsabs=1.e-25)[0]
                 for left, right in [(-hi, -lo), (lo, hi)])


def quadrature(gap, device='cpu'):
    model = example(gap)
    t, gamma = 13., [2.5, 4.]
    grid = mr.RamanGrid(1., 25., 180, width=.77, backend=device)
    exact = independent(model, t, grid, gamma)
    reverse = independent(model, t, grid, gamma, reverse=True)
    np.testing.assert_allclose(reverse, exact*np.exp(-gap/(aniso.KB_CM*t)), rtol=1.e-11)
    tested = []
    for term in TERMS:
        r = model.rates(t, raman=replace(grid, vertices=term), fwhm=gamma)
        tested.append(r.raman_pairs()[1, 0])
    return exact, np.asarray(tested)


def cases(name, steps, output=None):
    if name == 'Fe':
        from benchmarks.magrelax_fe import prepare
        ref, h, solve = prepare()
        n, modes = 6, [0, 1, 2]
    else:
        ref, h, solve = molecule(name)
        n = {'CH2': 3, 'NH2': 2, 'O2': 3, 'NO': 4}[name]
        modes = None
    for step in steps:
        out = mr.qdpt_derivatives(ref, h, solve, levels=n, step=step, modes=modes,
                                  quadratic=True)
        m = out.model
        if output is not None:
            output.mkdir(parents=True, exist_ok=True)
            m.save_npz(output/f'{name}_{step}.npz')
        print(name, step, 'min overlap', min(out.overlaps.min(), out.pair_overlaps.min(initial=1.)),
              'curvatures', np.linalg.norm(m.quadratic_cm), np.linalg.norm(m.moment_curvature))
        yield name, m


def report(name, model, device):
    hi, panels = (800, 800) if name == 'Fe' else (5000, 2500)
    grid = mr.RamanGrid(0., hi, panels, backend=device)
    for term in TERMS:
        kw = dict(field=FIELD, raman=replace(grid, vertices=term), shape='damped',
                  fwhm=10., min_gap=.001)
        q = model.rates(20., **kw)
        print(term, 'two-phonon gap', q.two_phonon.gap_rate, '1->0', q.two_phonon.generator[0, 1],
              'total gap', q.gap_rate)


def native_replay():
    data = json.loads(ARCHIVE.read_text())
    grid = mr.RamanGrid(1., 300., 400, scheme='orca', vertices='linear')
    worst = np.zeros(3)
    for (a, b), row in zip(SCALES, data['runs'], strict=True):
        if (row['status'] or (a, b) != (row['a'], row['b'])
                or row['header'] != ['Orbach-only', 'Raman-I-only', 'Orbach+Raman']):
            raise ValueError('unexpected native controls')
        table = np.asarray(row['rates'])
        model = mr.SpinPhononModel(*native_case(a, b))
        result = model.sweep(table[:, 0], raman=grid, min_gap=.001)
        predicted = np.array([[r.one_phonon.gap_rate, r.two_phonon.gap_rate, r.gap_rate]
                              for r in result])
        expected = table[:, 1:]
        if np.any(predicted[expected == 0.]):
            raise ArithmeticError('failed a native zero')
        scaled = (predicted-expected)/np.where(expected == 0., 1., expected)
        worst = np.maximum(worst, np.max(abs(scaled), axis=0))
    print('ORCA', data['version'], 'one, two, combined max rel', worst)
    return worst


def sensitivity(device):
    model = mr.SpinPhononModel.load_npz(FE)
    cases = [(400, 10., 1.), (800, 10., 1.), (1600, 10., 1.), (800, 5., 1.),
             (800, 20., 1.), (800, 10., .5), (800, 10., 2.)]
    for panels, fwhm, width in cases:
        grid = mr.RamanGrid(0., 800., panels, width=width, backend=device)
        result = model.rates(20., field=FIELD, shape='damped', fwhm=fwhm, min_gap=.001, raman=grid)
        print('Fe', panels, fwhm, width, result.two_phonon.gap_rate, result.gap_rate)
        if (panels, fwhm, width) == (800, 10., 1.):
            print('1->0 pairs', result.raman_pairs())
            secular = model.secular(20., field=FIELD, shape='damped', fwhm=fwhm,
                                    min_gap=.001, raman=grid)
            print('secular max absolute deviation', abs(secular.diagonal_block-result.total.generator).max())


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cases', nargs='+', choices=['Fe', 'CH2', 'O2', 'NH2', 'NO'], default=[])
    parser.add_argument('--device', choices=['cpu', 'gpu'], default='cpu')
    parser.add_argument('--steps', nargs='+', type=float, default=[.04, .02, .01])
    parser.add_argument('--save', type=Path)
    parser.add_argument('--fe', action='store_true', help='sensitivity for archived [FeCl4]-')
    parser.add_argument('--native', type=Path, help='fresh scratch directory, requires ORCA_PATH')
    parser.add_argument('--load', nargs='+', type=Path, default=[])
    args = parser.parse_args()
    native_replay()
    if args.fe:
        sensitivity(args.device)
    if args.native:
        native_scaling(args.native)
    for gap in [0., .3, 4., 25., 45.]:
        exact, tested = quadrature(gap, args.device)
        print('gap', gap, 'explicit Fock space', exact, 'max rel', max(abs(tested/exact-1)))
    for name in args.cases:
        for species, m in cases(name, args.steps, args.save):
            report(species, m, args.device)
    for path in args.load:
        print(path.name)
        report(path.name.partition('_')[0], mr.SpinPhononModel.load_npz(path), args.device)
