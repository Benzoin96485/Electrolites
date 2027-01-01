"""Fe8 interference and POLY_ANISO empirical centers. See M3_ANISO_TUNNELING.md."""
import argparse
import json
from pathlib import Path
import re

import numpy as np

from benchmarks.aniso import numbers
from benchmarks.aniso_virtual import DATA as VIRTUAL
from electrolites import aniso, aniso_giant_spin as gs, aniso_tunneling as at

DATA = VIRTUAL.with_name('aniso_tunneling_orca7.json')
X, Y, Z = np.eye(3)
REVERSAL = np.eye(21)[::-1]
QUADRATIC = [(.10, .15), (.35, .41)]
QUARTIC = [(.17, .24), (.55, .65), (.96, 1.08), (1.25, 1.34)]
ERROR = 'NNEQ: |E/D| for center  1 > 1/3'


def fe8(quartic=True):
    """Wernsdorfer et al., cond-mat/9912123, Eqs. 1–3 and Sec. IV."""
    d, c = (.292, -2.9e-5) if quartic else (.275, 0.)
    return gs.from_coefficients(10, {(2, 0): -aniso.KB_CM*d/3,
                                     (2, 2): aniso.KB_CM*.046,
                                     (4, 4): aniso.KB_CM*2*c}, g=2.)


def resonance(m, order=0, bx=0., by=0.):
    return at.crossing(m, np.array([-.025, .025])+.215*order, Z,
                       offset=[bx, by, 0.], lower=order)


def high_precision(quartic, starts, dps=35):
    """Independent ladder matrices in kelvin, with arbitrary precision."""
    from mpmath import mp

    with mp.workdps(dps):
        d, c = (mp.mpf('.292'), mp.mpf('-2.9e-5')) if quartic else (mp.mpf('.275'), 0)
        z = mp.diag([10-i for i in range(21)])
        sp, plus, minus = mp.zeros(21), mp.zeros(21, 11), mp.zeros(21, 10)
        plus[10, 10] = 1
        for j in range(20):
            sp[j, j+1] = mp.sqrt((j+1)*(20-j))
        for j in range(10):
            plus[j, j] = plus[20-j, j] = minus[j, j] = mp.sqrt(mp.mpf('.5'))
            minus[20-j, j] = -minus[j, j]
        h = -d*z**2+mp.mpf('.046')*(sp**2+sp.T**2)/2+c*(sp**4+sp.T**4)
        k = (sp+sp.T)*(mp.mpf(str(aniso.MUB_CM))/mp.mpf(str(aniso.KB_CM)))
        hp, kp = plus.T*h*plus, plus.T*k*plus
        hm, km = minus.T*h*minus, minus.T*k*minus

        def signed(x):
            return mp.eigsy(hp+x*kp, eigvals_only=True)[0]-mp.eigsy(hm+x*km, eigvals_only=True)[0]

        roots = [mp.findroot(signed, (x-.00001, x+.00001), tol=mp.mpf('1.e-20')) for x in starts]
        return float(abs(signed(0))), np.array(list(map(float, roots)))


def inputs():
    """Original unscaled and scaled versions, plus independent ratio tests."""
    ratios = [(-.2, .049), (-.2, .05), (-.2, -.05), (-.2, .065), (-.2, .067),
              (-.2, .25), (-.2, -.25), (-1., .25), (-1., -.25), (-2., .4),
              (-1., .4), (.2, .25), (.2, .065), (.2, .067), (.75, -.25),
              (.74, -.25), (-.2, .01), (-.2, .0)]
    cases = {f'g{i:02}': (3, f'{d} {r}') for i, (d, r) in enumerate(ratios)}
    d0 = -.275*aniso.KB_CM
    e0 = .046*aniso.KB_CM
    for label, n in [('fe8', 21), ('s1', 3), ('s2', 5), ('s3', 7),
                     ('s4', 9), ('half', 4), ('s6', 13)]:
        d, e = (d0, e0) if label == 'fe8' else (-.2, .05)
        for sign, suffix in [(1, 'x'), (-1, 'y')]:
            cases[label+suffix] = n, f'{d:.15f} {sign*e/d:.15f}'
    for name in ('fe8x', 'fe8y', 's1x', 's1y', 's2x', 's3x', 's4x', 'halfx', 's6x'):
        n, pair = cases[name]
        d, ratio = pair.split()
        cases[name+'_scaled'] = n, f'{4*float(d):.15f} {ratio}'
    for name in ('g03', 'g04', 'g09', 'g10', 'fe8x'):
        cases[name+'_half'] = cases[name]
        if name.startswith('g'):
            cases['mini-'+name+'_half'] = cases[name]
    cases['fe8r'] = 21, f'{d0:.15f} {e0:.15f}'
    cases['fe8m'] = 21, f'{d0:.15f} {-e0:.15f}'
    for name, (n, pair) in cases.items():
        spectator = 2 if name.endswith('_half') else 1
        table = f"""&POLY_ANISO
NNEQ
 2 F
 1 1
 {n} {spectator}
 B B
 2.0 2.0 2.0 {pair}
 2.0 2.0 2.0 0.0 0.0
PAIR
 1
 1 2 0.0
"""
        if not name.startswith('mini-'):
            field = '0.0004 2.4004 13' if name.endswith('_scaled') else '0.0001 0.6001 13'
            table += f"""TINT
 1.5 8.5 3
HINT
 {field}
TMAG
 2 2.5 8.5
ERAT
 1.0
MAVE
 1 3
ZEEM
 4
 1 0 0
 0 1 0
 0 0 1
 1 -2 3
PRLV
 2
"""
        yield name, table+'End of Input\n'


def prepare(root):
    for name, settings in inputs():
        path = root/name
        path.mkdir(parents=True)
        (path/'poly.in').write_text(settings)


def params(settings):
    lines = settings.splitlines()
    n, spectator = map(int, lines[4].split())
    d, ratio = map(float, lines[6].split()[-2:])
    return n, spectator, d, ratio


def collect(root):
    records = {}
    for name, settings in inputs():
        path = root/name
        if (path/'poly.in').read_text() != settings:
            raise ValueError(f'unexpected input for {name}')
        text = (path/'poly.out').read_text()
        status = int((path/'poly.status').read_text())
        ok = 'POLY_ANISO ENDED  OK' in text
        if status or not ok and (ERROR not in text or 'THE CODE WILL STOP NOW' not in text):
            raise ValueError(f'incomplete result for {name}')
        row = records[name] = dict(input=settings, status=status, ok=ok)
        if not ok:
            row['error'] = ERROR
            continue
        n, spectator, d, ratio = params(settings)
        for tag, value in [('D', d), ('E/D', ratio)]:
            s = re.search(rf'^ +{tag} factor \(from input\).*: +(\S+)', text, re.M)[1]
            np.testing.assert_allclose(float(s), value, atol=5.1e-5, rtol=0.)
        size = n*spectator
        rows = text.split('EigenValues of the Magnetic Interaction')[1].split('EigenVectors')[0]
        levels = [numbers(x)[-1] for x in rows.splitlines() if re.match(r'^\s+\d+\s+\|', x)]
        if len(levels) != size:
            raise ValueError('missing levels')
        row['levels'] = levels
        if 'ZEEM' not in settings:
            continue
        if f'included  {size} exchange states' not in text:
            raise ValueError('unexpected truncation')
        first, last, count = settings.split('HINT\n')[1].splitlines()[0].split()
        row['zeeman'] = []
        for j, n in enumerate([X, Y, Z, X-2*Y+3*Z], 1):
            f = path/f'zeeman_energy_{j:03d}.dat'
            axis = np.array(f.read_text().splitlines()[0].split(':')[1].split(), float)
            np.testing.assert_allclose(axis, n/np.linalg.norm(n), atol=1.e-12, rtol=0.)
            table = np.loadtxt(f)
            if table.shape != (int(count), size+1) or not np.isfinite(table).all():
                raise ValueError('missing field levels')
            np.testing.assert_allclose(table[:, 0], np.linspace(float(first), float(last), int(count)),
                                       rtol=0., atol=1.e-10)
            row['zeeman'].append(table[:, 1:].tolist())
    return records


def compare(row, *, convention='ratio'):
    """Actual r, opposite sign or energy interpretation of the fifth field."""
    n, spectator, d, r = params(row['input'])
    e = {'ratio': r*d, 'opposite': -r*d, 'energy': r}[convention]
    m = gs.from_coefficients((n-1)/2, {(2, 0): d/3, (2, 2): e}, g=2.).model()
    zero = abs(np.repeat(m.energies_cm, spectator)-row['levels']).max()
    if 'zeeman' not in row:
        return zero, 0., 0.
    first, last, count = row['input'].split('HINT\n')[1].splitlines()[0].split()
    fields = np.linspace(float(first), float(last), int(count))
    mult = np.arange(spectator)*2+1-spectator
    errors = []
    for direction, levels in zip([X, Y, Z, X-2*Y+3*Z], row['zeeman'], strict=True):
        axis = direction/np.linalg.norm(direction)
        ref = np.array([np.sort(np.add.outer(m.levels(axis*b), mult*aniso.MUB_CM*b).ravel())
                        for b in fields])
        errors.append(ref-levels)
    err = np.array(errors)
    return zero, abs(err).max(), abs(err[0, :, 1]-err[0, :, 0]).max()


def report(saved, precise):
    accepted = [(name, row) for name, row in saved.items() if row['ok']]
    print('Native', len(accepted), 'successful of', len(saved), 'cases')
    print('zero-field and Zeeman counts',
          sum(len(r['levels']) for _, r in accepted),
          sum(np.size(r['zeeman']) for _, r in accepted if 'zeeman' in r))
    print('Max errors across accepted cases', np.max([compare(r) for _, r in accepted], axis=0))
    for name in ('g01', 'g03_half', 'fe8x_scaled'):
        print(name, *(compare(saved[name], convention=c) for c in ('ratio', 'opposite', 'energy')))
    for quartic, windows in [(False, QUADRATIC), (True, QUARTIC)]:
        m = fe8(quartic)
        roots = [at.quench(m, b, X, REVERSAL).field_t for b in windows]
        ground = resonance(m)
        print('quartic', quartic, 'zero K', ground.splitting_cm/aniso.KB_CM)
        print('hard-axis quenches and spacings T', roots, np.diff(roots))
        if precise:
            print('independent ladder', high_precision(quartic, roots))
    for order in range(3):
        for bx in (0., .2):
            r = resonance(fe8(), order, bx)
            print('n, Bx, Bz, gap K, resolved', order, bx, r.field_t,
                  r.splitting_cm/aniso.KB_CM, r.resolved)
    for speed in (.001, .1):
        p = ground.passage(speed)
        ends = p.width_t*np.array([-64, 64])
        finite = at.propagate(ground.two_state(), ends, Z, speed)
        print('T/s, LZ, local finite, norm error', speed, p.switch_probability,
              finite.populations[0], finite.unitarity_error)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    group = ap.add_mutually_exclusive_group()
    group.add_argument('--prepare', type=Path)
    group.add_argument('--collect', type=Path)
    ap.add_argument('--precise', action='store_true')
    args = ap.parse_args()
    if args.prepare:
        prepare(args.prepare)
    else:
        if args.collect:
            DATA.write_text(json.dumps(collect(args.collect), separators=(',', ':'),
                                       allow_nan=False)+'\n')
        report(json.loads(DATA.read_text()), args.precise)
