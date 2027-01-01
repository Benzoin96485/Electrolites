"""Magnetocaloric checks from measured molecular parameters and native tables.

Run python -m benchmarks.aniso_magnetocaloric [--collect DIR].
See docs/M3_ANISO_MAGNETOCALORIC.md for assumptions and data sources.
"""
import argparse
import hashlib
import json
from pathlib import Path
import re

import numpy as np
from scipy.integrate import simpson
from scipy.special import entr, softmax

from benchmarks.aniso import numbers
from benchmarks.aniso_zeeman import DATA as CUT, model, replay
from electrolites import aniso, aniso_magnetocaloric as mc

DATA = CUT.with_name('aniso_magnetocaloric_orca7.json')
Z = np.array([0., 0., 1.])
T = 4.5
DT = .04
CO_TEMPS = T + np.array([-2, -1, 1, 2])*DT
GD_TEMPS = np.array([.8, 1.8, 3.7])


def gd_pair(coupled=True):
    """Two S=7/2 centers. Literature acetate J/k_B = +0.068 K, g = 2.01."""
    g = 2.01 if coupled else 2.
    j = .068*aniso.KB_CM if coupled else 0.
    s = aniso._spin(3.5)
    site = aniso.SpinOrbitModel(np.zeros(8), s, (g-aniso.GE)*s)
    return aniso.couple([aniso.Center(site, 8)]*2, [(0, 1, j)], excited=False)


def gd_analytic(fields, coupled=True):
    """Independent total-spin basis, shifted by the zero-field ground energy."""
    g = 2.01 if coupled else 2.
    j = .068*aniso.KB_CM if coupled else 0.
    rows = [.5*j*(56.-s*(s+1))+g*aniso.MUB_CM*fields*m
            for s in range(8) for m in range(-s, s+1)]
    return np.sort(np.stack(rows, axis=-1), axis=-1)


def _directions(text, fields, temps, nd):
    lines = text.splitlines()
    tables, directions = [], []
    for i, line in enumerate(lines):
        if 'Magnetization Vector' in line:
            n = numbers(' '.join(lines[i-5:i-2]))
            directions.append(n)
            np.testing.assert_allclose(numbers(lines[i-2]), [temps[(len(directions)-1)//(2*nd)]])
            table = np.array([numbers(x) for x in lines[i+2:i+2+len(fields)]])
            np.testing.assert_allclose(table[:, 0], fields, atol=.00051, rtol=0.)
            tables.append(table[:, -1])
    # Both utilities append the two (one for Gd) ZEEM directions to MVEC.
    dirs = np.array(directions).reshape(-1, nd, 3)
    np.testing.assert_allclose(dirs, np.broadcast_to(dirs[0], dirs.shape))
    arr = np.array(tables).reshape(len(temps), 2, nd, len(fields))
    np.testing.assert_array_equal(arr[:, 0], arr[:, 1])
    return dirs[0], arr[:, 0].transpose(1, 0, 2)


def _powder(text, fields):
    table = text.split('HIGH-FIELD POWDER MAGNETIZATION')[1].split('STATISTICAL SUM')[1]
    np.testing.assert_allclose(numbers(table.splitlines()[0]), CO_TEMPS)
    records = [numbers(x) for x in table.splitlines() if re.match(r'^ +\d+\.\d+\s+\|', x)]
    data = np.array(records)
    np.testing.assert_allclose(data[:, 0], fields, atol=1.e-7)
    if 'averaged on  185 directions' not in text:
        raise ValueError('use the native 185-direction hemisphere')
    return data[:, 2:].T


def collect(root):
    archive, _ = replay()
    cases = {}
    for name in ('co_45', 'co_89', 'cl_45', 'cl_89', 'gd2', 'gd_free'):
        path = root / 'native' / name
        text = (path / 'o').read_text()
        gd = name.startswith('gd')
        marker = 'POLY_ANISO' if gd else 'SINGLE_ANISO'
        if (int((path / 'status').read_text()) or f'{marker} ENDED  OK' not in text
                or f'included  {64 if gd else 40} exchange states' not in text):
            raise ValueError('incomplete run or truncated Zeeman basis')
        if not gd:
            electronic = next(path.glob('*.anisofile'))
            if hashlib.sha256(electronic.read_bytes()).hexdigest() != archive['sha256'][int(name.startswith('cl'))]:
                raise ValueError('mismatched electronic file')
        fields = np.linspace(.125, 7.125, 15) if gd else np.linspace(.125, 5.625, int(name[-2:]))
        dirs, m = _directions(text, fields, GD_TEMPS if gd else CO_TEMPS, 1 if gd else 2)
        en = []
        for i, n in enumerate(dirs, 1):
            f = path / f'zeeman_energy_{i:03d}.dat'
            direction = f.read_text().splitlines()[0].split(':')[1].split()
            np.testing.assert_allclose(np.array(direction, float), n, atol=1.e-12)
            data = np.loadtxt(f)
            np.testing.assert_allclose(data[:, 0], fields, atol=1.e-9)
            if data.shape[1] != (65 if gd else 41) or np.any(np.diff(data[:, 1:], axis=1) < 0.):
                raise ValueError('incomplete or unsorted native table')
            en.append(data[:, 1:] if gd else data[[0, -1], 1:])
        if not gd:
            m = np.concatenate((m, _powder(text, fields)[None]))
        cases[name] = dict(input=(path/'in').read_text(), fields=fields.tolist(),
                           directions=dirs.tolist(), moment=m.tolist(), levels=np.array(en).tolist())
    return dict(sha256=archive['sha256'], cases=cases)


def native_entropy(levels, t):
    p = softmax(-np.asarray(levels)/(aniso.KB_CM*t), axis=-1)
    return mc.R*entr(p).sum(axis=-1)


def compare(saved):
    archive, co = replay()
    if saved['sha256'] != archive['sha256']:
        raise ValueError('mismatched archive')
    models = [model(co), model(archive['cobalt'])]
    for name, row in saved['cases'].items():
        b = np.array(row['fields'])
        m = np.array(row['moment'])
        levels = np.array(row['levels'])
        if name.startswith('gd'):
            coupled = name == 'gd2'
            system = gd_pair(coupled)
            t = GD_TEMPS[:, None]
            result = mc.thermodynamics(system, t, b, orientation=Z)
            analytic = gd_analytic(b, coupled)
            entropy = native_entropy(levels[0], t[..., None])
            yield name, dict(energy=abs(analytic-levels[0]).max(),
                             moment=abs(m[0]-result.moment_mu_b).max(),
                             entropy=abs(entropy-result.entropy_j_mol_k).max())
            continue
        system = models[int(name.startswith('cl'))]
        # Use printed magnetic moments only, without analytic derivatives.
        derivative = np.array([1., -8., 8., -1.]) @ m/(12*DT)
        native = mc.J_MOL*simpson(derivative, x=b, axis=-1)
        ds = np.array([mc.isothermal(system, T, b[0], b[-1], orientation=n, order=31)
                       for n in [*row['directions'], 'powder']])
        direct = np.diff(native_entropy(levels, T), axis=1)[:, 0]
        yield name, dict(z=ds[0], oblique=ds[1], powder=ds[2], maxwell=abs(native-ds).max(),
                         endpoint=abs(direct-ds[:2]).max(), powder_error=abs(native[-1]-ds[-1]))


def materials():
    """Compare near the published field and temperature points, without fitting."""
    g = gd_pair(coupled=False)
    pair = gd_pair()
    # The independent model contains two copies of the gadolinium formate ion.
    data = [('formate', g, .29230*2, 1.8, 7., 56.), ('formate', g, .29230*2, .8, 1., 31.2),
            ('acetate', pair, .81289, 1.8, 7., 40.6), ('acetate', pair, .81289, .5, 1., 27.)]
    for name, system, mass, temp, field, observed in data:
        calc = -float(mc.isothermal(system, temp, 0., field, orientation=Z))/mass
        yield name, temp, field, calc, observed


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--collect', type=Path)
    args = ap.parse_args()
    if args.collect:
        DATA.write_text(json.dumps(collect(args.collect), separators=(',', ':'), allow_nan=False)+'\n')
    saved = json.loads(DATA.read_text())
    for key, row in compare(saved):
        print(key, ' '.join(f'{k}={v:.8g}' for k, v in row.items()))
    print('material   T/K field/T -dS(calc) -dS(exp) in J/(kg K)')
    for key, t, b, pred, obs in materials():
        print(f'{key:9} {t:.1f} {b:.1f} {pred:.5f} {obs:.1f}')
    for modes in (6., 18.):
        r = mc.adiabatic(gd_pair(), [1.8, .5], 0., [7., 1.], orientation=Z,
                         lattice=mc.Debye(61.6, modes))
        print(f'acetate, {modes:g} lattice modes, dT/K {r.delta_temperature}')
