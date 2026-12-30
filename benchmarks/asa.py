"""ORCA 7.0.0 ASA forward spectra and fits with every third grid point withheld."""
import argparse
import json
from pathlib import Path
import re

import numpy as np

from benchmarks.vibrations import write_fixture
from electrolites import asa

DATA = Path(__file__).with_name('data')/'asa_orca7.json'
SIMPLE = ('gauss', 'lorentz', 'voigt', 'three', 'blend', 'two')
IMDHO = ('lor1', 'lor2', 'lor3', 'voigt1', 'voigt2', 'other1', 'other2', 'other3')


def parameters(deck):
    """Read only the two fixed deck layouts used by these controls."""
    states = deck.split('$el_states\n')[1].split('\n\n')[0].splitlines()
    e, g, s, mu = np.array([[float(v) for v in line.split()[1:5]] for line in states[1:]]).T
    if len(e) != int(states[0]) or 'AbsScaleMode Ext' not in deck:
        raise ValueError('expected one row per state and absolute absorption')
    if 'Model Simple' in deck:
        return dict(energy=e, dipole=mu, gamma=g, sigma=s)

    def vector(block, skip):
        lines = deck.split(block+'\n')[1].split('\n\n')[0].splitlines()[skip:]
        return np.array([float(line.split()[1]) for line in lines])

    if len(e) != 1 or 'Model IMDHO' not in deck or 'RamanOrder 2' not in deck:
        raise ValueError('expected a single IMDHO state and two Raman orders')
    return dict(e00=e[0], dipole=mu[0], gamma=g[0], sigma=s[0], frequency=vector('$vib_freq_gs', 1),
                displacement=vector('$sdnc', 2), order=2, car=float(deck.split('CAR ')[1].split()[0]))


def extract(root):
    cases = {}
    for key in SIMPLE+IMDHO:
        path = root/key
        deck = (path/'asa.inp').read_text()
        if 'TOTAL RUN TIME' not in (path/'asa.out').read_text():
            raise ValueError(f'unfinished ASA run in {path}')
        kw = parameters(deck)
        x, y = np.loadtxt(path/'asa.abs.dat').T
        a, b = map(float, deck.split('AbsRange ')[1].splitlines()[0].split(','))
        n = int(deck.split('NAbsPoints ')[1].split()[0])
        if (not np.isfinite(y).all() or np.max(y) <= 0
                or not np.allclose(x, np.linspace(a, b, n), rtol=0, atol=1.e-6)):
            raise ValueError(f'bad absorption data in {path}')
        data = dict(input=deck, grid=[a, b, n], absorption=y.tolist())
        if 'frequency' in kw:
            freq = kw['frequency']
            i, j = np.triu_indices(len(freq))
            tables = []
            for order, shifts in enumerate((freq, freq[i]+freq[j]), 1):
                table = np.loadtxt(path/f'asa.o{order}.dat', skiprows=1)
                info = (path/f'asa.o{order}.info').read_text()
                values = [float(v) for v in re.findall(r'::\s*([\d.]+)=', info)]
                if (table.shape != (n, len(shifts)+1) or not np.isfinite(table).all()
                        or not np.array_equal(x, table[:, 0]) or not np.array_equal(values, shifts)):
                    raise ValueError(f'inconsistent Raman bands in {path}')
                tables.append(table[:, 1:])
            data['raman'] = np.column_stack(tables).T.tolist()
        cases[key] = data
    return dict(version='ORCA 7.0.0', cases=cases)


def compare(row, *, backend='cpu'):
    kw = parameters(row['input'])
    x = np.linspace(*row['grid'])
    y = np.asarray(row['absorption'])
    withheld = np.arange(len(x)) % 3 == 1
    w = (~withheld).astype(float)
    joint = 'raman' in row
    if joint:
        kw['backend'] = backend
    elif backend != 'cpu':
        raise ValueError("Simple Voigt bands use backend='cpu'")
    energy = 'e00' if joint else 'energy'
    r = (asa.profiles(grid=x, **kw) if joint else asa.bands(x, **kw))
    guess = dict(kw, gamma=1.18*kw['gamma'], sigma=.9*kw['sigma'], dipole=.9*kw['dipole'])
    guess[energy] = kw[energy]+65.
    if joint:
        z = np.asarray(row['raman']).T
        guess.pop('car')
        guess['displacement'] = .85*kw['displacement']
        fit = asa.fit_profiles(grid=x, absorption=y, raman=z, weights=w, raman_weights=w[:, None], **guess)
    else:
        fit = asa.fit_bands(x, y, weights=w, **guess)

    def error(predicted, target, selection=slice(None)):
        return float((abs(predicted-target)[selection].max(axis=0)/abs(target).max(axis=0)).max())

    result = dict(absorption=error(r['absorption'], y), fit_absorption=error(fit['absorption'], y, withheld),
                  withheld=int(withheld.sum()), nfev=fit['nfev'], rank=fit['rank'], nvar=len(fit['variables']),
                  converged=fit['converged'], cost=fit['cost'])
    for name in (energy, 'dipole', 'gamma', 'sigma', 'displacement'):
        if name in kw:
            result[name+'_absolute'] = float(np.max(abs(fit[name]-kw[name])))
    if joint:
        result.update(raman=error(r['raman'], z), fit_raman=error(fit['raman'], z, withheld),
                      profiles=z.shape[1])
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--backend', choices=('cpu', 'gpu'), default='cpu',
                        help='GPU evaluation covers IMDHO joint profiles only')
    parser.add_argument('--data', type=Path, default=DATA)
    parser.add_argument('--extract', type=Path)
    parser.add_argument('--write-inputs', type=Path)
    parser.add_argument('--case', action='append')
    args = parser.parse_args()
    if args.extract:
        write_fixture(args.data, extract(args.extract))
    else:
        cases = json.loads(args.data.read_text())['cases']
        selected = cases
        if args.backend == 'gpu' and not args.write_inputs:
            selected = [name for name, row in cases.items() if 'raman' in row]
        for name in args.case or selected:
            if args.write_inputs:
                folder = args.write_inputs/name
                folder.mkdir(parents=True, exist_ok=False)
                (folder/'asa.inp').write_text(cases[name]['input'])
            else:
                result = compare(cases[name], backend=args.backend)
                print(json.dumps(dict(case=name, **result), allow_nan=False))
