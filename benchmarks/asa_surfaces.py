"""Frequency changes, electronic interference and ASA executable diagnostics."""
import argparse
import json
from pathlib import Path
import re

import numpy as np

from benchmarks.vibrations import write_fixture
from electrolites import asa

DATA = Path(__file__).with_name('data')/'asa_surfaces_orca7.json'


def parameters(deck):
    """Read the fixed comparison decks. ASA's E0 is the minima separation."""
    def table(key, header):
        lines = deck.split('$'+key+'\n')[1].split('\n\n')[0].strip().splitlines()
        values = np.array([[float(v) for v in line.split()[1:]] for line in lines[header:]])
        dims = tuple(map(int, lines[0].split()))
        if values.shape[:len(dims)] != dims:
            raise ValueError('inconsistent data in '+key)
        return values.T

    energy, g, s, *xyz = table('el_states', 1)
    mu = np.array(xyz).T
    f = table('vib_freq_gs', 1)[0]
    k = table('sdnc', 2)
    kw = dict(frequency=f, dipole=np.linalg.norm(mu, axis=1), direction=mu,
              gamma=g, sigma=s, displacement=k, e00=energy, order=0)
    if 'Model IMDHOFA' in deck:
        fe = table('vib_freq_es', 2)
        kw.update(e00=energy+.5*(fe-f).sum(axis=1), excited_frequency=fe)
    if 'Model IMDHOT' in deck:
        kw.update(temperature=float(deck.split('TK ')[1].split()[0]))
    if 'RamanOrder' in deck:
        kw.update(order=int(deck.split('RamanOrder ')[1].split()[0]),
                  car=float(deck.split('CAR ')[1].split()[0]))
    return kw


def extract(root):
    cases = {}
    groups = json.loads((root/'groups.json').read_text())
    for key, kind in groups.items():
        path = root/key
        deck = (path/'asa.inp').read_text()
        log = (path/'asa.out').read_text()
        kw = parameters(deck)
        rc = int((path/'returncode').read_text())
        row = dict(input=deck, kind=kind, returncode=rc)
        cases[key] = row
        if kind == 'failure':
            error = 'TMatrix<T> Invalid range in SetCol'
            if rc != 1 or error not in log or 'TOTAL RUN TIME' in log:
                raise ValueError(f'unexpected status for {key}, inspect the new run')
            row['error'] = error
            continue
        if rc or 'TOTAL RUN TIME' not in log:
            raise ValueError(f'incomplete ASA calculation for {key}')
        x, y = np.loadtxt(path/'asa.abs.dat').T
        a, b = map(float, deck.split('AbsRange ')[1].splitlines()[0].split(','))
        n = int(deck.split('NAbsPoints ')[1].split()[0])
        if (not np.isfinite(y).all() or np.max(y) <= 0 or
                not np.allclose(x, np.linspace(a, b, n), rtol=0., atol=1e-6)):
            raise ValueError('invalid absorption in '+key)
        row.update(grid=[a, b, n], absorption=y.tolist())
        if not kw['order']:
            continue
        f = kw['frequency']
        i, j = np.triu_indices(len(f))
        tables = []
        for order, shifts in enumerate((f, f[i]+f[j])[:kw['order']], 1):
            table = np.loadtxt(path/f'asa.o{order}.dat', skiprows=1)
            info = (path/f'asa.o{order}.info').read_text()
            values = [float(v) for v in re.findall(r'::\s*([\d.]+)=', info)]
            if (table.shape != (n, len(shifts)+1) or not np.isfinite(table).all()
                    or not np.array_equal(x, table[:, 0]) or not np.array_equal(values, shifts)):
                raise ValueError('inconsistent Raman data in '+key)
            tables.append(table[:, 1:])
        row['raman'] = np.column_stack(tables).T.tolist()
    return dict(version='ORCA 7.0.0', cases=cases)


def _rel(y, ref, select=slice(None)):
    return float(abs(y-ref)[select].max()/abs(ref).max())


def compare(row, *, backend='cpu'):
    kw = parameters(row['input'])
    if row['kind'] == 'failure':
        return dict(returncode=row['returncode'], error=row['error'])
    x = np.linspace(*row['grid'])
    a = np.array(row['absorption'])
    result = asa.profiles(**kw, grid=x, backend=backend)
    errors = dict(absorption=_rel(result['absorption'], a))
    if 'raman' in row:
        r = np.array(row['raman']).T
        errors.update(raman=_rel(result['raman'], r), profiles=r.shape[1],
                      negative=int((r < 0).sum()), minimum=float(r.min()), maximum=float(r.max()))
        if row['kind'] == 'diagnostic':
            # Diagnostic hypothesis only. Broaden the diagonal and leave
            # the inter-state term at its homogeneous value, including its sign.
            raw = asa.profiles(**dict(kw, car=None, sigma=0.), grid=x, backend=backend)
            diag = result['raman_diagonal']/result['raman_scale']
            hybrid = diag+raw['raman_interference']
            hybrid *= kw['car']*result['absorption'].max()/hybrid.max()
            errors['unbroadened_cross'] = _rel(hybrid, r)
            from benchmarks.asa_poles import reference
            opts = {k: v for k, v in kw.items() if k not in ('order', 'car')}
            poles = reference(**opts, grid=x, laser=x)
            check = poles['unbroadened_cross']
            check *= kw['car']*poles['absorption'].max()/check.max()
            errors['pole_check'] = _rel(hybrid, check)
            errors['pole_unbroadened_cross'] = _rel(check, r)
            full = poles['raman']
            full *= kw['car']*poles['absorption'].max()/full.max()
            errors['pole_full'] = _rel(result['raman'], full)
            index = np.unravel_index(r.argmin(), r.shape)
            errors['min_index'] = [int(i) for i in index]
            errors['physical_at_minimum'] = float(result['raman'][index])
            errors['physical_minimum'] = float(result['raman'].min())
            if np.ptp(kw['sigma']) == 0.:
                shared = asa.profiles(**kw, grid=x, disorder='shared', backend=backend)
                errors['shared'] = _rel(shared['raman'], r)
    if row['kind'] not in ('joint', 'absorption'):
        return errors
    withheld = np.arange(len(x)) % 3 == 1
    weight = (~withheld).astype(float)
    kw.pop('car', None)
    guess = dict(kw, e00=kw['e00']+45., gamma=kw['gamma']*1.12, sigma=kw['sigma']*.94,
                 dipole=kw['dipole']*.93, displacement=kw['displacement']*.9)
    if 'excited_frequency' in kw:
        guess['excited_frequency'] = kw['excited_frequency']*1.015
    if 'raman' in row:
        guess.update(raman=r, raman_weights=weight[:, None])
    fit = asa.fit_profiles(grid=x, absorption=a, weights=weight, backend=backend, **guess)
    errors.update(fit_absorption=_rel(fit['absorption'], a, withheld),
                  withheld=int(withheld.sum()), rank=fit['rank'], nvar=len(fit['variables']),
                  nfev=fit['nfev'], cost=fit['cost'], converged=fit['converged'])
    for name in ('e00', 'gamma', 'sigma', 'dipole', 'displacement', 'excited_frequency'):
        if name in kw:
            errors[name+'_absolute'] = float(abs(fit[name]-kw[name]).max())
    if 'raman' in row:
        errors['fit_raman'] = _rel(fit['raman'], r, withheld)
        errors['fit_per_line'] = float((abs(fit['raman']-r)[withheld].max(axis=0)/r.max(axis=0)).max())
    return errors


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--backend', choices=('cpu', 'gpu'), default='cpu')
    parser.add_argument('--data', type=Path, default=DATA)
    parser.add_argument('--write-inputs', type=Path)
    parser.add_argument('--extract', type=Path)
    parser.add_argument('--case', action='append')
    args = parser.parse_args()
    if args.extract:
        write_fixture(args.data, extract(args.extract))
    else:
        cases = json.loads(args.data.read_text())['cases']
        groups = {}
        for name in args.case or cases:
            row = cases[name]
            if args.write_inputs:
                folder = args.write_inputs/name
                folder.mkdir(parents=True, exist_ok=False)
                (folder/'asa.inp').write_text(row['input'])
                groups[name] = row['kind']
            else:
                result = compare(row, backend=args.backend)
                print(json.dumps(dict(case=name, kind=row['kind'], **result), allow_nan=False))
        if groups:
            (args.write_inputs/'groups.json').write_text(json.dumps(groups, indent=2)+'\n')
