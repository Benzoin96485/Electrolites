"""Reproduce the COSMOSPACE response audit in docs/M6_COSMORS_RESPONSE.md."""
import argparse
import json
from itertools import product
from pathlib import Path

import numpy as np

if __package__:
    from .cosmors_orca import DATA, python_system
else:
    from cosmors_orca import DATA, python_system
from electrolites import cosmors as c


def stored(name, parameters='24a'):
    """Same ORCA 7 BP86/def2-TZVPD surface on both backends."""
    bohr = .529177210903
    s = json.loads(DATA.read_text())['segments'][name]
    return c.Segments(bohr*np.reshape(s['coords'], (-1, 3)), bohr**2*np.array(s['area']),
                      s['charge'], s['atom'], s['z'], bohr**3*s['volume'], parameters=parameters)


def maxima(out, **values):
    for key, v in values.items():
        error = float(np.max(abs(np.asarray(v))))
        if not np.isfinite(error):
            raise FloatingPointError(key)
        out[key] = max(out.get(key, 0.), error)


def finite_difference(temperature, x, value, found, errors):
    """Use only the original scalar routines for the displaced activities."""
    z = value(x, temperature)
    maxima(errors, ln_gamma=z-found['ln_gamma'])
    j = found['dln_gamma_dn']
    maxima(errors, Gibbs_Duhem=x @ j, scale=j @ x, symmetry=j-j.T)
    for dt in (.08, .04):
        d = (value(x, temperature+dt)-value(x, temperature-dt))/(2.*dt)
        h = -c.R*temperature**2*d
        maxima(errors, **{f'dT_{dt}': d-found['dln_gamma_dT'],
                          f'partial_h_{dt}': h-found['partial_h']})
    for i, e in enumerate(np.eye(len(x))):
        def change(dn):
            return value((x+dn*e)/(1.+dn), temperature)
        for h in (2e-5, 1e-5):
            if x[i] > 0.:
                d = (change(h)-change(-h))/(2.*h)
            else:
                d = (-3.*z+4.*change(h)-change(2.*h))/(2.*h)
            maxima(errors, **{f'dn_{h}': d-j[:, i]})


def audit(gpu):
    errors = {}
    jobs = 0
    for pars in ('24a', 'orca7'):
        ms = [stored(k, pars) for k in ('acetone', 'methanol', 'solvent water')]
        compositions = [[.21, .28, .51], [0., .3, .7], [0., 0., 1.]]
        for t, comp, ref in product([273.15, 298.15, 350., 400.], compositions, ['pure', 'conductor']):
            x = np.array(comp)
            a = c.activity_response(ms, x, t, reference=ref)
            finite_difference(t, x, lambda y, temp: c.ln_gamma(ms, y, temp, reference=ref),
                              a, errors)
            for suffix in ('_misfit', '_hb', ''):
                maxima(errors, energy_balance=x @ (a['contact_h'+suffix]-a['partial_h'+suffix]))
            if gpu:
                b = c.activity_response(ms, x, t, reference=ref, backend='gpu')
                for key, v in a.items():
                    maxima(errors, gpu=v-b[key])
            jobs += 1
    return dict(jobs=jobs, max_abs=errors)


def contacts(folder, gpu):
    """Compare Gerlach Eq. 18 from opencosmorspy to implicit Gibbs–Helmholtz."""
    paths = [folder/f'run.{role}.orcacosmo' for role in ('solute', 'solvent')]
    ms = [c.read_orcacosmo(path, volume_origin='file') for path in paths]
    sys = python_system(paths, contacts=True)
    refs = {'pure': 'pure_component', 'conductor': 'cosmo'}
    jobs = list(product([273.15, 298.15, 350., 400.], [0., .1, .5, .9, 1.], refs))
    for t, x, ref in jobs:
        sys.add_job(np.array([x, 1.-x]), t, refs[ref])
    other = sys.calculate()
    result = {}
    for i, (t, x, ref) in enumerate(jobs):
        out = c.activity_response(ms, [x, 1.-x], t, reference=ref, backend='gpu' if gpu else 'cpu')
        maxima(result, ln_gamma=other['tot']['lng'][i]-out['ln_gamma'])
        for dest, src in [('contact_h', 'aim_E'), ('partial_h', 'pm_E')]:
            for a, b in [('misfit', 'mf'), ('hb', 'hb')]:
                name = f'{dest}_{a}'
                maxima(result, **{name: other['enth'][f'{src}_{b}'][i]/1000.-out[name]})
    return dict(case=folder.name, jobs=len(jobs), max_abs=result)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gpu', action='store_true')
    parser.add_argument('--orca-files', type=Path, nargs='+', help='Optional ORCA folders created '
                        'by cosmors_orca.py. Requires opencosmorspy 1.0.0 for comparison.')
    args = parser.parse_args()
    print(json.dumps(audit(args.gpu)), flush=True)
    for folder in args.orca_files or []:
        print(json.dumps(contacts(folder, args.gpu)), flush=True)
