"""Replay ORCA 7 ESD(RR) HT spectra and isolate terms in the Raman amplitude."""
import argparse
import json
from pathlib import Path
import re

import numpy as np
from pyscf.data import nist

from . import asa_thermal, rraman, vibronic
from .vibrations import write_fixture
from electrolites import asa

DATA = rraman.DATA.with_name('asa_ht_orca7.json')


def _read(path):
    text = (path/'calc.out').read_text()
    deck = (path/'calc.inp').read_text()
    code = int((path/'returncode').read_text())
    npoints = int(re.search(r'npoints (\d+)', deck)[1])
    if 'ORCA finished by error termination in ORCA_ESD' in text:
        if ('Error (BLAS_InvertMatrix)' not in text or 'ORCA TERMINATED NORMALLY' in text
                or list(path.glob('calc.spectrum.*'))):
            raise ValueError(f'unexpected ESD failure in {path}')
        return dict(input=deck, returncode=code, npoints=npoints, failure='BLAS_InvertMatrix')
    model = rraman.surface_data(path)
    if code or model['sigma'] or int(text.split('Number of points:')[1].split()[0]) != npoints:
        raise ValueError(f'expected completed Lorentzian scan in {path}')
    row = {key: model[key] for key in ('input', 'mode_frequency', 'displacement', 'e00', 'gamma',
           'transition_dipole', 'duschinsky', 'excited_frequency', 'lines', 'intensity') if key in model}
    if 'doht true' in deck:
        table = text.split('The first order derivatives per mode are:')[1].split('Real part:')[1]
        modes = len(row['mode_frequency'])
        row['derivative'] = [list(map(float, x.split()[1:])) for x in table.strip().splitlines()[1:modes+1]]
    lasers = list(map(int, re.search(r'lasere ([\d,]+)', deck)[1].split(',')))
    # The compact archive keeps verbatim rows at the nearest bins to each
    # harmonic shift and its +/-5 cm^-1 flanks, plus the full spectra hashes.
    profiles = []
    centers = rraman._shifts(np.array(row['mode_frequency']))
    samples = np.unique((centers[:, None]+[-5., 0., 5.]).ravel())
    for laser in lasers:
        x, y, one, two = np.loadtxt(path/f'calc.spectrum.{laser}.sample', skiprows=1).T
        if (not np.allclose(y, one+two, rtol=2e-6, atol=0.)
                or not np.allclose(x, samples, atol=5001/npoints, rtol=0.)
                or (profiles and not np.array_equal(row['grid'], x))):
            raise ValueError(f'invalid sampled spectrum in {path}')
        row['grid'] = x.tolist()
        profiles.append(np.column_stack((one, two)).tolist())
    return dict(row, returncode=code, npoints=npoints, laser=lasers, profiles=profiles)


def extract(path):
    """Keep two grids with the same surface, moments and excitation energies."""
    rows = {}
    for folder in sorted((path/'fine').iterdir()):
        low, row = _read(path/'coarse'/folder.name), _read(folder)
        coarse = {key: low.pop(key) for key in ('npoints', 'grid', 'profiles') if key in low}
        low['input'] = re.sub(r'npoints \d+', f"npoints {row['npoints']}", low['input'])
        if row['npoints'] != 4*coarse['npoints'] or low != {k: v for k, v in row.items() if k not in coarse}:
            raise ValueError(f'inconsistent ORCA pair for {folder.name}')
        rows[folder.name] = dict(row, coarse=coarse)
    return dict(version='ORCA 7.0.0', cases=rows)


def _options(model, spec):
    f = np.array(model['mode_frequency'])
    mu = np.array(spec.get('dipole', model['transition_dipole']))
    kw = dict(frequency=f, e00=model['e00'], displacement=model['displacement'],
              dipole=np.linalg.norm(mu), direction=mu)
    for name in ('excited_frequency', 'duschinsky'):
        if name in model:
            kw[name] = model[name]
    if 'derivative' in spec:
        # Final-state mass-weighted gradients in the ABS and RR decks.
        # For Q_g = J Q_e + K a covector transforms with J^(-T).
        d = np.array(spec['derivative'])
        if 'duschinsky' in kw:
            d = np.linalg.solve(np.asarray(kw['duschinsky']).T, d)
        d *= np.sqrt(nist.HARTREE2WAVENUMBER/f[:, None])
        kw.update(dipole_derivative=d, dipole_origin='excited')
    return kw


def absorption():
    for name, row in vibronic.cases().items():
        spec = row['absorption']
        if 'derivative' not in spec:
            continue
        x = np.linspace(*spec['grid'])[spec['index']]
        y = asa.profiles(**_options(row['model'], spec), order=0, grid=x, gamma=row['gamma'],
                         sigma=row['sigma'], temperature=row['temperature'])['absorption']
        target = np.array(spec['values'])
        ratio = spec['npoints']/spec['coarse_npoints']
        limit = target+(target-spec['coarse_values'])/(ratio-1)
        yield dict(case=name, absorption=float(abs(y-target).max()/target.max()),
                   extrapolated=float(abs(y-limit).max()/limit.max()))


def _terms(kw, cutoff=19):
    """Separate FC, incoming, outgoing and double derivative by coordinate integrals."""
    f = kw['frequency']
    k = np.array(kw['displacement'])
    d = kw['dipole_derivative']
    if np.max(abs(k)) > 3.:
        return None
    n = len(f)
    fe = np.asarray(kw.get('excited_frequency', f))
    rotation = np.asarray(kw.get('duschinsky', np.eye(n)))
    active = np.ones(n, bool) if 'duschinsky' in kw else (k != 0.) | d.any(axis=1)
    eye = np.eye(n, dtype=int)
    i, j = np.triu_indices(n)
    final = np.vstack([eye, eye[i]+eye[j]])
    keep = ~final[:, ~active].any(axis=1)
    f, fe, k, d = f[active], fe[active], k[active], d[active]
    m = len(f)
    levels = np.indices(({1: 48, 2: 24, 3: cutoff+1}[m],)*m).reshape(m, -1).T
    if m == 3:
        levels = levels[levels.sum(axis=1) <= cutoff]
    ground = np.vstack([np.zeros(m, int), final[keep][:, active]])
    args = f, fe, k, rotation[np.ix_(active, active)], ground, levels
    constant = asa_thermal._quadrature(*args)[..., None]*kw['direction']
    linear = asa_thermal._quadrature(*args, (np.zeros(3), d, k))
    gap = kw['e00']+levels @ fe
    poles = nist.HARTREE2WAVENUMBER/(gap-np.array(kw['laser'])[:, None]-1j*kw['gamma'])

    def term(left, right):
        result = np.zeros((len(poles), len(final), 3, 3), complex)
        result[:, keep] = np.einsum('lv,fvi,vj->lfij', poles, left[1:], right[0], optimize=True)
        return result

    return (term(constant, constant), term(constant, linear),
            term(linear, constant), term(linear, linear))


def _activity(a, tensor):
    return 12*np.sum(abs(asa_thermal._polarizations(a, tensor))**2, axis=-1)


def _errors(row, strength):
    center = rraman._shifts(np.array(row['mode_frequency']))
    y = rraman._profile(row, dict(activity=strength), center)
    target = np.asarray(row['profiles'])
    delta = abs(y-target)/target.sum(axis=2).max(axis=1)[:, None, None]
    return delta.max(axis=(0, 1)).tolist()


def compare(row):
    """Report the two orders separately. No intensity calibration or sign search."""
    kw = dict(_options(row, row), grid=row['laser'], order=2, laser=row['laser'], gamma=row['gamma'])
    result = {key: asa.profiles(**kw, tensor=key)['activity'] for key in ('isotropic', 'symmetric')}
    out = {key: _errors(row, a) for key, a in result.items()}
    coarse = dict(row, **row['coarse'])
    out['coarse_symmetric'] = _errors(coarse, result['symmetric'])
    measure = 1.
    if 'duschinsky' in kw:
        measure = np.linalg.det(kw['duschinsky'])**-2
        out['excited_measure'] = _errors(row, measure*result['symmetric'])
        if measure != 1.:
            raw = np.array(row['derivative'])*np.sqrt(nist.HARTREE2WAVENUMBER/kw['frequency'][:, None])
            unconverted = asa.profiles(**dict(kw, dipole_derivative=raw), tensor='symmetric')
            out['unconverted'] = _errors(row, unconverted['activity'])
    terms = _terms(kw) if 'derivative' in row else None
    if terms is not None:
        fc, incoming, outgoing, both = terms
        a = fc+incoming+outgoing+both
        out['integral'] = max(float(abs(_activity(a, key)-s).max()/s.max()) for key, s in result.items())
        # Diagnostic substitutions only. Neither is part of the ASA forward model.
        for key, single in (('twice_in', incoming), ('twice_out', outgoing)):
            alt = measure*_activity(fc+2*single+both, 'symmetric')
            out[key] = _errors(row, alt)
            out['coarse_'+key] = _errors(coarse, alt)
    return out


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--extract', type=Path)
    parser.add_argument('--data', type=Path, default=DATA)
    args = parser.parse_args()
    if args.extract:
        write_fixture(args.data, extract(args.extract))
    else:
        for item in absorption():
            print(json.dumps(item, allow_nan=False), flush=True)
        for name, case in json.loads(args.data.read_text())['cases'].items():
            if 'failure' not in case:
                print(json.dumps(dict(case=name, **compare(case)), allow_nan=False), flush=True)
