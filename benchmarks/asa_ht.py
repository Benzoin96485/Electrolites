"""Joint fits against independently integrated Herzberg–Teller spectra."""
import argparse
import itertools
import json

import numpy as np

from . import asa_thermal as thermal
from electrolites import asa


def example(disorder='independent', tensor='norm', temperature=146.):
    kw = thermal.example(disorder, tensor, temperature)
    derivative = np.array([[[.09, -.04, .05], [-.124, .032, 0.]],
                           [[.11, 0., -.07], [0., -.24, .12]]])
    return dict(kw, dipole_derivative=derivative,
                dipole_origin='excited' if disorder == 'shared' else 'ground')


def inverse(disorder, tensor, *, backend='cpu'):
    """Recover four signed derivatives, two displacements and two mixing angles."""
    kw = example(disorder, tensor)
    coarse = thermal.reference(**kw, levels=16, tail=1e-16)
    data = thermal.reference(**kw, levels=22, tail=1e-19)
    options = dict(kw, order=2, branches='all', thermal_tol=1e-10, backend=backend)
    forward = asa.profiles(**options)
    target = thermal.align(data, forward['quanta_change'])
    target['absorption'] = data['absorption']
    jac = options.pop('duschinsky')
    angles = np.arctan2(jac[:, 1, 0], jac[:, 0, 0])[:, None]
    mask = np.zeros_like(kw['dipole_derivative'], dtype=bool)
    mask[[0, 0, 1, 1], [0, 1, 0, 1], [1, 0, 2, 1]] = True
    options.update(mode_angles=angles+np.array([[-.027], [.024]]),
                   displacement=kw['displacement']+np.diag([-.039, .042]),
                   dipole_derivative=kw['dipole_derivative']+.013*mask)
    ga = np.arange(len(kw['grid'])) % 3 == 1
    gr = np.arange(len(kw['laser'])) % 3 == 1
    fit = asa.fit_profiles(**options, absorption=target['absorption'], raman=target['raman'],
                           vary=dict(dipole_derivative=mask, mode_angles=True, displacement=np.eye(2, dtype=bool)),
                           weights=~ga, raman_weights=~gr[:, None])
    errors = dict(disorder=disorder, tensor=tensor, origin=kw['dipole_origin'], temperature=kw['temperature'],
                  nfev=fit['nfev'], rank=fit['rank'], nvar=len(fit['variables']),
                  converged=fit['converged'], omitted=fit['omitted_population'],
                  states=len(fit['population']), profiles=len(fit['shift']),
                  withheld_absorption=int(ga.sum()), withheld_raman=int(gr.sum()))
    for key in ('absorption', 'raman', 'raman_diagonal'):
        peak = target[key].max()
        errors['truncation_'+key] = float(abs(coarse[key]-data[key]).max()/peak)
        errors[key] = float(abs(forward[key]-target[key]).max()/peak)
        withheld = ga if key == 'absorption' else gr
        delta = abs(fit[key]-target[key])[withheld]
        errors['fit_'+key] = float(delta.max()/peak)
        if key == 'raman':
            errors['fit_per_line'] = float((delta.max(axis=0)/target[key].max(axis=0)).max())
    for key in ('dipole_derivative', 'displacement', 'duschinsky'):
        errors[key+'_absolute'] = float(abs(kw[key]-fit[key]).max())
    errors['angle_absolute'] = float(abs(fit['mode_angles']-angles).max())
    return errors


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--backend', choices=('cpu', 'gpu'), default='cpu')
    args = parser.parse_args()
    for mode, convention in itertools.product(('shared', 'independent'), ('norm', 'isotropic')):
        print(json.dumps(inverse(mode, convention, backend=args.backend), allow_nan=False), flush=True)
