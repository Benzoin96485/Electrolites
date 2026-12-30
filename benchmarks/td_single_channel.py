"""Exact two-primitive TDHF controls independent of response matrices and AO libraries.

python -m benchmarks.td_single_channel [--gpu]
"""
import argparse
import json

import numpy as np

from .cis_single_channel import cases, exact_matrix, reference


def exact(z, alpha, radius, *, dps=45):
    """Differentiate E_RHF + sqrt(A^2-B^2) along R, F and R+F in high precision."""
    from mpmath import mp
    from .cis_single_channel_reference import _angle, _coefficients, _energy

    with mp.workdps(dps):
        a, r = mp.mpf(str(alpha)), mp.mpf(str(radius))
        data = {name: {} for name in ('singlet', 'triplet')}
        angle = _angle(_coefficients(r, z, a))

        def along(dr, df):
            c = [mp.diff(lambda t: _coefficients(r+t*dr, z, a, field=t*df), mp.zero, j)
                 for j in range(3)]

            def d(i, j, name='rhf'):
                return mp.diff(lambda t: _energy(c[i], t, name), angle, j)

            # Implicit derivative of the stationary RHF angle. The Taylor
            # coefficients of the total CIS energies are linear in c.
            t = -d(1, 1)/d(0, 2)
            tt = -(d(2, 1)+2*t*d(1, 2)+t*t*d(0, 3))/d(0, 2)

            def energy(name):
                return mp.matrix([d(0, 0, name), d(1, 0, name)+t*d(0, 1, name),
                                  d(2, 0, name)+2*t*d(1, 1, name)+t*t*d(0, 2, name)
                                  + tt*d(0, 1, name)])

            ground, singlet, triplet = map(energy, ('rhf', 'singlet', 'triplet'))
            b = (singlet-triplet)/2
            for spin, target in [('singlet', singlet), ('triplet', triplet)]:
                a0, a1, a2 = target-ground
                b0, b1, b2 = b if spin == 'singlet' else -b
                if a0 <= abs(b0):
                    data[spin] = None
                    continue
                w = mp.sqrt(a0**2-b0**2)
                e = ground[0]+w
                slope = ground[1]+(a0*a1-b0*b1)/w
                negative = -(a0*b1-b0*a1)**2/w**3
                curvature = ground[2]+(a0*a2-b0*b2)/w+negative
                yield spin, (e, w, slope, curvature, negative)

        radial, field, both = [dict(along(*direction)) for direction in ((1, 0), (0, 1), (1, 1))]
        for name, (e, w, g, h, negative) in radial.items():
            _, _, f, ff, _ = field[name]
            mixed = (both[name][3]-h-ff)/2
            data[name] = dict(energy=float(e), excitation=float(w), gradient=float(g),
                              curvature=float(h), dipole=float(-f), polarizability=float(-ff),
                              dipole_derivative=float(-mixed), negative=float(negative))
        return data


def _solve(mf, spin):
    from electrolites import soc_td
    from electrolites._population import array_module
    td = mf.TDHF().set(singlet=spin == 'singlet', nstates=1)
    soc_td._dense(td, 1, 1, False, 1, array_module(mf.mo_coeff), 1.e-10, use_action=True)
    return td


def benchmark(z, alpha, radius, *, gpu=False):
    from electrolites import td_response
    ref = exact(z, alpha, radius)
    mf = next(reference(z, alpha, radius, gpu))[1]._scf
    for spin, target in ref.items():
        if target is None:
            try:
                _solve(mf, spin)
            except ValueError as exc:
                if 'positive' not in str(exc):
                    raise
                yield dict(spin=spin, stable=False)
                continue
            raise RuntimeError('accepted an unstable reference')
        td = _solve(mf, spin)
        result = td_response.vibrational(td)
        values = dict(energy=result['energy'], excitation=result['excitation'],
                      gradient=result['gradient'][1, 2], dipole=result['dipole'][2],
                      dipole_derivative=result['dipole_derivative'][1, 2, 2],
                      polarizability=result['dipole_dipole'][2, 2])
        errors = {key: abs(float(value)-target[key]) for key, value in values.items()}
        h = result['hessian'].transpose(0, 2, 1, 3).reshape(6, 6)
        errors['hessian'] = float(np.max(abs(h-exact_matrix(radius, target))))
        errors['separation'] = abs(result['separation']-2*target['excitation'])
        yield dict(spin=spin, stable=True, errors=errors, reference=target)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--gpu', action='store_true')
    args = cli.parse_args()
    for tag, z, alpha, r in cases():
        for record in benchmark(z, alpha, r, gpu=args.gpu):
            print(json.dumps(dict(case=tag, **record)), flush=True)
