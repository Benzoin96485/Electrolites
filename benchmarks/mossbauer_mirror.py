"""Follow the two aqueous [FeCl4]2- branches through a mirror crossing.

For the archived test, run python -m benchmarks.mossbauer_mirror. To rebuild,
pass --seeds DIR with the two ORCA chloride jobs from mossbauer_water.
Each displaced point solves a new SCF from its own projected initial density.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from benchmarks import mossbauer_chloride as cl
from benchmarks.mossbauer_grad import tight_reference
from electrolites import mossbauer as mb


DATA = cl.DATA.with_name('mossbauer_mirror.json')
STEPS = (1., .5, .25)
SIGNS = (-1, 1)
GRID = np.linspace(-2., 2., 401)
BEAM = np.array([1., 0., 1.])/np.sqrt(2.)


def response(mf):
    """Use the same reference on both devices for the property response."""
    r, = mb.gradients(mf)
    return dict(backend=r['backend'], residual=r['response_residual'],
                **{k: r[k].tolist() for k in ('drho0', 'dV', 'd_dEQ_mm_s')})


def compute(root, gpu):
    result = {}
    for sign in SIGNS:
        rows = {}
        for x in [0.] + [s*h for h in STEPS for s in SIGNS]:
            mol, dm, u = cl.initial(root, 'tz', sign, x)
            mf = tight_reference(mol, dm)
            row = cl._site(mf)
            if np.sign(row['V'][0][2]) != -sign:
                raise RuntimeError(f'lost chloride seed {sign} at displacement {x}')
            if x == 0:
                g = mf.nuc_grad_method()
                g.grid_response = True
                row['d_energy_Eh'] = g.kernel().tolist()
                # Resume the stationary point from its converged density, as in
                # the separate response jobs. Check the branch in molecular axes.
                ref = tight_reference(mol, mf.make_rdm1())
                other = cl._site(ref)
                if (abs(other['energy_Eh']-row['energy_Eh']) > 5.e-10 or
                        np.max(abs(np.subtract(other['V'], row['V']))) > 2.e-7):
                    raise RuntimeError('the symmetry-point response starts on a different state')
                row['cpu'] = response(ref)
                if gpu:
                    row['gpu'] = response(ref.to_gpu())
            rows[str(x)] = row
        result[str(sign)] = rows
    return dict(direction=u.tolist(), branches=result)


def profile(row, beam=BEAM):
    """Keep the isomer shift fixed at zero to isolate the EFG response."""
    sticks = mb.lines(row['V'], direction=beam, shift_mm_s=0.)
    return mb.spectrum(sticks, GRID)


def slopes(data, sign, backend='cpu', beam=BEAM):
    """Derivatives with respect to dimensionless displacement amplitude."""
    site = data['branches'][str(sign)]['0.0']
    fields = site[backend]
    row = dict(V=site['V'], dV=fields['dV'])
    sr = mb.spectrum_gradient(row, GRID, direction=beam, shift_mm_s=0.)

    def project(a):
        return np.einsum('ij,ij...->...', data['direction'], a)

    out = dict(rho0=project(fields['drho0']), dEQ_mm_s=project(fields['d_dEQ_mm_s']),
               V=project(fields['dV']), spectrum=project(sr['derivative']))
    if backend == 'cpu':
        out['energy_Eh'] = project(site['d_energy_Eh'])
    return out


def difference(data, sign, h, beam=BEAM):
    """Set sign=None to select the lower of the two solutions independently at each point."""
    def at(x):
        branches = data['branches']
        if sign is None:
            return min((rows[str(x)] for rows in branches.values()), key=lambda r: r['energy_Eh'])
        return branches[str(sign)][str(x)]

    plus, minus = at(h), at(-h)
    result = {k: np.subtract(plus[k], minus[k])/(2*h)
              for k in ('energy_Eh', 'rho0', 'dEQ_mm_s', 'V')}
    result['spectrum'] = (profile(plus, beam)-profile(minus, beam))/(2*h)
    return result


def report(data):
    print('Displacement norm in bohr', np.linalg.norm(data['direction']))
    for sign in SIGNS:
        branch = data['branches'][str(sign)]
        print('Seed', sign, 'Vxz and low-velocity fraction at mirror geometry',
              branch['0.0']['V'][0][2], cl.oriented([branch['0.0']])[0])
        for backend in ('cpu', 'gpu'):
            if backend not in branch['0.0']:
                continue
            analytic = slopes(data, sign, backend)
            print(backend, 'response residual', branch['0.0'][backend]['residual'])
            for k, a in analytic.items():
                errors = [np.max(abs(difference(data, sign, h)[k]-a)) for h in STEPS]
                print(' ', k, a if np.ndim(a) == 0 else np.max(abs(a)), 'FD errors', *errors)
    print('Largest apparent spectral derivative when choosing the lower state')
    for h in STEPS:
        print(h, *(max(abs(difference(data, None, h, beam)['spectrum'])) for beam in (BEAM, None)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seeds', type=Path)
    parser.add_argument('--gpu', action='store_true')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if args.gpu and not args.seeds:
        parser.error('supply --seeds with --gpu to recompute the response')
    data = compute(args.seeds, args.gpu) if args.seeds else json.loads(DATA.read_text())
    report(data)
    if args.output:
        args.output.write_text(json.dumps(data, indent=2, allow_nan=False)+'\n')


if __name__ == '__main__':
    main()
