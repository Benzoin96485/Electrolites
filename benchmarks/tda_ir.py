"""Cartesian and field differences for excited-state dipole derivatives.

Run e.g. python -m benchmarks.tda_ir hf-s1-vac pbe0-s1-opt --fd all
or python -m benchmarks.tda_ir --orca --gpu.
"""
import argparse
import json

import numpy as np

from electrolites import tda_response, triplet_grad
from electrolites._population import host
from .tda_cpcm import overlap
from .tda_response import ORIGIN, moments, reference
from .triplet_cpcm import solve


def _max(a):
    return float(np.max(abs(a)))


def _dipoles(mol):
    with mol.with_common_orig(ORIGIN):
        return mol.intor_symmetric('int1e_r', comp=3)


def _move(mol, delta):
    return mol.set_geom_(mol.atom_coords()+delta.reshape(-1, 3), unit='Bohr', inplace=False)


def _explicit(mol):
    """Differentiate only the field integrals, without int1e_irp."""
    step = 1.e-5
    return np.array([(_dipoles(_move(mol, step*d))-_dipoles(_move(mol, -step*d)))/(2*step)
                     for d in np.eye(mol.natm*3)])


def _gradient(other, state, derivative, field, *, return_density=False):
    # The static perturbation has been added to get_hcore. Its explicit
    # basis and nuclear derivatives must still be added to the contraction.
    g = triplet_grad._restricted_gradient(other, state, True, 512, 1.e-12, 80, 1.e-7)
    density = host(g['density'])
    potential = np.einsum('xfij,ij->xf', derivative, density)
    z = other.mol.atom_charges()
    gradient = g['gradient'].ravel()+potential @ field-np.outer(z, field).ravel()
    return (gradient, density) if return_density else gradient


def _moment(td, state):
    mol = td.mol
    return mol.atom_charges() @ (mol.atom_coords()-ORIGIN)-moments(td, state, _dipoles(mol))


def differences(td, state, options, result, fd, records=None):
    """Obtain dμ/dR from displaced moments and minus d(gradient)/dF."""
    mol = td.mol
    apt = result['dipole_derivative'].reshape(-1, 3)
    ops, derivative = _dipoles(mol), _explicit(mol)
    nuclear = np.eye(apt.shape[0])
    electric = np.eye(3)
    if fd == 'axis':
        nuclear = nuclear[[1]]
        electric = electric[[2]]
    minimum, count = 1., 0
    checks = {}
    for kind, targets, directions, step in (
            ('moment', nuclear @ apt, nuclear, .002),
            ('force', electric @ apt.T, electric, .0005)):
        estimates = []
        for h in (step, step/2):
            values = []
            for d in directions:
                for sign in (1, -1):
                    delta = sign*h*d
                    if kind == 'moment':
                        other = solve(_move(mol, delta), **options)
                        value = _moment(other, state)
                    else:
                        op = np.einsum('x,xij->ij', delta, ops)
                        other = solve(mol, perturbation=op, **options)
                        value = -_gradient(other, state, derivative, delta)
                    match = overlap(td, other, state)
                    if getattr(td, 'with_solvent', None) is not None:
                        a, b = td.with_solvent.surface, other.with_solvent.surface
                        if not np.array_equal(a['gslice_by_atom'], b['gslice_by_atom']):
                            raise RuntimeError('surface support changed at a displaced point')
                    minimum = min(minimum, match)
                    count += 1
                    values.append(value)
                    if records is not None:
                        records.append(dict(kind=kind, direction=delta.tolist(), overlap=match,
                                            value=value.tolist()))
            p, m = np.array(values).reshape(len(directions), 2, -1).transpose(1, 0, 2)
            estimates.append((p-m)/(2*h))
        estimates.append((4*estimates[1]-estimates[0])/3)
        checks[kind] = [_max(a-targets) for a in estimates]
    return dict(solves=count, overlap=minimum, **checks)


def benchmark(case, *, gpu=False, point=False, basis='sto-3g', order=11, level=0,
              fd='axis', records=None):
    build, state = reference(case, basis, gpu=gpu, point=point, order=order, level=level)
    td = build()
    r = tda_response.vibrational(td, state, origin=ORIGIN)
    apt = r['dipole_derivative']
    output = dict(case=case, basis=basis, backend=r['backend'], gap=r['separation'],
                  energy=r['energy'], apt=apt.tolist(), dipole=r['dipole'].tolist(),
                  moment_residual=_max(r['dipole']-_moment(td, state)),
                  translation=_max(apt.sum(axis=0)-td.mol.charge*np.eye(3)))
    if 'cpcm' in r:
        output['cpcm'] = r['cpcm']
    if fd != 'none':
        options = dict(build.keywords, method=build.args[1])
        output.update(differences(td, state, options, r, fd, records))
    return output


def orca(gpu=False):
    from .cas_xray import molecule
    from .tda_ir_orca import archive, inputs, MINIMA, mixed
    from .tda_response_orca import CASES, archive as field_archive, estimates, inputs as field_inputs

    rows, fields = archive(), field_archive()
    for state in MINIMA:
        name = f'lih-s{state}'
        probe = rows[name+'-num1']
        mol = molecule(dict(inputs())[name+'-g0'], 'def2-svp')
        td = solve(mol, tda=True, singlet=True, eps=None, nstates=6, gpu=gpu)
        r = tda_response.vibrational(td, state, mass=probe['mass'])
        d = float(r['dipole_derivative'][1, 2, 2])
        ext = mixed(rows, state)[-1]
        yield dict(case=name, backend=r['backend'], energy=r['energy'], gradient=_max(r['gradient']),
                   frequency=float(r['frequency'][0]), intensity=float(r['ir_intensity'][0]),
                   derivative=d, delta={k: d-ext[k] for k in ('dipole', 'gradient', 'energy')},
                   numfreq=d-probe['derivatives'][5][2])
    for name in CASES:
        mol = molecule(dict(field_inputs())[name], 'def2-svp')
        td = solve(mol, tda=True, singlet=name[-2] == 's', eps=None, gpu=gpu)
        r = tda_response.vibrational(td, int(name[-1]))
        apt = r['dipole_derivative'].reshape(-1, 3)
        yield dict(case='water-'+name[-2:], backend=r['backend'], derivative=apt.tolist(),
                   delta=[_max(apt-v['dipole_derivative']) for v in estimates(fields, name)],
                   numfreq=_max(apt-rows['water-'+name[-2:]+'-num1']['derivatives']))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('cases', nargs='*')
    parser.add_argument('--orca', action='store_true')
    parser.add_argument('--gpu', action='store_true')
    parser.add_argument('--basis', default='sto-3g')
    parser.add_argument('--fd', choices=('none', 'axis', 'all'), default='axis')
    parser.add_argument('--point', action='store_true')
    parser.add_argument('--order', type=int, default=11)
    parser.add_argument('--level', type=int, default=0)
    parser.add_argument('--records', action='store_true')
    args = vars(parser.parse_args())
    cases = args.pop('cases')
    if args.pop('orca'):
        for row in orca(args['gpu']):
            print(json.dumps(row, allow_nan=False), flush=True)
    elif not cases:
        parser.error('provide cases or --orca')
    save = args.pop('records')
    for case in cases:
        records = [] if save else None
        row = benchmark(case, records=records, **args)
        if save:
            row['records'] = records
        print(json.dumps(row, allow_nan=False), flush=True)
