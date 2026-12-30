"""Reoptimized nuclear and electric probes of excited-state static Raman tensors.

    python -m benchmarks.tda_raman hf-s1-vac hf-s2-opt --fd all
    python -m benchmarks.tda_raman pbe0-s1-opt --fd axis --gpu
    python -m benchmarks.tda_raman --orca
"""
import argparse
import json

import numpy as np

from electrolites import td_response, tda_response
from . import td_hessian, tda_cpcm
from .tda_ir import _dipoles, _explicit, _gradient, _move
from .tda_response import ORIGIN, _energy_matrix, _max, reference
from .triplet_cpcm import solve


def differences(td, state, options, result, fd, records=None, *, unrestricted=False):
    """Compare d(alpha)/dR and minus d²(gradient)/dF² to one Cartesian tensor."""
    mol = td.mol
    build, gradient = solve, _gradient
    if unrestricted:
        from electrolites import utd_response
        from . import utd_hessian
        response, overlap = utd_response, utd_hessian.overlap
        build, gradient = utd_hessian._prepare, utd_hessian._gradient
    elif options['tda']:
        response, overlap = tda_response, tda_cpcm.overlap
    else:
        response, overlap = td_response, td_hessian.overlap
    deriv = result['derivative'].reshape(-1, 3, 3)
    ops, explicit = _dipoles(mol), _explicit(mol)
    nuclei = mol.atom_charges() @ (mol.atom_coords()-ORIGIN)
    nuclear = np.eye(len(deriv))
    fields = np.eye(3)
    i, j = np.triu_indices(3, 1)
    fields = np.vstack((fields, fields[i]+fields[j]))
    if fd == 'axis':
        nuclear, fields = nuclear[[1]], fields[[2]]
    minimum, count = 1., 0
    checks = {}
    beta, electric = result['hyperpolarizability'], []
    for kind, directions, step in (('polar', nuclear, .002), ('force', fields, .0005)):
        estimates = []
        for h in (step, .5*step, .25*step):
            values, moments = [], []
            for d in directions:
                for sign in (1, -1):
                    delta = sign*h*d
                    if kind == 'polar':
                        other = build(_move(mol, delta), perturbation=None, **options)
                        value = response.polarizability(other, state, origin=ORIGIN)
                    else:
                        op = np.einsum('x,xij->ij', delta, ops)
                        other = build(mol, perturbation=op, **options)
                        value, dm = gradient(other, state, explicit, delta, return_density=True)
                        moments.append(nuclei-np.einsum('xij,ij->x', ops, dm))
                    match = overlap(td, other, state)
                    minimum, count = min(minimum, match), count+1
                    values.append(value)
                    if records is not None:
                        records.append(dict(kind=kind, delta=delta.tolist(), value=value.tolist(),
                                            energy=float(other._scf.e_tot)+float(other.e[state-1]),
                                            overlap=match))
                        if kind == 'force':
                            records[-1]['dipole'] = moments[-1].tolist()
            a, b = np.array(values)[::2], np.array(values)[1::2]
            if kind == 'polar':
                target = np.einsum('ux,xfg->ufg', directions, deriv)
                estimate = (a-b)/(2*h)
            else:
                g = result['gradient'].ravel()
                raw = ((g-a)+(g-b))/h**2
                if fd == 'axis':
                    estimate, target = raw[0], deriv[:, 2, 2]
                else:
                    estimate = np.array([_energy_matrix(v, 3) for v in raw.T])
                    target = deriv
                p, m = np.array(moments)[::2], np.array(moments)[1::2]
                mu = result['dipole']
                raw = ((p-mu)+(m-mu))/h**2
                if fd == 'axis':
                    btarget = beta[:, 2, 2]
                    electric.append(raw[0])
                else:
                    btarget = beta
                    electric.append(np.array([_energy_matrix(v, 3) for v in raw.T]))
            estimates.append(estimate)
        extrapolated = [(4*b-a)/3 for a, b in zip(estimates, estimates[1:])]
        checks[kind] = [_max(v-target) for v in estimates+extrapolated]
    ext = [(4*b-a)/3 for a, b in zip(electric, electric[1:])]
    checks['moment'] = [_max(v-btarget) for v in electric+ext]
    return dict(count=count, minimum_overlap=minimum, **checks)


def invariants(mol, alpha, d):
    """Translation and covariance under infinitesimal rigid rotations."""
    def rotate(axis):
        b = np.cross(axis, np.eye(3)).T
        lhs = np.einsum('ax,axij->ij', mol.atom_coords() @ b.T, d)
        return _max(lhs-(b @ alpha-alpha @ b))

    return dict(translation=_max(d.sum(axis=0)), rotation=max(map(rotate, np.eye(3))))


def benchmark(case, *, fd=None, records=None, full=False, **kwargs):
    build, state = reference(case, **kwargs)
    td = build(tda=not full)
    response = td_response if full else tda_response
    result = response.raman_derivative(td, state, origin=ORIGIN)
    ref = response.vibrational(td, state, origin=ORIGIN)
    d = result['derivative']
    out = dict(case=case, backend=result['backend'], basis=td.mol.basis, gap=result['separation'],
               energy=result['energy'], gradient=result['gradient'].tolist(), derivative=d.tolist(),
               maximum=_max(d), symmetry=result['derivative_asymmetry'],
               beta=result['hyperpolarizability'].tolist(), beta_symmetry=result['beta_asymmetry'],
               **invariants(td.mol, ref['dipole_dipole'], d))
    for name in ('gradient', 'dipole_dipole', 'dipole_derivative'):
        out[name+'_error'] = _max(result[name]-ref[name])
    for key in ('method', 'field_solves', 'beta_correction', 'derivative_correction', 'scf_residual'):
        if key in result:
            out[key] = result[key]
    if 'cpcm' in result:
        out['cpcm'] = result['cpcm']
    if fd:
        options = dict(build.keywords, method=build.args[1], tda=not full)
        out.update(differences(td, state, options, result, fd, records))
    return out


def primitives(gpu=False, *, full=False):
    """Check every Cartesian component against the axial, two-s analytic model."""
    from . import cis_single_channel as one
    from .cis_single_channel_reference import electric

    for name, z, alpha, radius in one.cases():
        ref = electric(z, alpha, radius, full=full)
        for spin, td in one.reference(z, alpha, radius, gpu):
            if full:
                from .td_single_channel import _solve
                if ref[spin] is None:
                    continue
                result = td_response.raman_derivative(_solve(td._scf, spin))
            else:
                result = tda_response.raman_derivative(td)
            exact = ref[spin]
            axis = np.array([0., 0., 1.])
            line = np.outer(axis, axis)
            beta = exact['beta']*axis[:, None, None]*line
            # Two s functions couple only to the field along the bond.
            # alpha(R)=alpha_parallel(|R|) u u^T with u=R/|R|.
            perp = (np.eye(3)-line)/radius
            dr = exact['derivative']*axis[:, None, None]*line
            dr += exact['polarizability']*(perp[:, :, None]*axis+perp[:, None, :]*axis[:, None])
            yield dict(model=name, spin=spin, backend=result['backend'],
                       dipole=_max(result['dipole']-exact['dipole']*axis),
                       alpha=_max(result['dipole_dipole']-exact['polarizability']*line),
                       beta=_max(result['hyperpolarizability']-beta),
                       derivative=_max(result['derivative']-np.stack((-dr, dr))),
                       axial=exact)


def orca(gpu=False, *, full=False):
    from .cas_xray import molecule
    if full:
        from . import td_hessian_orca as ir
        from .td_raman_orca import inputs, archive, estimates, mixed as axial_dipoles
        cases, response = ir.CASES, td_response
    else:
        from . import tda_ir_orca as ir
        from .cis_raman_orca import CASES, inputs, archive, estimates, axial_dipoles
        cases, response = CASES, tda_response

    for name in cases:
        lih = name.startswith('lih')
        mol = molecule(dict(inputs())[name+'-g0' if full else name], 'def2-svp')
        td = solve(mol, tda=not full, singlet=name[-2] == 's', eps=None,
                   nstates=(8 if full else 6) if lih else 4, gpu=gpu)
        state = int(name[-1])
        if lih:
            a = response.raman(td, state, mass=ir.archive()[name+'-num1']['mass'])
        else:
            a = response.raman_derivative(td, state)
        d = a['derivative'].reshape(-1, 3, 3)
        row = dict(case=name, backend=a['backend'], derivative=d.tolist(), maximum=_max(d),
                   gradient=_max(a['gradient']), errors=[_max(v-d) for v in estimates(archive(), name)],
                   beta=a['hyperpolarizability'].tolist(), beta_symmetry=a['beta_asymmetry'],
                   beta_errors=[_max(v-a['hyperpolarizability']) for v in estimates(archive(), name, 'dipole')],
                   **invariants(mol, a['dipole_dipole'], a['derivative']))
        if lih:
            row.update(frequency=float(a['frequency'][0]), activity=float(a['activity'][0]),
                       depolarization=float(a['depolarization'][0]),
                       axial=[float(d[5, 2, 2]-v) for v in axial_dipoles(name)])
        yield row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('cases', nargs='*')
    parser.add_argument('--fd', choices=('axis', 'all'))
    parser.add_argument('--basis', default='sto-3g')
    parser.add_argument('--gpu', action='store_true')
    parser.add_argument('--full', action='store_true', help='full X/Y response')
    parser.add_argument('--point', action='store_true')
    parser.add_argument('--level', type=int, default=0)
    parser.add_argument('--order', type=int, default=11)
    source = parser.add_mutually_exclusive_group()
    source.add_argument('--orca', action='store_true')
    source.add_argument('--primitives', action='store_true')
    parser.add_argument('--records', action='store_true')
    args = parser.parse_args()
    if args.orca or args.primitives:
        if args.fd or args.cases or args.point or args.records:
            parser.error('these checks use a fixed series')
        run = orca if args.orca else primitives
        for row in run(args.gpu, full=args.full):
            print(json.dumps(row), flush=True)
        return
    for case in args.cases or ['hf-s1-vac']:
        records = [] if args.records else None
        row = benchmark(case, full=args.full, basis=args.basis, gpu=args.gpu, fd=args.fd,
                        point=args.point, level=args.level, order=args.order, records=records)
        if args.records:
            row['records'] = records
        print(json.dumps(row), flush=True)


if __name__ == '__main__':
    main()
