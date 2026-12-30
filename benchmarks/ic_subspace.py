"""Local overlap derivatives and direct oscillator sums for grouped excited-state IC."""
import argparse
from copy import copy
import json

import numpy as np
from pyscf import dft, gto, scf
from pyscf.data import nist

from .excited_ic import KT, water_sum
from .triplet_grad import _polish
from electrolites import nonradiative as nr, soc_td
from electrolites._population import array_module

CASES = {
    # Molecule, displacement of one hydrogen in angstrom, functional, TDA, singlet.
    'nh3-s': ('nh3', 0., 'rhf', True, True),
    'nh3-t': ('nh3', 0., 'rhf', False, False),
    'nh3-split': ('nh3', 1e-4, 'rhf', True, True),
    'nh3-pbe0-s': ('nh3', 1e-4, 'pbe0', True, True),
    'nh3-pbe0-t': ('nh3', 0., 'pbe0', False, False),
    'h3-s': ('h3', 0., 'rhf', True, True),
    'h3-t': ('h3', 0., 'rhf', False, False),
    'h3-split': ('h3', 1e-4, 'rhf', True, True),
}
OPTIONS = dict(temperature=400., gamma=100., sigma=60., electronic_temperature=10.)


def groups(name):
    return (4, 5), ((2, 3) if CASES[name][0] == 'nh3' else (1, 2))


def molecule(name):
    system, dx = CASES[name][:2]
    radius, z = (.94, .38) if system == 'nh3' else (.5, 0.)
    a = 2*np.pi*np.arange(3)/3
    h = np.column_stack((radius*np.cos(a), radius*np.sin(a), np.full(3, z)))
    h[0, 0] += dx
    atoms = [('H', x) for x in h]
    if system == 'nh3':
        atoms.insert(0, ('N', (0., 0., 0.)))
    return gto.M(atom=atoms, basis='def2-svp', charge=int(system == 'h3'), verbose=0)


def solve(name, mol=None, gpu=False, level=1):
    _, _, xc, tda, singlet = CASES[name]
    mol = molecule(name) if mol is None else mol
    mf = scf.RHF(mol) if xc == 'rhf' else dft.RKS(mol, xc=xc)
    if xc != 'rhf':
        mf.grids.level = level
        mf.small_rho_cutoff = 0
    if gpu:
        mf = mf.to_gpu()
    mf.run(conv_tol=1e-12, conv_tol_grad=1e-8)
    if not gpu:
        _polish(mf)
    channels, _ = soc_td._solve_channels(mf, 6, tda, 'dense', 1e-10, 150, None,
                                         singlet_only=singlet, triplet_only=not singlet)
    return channels[0]


def rotate(td, roots, matrix):
    """Return a new object in a rotated basis of an exactly degenerate multiplet."""
    other = copy(td)
    other.xy = list(td.xy)
    xp = array_module(td._scf.mo_coeff)
    x, y = zip(*(td.xy[i-1] for i in roots))
    u = xp.asarray(matrix)
    x = xp.einsum('ba,bij->aij', u, xp.stack(x))
    tda = np.isscalar(y[0])
    if not tda:
        y = xp.einsum('ba,bij->aij', u, xp.stack(y))
    for a, i in enumerate(roots):
        other.xy[i-1] = x[a], 0 if tda else y[a]
    return other


def transform(a, left, right):
    return np.einsum('ai,ab...,bj->ij...', left, a, right)


def _moving(td, displaced, initial, final, etf):
    tr = nr.ic_transport(td, displaced, initial, final, etf=etf)
    mats = [tr['transported_overlap'][len(initial):, :len(initial)]]
    for key, roots in (('initial', initial), ('final', final)):
        u = tr[key+'_rotation']
        energies = displaced.e[np.asarray(roots)-1]
        mats.append(u.T @ np.diag(energies) @ u
                    + (displaced._scf.e_tot-td._scf.e_tot)*np.eye(len(roots)))
    return mats


def difference(name, td, direction, h):
    """Differentiate both cross overlaps and both aligned total Hamiltonians."""
    values = []
    for sign in (-1, 1):
        xyz = td.mol.atom_coords()+sign*h*direction
        mol = td.mol.set_geom_(xyz, unit='Bohr', inplace=False)
        other = solve(name, mol)
        values.append(np.array([_moving(td, other, *groups(name), etf) for etf in (True, False)]))
    return (values[1]-values[0])/(2*h)


def derivatives(name, td, steps=(8.e-4, 4.e-4)):
    """Independent two-step differences of every Cartesian component."""
    analytic = []
    for etf in (True, False):
        r = nr.ic_blocks(td, *groups(name), etf=etf)
        analytic.append([r[key] for key in ('cartesian_nac', 'initial_gradient_matrix', 'final_gradient_matrix')])
    analytic = np.asarray(analytic)
    directions = np.eye(td.mol.natm*3).reshape(-1, td.mol.natm, 3)
    estimates = []
    for h in steps:
        dx = np.stack([difference(name, td, x, h) for x in directions], axis=-1)
        estimates.append(dx.reshape(analytic.shape))
    ratio = (steps[0]/steps[1])**2
    estimates.append((ratio*estimates[1]-estimates[0])/(ratio-1))
    return {label: abs(analytic-x).max(axis=(2, 3, 4, 5)).tolist()
            for label, x in zip(('coarse', 'fine', 'extrapolated'), estimates)}


def direct(r, n):
    """Three-mode sum using oscillator integrals in the original root order."""
    ei, ef = r['initial_energies'], r['final_energies']
    p = np.exp(-(ei-ei.min())/(KT*r['electronic_temperature']))
    gaps = r['e00']+(ei-ei.mean())[None, :]-(ef-ef.mean())[:, None]
    total = 0.
    for f, i in np.ndindex(gaps.shape):
        pair = dict(r, e00=gaps[f, i], nac=r['nac'][f, i])
        total += p[i]*water_sum(pair, n)
    return float(total/p.sum())


def compare(reference, test, ui, uf):
    errors = dict(rate=abs(test['rate']/reference['rate']-1),
                  e00=abs(reference['e00']-test['e00']))
    for key, left, right in (('cartesian_nac', uf, ui), ('transition_gradient', uf, ui),
                             ('initial_gradient_matrix', ui, ui), ('final_gradient_matrix', uf, uf)):
        errors[key] = float(abs(reference[key]-transform(test[key], left, right)).max())
    return errors


def check(name, gpu=False, fd=False, level=1, spectral_backend='cpu'):
    if fd and level != 1:
        raise ValueError('the displaced gradient controls use grid level 1')
    td = solve(name, level=level)
    initial, final = groups(name)
    r = nr.ic_subspace_from_td(td, initial, final, spectral_backend='cpu' if gpu else spectral_backend,
                                **OPTIONS)
    out = dict(case=name, level=level, spectral_backend=r['spectral_backend'], rate=r['rate'],
               e00=r['e00'], electronic_gap=r['coupling_gap'].tolist(), separation=r['separation'],
               residual=r['response_residual'],
               initial_width=float(np.ptp(r['initial_energies'])), final_width=float(np.ptp(r['final_energies'])),
               rms=[float(r[k+'_slope_rms'].max()) for k in ('initial', 'final')],
               translation=float(abs(r['cartesian_nac'].sum(axis=2)).max()))
    if gpu:
        device = solve(name, gpu=True, level=level)
        tr = nr.ic_transport(td, device, initial, final)
        other = nr.ic_subspace_from_td(device, initial, final, spectral_backend=spectral_backend, **OPTIONS)
        out['gpu_spectral_backend'] = other['spectral_backend']
        if other['backend'] != 'gpu':
            raise RuntimeError('GPU reference required')
        out['gpu'] = compare(r, other, tr['initial_rotation'], tr['final_rotation'])
        out['gpu_residual'] = other['response_residual']
        return out
    if len(r['frequency']) == 3:
        out['direct'] = [abs(direct(r, n)/r['rate']-1) for n in (24, 40)]
    if max(out['initial_width'], out['final_width']) < 1e-7:
        ui, uf = np.array([[.6, -.8], [.8, .6]]), np.array([[.8, .6], [.6, -.8]])
        moved = rotate(rotate(td, initial, ui), final, uf)
        other = nr.ic_subspace_from_td(moved, initial, final, spectral_backend=spectral_backend, **OPTIONS)
        out['rotation'] = compare(r, other, ui.T, uf.T)
    if fd:
        out['derivatives'] = derivatives(name, td)
    return out


def grid_scan(name):
    """Compare electronic splittings at exact and weakly broken symmetry."""
    if CASES[name][2] != 'pbe0':
        raise ValueError('choose an NH3 PBE0 control')
    for level in range(1, 7):
        for geometry in ('nh3-s', 'nh3-split'):
            td = solve(name, molecule(geometry), level=level)
            i, f = groups(name)
            e = td.e*nist.HARTREE2WAVENUMBER
            yield dict(case=name, level=level, dx=CASES[geometry][1],
                       initial=float(np.ptp(e[np.asarray(i)-1])), final=float(np.ptp(e[np.asarray(f)-1])))


def vibronic_scan(name, levels=(8, 12, 16, 20, 24, 28, 32), max_dimension=2048, level=1,
                  spectral_backend='cpu'):
    """Compare the same two-mode projection with and without traceless slopes."""
    td = solve(name, level=level)
    r = nr.ic_subspace_from_td(td, *groups(name), spectral_backend=spectral_backend, **OPTIONS)
    select = [1, 2] if CASES[name][0] == 'nh3' else [0, 1]
    f, d = r['frequency'][select], r['nac'][:, :, select]
    gi, gf = r['initial_slopes'][:, :, select], r['final_slopes'][:, :, select]
    ei, ef = r['initial_energies'], r['final_energies']
    a, b = gi.trace()/len(ei), gf.trace()/len(ef)
    gap = ei.mean()-ef.mean()-.5*((a*a-b*b)/f).sum()
    opts = {key: OPTIONS[key] for key in ('temperature', 'gamma', 'sigma')}
    centroid = nr.ic_subspace(f, (b-a)/f, gap, d, initial_offsets=np.diag(ei-ei.mean()),
                              final_offsets=np.diag(ef-ef.mean()),
                              electronic_temperature=opts['temperature'], backend=spectral_backend, **opts)
    for size in levels:
        v = nr.ic_vibronic(f, d, levels=size, initial_hamiltonian=np.diag(ei),
                            final_hamiltonian=np.diag(ef), initial_slopes=gi, final_slopes=gf,
                            max_dimension=max_dimension, backend=spectral_backend, **opts)
        yield dict(case=name, level=level, spectral_backend=v['spectral_backend'], modes=select,
                   levels=size, frequency=f.tolist(), centroid=centroid['rate'],
                   rate=v['rate'], ratio=v['rate']/centroid['rate'],
                   edge=v['boundary_population'].tolist())


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('case', choices=['all', *CASES])
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--gpu', action='store_true', help='compare electronic response backends')
    parser.add_argument('--spectral-backend', choices=('cpu', 'gpu'), default='cpu',
                        help='rate integration or oscillator basis, unused by --grid-scan')
    mode.add_argument('--fd', action='store_true')
    mode.add_argument('--grid-scan', action='store_true')
    mode.add_argument('--vibronic', action='store_true')
    parser.add_argument('--level', type=int, default=1)
    parser.add_argument('--levels', type=int, nargs='+', default=[8, 12, 16, 20, 24, 28, 32])
    parser.add_argument('--max-dimension', type=int, default=2048)
    args = parser.parse_args()
    for case in CASES if args.case == 'all' else [args.case]:
        if args.grid_scan or args.vibronic:
            scan = (grid_scan(case) if args.grid_scan else
                    vibronic_scan(case, args.levels, args.max_dimension, args.level, args.spectral_backend))
            for row in scan:
                print(json.dumps(row, allow_nan=False), flush=True)
        else:
            row = check(case, args.gpu, args.fd, args.level, args.spectral_backend)
            print(json.dumps(row, allow_nan=False), flush=True)
