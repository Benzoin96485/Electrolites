"""Independent MBIS checks on symmetric diatomics and diffuse radicals.

Use --fixed to import the ORCA orbitals from benchmarks.mbis_ecp or
omit it to run PySCF. The optimizer fits log populations and log widths
by direct minimization. The optional restart audit identifies merged
components and independently optimizes an alternative distribution.
Use --orientation to test for a common rotation of two PbO+ reports.
"""
import argparse
from itertools import permutations
import json
from pathlib import Path

import numpy as np
from pyscf.dft.gen_grid import Grids
from pyscf.dft.numint import eval_ao
from scipy.optimize import minimize
from scipy.special import logsumexp

from benchmarks import hirshfeld_heavy as heavy

# Occupied principal shells for neutral N, Cl, I and F.
NEUTRAL = {'n2': [2., 5.], 'cl2': [2., 8., 7.], 'i2m': [2., 8., 18., 18., 7.]}


def grid(name, level, folder=None, *, dm=None):
    mol = heavy.molecule(name)
    if dm is None:
        dm = heavy.same_density(folder, name) if folder else heavy.converge(mol).make_rdm1()
    if mol.spin:
        dm = dm.sum(axis=0)
    g = Grids(mol).set(level=level).build(with_non0tab=False)
    ao = eval_ao(mol, g.coords)
    rho = g.weights*np.einsum('pi,ij,pj->p', ao, dm, ao, optimize=True)
    delta = g.coords[None] - mol.atom_coords()[:, None]
    return rho, np.linalg.norm(delta, axis=-1), delta[:, :, 2]


def point(owner, n, width, rho, r):
    t = r[owner]/width[:, None]
    logs = np.log(n/(8*np.pi*width**3))[:, None] - t
    promol = logsumexp(logs, axis=0)
    p = rho*np.exp(logs-promol)
    value = n.sum() - rho@promol
    return value, p, t


def optimize(owner, n, width, rho, r):
    def cost(x):
        counts, sigma = np.exp(x).reshape(2, -1)
        value, p, t = point(owner, counts, sigma, rho, r)
        # Derivatives with respect to ln N and ln sigma.
        grad = np.r_[counts-p.sum(axis=1), np.einsum('ij,ij->i', p, 3.-t)]
        return value, grad

    sol = minimize(cost, np.log(np.r_[n, width]), method='BFGS', jac=True,
                   options=dict(gtol=1e-9))
    err = float(np.linalg.norm(sol.jac, ord=np.inf))
    if not np.isfinite(sol.fun) or err > 2e-6:
        raise RuntimeError(f'direct fit failed ({sol.message}, gradient {err})')
    n, width = np.exp(sol.x).reshape(2, -1)
    return dict(objective=sol.fun, max_gradient=err, populations=n.tolist(), widths=width.tolist())


def symmetry(name, level=5, folder=None, *, dm=None):
    """Compare early iterates with the independent fixed-density minimum."""
    rho, r, dz = grid(name, level, folder, dm=dm)
    one = NEUTRAL[name]
    k = len(one)
    n = np.tile(one, 2)
    width = np.tile(np.geomspace(.5/sum(one), .5, k), 2)
    owner = np.repeat([0, 1], k)
    # In I−I the ECP removes 28 electrons at each site. Compare a neutral
    # all-shell start in the early iterates with an explicit-shell minimum.
    take = np.tile(np.arange(k) >= (3 if name == 'i2m' else 0), 2)
    sol = optimize(owner[take], n[take], width[take], rho, r)
    _, p, _ = point(owner[take], np.array(sol['populations']), np.array(sol['widths']), rho, r)
    sol['dipole_z'] = -p[owner[take] == 0].sum(axis=0) @ dz[0]
    steps = []
    for i in range(1, 6):
        cost, p, _ = point(owner, n, width, rho, r)
        n = p.sum(axis=1)
        width = np.einsum('ij,ij->i', p, r[owner])/(3*n)
        steps.append(dict(step=i, population=n[:k].sum(), valence=n[k-1],
                          width=width[k-1], dipole_z=-p[:k].sum(axis=0)@dz[0],
                          objective_before=cost))
    return dict(steps=steps, minimum=sol)


def diffuse(name, level=5, folder=None, *, dm=None):
    """Compare a coalesced fit with the split minimum at fixed orbitals."""
    rho, r, _ = grid(name, level, folder, dm=dm)
    a, b = heavy.molecule(name).atom_charges()
    two = optimize([0, 0, 1, 1], [a-2., 2., 2., b-2.], [.7, 1.5, .05, .5], rho, r)
    one = optimize([0, 1, 1], [a, 2., b-2.], [.8, .05, .5], rho, r)
    n, s = np.array(one['populations']), np.array(one['widths'])
    cost, p, t = point([0, 1, 1], n, s, rho, r)
    # Split the metal density into equal populations and widths sigma*(1 ± h).
    curvature = -p[0] @ (t[0]**2-8*t[0]+12)
    h = 1e-4
    ns = np.r_[n[0]*.5, n[0]*.5, n[1:]]
    w = np.r_[s[0]*(1+h), s[0]*(1-h), s[1:]]
    delta = point([0, 0, 1, 1], ns, w, rho, r)[0] - cost
    return dict(single=one, split=two, curvature=curvature, numerical=2*delta/h**2)


def alternative(name, level, folder, t, *, dm=None):
    """Test a different population split by direct log-parameter minimization.

    t is the neutral-start fit. Only sites with coincident outer components
    can be tested this way without increasing the number of Slaters.
    """
    n = np.array(t['shell_population'])
    width = np.array(t['shell_width'])
    owner = np.array(t['shell_atom'])
    last = (np.cumsum(np.bincount(owner))-1)[t['valence_coalesced']]
    if not len(last):
        return None
    rho, r, _ = grid(name, level, folder, dm=dm)
    cost, _, _ = point(owner, n, width, rho, r)
    for j in last:
        total = n[j-1]+n[j]
        n[j-1], n[j] = .9995*total, .0005*total
        width[j] *= 6.
    sol = optimize(owner, n, width, rho, r)
    charges = heavy.molecule(name).atom_charges() - np.bincount(owner, sol['populations'])
    return dict(original=cost, charges=charges.tolist(), **sol)


def check_restarts(root, level):
    """Compare every coalesced primary fit with a separate BFGS trial."""
    from pyscf import scf
    from benchmarks import mbis_ecp
    from electrolites import stockholder

    for group, name, *_ in mbis_ecp.cases():
        if group not in ('base', 'PBE', 'PBE0'):
            continue
        folder = root/group
        mol = heavy.molecule(name)
        mf = scf.UHF(mol) if mol.spin else scf.RHF(mol)
        dm = heavy.same_density(folder, name)
        base = stockholder.mbis(mf, dm, level=level, moments=False, tol=1e-10, mbis_restart=False)
        other = alternative(name, level, folder, base, dm=dm)
        if other:
            final = stockholder.mbis(mf, dm, level=level, moments=False, tol=1e-10)
            yield dict(group=group, name=name, start=final['mbis_start'],
                       objective_difference=final['mbis_objective']-other['objective'],
                       charge_difference=max(abs(final['charges']-other['charges'])),
                       initial_charges=base['charges'].tolist(), **other)


def lao_stability(level=5, guess='minao'):
    """Follow any negative internal UKS mode in PBE0/LaO."""
    from pyscf import dft
    from pyscf.scf import stability
    from electrolites import stockholder

    mol = heavy.molecule('lao')
    mf = dft.UKS(mol, xc='PBE0')
    mf.grids.level = level
    mf.set(conv_tol=1e-12, conv_tol_grad=2e-7, max_cycle=160, diis_space=14,
           direct_scf=False, init_guess=guess)
    dm = None
    states = []
    for _ in range(3):
        mf.kernel(dm0=dm)
        if not mf.converged:
            raise RuntimeError('LaO PBE0 did not converge')
        c, _, stable, _ = stability.uhf_stability(mf, external=False, return_status=True)
        data = stockholder.analyze(mf, level=5, tol=1e-10, max_cycle=5000)
        states.append(dict(energy=mf.e_tot, stable=bool(stable), s2=mf.spin_square()[0],
                           mbis=data['mbis']['charges'][0],
                           hirshfeld=data['hirshfeld']['charges'][0]))
        if stable:
            break
        dm = mf.make_rdm1(c, mf.mo_occ)
    return states


def _moments(row):
    """Restore full symmetric Cartesian tensors from the archive's unique entries."""
    from benchmarks.mbis_ecp import AXES

    for rank, (key, names) in enumerate(AXES.items(), start=1):
        values = np.asarray(row[key])
        if values.shape != (2, len(names.split())) or not np.isfinite(values).all():
            raise ValueError(f'invalid PbO+ {key}')
        tensor = np.empty((2,)+(3,)*rank)
        for name, column in zip(names.split(), values.T):
            for indices in permutations(map('xyz'.index, name)):
                tensor[(slice(None), *indices)] = column
        yield key, tensor


def orientation(source, target):
    """Predict every Cartesian moment from the Pb transverse quadrupole alone.

    The molecular axis in pbop-stab is z. A second-rank transverse component
    transforms as exp(2i*angle), so the angle is defined modulo pi. The
    axial UHF solution has C2 symmetry about the bond.
    """
    a, b = dict(_moments(source)), dict(_moments(target))

    def phase(moments):
        q = moments['quadrupole'][0]
        z = q[0, 0] - q[1, 1] + 2j*q[0, 1]
        if abs(z) < 1e-8:
            raise ValueError('undefined azimuth for an isotropic Pb transverse quadrupole')
        return z

    angle = .5*np.angle(phase(b)/phase(a))
    c, s = np.cos(angle), np.sin(angle)
    rot = np.array([[c, -s, 0.], [s, c, 0.], [0., 0., 1.]])
    result = dict(degrees=float(np.degrees(angle)), raw={}, aligned={})
    for key, x in a.items():
        result['raw'][key] = float(abs(x-b[key]).max())
        for axis in range(1, x.ndim):
            x = np.moveaxis(np.tensordot(rot, x, axes=(1, axis)), 0, axis)
        result['aligned'][key] = float(abs(x-b[key]).max())
    return result


def _pbo_report(path):
    rows = [r for r in json.loads(path.read_text())
            if r['group'] == 'base' and r['name'] == 'pbop-stab']
    if len(rows) != 1:
        raise ValueError(f'expected one base/pbop-stab record in {path}')
    return rows[0]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--fixed', type=Path, help='MBIS archive directory')
    parser.add_argument('--level', type=int, default=5)
    parser.add_argument('--stability', action='store_true', help='also inspect LaO UKS solutions')
    parser.add_argument('--restarts', action='store_true', help='audit coalesced primary fits only')
    parser.add_argument('--orientation', nargs=2, type=Path, metavar=('SOURCE', 'TARGET'),
                        help='compare stable PbO+ moments from two mbis_ecp reports')
    args = parser.parse_args()
    root = args.fixed
    if args.orientation:
        if root or args.stability or args.restarts:
            parser.error('--orientation reads two reports and runs separately')
        print(json.dumps(orientation(*map(_pbo_report, args.orientation)), indent=2))
        return
    if args.restarts:
        if root is None:
            parser.error('--restarts requires --fixed')
        for row in check_restarts(root, args.level):
            print(json.dumps(row), flush=True)
        return
    folder = root/'base' if root else None
    for name in NEUTRAL:
        print(name, json.dumps(symmetry(name, args.level, folder)), flush=True)
    for name in ('baf', 'srf', 'lao-tight'):
        print(name, json.dumps(diffuse(name, args.level, folder)), flush=True)
    if root:
        for name, acc in (('baf', 6.5), ('lao-tight', 5.), ('lao-tight', 9.)):
            print(name, acc, json.dumps(diffuse(name, args.level, root/f'acc/{acc}')), flush=True)
        for xc in ('PBE', 'PBE0'):
            for name in ('baf', 'lao'):
                print(xc, name, json.dumps(diffuse(name, args.level, root/xc)), flush=True)
    if args.stability:
        for guess in ('minao', 'atom'):
            print('PBE0 LaO', guess, json.dumps(lao_stability(args.level, guess)), flush=True)


if __name__ == '__main__':
    main()
