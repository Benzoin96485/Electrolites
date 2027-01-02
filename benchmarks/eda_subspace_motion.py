"""NOCV group motion against independently rediagonalized displaced fragments."""
import numpy as np
from pyscf import gto

from electrolites import eda_boundary_motion as boundary
from electrolites import eda_displacement as cd
from electrolites import eda_motion, eda_nocv

from .eda_motion import case, solve
from .spinor_hessian import _diff
from .spinor_raman import maximum


def system(label):
    if label != 'axial':
        return case(label)
    mol = gto.M(atom='Ne 0 0 0; He 0 0 3.7', unit='Bohr', basis='6-31g*',
                verbose=0, parse_arg=False)
    return mol, [[0], [1]], {}


def check(label='complex', cp=True, *, channel='total', limit=None, tol=1.e-7,
          fixed=False, xc=None, step=None):
    m, fragments, kw = system(label)
    mf, res = solve(m, fragments, cp, kw, xc=xc)
    xyz = m.atom_coords()
    v = np.random.default_rng(7173).normal(size=xyz.shape)
    v /= np.linalg.norm(v)
    z = np.linspace(-1., 5., 11)
    opts = dict(axis=(1., .3, .5), origin=(.1, .2, -.4))
    params = dict(channel=channel, degeneracy_tol=tol, max_groups=limit)
    if fixed:
        r = eda_motion.kernel(mf, res, z, v, **opts, **params)
    else:
        r = boundary.kernel(mf, res, (0, 1), v, **params)

    def sample(t):
        p = xyz+t*v
        mol = m.set_geom_(p, unit='Bohr', inplace=False)
        _, data = solve(mol, fragments, cp, kw, xc=xc)
        result = []
        if fixed:
            distances, proj = z, opts
        else:
            distances, crossing = np.asarray(cd.boundaries(data, (0, 1))).T
            n = p[1]-p[0]
            result.extend((distances, crossing, p[0]+distances[:, None]*n/np.linalg.norm(n)))
            proj = dict(axis=n, origin=p[0])
        # Use the original EDA SVD pairs at the new geometry. Sum a whole
        # reference cluster even if its degeneracy splits under displacement.
        d = data['dm_adduct']-data['dm_orthogonal']
        rest = {'alpha': d[0], 'beta': d[1], 'total': d.sum(0), 'spin': d[0]-d[1]}[channel].copy()
        for group in r.groups:
            name, ids = group.channel, group.indices
            sign = -1 if channel == 'spin' and name == 'beta' else 1
            n = data['nocv'][name]
            charge = sum(n['eigenvalues'][i] for i in ids)
            density = sign*sum(eda_nocv.deformation_density(data, i, name) for i in ids)
            rest -= density
            f = cd.project(mol, density, distances, **proj)
            result.extend((charge, f.charge, f.density, -f.first_moment))
        f = cd.project(mol, rest, distances, **proj)
        return result+[f.charge, f.density, -f.first_moment]

    analytic, names = [], []
    if not fixed:
        analytic.extend([r.distance_derivative[0], r.density_derivative[0],
                         r.position_derivative[0]])
        names.extend(('distance', 'crossing', 'position'))
    for g in r.groups:
        analytic.extend([g.weight_derivative[0], g.profile.derivative.charge[0],
                         g.profile.derivative.density[0], g.profile.dipole[0]])
        names.extend(('weight', 'charge', 'density', 'dipole'))
    analytic.extend([r.unresolved.derivative.charge[0], r.unresolved.derivative.density[0],
                     r.unresolved.dipole[0]])
    names.extend(('omitted_charge', 'omitted_density', 'omitted_dipole'))
    errors = {}
    if step is None:
        step = .005 if label == 'lih' else .001
    for name, value, fd in zip(names, analytic, _diff(sample, step), strict=True):
        errors[name] = max(errors.get(name, 0.), maximum(value-fd))
    errors['sum'] = maximum(r.orbital.derivative.charge-r.unresolved.derivative.charge
                            - sum(g.profile.derivative.charge for g in r.groups))
    return errors, r


CASES = [
    ('complex', {'limit': 1}), ('complex', {'xc': 'pbe'}),
    ('chain', {'limit': 2}), ('trimer', {'tol': .1}),
    ('radical', {'channel': 'spin'}), ('triplet', {'channel': 'alpha'}),
    ('ions', {'channel': 'beta', 'fixed': True}), ('axial', {'fixed': True}),
    ('lih', {'channel': 'total', 'limit': 1}),
]


if __name__ == '__main__':
    for label, opts in CASES:
        for cp in (False, True):
            errors, r = check(label, cp, **opts)
            print(label, cp, [(g.channel, g.indices) for g in r.groups], errors, flush=True)
