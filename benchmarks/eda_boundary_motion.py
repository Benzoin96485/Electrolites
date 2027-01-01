"""Four-point total derivatives with new adduct, fragments and roots at each step."""
import numpy as np
from pyscf import dft, gto, scf

from electrolites import eda_boundary_motion as moving
from electrolites import eda_displacement as cd
from electrolites import eda_nocv
from electrolites._population import host

from .spinor_hessian import _diff
from .spinor_raman import maximum


def system(label='complex'):
    kw = {}
    if label == 'complex':
        atom = 'He 0 0 0; H .3 -.2 2.8; H .78 .1 4.1'
        fragments = [[0], [1, 2]]
    elif label == 'polarized':
        atom = 'Ne 0 0 0; H .3 -.2 3.6; H .78 .1 4.9'
        fragments = [[0], [1, 2]]
    elif label == 'ions':
        atom = 'He 0 0 0; H .3 -.2 2.1'
        fragments = [[0], [1]]
        kw.update(charges=[1, 0], spins=[1, -1])
    elif label == 'chain':
        atom = 'He 0 0 0; He 0 0 8; He .1 .2 2.6; He .2 -.1 5.4'
        fragments = [[3, 0], [1, 2]]
    elif label == 'trimer':
        atom = 'He 0 0 0; He .3 -.2 2.8; He 2.3 .8 1.4'
        fragments = [[2], [0], [1]]
    else:
        raise ValueError(label)
    polar = label == 'polarized'
    mol = gto.M(atom=atom, unit='Bohr', basis='6-31g*' if polar else '6-31g',
                verbose=0, cart=polar,
                parse_arg=False, charge=int(label == 'ions'))
    return mol, fragments, kw


def solve(mol, fragments, cp, kw, xc=None):
    if xc is None:
        mf = scf.RHF(mol)
    else:
        mf = dft.RKS(mol, xc=xc)
        mf.grids.level = 1
        mf.grids.prune = None
    mf.run(conv_tol=1.e-13, conv_tol_grad=3.e-11)
    return mf, eda_nocv.eda(mf, fragments, counterpoise=cp, conv_tol=1.e-13, **kw)


def check(label='complex', cp=False, step=.001, xc=None):
    mol, fragments, kw = system(label)
    mf, res = solve(mol, fragments, cp, kw, xc)
    xyz = mol.atom_coords()
    v = np.random.default_rng(488).normal(size=xyz.shape)
    v /= np.linalg.norm(v)
    atoms = (0, 1)
    a = moving.kernel(mf, res, atoms, v)
    r = a.deformation.derivative
    size = len(a.distances)

    def displace(t):
        p = xyz+t*v
        m = mol.set_geom_(p, unit='Bohr', inplace=False)
        _, result = solve(m, fragments, cp, kw, xc)
        z, rho = np.asarray(cd.boundaries(result, atoms)).T
        n = p[1]-p[0]
        n /= np.linalg.norm(n)
        dm = host(result['dm_adduct'])-host(result['dm_promolecule'])
        data = cd.project(m, dm.sum(axis=0), np.r_[z, a.distances], axis=n, origin=p[0])
        return (z, rho, p[0]+z[:, None]*n, data.charge[:size], data.charge[size:],
                data.density[:size], -data.first_moment)

    analytic = (a.distance_derivative, a.density_derivative, a.position_derivative,
                r.charge, r.charge-a.boundary_term, r.density, a.deformation.dipole)
    names = ('distance', 'point', 'position', 'charge', 'fixed', 'plane', 'dipole')
    fd = _diff(displace, step)
    errors = {key: maximum(x[0]-y) for key, x, y in zip(names, analytic, fd, strict=True)}
    errors['electrons'] = maximum(r.electrons)
    return errors, maximum(a.boundary_term)


if __name__ == '__main__':
    for name in ('complex', 'ions', 'trimer', 'chain', 'polarized'):
        for cp in (False, True):
            errors, term = check(name, cp)
            print(name, cp, 'sliding', term, errors, flush=True)
    for cp in (False, True):
        errors, term = check('complex', cp, xc='pbe')
        print('PBE', cp, 'sliding', term, errors, flush=True)
