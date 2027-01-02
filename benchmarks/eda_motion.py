"""Re-solve the adduct and each fragment at four displaced geometries."""
import numpy as np
from pyscf import dft, gto, scf

from electrolites import eda_boundary_motion as boundary
from electrolites import eda_displacement as cd
from electrolites import eda_motion as motion
from electrolites import eda_nocv
from electrolites._population import host

from .eda_boundary_motion import system
from .spinor_hessian import _diff
from .spinor_raman import maximum


def case(label):
    if label in ('au', 'ag'):
        from .eda_multifragment import molecule
        return molecule(label), [[0], [1, 2]], {'charges': [1, 0]}
    if label in ('nah', 'na2'):
        other = 'H' if label == 'nah' else 'Na'
        mol = gto.M(atom=f'Na 0 0 0; {other} .1 .2 4.55', unit='Bohr', verbose=0,
                    basis={'Na': 'lanl2dz', 'default': '6-31g'},
                    ecp={'Na': 'lanl2dz'}, parse_arg=False)
        return mol, [[0], [1]], {'spins': [1, -1]}
    if label == 'lih':
        atom, spins = 'Li 0 0 0; H .7 -.2 3.0', [1, -1]
    elif label == 'radical':
        atom, spins = 'He 0 .1 -.2; H .42 .8 2.75', [0, 1]
    elif label == 'triplet':
        atom, spins = 'H 0 0 0; H .3 -.2 2.6', [1, 1]
    else:
        return system(label)
    mol = gto.M(atom=atom, unit='Bohr', basis='6-31g', verbose=0, parse_arg=False,
                spin=sum(spins))
    return mol, [[0], [1]], {'spins': spins}


def solve(mol, fragments, cp, kw, xc=None, gpu=False, *, auxbasis=None):
    if xc:
        mf = (dft.UKS if mol.spin else dft.RKS)(mol, xc=xc)
    else:
        mf = (scf.UHF if mol.spin else scf.RHF)(mol)
    if auxbasis is not None:
        mf = mf.density_fit(auxbasis)
    if gpu:
        mf = mf.to_gpu()
    if xc:
        mf.grids.level = 1
        mf.grids.prune = None
    mf.max_cycle = 220
    if mol.atom_symbol(0) == 'Li':
        mf.diis_space = 5
    tol = 1.e-12 if gpu else 1.e-13
    mf.run(conv_tol=tol, conv_tol_grad=1.e-9 if gpu else 3.e-11)
    return mf, eda_nocv.eda(mf, fragments, counterpoise=cp, conv_tol=tol, **kw)


def check(label, cp, *, channel='total', xc=None, step=None, crossing=True):
    # A diffuse Li 2s electron makes the finite difference noisy at small steps.
    if step is None:
        step = .005 if label == 'lih' else .001
    mol, fragments, kw = case(label)
    xyz = mol.atom_coords()
    v = np.random.default_rng(488).normal(size=xyz.shape)
    v /= np.linalg.norm(v)
    mf, res = solve(mol, fragments, cp, kw, xc)
    fractions = np.array([-.3, .1, .45, .7, 1., 1.4])
    if crossing:
        result = boundary.kernel(mf, res, (0, 1), v, channel=channel)
        total = result.deformation
    else:
        result = motion.kernel(mf, res, fractions, v, bond=(0, 1), fractional=True,
                               channel=channel)
        total = result.total
    stages = (result.pauli, result.orbital, total)

    def sample(t):
        p = xyz+t*v
        m = mol.set_geom_(p, unit='Bohr', inplace=False)
        _, r = solve(m, fragments, cp, kw, xc)
        n = p[1]-p[0]
        z = np.asarray(cd.boundaries(r, (0, 1)))[:, 0] if crossing else fractions*np.linalg.norm(n)
        a, b, c = [host(r['dm_'+s]) for s in ('promolecule', 'orthogonal', 'adduct')]
        data = []
        for x, y in (b-a, c-b, c-a):
            dm = {'total': x+y, 'alpha': x, 'beta': y, 'spin': x-y}[channel]
            f = cd.project(m, dm, z, axis=n, origin=p[0])
            data.extend([f.charge, f.density, -f.first_moment])
        return data

    names, analytic = [], []
    for tag, s in zip(('pauli', 'orbital', 'total'), stages, strict=True):
        names.extend([tag+'_'+name for name in ('charge', 'plane', 'dipole')])
        analytic.extend([s.derivative.charge[0], s.derivative.density[0], s.dipole[0]])
    errors = {key: maximum(a-b) for key, a, b in zip(names, analytic, _diff(sample, step),
                                                      strict=True)}
    errors['electrons'] = max(maximum(s.derivative.electrons) for s in stages)
    errors['sum'] = maximum(result.pauli.derivative.charge + result.orbital.derivative.charge
                            - total.derivative.charge)
    return errors, [s.derivative.charge[0] for s in stages]


if __name__ == '__main__':
    for label, channel, xc, crossing in [
            ('complex', 'total', None, True), ('ions', 'spin', None, True),
            ('chain', 'total', None, True), ('trimer', 'total', None, True),
            ('polarized', 'total', None, False), ('lih', 'beta', None, True),
            ('lih', 'alpha', None, False), ('triplet', 'alpha', None, True),
            ('complex', 'total', 'pbe', True), ('radical', 'spin', 'pbe', True)]:
        for cp in (False, True):
            err, dq = check(label, cp, channel=channel, xc=xc, crossing=crossing)
            print(label, cp, channel, xc, crossing, err, dq, flush=True)
