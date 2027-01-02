"""RI-J molecular profile motion against reoptimized static projections."""
import argparse
import json

import numpy as np
from pyscf import gto, scf

from electrolites import displacement_motion as motion, eda_displacement as cd
from .efg_hfc_rij import DIRECTION, TightDIIS, solve
from .spinor_hessian import _diff
from .spinor_raman import maximum

PLANES = np.linspace(-.65, 1.7, 15)


def _ecp(step):
    xyz = [[.11, .35, -.18], [.22, -.07, 3.42]]
    mol = gto.M(atom=list(zip(('Na', 'H'), xyz+step*DIRECTION[:2])), unit='bohr',
                basis={'Na': 'lanl2dz', 'H': '6-31g'}, ecp={'Na': 'lanl2dz'}, verbose=0)
    mf = scf.RHF(mol).density_fit(auxbasis='weigend', only_dfj=True)
    mf.chkfile, mf.DIIS = None, TightDIIS
    mf.run(conv_tol=1.e-13, conv_tol_grad=2.e-11, max_cycle=200)
    if not mf.converged:
        raise RuntimeError('NaH SCF failed')
    del mf.DIIS
    return mf


def _density(mf, channel):
    dm = mf.make_rdm1()
    if dm.ndim == 2:
        return dm*dict(total=1., alpha=.5, beta=.5, spin=0.)[channel]
    return dict(total=dm.sum(0), alpha=dm[0], beta=dm[1], spin=dm[0]-dm[1])[channel]


def check(label='nh2', xc=None, pcm=None, *, channel='total', fixed=False,
          gpu=False, step=.001):
    if label == 'nah' and (xc or pcm):
        raise ValueError('NaH control uses vacuum RHF')

    def driver(t):
        return _ecp(t) if label == 'nah' else solve(label, xc, pcm, t)

    cpu = driver(0.)
    if gpu:
        from electrolites import fastdfj, xc_omega  # noqa: F401
        xc_omega.apply()
        mf = cpu.to_gpu()
    else:
        mf = cpu
    v = DIRECTION[:cpu.mol.natm]
    frame = (dict(axis=(.2, -.3, .8), origin=(.18, .2, -.5)) if fixed else
             dict(bond=(0, 1), fractional=True))
    r = motion.kernel(mf, PLANES, v, channel=channel, tol=1.e-11, **frame)

    def sample(t):
        obj = driver(t)
        x = obj.mol.atom_coords()
        o, u = ((np.asarray(frame['origin']), np.asarray(frame['axis'])) if fixed else
                (x[0], x[1]-x[0]))
        z = PLANES if fixed else PLANES*np.linalg.norm(u)
        proj = cd.project(obj.mol, _density(obj, channel), z, axis=u, origin=o)
        dipole = obj.dip_moment(unit='AU', verbose=0, origin=o) @ u/np.linalg.norm(u)
        return proj.charge, proj.density, proj.first_moment, dipole

    q, rho, moment, dip = _diff(sample, step)
    d = r.derivative
    out = dict(label=label, xc=xc, pcm=pcm, channel=channel, fixed=fixed, gpu=gpu,
               charge=maximum(d.charge-q), density=maximum(d.density-rho),
               moment=maximum(d.first_moment-moment), electrons=maximum(d.electrons))
    if channel == 'total':
        out['dipole'] = maximum(r.dipole-dip)
    if label == 'uhf1' and not xc and not pcm and channel == 'total':
        # Deliberately apply the one-body shortcut to ordinary RI-J UHF.
        # The unperturbed orbitals are unchanged in this diagnostic.
        dd = motion._single(cpu, np, v[None], 1.)
        bare = motion.project(cpu.mol, _density(cpu, channel), PLANES, v, dm1=dd, **frame)
        out['core_charge'] = maximum(bare.derivative.charge-q)
        out['core_density'] = maximum(bare.derivative.density-rho)
    return out


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--label', choices=('water', 'nh2', 'nah', 'core', 'uhf1'), default='nh2')
    cli.add_argument('--xc')
    cli.add_argument('--pcm')
    cli.add_argument('--channel', choices=('total', 'alpha', 'beta', 'spin'), default='total')
    cli.add_argument('--fixed', action='store_true')
    cli.add_argument('--gpu', action='store_true')
    print(json.dumps(check(**vars(cli.parse_args())), allow_nan=False))
