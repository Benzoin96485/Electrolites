"""Fixed and moving planes at independently displaced SCF geometries."""
import argparse
import json

import numpy as np
from pyscf import dft, gto, scf

from electrolites import displacement_motion as motion
from electrolites import eda_displacement as cd
from electrolites import spinor_displacement as sd
from electrolites import x2c_spinor as sp
from electrolites._population import host

from .spinor_hessian import _diff, molecule
from .spinor_raman import maximum


def _scalar(mol, model, gpu, seed=None):
    if model == 'PBE0':
        mf = dft.KS(mol, xc='PBE0')
        mf.grids.level = 2
    else:
        # Use regular UHF on the device for one electron. The GPU4PySCF
        # 1.8.1 HF1e driver does not accept dm0 and fails in its eigensolver.
        mf = scf.uhf.UHF(mol) if gpu and mol.nelectron == 1 else scf.HF(mol)
    if model == 'RI':
        mf = mf.density_fit(auxbasis='weigend')
    if model == 'PCM':
        mf = mf.PCM()
        mf.with_solvent.lebedev_order = 17
        mf.with_solvent.eps = 12.
    if gpu:
        mf = mf.to_gpu()
    mf.conv_tol = 1.e-13
    mf.conv_tol_grad = 2.e-10
    mf.direct_scf_tol = 1.e-14
    mf.max_cycle = 100
    mf.kernel(dm0=seed)
    if not mf.converged:
        raise RuntimeError('SCF did not converge')
    return mf


def check(label='water', model='HF', gpu=False, step=.0006, moving=True, channel='total'):
    """Four-point differences of independently optimized charge profiles."""
    mol = (gto.M(atom='N 0 0 0; H .1 .8 .63; H -.17 -.76 .67', spin=1,
                 basis='6-31g', verbose=0) if label == 'NH2' else molecule(label))
    xyz = mol.atom_coords()
    v = np.random.default_rng(136).normal(size=xyz.shape)
    v /= np.linalg.norm(v)
    z = np.linspace(-1., 3., 21)
    frame = dict(bond=(0, 1)) if moving else dict(axis=(.6, -.5, .7), origin=(.23, .07, -.18))
    four = model == 'RKB'
    if four:
        if channel != 'total':
            raise ValueError('spinor benchmark requires total charge')
        options = dict(gpu=gpu, light_speed=12., field=(.001, -.002, .003),
                       origin=(.2, -.2, .4), conv_tol=1.e-13, conv_tol_grad=6.e-12)
        ref = sp.solve(mol, **options)
        seed = host(ref.density)
        result = motion.spinor(ref, z, v, **frame)
        r = result.total
    else:
        mf = _scalar(mol, model, gpu)
        seed = host(mf.make_rdm1())
        r = motion.kernel(mf, z, v, channel=channel, **frame)

    def moved(t):
        p = xyz+t*v
        m = mol.set_geom_(p, unit='Bohr', inplace=False)
        f = dict(origin=p[0], axis=p[1]-p[0]) if moving else frame
        normal = f['axis']/np.linalg.norm(f['axis'])
        if four:
            state = sp.solve(m, dm0=seed, **options)
            parts = sd.project(state, z, **f)
            g = parts.total
            dipole = state.dipole(f['origin']) @ normal
            extra = (parts.large.charge, parts.small.charge, parts.small.electrons)
        else:
            dm = host(_scalar(m, model, gpu, seed).make_rdm1())
            if dm.ndim == 3:
                dm = dict(total=dm.sum(0), spin=dm[0]-dm[1], alpha=dm[0], beta=dm[1])[channel]
            else:
                dm = dm*dict(total=1., spin=0., alpha=.5, beta=.5)[channel]
            g = cd.project(m, dm, z, **f)
            with m.with_common_orig(f['origin']):
                electronic = np.einsum('aij,ij->a', m.intor('int1e_r'), dm)
            dipole = (m.atom_charges() @ (p-f['origin'])-electronic) @ normal
            extra = ()
        return (g.charge, g.density, g.first_moment, dipole, *extra)

    charge, density, moment, dipole, *parts = _diff(moved, step)
    d = r.derivative
    stats = dict(label=label, model=model, channel=channel, moving=moving, gpu=gpu,
                 charge=maximum(d.charge-charge), density=maximum(d.density-density),
                 electrons=maximum(d.electrons), moment=maximum(d.first_moment-moment),
                 residual=float(r.residual))
    if channel == 'total':
        stats['dipole'] = maximum(r.dipole-dipole)
    if four:
        stats.update(large=maximum(result.large.derivative.charge-parts[0]),
                     small=maximum(result.small.derivative.charge-parts[1]),
                     population=maximum(result.small.derivative.electrons-parts[2]),
                     defect=maximum(result.defect))
    return stats


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('label', nargs='?', default='water')
    parser.add_argument('--model', choices=('HF', 'PBE0', 'RI', 'PCM', 'RKB'), default='HF')
    parser.add_argument('--channel', choices=('total', 'alpha', 'beta', 'spin'), default='total')
    parser.add_argument('--gpu', action='store_true')
    parser.add_argument('--fixed', action='store_true')
    args = parser.parse_args()
    print(json.dumps(check(args.label, args.model, args.gpu,
                           moving=not args.fixed, channel=args.channel)))
