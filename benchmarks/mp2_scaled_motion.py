"""SCS and SOS density-response controls from scaled energies and three-center CPHF."""
import argparse
import json

import numpy as np
from pyscf import scf

from electrolites import mp2_polar
from electrolites import mp2_spatial_raman as raman

from . import mp2_ri_motion as ri
from .mp2_density_motion_orca import FIELD
from .mp2_ri_motion_orca import solve
from .mp2_scaled_motion_orca import MODELS
from .spinor_hessian import _diff, molecule


def mixed(label, method, frozen, *, c_os, c_ss, gpu=False, step=.001, field=.001, corr=False):
    """Twice differentiate an independent three-center polarizability.

    The observable is the z component of the induced dipole, with each
    field derivative contracted against the same oblique polarization.
    """
    mol = molecule(label)
    mf = solve(mol, method=method)
    v = ri.direction(mol)
    kw = dict(frozen=frozen, auxbasis=ri.PAIR, c_os=c_os, c_ss=c_ss)
    obj = mf.to_gpu() if gpu else mf
    a = raman.kernel(obj, [.4], v, polarization=FIELD, order=2, correlation_only=corr, **kw)

    def displaced(t):
        m = mol.set_geom_(mol.atom_coords()+v*t, unit='Bohr', inplace=False)
        h = scf.hf.get_hcore(m)
        r = np.einsum('x,xij->ij', FIELD, m.intor('int1e_r', comp=3))

        def polarized(q):
            x = solve(m, method=method, seed=mf.make_rdm1(), hcore=h+q*r)
            p = mp2_polar.polarizability(x, tol=1.e-12, **kw)
            tensor = p['corr_polarizability' if corr else 'polarizability']
            return (tensor[2] @ FIELD,)

        return polarized(0.)[0], _diff(polarized, field)[0]

    da, db = _diff(displaced, step)
    return dict(label=label, method=method, frozen=frozen, c_os=c_os, c_ss=c_ss,
                gpu=gpu, step=step, field=field, corr=corr,
                raman=float(abs(a.alpha_derivative[0]-da)),
                hyper_raman=float(abs(a.beta_derivative[0]-db)))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('label', nargs='?', default='water')
    p.add_argument('--model', choices=MODELS, default='scs')
    p.add_argument('--frozen', type=int, default=1)
    p.add_argument('--gpu', action='store_true')
    p.add_argument('--correlation-only', action='store_true')
    p.add_argument('--check', choices=('density', 'mixed', 'energy'), default='energy')
    args = p.parse_args()
    method, auxbasis, os, ss = MODELS[args.model]
    options = dict(c_os=os, c_ss=ss, gpu=args.gpu)
    if args.check == 'energy':
        if args.correlation_only:
            p.error('energy checks both densities')
        result = ri.energy(args.label, method, args.frozen, auxbasis=auxbasis, **options)
    else:
        if auxbasis is None:
            p.error('three-center checks require RI-MP2')
        check = mixed if args.check == 'mixed' else ri.check
        result = check(args.label, method, args.frozen, corr=args.correlation_only, **options)
    print(json.dumps(result, allow_nan=False))
