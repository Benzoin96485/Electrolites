"""Independent three-center controls for complete RI-MP2 Raman tensors."""
import argparse
import json

import numpy as np
from pyscf import scf

from electrolites import mp2_hyper_raman as hr
from electrolites import mp2_polar, mp2_raman

from .mp2_density_motion import _weights
from .mp2_density_motion_orca import FIELD
from .mp2_ri_motion import direction, maximum, molecule, solve
from .mp2_ri_raman_orca import MODELS
from .spinor_hessian import _diff


def check(model, *, label='water', frozen=1, step=.001, field=.002, gpu=False):
    """Displace the independent RI-MP2 polarizability in a field and in geometry."""
    method, auxbasis, c_os, c_ss = MODELS[model]
    if auxbasis is None:
        raise ValueError('the independent polarizability requires RI-MP2')
    m = molecule(label)
    mf = solve(m, method=method)
    x = mf.to_gpu() if gpu else mf
    v = direction(m)
    opts = dict(frozen=frozen, auxbasis=auxbasis, c_os=c_os, c_ss=c_ss)
    a = mp2_raman.tensors(x, **opts)
    b = hr.tensors(x, **opts)

    def displaced(t):
        mol = m.set_geom_(m.atom_coords()+t*v, unit='Bohr', inplace=False)
        h = scf.hf.get_hcore(mol)
        r = np.einsum('x,xij->ij', FIELD, mol.intor('int1e_r', 3))
        values = []
        for k in range(-2, 3):
            y = solve(mol, method=method, seed=mf.make_rdm1(), hcore=h+k*field*r)
            p = mp2_polar.polarizability(y, tol=1.e-12, **opts)
            values.append(p['polarizability'])

        def diff(order):
            delta = np.array(values)-values[2]
            return np.einsum('i,ixy->xy', _weights(2, order), delta)/field**order

        return values[2], diff(1), diff(2)

    alpha, beta, gamma = displaced(0.)
    da, db, _ = _diff(displaced, step)
    return dict(model=model, label=label, frozen=frozen, step=step, field=field, gpu=gpu,
                alpha=maximum(alpha-a['alpha']), beta=maximum(beta-a['beta'] @ FIELD),
                gamma=maximum(gamma-b['gamma'] @ FIELD @ FIELD),
                raman=maximum(da-np.einsum('xy,xyij->ij', v, a['derivative'])),
                hyper_raman=maximum(db-np.einsum('xy,xyijk,k->ij', v, b['derivative'], FIELD)))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model', choices=[k for k, v in MODELS.items() if v[1]], default='scs')
    p.add_argument('--frozen', type=int, default=1)
    p.add_argument('--gpu', action='store_true')
    args = p.parse_args()
    print(json.dumps(check(args.model, frozen=args.frozen, gpu=args.gpu), allow_nan=False))
