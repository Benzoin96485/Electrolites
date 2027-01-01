"""Check IR and dispersive Raman gradients against independent SCF displacements."""
import argparse
import json

import numpy as np
from pyscf import gto
from electrolites import x2c_spinor as sp
from electrolites._population import host
from .spinor_response import molecule


def system(label):
    if label == 'cart':
        return gto.M(atom='He 0 0 0; H .32 -.21 .71', charge=1, spin=0, cart=True,
                     basis={'H': 'sto-3g',
                            'He': [[0, [1.7, 1.]], [0, [.37, 1.]], [2, [.8, 1.]]]},
                     nucmod=gto.mole.dyall_nuc_mod, verbose=0)
    if label == 'HBr':
        return gto.M(atom='Br 0 0 0; H 0 0 1.414', basis='sto-3g',
                     nucmod=gto.mole.dyall_nuc_mod, verbose=0)
    return molecule(label)


def maximum(a):
    return float(np.max(abs(a)))


def check(label, gpu=False, speed=12., step=.0006, field_step=.0002):
    m = system(label)
    field = np.array([.002, -.001, .003])
    opts = dict(light_speed=speed, conv_tol=1.e-13, conv_tol_grad=7.e-12,
                gpu=gpu, origin=(.2, .5, -.3))
    ref = sp.solve(m, field=field, **opts)
    z = .074+.006j
    st = ref.raman(translation=False)
    res = ref.raman(z.real, damping=z.imag, translation=False)
    v = np.random.default_rng(88).normal(size=(m.natm, 3))
    v /= np.linalg.norm(v)
    u = np.array([-.32, .44, .18])
    seed = host(ref.density)

    def geometry(t):
        q = m.set_geom_(m.atom_coords()+t*v, unit='Bohr', inplace=False)
        s = sp.solve(q, field=field, dm0=seed, **opts)
        return s.dipole(), host(s.response().alpha), host(s.response(z.real, damping=z.imag).alpha)

    def force(t):
        s = sp.solve(m, field=field+t*u, dm0=seed, **opts)
        return s.gradient(translation=False)

    displaced = [geometry(i*step) for i in (2, 1, -1, -2)]
    d, p, q = [(-a+8*b-8*c+e)/(12*step) for a, b, c, e in zip(*displaced, strict=True)]
    a, b, c, e = [force(i*field_step) for i in (2, 1, -1, -2)]
    first = (-a+8*b-8*c+e)/(12*field_step)
    second = (-a+16*b-30*ref.gradient(translation=False)+16*c-e)/(12*field_step**2)
    return dict(label=label, dipole=maximum(d-np.einsum('ax,axk->k', v, st.dipole)),
                static=maximum(p-np.einsum('ax,axkl->kl', v, st.polarizability)),
                optical=maximum(q-np.einsum('ax,axkl->kl', v, res.polarizability)),
                force=maximum(first+st.dipole@u),
                curvature=maximum(second+np.einsum('axij,i,j->ax', st.polarizability, u, u)),
                charge=maximum(st.dipole.sum(axis=0)-np.eye(3)*m.charge),
                translation=maximum(res.polarizability.sum(axis=0)), residual=res.residual)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gpu', action='store_true')
    parser.add_argument('--physical', action='store_true')
    parser.add_argument('--label', nargs='+', default=['HeH', 'cart', 'LiH', 'water'])
    args = parser.parse_args()
    for label in args.label:
        print(json.dumps(check(label, gpu=args.gpu, speed=None if args.physical else 12.)))
