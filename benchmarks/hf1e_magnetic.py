"""One-electron London response from finite-field core diagonalizations."""
import argparse
import json

import numpy as np
from pyscf import gto, scf
from pyscf.data import nist
from scipy.linalg import eigh

from electrolites import epr_response as epr, nmr
from .mp2_shielding import _basis, _coeff, _mixed
from .nmr_ri_ssc import AXIS, SPIN, WIDTHS, finite_moments

TRIANGLE = 'H .12 -.2 .4; H .8 .62 1.; H .03 -.7 .59'


def system(method='ri-j', basis='6-31g*'):
    m = gto.M(atom=TRIANGLE, basis=basis, charge=2, spin=1, verbose=0)
    mf = scf.UHF(m)
    if method != 'exact':
        mf = mf.density_fit(auxbasis='weigend', only_dfj=method == 'ri-j')
    return mf.run(conv_tol=1.e-13)


def core(h, s):
    o = eigh(h, s)[1][:, :1]
    return o @ o.conj().T


def finite(m, width=0., step=.001):
    """Shielding and imaginary density from the lowest core eigenvector."""
    aug = _basis(m)
    h, s = scf.hf.get_hcore(aug), aug.intor('int1e_ovlp')
    z = -.5j*aug.intor('int1e_cg_irxp', comp=3, hermi=2)
    point = m.atom_coord(0)
    with aug.with_rinv_zeta(width), aug.with_rinv_origin(point):
        op = -1j*aug.intor_asymmetric('int1e_prinvxp', 3)
        mixed = np.array([[_mixed(m, aug, point, np.zeros(3), a, b) for b in np.eye(3)]
                          for a in np.eye(3)])

    def evaluate(t):
        x, d = [], []
        for axis in range(3):
            field = t*np.eye(3)[axis]
            c = np.vstack(_coeff(m, aug, field))
            dm = core(c.conj().T @ (h+t*z[axis]) @ c, c.conj().T @ s @ c)
            a = c.conj().T @ op @ c+t*mixed[axis]
            x.append(nmr.PPM*np.einsum('xij,ji->x', a, dm).real/t)
            d.append(dm.imag/t)
        return np.array(x), np.array(d)
    return tuple((4*x-y)/3 for x, y in zip(evaluate(step/2), evaluate(step)))


def check(method='ri-j', *, width=0., basis='6-31g*'):
    mf = system(method, basis)
    m = mf.mol
    x = nmr.shielding(mf, [0], magnetization=width or 'point')
    ref, density = finite(m, width)
    r = epr.g_tensor(mf, 'giao', soc='1e')
    z = epr._spin_orbit(mf, *epr._densities(mf), '1e')[0]
    expected = nist.G_ELECTRON*1.e6*np.einsum('aij,bij->ab', density, z)

    def localized(op):
        h = mf.get_hcore()
        u = op[0] if np.ndim(op) == 3 else op
        return np.stack([core(h+u, mf.get_ovlp()), np.zeros_like(h)])
    ssc = finite_moments(m, localized)
    j = nmr.spin_spin(mf, [(0, 1)], magnetization=dict(enumerate(WIDTHS)))
    result = dict(method=method, width=width, basis=basis, gradient=x['orbital_gradient'],
                  usual_fock_gradient=float(abs(mf.get_grad(mf.mo_coeff, mf.mo_occ,
                                                           mf.get_fock())).max()),
                  sigma=float(abs(x['total'][0]-ref).max()), sigma_xx=float(ref[0, 0]),
                  soc=float(abs(r.contributions['soc_1e']-expected).max()))
    for t in ('dso', 'pso', 'fc', 'sd', 'fc_sd'):
        result[t] = float(abs(SPIN @ j['K'][t][0] @ AXIS-ssc[t]))
    return result


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--method', choices=('exact', 'ri-j', 'ri-jk'), default='ri-j')
    cli.add_argument('--width', type=float, default=0.)
    cli.add_argument('--basis', default='6-31g*')
    print(json.dumps(check(**vars(cli.parse_args())), allow_nan=False))
