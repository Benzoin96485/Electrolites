"""Five-point nuclear derivatives of an independent one-electron RKB model.

Run python -m benchmarks.dkh_operator_grad. Rebuild the free Dirac problem
at each displaced geometry. Report maximum absolute errors in atomic units
over all Cartesian components of the operators and the hyperfine tensor.
"""
import json

import numpy as np
from pyscf import scf
from pyscf.data import nist
from scipy import linalg

from benchmarks import dkh_hfc as rkb
from electrolites import dkh_hfc
from electrolites._dkh_operator_grad import operator_derivatives
from electrolites.scalar_rel import scalar_relativistic

DIRECTION = np.array([[.2, -.4, .1], [.5, .3, -.2], [-.3, .1, .45]])


def _reference(mf, order, pc, width):
    """Mixed curvature of the lowest positive-energy state, with no SCF."""
    h, _ = rkb.effective(mf, width)
    z, j, cross = rkb.differences(h, pc)
    # At PC1 on DKH2 the zero-field Hamiltonian still has order two.
    zero = np.zeros(3)
    e, u = linalg.eigh(h(zero, zero, order), mf.mol.intor_symmetric('int1e_ovlp'))
    g, virtual = u[:, 0], u[:, 1:]
    # Sum excited states explicitly in the contracted positive space.
    # The negative states have already contributed to h at DKH2.
    left = g.conj() @ z @ virtual
    right = virtual.conj().T @ j @ g
    orbital = 2*((left / (e[0]-e[1:])) @ right.T).real
    mixed = (g.conj() @ cross @ g).real
    return dict(soc=z, noc=j, mixed=cross, orbital=orbital, direct=mixed)


def check(order, charge_width, width, c=5.7, *, picture_change=None, step=.001):
    """Check AO matrices and d(A_orb + A_mixed) for a moving He probe."""
    mol = rkb.molecule(charge_width)
    pc = order if picture_change is None else picture_change

    def build(m):
        return scalar_relativistic(scf.UHF(m), f'dkh{order}', light_speed=c)

    def displaced(k):
        xyz = mol.atom_coords() + k*step*DIRECTION
        m = mol.set_geom_(xyz, unit='Bohr', inplace=False)
        return _reference(build(m), order, pc, width)

    p, m, pp, mm = map(displaced, (1, -1, 2, -2))
    ref = {k: (8*(p[k]-m[k]) - (pp[k]-mm[k]))/(12*step) for k in p}
    mf = build(mol).run()
    moment = width or 'point'
    model = dkh_hfc._Model(mf.with_x2c, pc)
    ao = operator_derivatives(model, 0, moment, DIRECTION[None])
    grad = dkh_hfc.gradients(mf, [0], picture_change=pc, magnetization=moment,
                             g_factors={0: 1.}, directions=DIRECTION, conv_tol=1.e-12)
    # The one spin-up electron has 2S = 1. Use a unit nuclear g factor.
    unit = (nist.ALPHA**2*.5*nist.G_ELECTRON*.5*nist.E_MASS/nist.PROTON_MASS
            * nist.HARTREE2J/nist.PLANCK*1.e-6)
    orbital, direct = (grad[key][0, 0]/unit for key in ('dA_orb', 'dA_mixed'))
    errors = {'ao_'+k: rkb.maximum(ao[k][0]-ref[k]) for k in ('soc', 'noc', 'mixed')}
    return dict(order=order, picture_change=pc, c=c, charge=charge_width, magnetization=width,
                step=step, **errors, orbital_norm=rkb.maximum(ref['orbital']),
                direct_norm=rkb.maximum(ref['direct']),
                orbital=rkb.maximum(orbital-ref['orbital']), direct=rkb.maximum(direct-ref['direct']),
                total=rkb.maximum(orbital+direct-ref['orbital']-ref['direct']))


if __name__ == '__main__':
    for order, pc in ((1, 1), (2, 1), (2, 2)):
        for c in (5.7, 137.0359895):
            for charge, width in ((0., 0.), (3.17, 3.17), (3.17, 1.9), (0., 1.9)):
                print(json.dumps(check(order, charge, width, c, picture_change=pc)), flush=True)
