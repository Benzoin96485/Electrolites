"""Independent shielding slopes with ordinary Cartesian Gaussian integrals."""
import argparse
import json

import numpy as np
from pyscf import gto, scf
from pyscf.data import nist

from electrolites import mp2_shielding
from .mp2_london_magnetizability import (POINT, _basis, _coeff, _exact, _fit, _polynomial,
                                        energy, ri, system)
from .mp2_rotation import MODELS, AXIS, SPIN, base

ORIGIN = np.array([.9, -.2, -.48])


def _mixed(m, aug, point, origin, magnetic=AXIS, moment=SPIN):
    """Integrate (B × (r-O))·(m × (r-P))/(2|r-P|^3) by parts."""
    with aug.with_rinv_origin(point):
        ip = aug.intor('int1e_iprinv', comp=3)
    ip += ip.swapaxes(1, 2).copy()
    xyz = m.atom_coords()
    centers = np.repeat([m.bas_atom(sh) for sh in range(m.nbas)],
                        np.diff(aug.ao_loc_nr()[:m.nbas+1]))
    result = np.zeros((m.nao, m.nao))
    for k, axis in enumerate(np.eye(3)):
        # Cartesian polynomial (r_k-O_k) multiplying each ket.
        a, b, c = _polynomial(m, aug, np.broadcast_to(axis, xyz.shape))
        u = np.vstack((a, b*0, c*0)).real
        v = np.vstack(((xyz[centers, k]-origin[k])[:, None]*a, b, c*0)).real
        field = (magnetic @ moment)*axis-moment[k]*magnetic
        result += u.T @ np.einsum('x,xpq->pq', field, ip) @ v
    return .25*(result+result.T)


def field(mf, gauge, auxbasis, frozen, point, origin, *, evaluate=energy):
    """Only constant, linear and mixed field terms can affect the desired slope."""
    m = mf.mol
    aug = _basis(m)
    with aug.with_rinv_origin(point):
        moment = -1j*np.einsum('i,ipq->pq', SPIN, aug.intor_asymmetric('int1e_prinvxp', 3))
    mixed = _mixed(m, aug, point, origin)

    def probe(c, step):
        return c.conj().T @ (step*moment) @ c+step**2*mixed

    return slopes(mf, gauge, auxbasis, frozen, aug, origin, AXIS, probe, evaluate=evaluate)


def slopes(mf, gauge, auxbasis, frozen, aug, origin, axis, probe, *, evaluate=energy):
    """Rebuild magnetic orbitals in opposite moment perturbations."""
    m = mf.mol
    h, s = scf.hf.get_hcore(aug), aug.intor('int1e_ovlp')
    with aug.with_common_orig(origin):
        angular = aug.intor('int1e_cg_irxp', comp=3, hermi=2)
    zeeman = -.5j*np.einsum('i,ipq->pq', axis, angular)
    fit = getattr(mf, 'with_df', None)
    if fit is None or mf.only_dfj or auxbasis is None:
        exact = _exact(aug)
    j = _fit(m, aug, fit.auxbasis) if fit is not None else exact
    k = j if fit is not None and not mf.only_dfj else exact
    g = _fit(m, aug, auxbasis) if auxbasis else exact

    def slope(step):
        phase = axis*step if gauge == 'giao' else np.zeros(3)
        coeff = _coeff(m, aug, phase, origin)
        c = np.vstack(coeff)
        gj = j(coeff)
        gk = k(coeff) if k is not j else gj
        v = g(coeff) if g is not j else gj
        f = c.conj().T @ (h+step*zeeman) @ c
        d = probe(c, step)
        metric = c.conj().T @ s @ c
        plus = evaluate(mf, f+d, metric, gj, gk, v, frozen)
        minus = evaluate(mf, f-d, metric, gj, gk, v, frozen)
        return (plus-minus)/(2*step**2)

    return slope


def check(model='scs', label='water', frozen=1, gauge='giao', *, step=.003, gpu=False):
    method, auxbasis, os, ss = MODELS[model]
    m = (gto.M(atom=base.WATER, unit='Bohr', basis='def2-svp', verbose=0)
         if label == 'native' else system(label))
    point = m.atom_coord(1) if label == 'native' else POINT
    mf = ri.solve(m, method=method)
    origin = point if gauge == 'site' else ORIGIN
    if gauge == 'nuclear':
        origin = np.average(m.atom_coords(), axis=0, weights=m.atom_charges())
    options = dict(frozen=frozen, points=point, origin=gauge if gauge != 'common' else origin,
                   auxbasis=auxbasis, c_os=os, c_ss=ss)
    x = mp2_shielding.kernel(mf.to_gpu() if gpu else mf, **options)
    slope = field(mf, gauge, auxbasis, frozen, point, origin)
    numerical = (4*slope(step/2)-slope(step))/3*nist.ALPHA**2*1.e6
    out = dict(model=model, label=label, frozen=frozen, gauge=gauge, gpu=gpu, step=step)
    for key, ref in [('scf', numerical[0]), ('corr', os*numerical[1]+ss*numerical[2])]:
        out[key+'_value'] = float(ref)
        out[key] = float(abs(AXIS @ x[key][0] @ SPIN-ref))
        out[key+'_transposed'] = float(abs(SPIN @ x[key][0] @ AXIS-ref))
        swapped = x[key+'_dia'][0].T+x[key+'_para'][0]
        out[key+'_swapped'] = float(AXIS @ swapped @ SPIN)
    return out


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model', choices=MODELS, default='scs')
    p.add_argument('--label', default='water')
    p.add_argument('--frozen', type=int, default=1)
    p.add_argument('--gauge', choices=('giao', 'common', 'site', 'nuclear'), default='giao')
    p.add_argument('--gpu', action='store_true')
    args = p.parse_args()
    print(json.dumps(check(args.model, args.label, args.frozen, args.gauge, gpu=args.gpu),
                     allow_nan=False))
