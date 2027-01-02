"""Reoptimize unrestricted orbitals and doubles in collinear spin fields."""
import argparse
import json

import numpy as np
from pyscf import gto
from scipy.linalg import eigh

from .mp2_ssc import AXIS, MODELS, SPIN, UNIT, WATER, _integrals, mp2_ssc, ri, system


def energy(mf, integrals, field, frozen):
    """UHF and canonical UMP2 components with distinct alpha and beta orbitals."""
    h, s, j, k, g = integrals
    m = mf.mol
    no = m.nelectron//2
    dm = np.stack([.5*mf.make_rdm1()]*2)
    one = np.array([h+field, h-field])
    for _ in range(500):
        f = one+np.einsum('pqrs,sr->pq', j, dm.sum(axis=0))
        f -= np.einsum('pqrs,xqr->xps', k, dm)
        e, c = (np.array(z) for z in zip(*(eigh(x, s) for x in f), strict=True))
        d = c[:, :, :no] @ c[:, :, :no].swapaxes(1, 2)
        if np.max(abs(d-dm)) < 8.e-14:
            break
        dm += .65*(d-dm)
    else:
        raise RuntimeError('UHF iteration failed to converge')
    hf = .5*(np.einsum('xpq,xqp->', d, one)+e[:, :no].sum())+m.energy_nuc()
    occ, vir = c[:, :, frozen:no], c[:, :, no:]
    gap = e[:, frozen:no, None]-e[:, None, no:]

    def pair(a, b):
        x = np.einsum('pqrs,pa,qi,rb,sj->ijab', g, vir[a], occ[a], vir[b], occ[b],
                      optimize=True)
        t = x/(gap[a, :, None, :, None]+gap[b, None, :, None, :])
        if a == b:
            return .5*np.vdot(x-x.swapaxes(2, 3), t)
        return np.vdot(x, t)

    return np.array([hf, pair(0, 1), pair(0, 0)+pair(1, 1)])


def operators(m, site, axis):
    """Build the full dipolar operator directly before projecting the nucleus."""
    coord = m.atom_coord(site)
    ao = m.eval_gto('GTOval', coord[None])[0]
    fc = 4*np.pi/3*np.outer(ao, ao)
    with m.with_rinv_origin(coord):
        raw = m.intor('int1e_sa01sp', 12).reshape(3, 4, m.nao, m.nao)[:, :3]
    x = -np.einsum('i,iwpq->wpq', axis, raw)
    sd = .5*(x+x.swapaxes(1, 2))-axis[:, None, None]*fc
    return fc, sd


def spin_slopes(mf, integrals, frozen, step, fa, sa, fb, sb):
    """Mixed slopes for FC, dipolar, and each order of their cross response."""
    def mixed(a, b):
        def slope(ds):
            ep = energy(mf, integrals, ds*(a+b), frozen)
            em = energy(mf, integrals, ds*(a-b), frozen)
            return (ep-em)/(2*ds*ds)

        return (4*slope(.5*step)-slope(step))/3

    ab = mixed(fa, np.einsum('w,wpq->pq', SPIN, sb))
    ba = mixed(np.einsum('w,wpq->pq', AXIS, sa), fb)
    return dict(fc=(SPIN @ AXIS)*mixed(fa, fb), sd=sum(mixed(a, b) for a, b in zip(sa, sb)),
                fc_sd=ab+ba, ab=ab, ba=ba)


def spin(mf, integrals, frozen, step):
    return spin_slopes(mf, integrals, frozen, step, *operators(mf.mol, 0, SPIN),
                       *operators(mf.mol, 1, AXIS))


def check(model='scs', label='water', frozen=1, *, step=.0007, gpu=False):
    method, auxbasis, os, ss = MODELS[model]
    m = (gto.M(atom=WATER, basis='def2-svp', unit='Bohr', verbose=0)
         if label == 'native' else system(label))
    mf = ri.solve(m, method=method)
    options = dict(frozen=frozen, auxbasis=auxbasis, c_os=os, c_ss=ss, terms=('fc', 'sd'))
    x = mp2_ssc.kernel(mf.to_gpu() if gpu else mf, [(0, 1)], **options)
    numerical = spin(mf, _integrals(mf, auxbasis), frozen, step)
    out = dict(model=model, label=label, frozen=frozen, gpu=gpu, step=step)
    for term, values in numerical.items():
        for key, raw in [('scf', values[0]), ('corr', os*values[1]+ss*values[2])]:
            out[term+'_'+key+'_value'] = float(UNIT*raw)
            if term in x[key]['K']:
                got = x[key]['K'][term][0]
                out[term+'_'+key] = float(abs(SPIN @ got @ AXIS-UNIT*raw))
    return out


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model', choices=MODELS, default='scs')
    p.add_argument('--label', default='water')
    p.add_argument('--frozen', type=int, default=1)
    p.add_argument('--step', type=float, default=.0007)
    p.add_argument('--gpu', action='store_true')
    args = p.parse_args()
    print(json.dumps(check(args.model, args.label, args.frozen, step=args.step, gpu=args.gpu),
                     allow_nan=False))
