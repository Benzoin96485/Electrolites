"""Reoptimize complex orbitals and independently differentiate HF, OS and SS energies."""
import argparse
import json

import numpy as np
from scipy.linalg import eigh

from electrolites import mp2_magnetizability as mag
from .mp2_ri_raman_orca import MODELS as SCALED
from .mp2_ri_vcd import POINT, fitted, ri, system

MODELS = {'mp2': ('exact', None, 1., 1.), **SCALED}


def energy(mf, h, s, j, k, g, frozen=0):
    """Direct complex AO SCF followed by canonical opposite and same-spin energies."""
    m = mf.mol
    no = m.nelectron//2
    dm = mf.make_rdm1().astype(complex)
    for _ in range(500):
        f = h + np.einsum('pqrs,sr->pq', j, dm) - .5*np.einsum('pqrs,qr->ps', k, dm)
        if np.max(abs(f-f.conj().T)) > 2.e-11:
            raise RuntimeError('non-Hermitian finite-field operator')
        e, c = eigh(f, s)
        o = c[:, :no]
        d = 2*(o @ o.conj().T)
        if np.max(abs(d-dm)) < 8.e-14:
            break
        dm += .65*(d-dm)
    else:
        raise RuntimeError('complex RHF failed to converge')
    hf = .5*np.trace(d @ h).real+e[:no].sum()+m.energy_nuc()
    # Exercise the conjugation of both virtual orbitals with arbitrary phases.
    c *= np.exp(1j*np.random.default_rng(246).normal(size=m.nao))
    o, v = c[:, frozen:no], c[:, no:]
    b = np.einsum('pqrs,pa,qi,rb,sj->ijab', g, v.conj(), o, v.conj(), o, optimize=True)
    delta = e[frozen:no, None]-e[no:]
    t = b/(delta[:, None, :, None]+delta[None, :, None, :])
    return np.array([hf, np.vdot(b, t).real, np.vdot(b-b.swapaxes(-1, -2), t).real])


def common(mf, origin, auxbasis, frozen):
    m = mf.mol
    fit = getattr(mf, 'with_df', None)
    if fit is None or mf.only_dfj or auxbasis is None:
        exact = m.intor('int2e')
    j = fitted(m, fit.auxbasis) if fit is not None else exact
    k = j if fit is not None and not mf.only_dfj else exact
    g = fitted(m, auxbasis) if auxbasis else exact
    with m.with_common_orig(origin):
        angular = m.intor('int1e_cg_irxp', comp=3, hermi=2)
        rr = m.intor('int1e_rr', comp=9).reshape(3, 3, m.nao, m.nao)
    h, s = mf.get_hcore(), mf.get_ovlp()

    def perturb(field):
        # Minimal coupling in the common gauge, through the quadratic term.
        a = -.5j*np.einsum('i,ipq->pq', field, angular)
        b = .125*((field @ field)*np.einsum('iipq->pq', rr)
                  -np.einsum('i,j,ijpq->pq', field, field, rr))
        return energy(mf, h+a+b, s, j, k, g, frozen)
    return perturb


def differentiate(perturb, step):
    """Six oblique directions span the symmetric magnetic curvature."""
    q = np.eye(3)
    directions = np.concatenate([q, (q+np.roll(q, 1, axis=0))/np.sqrt(2.)])
    zero = perturb(np.zeros(3))
    curv = []
    for v in directions:
        lo, hi = [perturb(v*step*t) for t in (1., .5)]
        # Time reversal makes E(B)=E(-B). Use both increments.
        curv.append(-2*(16*(hi-zero)-(lo-zero))/(3*step**2))
    return zero, directions, np.array(curv).T


def check(model='scs', label='water', frozen=1, *, step=.006, gpu=False):
    method, auxbasis, os, ss = MODELS[model]
    mf = ri.solve(system(label), method=method)
    opt = dict(frozen=frozen, origin=POINT, auxbasis=auxbasis, c_os=os, c_ss=ss)
    x = mag.kernel(mf.to_gpu() if gpu else mf, **opt)
    zero, v, y = differentiate(common(mf, POINT, auxbasis, frozen), step)
    e = os*zero[1]+ss*zero[2]
    err = dict(model=model, label=label, frozen=frozen, gpu=gpu, step=step,
               e_corr=float(abs(e-x['e_corr'])), residual=x['response_residual'],
               asymmetry=x['asymmetry'])
    corr = os*y[1]+ss*y[2]
    for key, actual in [('scf', y[0]), ('corr', corr), ('total', y[0]+corr)]:
        err[key] = ri.maximum(np.einsum('vi,ij,vj->v', v, x[key], v)-actual)
    return err


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model', choices=MODELS, default='scs')
    p.add_argument('--label', default='water')
    p.add_argument('--frozen', type=int, default=1)
    p.add_argument('--gpu', action='store_true')
    args = p.parse_args()
    print(json.dumps(check(args.model, args.label, args.frozen, gpu=args.gpu), allow_nan=False))
